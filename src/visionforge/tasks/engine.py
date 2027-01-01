"""Generic training engine for researcher-defined tasks (ADR-058).

Drives a :class:`~visionforge.tasks.base.TaskSpec`'s four Level 1 hooks with
everything the built-in trainers provide — seeding (+ determinism flag), device
resolution, the epoch loop with optional AMP, LR scheduling, early stopping,
best-checkpoint selection by the task's declared primary metric (direction
aware), SSE ``start``/``epoch_end``/``end`` events, TensorBoard scalars, the
primary-metric curve plot and the ADR-013 ``run.json`` with environment capture.

A Level 2 task (custom ``run``) receives a :class:`TaskRunContext` instead and
owns the loop while still honouring the run-dir/SSE/run.json contracts.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import torch
from loguru import logger
from torch import nn

from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.dataset_fingerprint import fingerprint_from_config
from visionforge.core.plotter import MetricsPlotter
from visionforge.core.run_record_file import write_run_record
from visionforge.core.run_record_version import version_header
from visionforge.core.tracking import TensorBoardLogger
from visionforge.core.trainer import _seed_everything, resolve_device
from visionforge.core.training_loop import (
    NonFiniteMetricError,
    current_lr,
    record_non_finite_failure,
    require_finite,
    set_progress_epoch,
    with_batch_progress,
)
from visionforge.core.user_code import (
    TASK,
    USER_CODE_KEY,
    code_entry,
    model_entries,
    source_file,
    user_code_block,
)
from visionforge.tasks.base import BaseTaskConfig
from visionforge.tasks.registry import TaskInfo
from visionforge.utils.environment import capture_environment

ProgressCallback = Callable[[dict[str, Any]], None]
_CHECKPOINT_NAME = "best_model.pth"


def _plain_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """The metrics with numpy and torch scalars as ``float``.

    A task returns what scikit-learn or numpy gave it, and JSON takes no
    ``np.float32``: the finished run would fail while its record is written.
    """
    return {
        key: float(value) if hasattr(value, "item") else value
        for key, value in metrics.items()
    }


@dataclass
class TaskEpochResult:
    """One epoch of a custom-task run: train loss + the task's val metrics."""

    epoch: int
    train_loss: float
    val_metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class TaskRunResult:
    """Summary of a completed custom-task run."""

    metrics: dict[str, float]
    best_epoch: int
    total_epochs: int
    device_used: str
    run_dir: Path
    model_path: Path | None
    history: list[TaskEpochResult] = field(default_factory=list)
    # Plot files this run produced, so run.json can declare them (ADR-079).
    graphics: list[Path] = field(default_factory=list)
    # True only when the Level 1 loop broke on the stop token (ADR-111). A
    # Level 2 run owns its loop, so it is never cut.
    stopped: bool = False
    # Health warnings for the researcher, as in the built-in trainers (ADR-099).
    warnings: list[dict[str, str]] = field(default_factory=list)


@dataclass
class TaskRunContext:
    """What a Level 2 ``run(cfg, ctx)`` gets to honour the contracts itself."""

    run_dir: Path
    device: torch.device
    device_label: str
    emit: ProgressCallback

    def __post_init__(self) -> None:
        # Not a field: the public members of the context are pinned (ADR-190).
        # Every checkpoint written through ``save_checkpoint``, in order, so the
        # engine can record the one the run leaves behind in run.json (ADR-276).
        self._saved_checkpoints: list[Path] = []

    def save_checkpoint(self, model: nn.Module, name: str = _CHECKPOINT_NAME) -> Path:
        """Persist ``model``'s state dict under the run dir and return the path."""
        path = self.run_dir / name
        torch.save(model.state_dict(), path)
        self._saved_checkpoints.append(path)
        return path

    def _recorded_checkpoint(self) -> Path | None:
        """The checkpoint run.json names: ``best_model.pth`` if saved, else the last."""
        for path in reversed(self._saved_checkpoints):
            if path.name == _CHECKPOINT_NAME:
                return path
        return self._saved_checkpoints[-1] if self._saved_checkpoints else None


class GenericTaskEngine:
    """Runs one custom task config end to end (Level 1 hooks or Level 2 run)."""

    def __init__(self, info: TaskInfo, config: BaseTaskConfig) -> None:
        if info.spec_cls is None:
            raise ValueError(f"Task '{info.key}' has no spec class registered.")
        self._info = info
        self._config = config
        self._device, _, self._device_label = resolve_device(config.device)

    def run(
        self,
        progress_callback: ProgressCallback | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> TaskRunResult:
        """Train per the spec and return the aggregated result.

        ``cancel_token`` is read at the top of each Level 1 epoch, like the
        built-in trainers do (ADR-088). A Level 2 ``run`` owns its loop and has
        no hook to read it at, so it always runs to its end (ADR-111).

        Raises:
            ValueError: when a hook reports no value for the primary metric.
        """
        cfg = self._config
        info = self._info
        assert info.spec_cls is not None  # narrowed in __init__
        spec = info.spec_cls()
        emit: ProgressCallback = progress_callback or (lambda _e: None)

        _seed_everything(cfg.training.seed, deterministic=cfg.training.deterministic)
        run_dir = self._make_run_dir()
        logger.info("Custom task '{}' using device: {}", info.key, self._device_label)

        if spec.has_custom_run():
            ctx = TaskRunContext(
                run_dir=run_dir,
                device=self._device,
                device_label=self._device_label,
                emit=emit,
            )
            emit({"event": "start", "total_epochs": 1, "device": self._device_label})
            metrics = _plain_metrics(spec.run(cfg, ctx) or {})
            result = TaskRunResult(
                metrics=metrics,
                best_epoch=1,
                total_epochs=1,
                device_used=self._device_label,
                run_dir=run_dir,
                model_path=ctx._recorded_checkpoint(),
            )
            self._write_run_json(result)
            emit({"event": "end", "total_epochs": 1})
            return result

        return self._run_level1(spec, cfg, run_dir, emit, cancel_token)

    # ── level 1 loop ─────────────────────────────────────────────────────────

    def _run_level1(
        self,
        spec: Any,
        cfg: BaseTaskConfig,
        run_dir: Path,
        emit: ProgressCallback,
        cancel_token: CancellationToken | None = None,
    ) -> TaskRunResult:
        """Run the Level 1 epoch loop with checkpoint and stop handling."""
        model = spec.build_model(cfg).to(self._device)
        train_loader, val_loader, test_loader = spec.build_loaders(cfg)
        train_loader = with_batch_progress(train_loader, emit, cfg.training.epochs)
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)

        primary = self._info.primary_metric
        higher_better = self._info.metrics.get(primary, "higher") == "higher"
        best_value = float("-inf") if higher_better else float("inf")
        best_epoch = 0
        patience = 0
        model_path = run_dir / _CHECKPOINT_NAME
        history: list[TaskEpochResult] = []
        use_amp = cfg.training.mixed_precision and self._device.type == "cuda"
        scaler = torch.amp.GradScaler(enabled=use_amp)
        tb = TensorBoardLogger(run_dir / "tensorboard")
        t0 = time.monotonic()

        emit(
            {
                "event": "start",
                "total_epochs": cfg.training.epochs,
                "device": self._device_label,
            }
        )
        stopped = False
        try:
            for epoch in range(1, cfg.training.epochs + 1):
                # The same safe point as the built-in trainers: the previous
                # epoch's checkpoint is written and its metrics emitted.
                if is_cancelled(cancel_token):
                    logger.info(
                        "Run cancelled at epoch {}; keeping the best checkpoint.",
                        epoch,
                    )
                    stopped = True
                    break
                set_progress_epoch(train_loader, epoch)
                epoch_lr = current_lr(optimizer)
                train_loss = self._train_epoch(
                    spec, model, train_loader, cfg, optimizer, scaler, use_amp, epoch
                )
                # A NaN loss poisons the weights; stop before scoring them (ADR-182).
                require_finite("train_loss", epoch, train_loss, best_epoch)

                model.eval()
                val_metrics = _plain_metrics(
                    spec.compute_metrics(model, val_loader, cfg)
                )
                value = self._primary_metric_value(val_metrics, primary)
                require_finite(primary, epoch, value, best_epoch)
                history.append(TaskEpochResult(epoch, train_loss, dict(val_metrics)))
                tb.log_scalars(
                    epoch,
                    {"loss/train": train_loss}
                    | {f"{k}/val": v for k, v in val_metrics.items()},
                )
                emit(
                    self._epoch_event(
                        epoch,
                        cfg.training.epochs,
                        train_loss,
                        value,
                        val_metrics,
                        epoch_lr,
                        round(time.monotonic() - t0, 3),
                    )
                )

                improved = value > best_value if higher_better else value < best_value
                if improved:
                    best_value = value
                    best_epoch = epoch
                    patience = 0
                    torch.save(model.state_dict(), model_path)
                else:
                    patience += 1
                    # 0 disables early stopping, as in the built-in trainers;
                    # unguarded, `1 >= 0` ends the run at the first epoch
                    # without improvement.
                    if (
                        cfg.training.early_stopping_patience > 0
                        and patience >= cfg.training.early_stopping_patience
                    ):
                        logger.info("Early stopping at epoch {}.", epoch)
                        break

                self._step_scheduler(scheduler, value)
        except NonFiniteMetricError as error:
            self._record_non_finite(error, run_dir, model_path, history, best_epoch)
            raise
        finally:
            tb.close()

        return self._finish_level1(
            spec,
            cfg,
            run_dir,
            emit,
            model,
            val_loader,
            test_loader,
            model_path,
            history,
            best_epoch,
            stopped,
        )

    def _record_non_finite(
        self,
        error: NonFiniteMetricError,
        run_dir: Path,
        model_path: Path,
        history: list[TaskEpochResult],
        best_epoch: int,
    ) -> None:
        """Leave a failed run.json that names the epoch and the metric (ADR-182)."""
        failed = TaskRunResult(
            metrics={},
            best_epoch=best_epoch,
            total_epochs=len(history),
            device_used=self._device_label,
            run_dir=run_dir,
            model_path=model_path if model_path.is_file() else None,
            history=history,
            warnings=[error.health_warning().to_dict()],
        )
        self._write_run_json(failed)
        record_non_finite_failure(run_dir, error)

    @staticmethod
    def _epoch_event(
        epoch: int,
        total_epochs: int,
        train_loss: float,
        value: float,
        val_metrics: dict[str, float],
        lr: float | None,
        elapsed_s: float,
    ) -> dict[str, Any]:
        """The ``epoch_end`` event of one epoch."""
        return {
            "event": "epoch_end",
            "epoch": epoch,
            "total_epochs": total_epochs,
            "train_loss": train_loss,
            # val_accuracy keeps the live monitor's chart populated for any
            # task (it plots this compat field).
            "val_accuracy": value,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **({} if lr is None else {"lr": lr}),
            "elapsed_s": elapsed_s,
        }

    @staticmethod
    def _primary_metric_value(val_metrics: dict[str, float], primary: str) -> float:
        """Validate and read the declared primary validation metric."""
        if primary not in val_metrics:
            raise ValueError(
                f"compute_metrics must return the declared primary metric "
                f"'{primary}' (got: {sorted(val_metrics)})."
            )
        return float(val_metrics[primary])

    def _train_epoch(
        self,
        spec: Any,
        model: nn.Module,
        train_loader: Any,
        cfg: BaseTaskConfig,
        optimizer: torch.optim.Optimizer,
        scaler: Any,
        use_amp: bool,
        epoch: int,
    ) -> float:
        """Train one epoch and return its mean batch loss.

        Raises:
            ValueError: if the loader yields no batch: the epoch trained nothing.
        """
        model.train()
        total = 0.0
        batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self._device.type, enabled=use_amp):
                loss = spec.compute_loss(model, batch, cfg)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            batches += 1
        if not batches:
            raise ValueError(
                f"The train loader gave no batch in epoch {epoch}, so nothing was "
                f"trained. Check build_loaders: drop_last=True with fewer samples "
                f"than batch_size ({cfg.training.batch_size}), an empty dataset, or "
                f"an iterator that can only be read once."
            )
        return total / batches

    @staticmethod
    def _step_scheduler(scheduler: Any | None, value: float) -> None:
        """Step the scheduler with the primary metric only for plateau mode."""
        if scheduler is None:
            return
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(value)
        else:
            scheduler.step()

    def _finish_level1(
        self,
        spec: Any,
        cfg: BaseTaskConfig,
        run_dir: Path,
        emit: ProgressCallback,
        model: nn.Module,
        val_loader: Any,
        test_loader: Any,
        model_path: Path,
        history: list[TaskEpochResult],
        best_epoch: int,
        stopped: bool,
    ) -> TaskRunResult:
        """Save final artifacts and report completed or stopped training."""
        if not history:
            # Stopped before its first epoch. Saving the untrained weights here
            # and scoring them would report a result nothing was trained for.
            empty = TaskRunResult(
                stopped=True,
                metrics={},
                best_epoch=0,
                total_epochs=0,
                device_used=self._device_label,
                run_dir=run_dir,
                model_path=None,
            )
            self._write_run_json(empty)
            emit({"event": "end", "total_epochs": 0})
            return empty

        if not model_path.is_file():  # no epoch improved (NaN); keep a checkpoint
            torch.save(model.state_dict(), model_path)
            best_epoch = best_epoch or len(history)

        # Reload the best checkpoint and compute the final (+ optional test) metrics.
        model.load_state_dict(
            torch.load(str(model_path), map_location="cpu", weights_only=True)
        )
        model = model.to(self._device)
        model.eval()
        final_metrics = {
            k: float(v) for k, v in spec.compute_metrics(model, val_loader, cfg).items()
        }
        if test_loader is not None:
            test_metrics = spec.compute_metrics(model, test_loader, cfg)
            final_metrics |= {f"test_{k}": float(v) for k, v in test_metrics.items()}

        graphics = self._render_curves(run_dir, history)
        result = TaskRunResult(
            stopped=stopped,
            metrics=final_metrics,
            best_epoch=best_epoch,
            total_epochs=len(history),
            device_used=self._device_label,
            run_dir=run_dir,
            model_path=model_path,
            history=history,
            graphics=graphics,
        )
        self._write_run_json(result)
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        emit({"event": "end", "total_epochs": len(history)})
        return result

    # ── helpers ──────────────────────────────────────────────────────────────

    def _make_run_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = self._config.output.models_dir / f"{self._config.name}_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        cfg = self._config.training
        params = [p for p in model.parameters() if p.requires_grad]
        if cfg.optimizer == "sgd":
            return torch.optim.SGD(
                params, lr=cfg.learning_rate, momentum=0, weight_decay=cfg.weight_decay
            )
        if cfg.optimizer == "adamw":
            return torch.optim.AdamW(
                params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        return torch.optim.Adam(
            params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> Any | None:
        sched = self._config.training.scheduler
        if sched.kind == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self._config.training.epochs
            )
        if sched.kind == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=sched.step_size, gamma=sched.gamma
            )
        if sched.kind == "plateau":
            mode: Literal["min", "max"] = (
                "max"
                if self._info.metrics.get(self._info.primary_metric) == "higher"
                else "min"
            )
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=mode,
                patience=sched.patience,
                factor=sched.factor,
                min_lr=sched.min_lr,
            )
        return None

    def _render_curves(
        self, run_dir: Path, history: list[TaskEpochResult]
    ) -> list[Path]:
        """Render the loss curve and the primary-metric curve; return what exists.

        Returning the paths is the point (ADR-079): the primary-metric curve was
        already being written here, but ``run.json`` declared ``graphics: []``,
        so every custom run left an orphaned PNG on disk that the GUI never
        showed. A loss curve comes free from the same history and is what every
        built-in task plots first.
        """
        graphics: list[Path] = []

        if history:
            loss_path = run_dir / "loss.png"
            MetricsPlotter.metric_curve(
                [r.epoch for r in history],
                [r.train_loss for r in history],
                loss_path,
                label="train_loss",
                ylabel="loss",
                title=f"{self._info.label} — train loss",
                color="#3b82f6",
            )
            graphics.append(loss_path)

        primary = self._info.primary_metric
        epochs = [r.epoch for r in history if primary in r.val_metrics]
        values = [r.val_metrics[primary] for r in history if primary in r.val_metrics]
        if values:
            curve_path = run_dir / f"{primary}_curve.png"
            MetricsPlotter.metric_curve(
                epochs,
                values,
                curve_path,
                label=primary,
                ylabel=primary,
                title=f"{self._info.label} — {primary} (val)",
            )
            graphics.append(curve_path)

        return graphics

    def _user_code(self) -> dict[str, Any]:
        """The ``user_code`` field: the task's file and the custom model's (ADR-266)."""
        block = user_code_block(
            [
                code_entry(TASK, self._info.key, source_file(self._info.spec_cls)),
                *model_entries(self._config),
            ]
        )
        return {USER_CODE_KEY: block} if block else {}

    def _write_run_json(self, result: TaskRunResult) -> None:
        """Write the ADR-013 run.json; ``task`` is stamped ``custom:<key>``."""
        run_json: dict[str, Any] = {
            **version_header(),
            "id": f"{self._config.name}_{result.run_dir.name}",
            "experiment": self._config.name,
            "task": f"custom:{self._info.key}",
            "task_label": self._info.label,
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            # True when the stop cut this run (ADR-111); "completed" says only
            # that it ended cleanly, with total_epochs as far as it got.
            "stopped": result.stopped,
            "device_used": result.device_used,
            "environment": capture_environment(),
            # Proves two runs saw the same data, not just the same path.
            "dataset_fingerprint": fingerprint_from_config(self._config),
            **self._user_code(),
            "run_dir": str(result.run_dir.resolve()),
            "config": self._config.model_dump(mode="json"),
            "metrics": {
                "best_epoch": result.best_epoch,
                "total_epochs": result.total_epochs,
                **result.metrics,
            },
            "history": [
                {
                    "epoch": r.epoch,
                    "train_loss": r.train_loss,
                    **{f"val_{k}": v for k, v in r.val_metrics.items()},
                }
                for r in result.history
            ],
            "artifacts": {
                "model": str(result.model_path) if result.model_path else None,
                "graphics": [str(p) for p in result.graphics],
                "report": None,
            },
            "tests": [],
            "warnings": result.warnings,
        }
        write_run_record(result.run_dir / "run.json", run_json)


__all__ = [
    "GenericTaskEngine",
    "TaskEpochResult",
    "TaskRunContext",
    "TaskRunResult",
]
