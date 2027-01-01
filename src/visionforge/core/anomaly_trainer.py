"""Training/scoring loop for the anomaly-detection task.

Handles both model families behind one interface:

- **ConvAutoencoder** — a real gradient loop minimizing reconstruction MSE on
  normal images; the per-image anomaly score is the mean reconstruction error.
  Best checkpoint by lowest train reconstruction loss; test AUROC is computed and
  streamed each epoch for monitoring.
- **PatchCore** — no gradient training: one pass builds the coreset memory bank
  from the normal train set, then the test set is scored. Emits a single fit
  ``epoch_end``. Having no epochs, it reads the stop signal between its phases
  instead (ADR-111).

The metric is image-level AUROC over the labelled test split (sklearn), plus a
decision threshold taken from a percentile of the normal-score distribution and
the resulting image-level F1. Reuses ``resolve_device``/``_seed_everything``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from sklearn.metrics import f1_score, roc_auc_score

from visionforge.core import resume, training_loop
from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.history_keys import upgrade_anomaly_epoch
from visionforge.core.resume_provenance import validate_resume_dataset
from visionforge.core.tracking import TensorBoardLogger
from visionforge.core.trainer import _seed_everything, resolve_device
from visionforge.core.training_health import stagnant_loss, summarize
from visionforge.models.anomaly_factory import ConvAutoencoder, PatchCore
from visionforge.utils.anomaly_config import AnomalyConfig


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Image-level AUROC; ``None`` when the labels hold fewer than two classes.

    With only normal (or only anomalous) images there is no pair to rank, so
    the AUROC is undefined. It used to come back as 0.5, which reads as a
    measured chance-level detector and entered replicate means as one (#170).
    """
    y = labels.detach().cpu().numpy()
    s = scores.detach().cpu().numpy()
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def _fmt(value: float | None) -> str:
    """A metric for the log line: four decimals, or "n/a" when undefined."""
    return "n/a" if value is None else f"{value:.4f}"


def compute_threshold(normal_scores: torch.Tensor, percentile: float) -> float:
    """Decision threshold = ``percentile`` of the normal-score distribution."""
    if normal_scores.numel() == 0:
        return 0.0
    return float(np.percentile(normal_scores.detach().cpu().numpy(), percentile))


def score_images(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Score images using reconstruction error or PatchCore patch distance."""
    if isinstance(model, ConvAutoencoder):
        recon = model(inputs)
        err: torch.Tensor = ((recon - inputs) ** 2).mean(dim=(1, 2, 3))
        return err
    if isinstance(model, PatchCore):
        return model.score(inputs)
    raise TypeError(f"Unsupported anomaly model: {type(model).__name__}")


@dataclass
class AnomalyEpochResult:
    """Metrics for a single anomaly training epoch."""

    epoch: int
    # None for PatchCore: it fits a memory bank, with no gradient loss to report.
    train_loss: float | None
    # Scored on the test split every epoch, never used to pick the checkpoint
    # (train_loss does); named for its split since ADR-241.
    # None when the test split holds a single class: nothing to rank (#170).
    test_auroc: float | None
    val_threshold: float
    # None when the test split has no anomalous image: recall is 0/0.
    val_image_f1: float | None


@dataclass
class AnomalyTrainResult:
    """Summary of a completed anomaly training run."""

    best_epoch: int
    # None when nothing was scored: a run stopped before its first epoch, or a
    # PatchCore stopped once its memory bank was built (ADR-111).
    best_auroc: float | None
    total_epochs: int
    device_used: str
    history: list[AnomalyEpochResult] = field(default_factory=list)
    model_path: Path = field(default_factory=lambda: Path("."))
    # Things about this run the researcher has to be told, because the
    # metrics alone would look like a result (ADR-099).
    warnings: list[dict[str, str]] = field(default_factory=list)
    # True only when the loop broke on the stop token (ADR-111): a run whose
    # stop arrived in its last epoch, or after it, finished and is not cut.
    stopped: bool = False


def _calibration_loader(data_module: Any) -> Any:
    """The loader whose normals calibrate the threshold.

    Prefers the module's non-augmented view of the training normals; falls back
    to the training loader for a data module that predates it (and for the
    hand-rolled ones in tests), so this is an improvement where available
    rather than a new requirement.
    """
    getter = getattr(data_module, "calibration_loader", None)
    if callable(getter):
        return getter()
    return data_module.train_loader()


class AnomalyTrainer(training_loop.TrainingOutput):
    """Manages training/scoring for one anomaly-detection experiment."""

    def __init__(self, config: AnomalyConfig) -> None:
        self._config = config
        self._loader_workers: dict[str, int] = {}
        self._percentile = config.training.threshold_percentile
        self._device, self._dp_ids, self._device_label = resolve_device(config.device)

    def fit(
        self,
        model: nn.Module,
        data_module: Any,
        optimizer: torch.optim.Optimizer | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_token: CancellationToken | None = None,
        resume_dir: Path | None = None,
    ) -> AnomalyTrainResult:
        """Train (autoencoder) or fit the memory bank (PatchCore) and score test."""
        if resume_dir is not None and isinstance(model, PatchCore):
            raise ValueError("Cannot resume PatchCore: it has no resumable epoch loop.")
        resumed = (
            resume.require_resume_state(resume_dir) if resume_dir is not None else None
        )
        if resume_dir is not None:
            validate_resume_dataset(resume_dir, self._config)
        _seed_everything(
            self._config.training.seed,
            deterministic=self._config.training.deterministic,
        )
        logger.info("AnomalyTrainer using device: {}", self._device_label)
        model = model.to(self._device)
        # PatchCore has no gradient loop and no epochs, so only the autoencoder
        # path can be continued at all. Resolved before anything is created: a
        # resumed run must continue in its own directory, or it leaves an empty
        # one behind and writes its TensorBoard events where nothing will look.
        run_dir = (
            resume_dir
            if resumed is not None and resume_dir is not None
            else self._make_run_dir()
        )
        model_path = run_dir / "best_model.pth"

        if progress_callback is not None:
            progress_callback(
                {
                    "event": "start",
                    "total_epochs": (
                        1
                        if isinstance(model, PatchCore)
                        else self._config.training.epochs
                    ),
                    "device": self._device_label,
                }
            )

        tb = TensorBoardLogger(run_dir / "tensorboard")
        try:
            if isinstance(model, PatchCore):
                result = self._fit_patchcore(
                    model, data_module, model_path, progress_callback, tb, cancel_token
                )
            else:
                result = self._fit_autoencoder(
                    model,
                    data_module,
                    optimizer,
                    model_path,
                    progress_callback,
                    tb,
                    cancel_token,
                    resumed,
                )
        finally:
            tb.close()

        self._write_run_json(run_dir, result)
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        if progress_callback is not None:
            progress_callback({"event": "end", "total_epochs": result.total_epochs})
        return result

    def evaluate(
        self, model: nn.Module, calibration_loader: Any, test_loader: Any
    ) -> tuple[float | None, float, float | None]:
        """Return test AUROC, calibrated threshold and image-level F1."""
        return self.evaluate_with_scores(model, calibration_loader, test_loader)[0]

    def evaluate_with_scores(
        self, model: nn.Module, calibration_loader: Any, test_loader: Any
    ) -> tuple[tuple[float | None, float, float | None], np.ndarray, np.ndarray]:
        """Return anomaly metrics, per-image test labels and anomaly scores."""
        model = model.to(self._device)
        model.eval()
        normal_scores = self._collect_scores(model, calibration_loader)[0]
        test_scores, test_labels = self._collect_scores(model, test_loader)
        metrics = self._metrics(normal_scores, test_scores, test_labels)
        return (
            metrics,
            test_labels.detach().cpu().numpy().ravel(),
            test_scores.detach().cpu().numpy().ravel(),
        )

    # ── private ─────────────────────────────────────────────────────────────────

    def _fit_autoencoder(
        self,
        model: nn.Module,
        data_module: Any,
        optimizer: torch.optim.Optimizer | None,
        model_path: Path,
        progress_callback: Callable[[dict[str, Any]], None] | None,
        tb: TensorBoardLogger,
        cancel_token: CancellationToken | None = None,
        resumed: resume.ResumeState | None = None,
    ) -> AnomalyTrainResult:
        cfg = self._config.training
        optimizer = optimizer or self._build_optimizer(model)
        scheduler = training_loop.build_scheduler(optimizer, cfg)
        criterion = nn.MSELoss()
        train_loader = training_loop.with_batch_progress(
            data_module.train_loader(), progress_callback, cfg.epochs
        )
        test_loader = data_module.test_loader()
        calibration_loader = _calibration_loader(data_module)
        self._loader_workers = {
            name: loader.num_workers
            for name, loader in (
                ("train", train_loader),
                ("test", test_loader),
                ("calibration", calibration_loader),
            )
            if hasattr(loader, "num_workers")
        }

        history: list[AnomalyEpochResult] = []
        best_loss = float("inf")
        best_epoch = 0
        patience = 0
        start_epoch = 1
        run_dir = model_path.parent

        # Weights alone cannot continue: the optimizer comes back too, or the
        # search restarts somewhere the loss curve never was.
        if resumed is not None:
            model.load_state_dict(resumed.model)
            optimizer.load_state_dict(resumed.optimizer)
            if scheduler is not None and resumed.scheduler is not None:
                scheduler.load_state_dict(resumed.scheduler)
            elif scheduler is not None:
                # Stopped by a version that never applied it: the epochs already
                # trained had one rate, and so will the rest of this run.
                logger.warning(
                    "Resume state of {} has no scheduler: continuing at a fixed "
                    "learning rate, as the run started.",
                    run_dir.name,
                )
                scheduler = None
            best_loss = resumed.best_metric
            best_epoch = resumed.best_epoch
            patience = resumed.patience_counter
            # A snapshot taken before ADR-241 has the AUROC under its old name.
            history = [
                AnomalyEpochResult(**upgrade_anomaly_epoch(h)) for h in resumed.history
            ]
            start_epoch = resumed.epoch + 1
            logger.info(
                "Resuming {} at epoch {} of {}.",
                run_dir.name,
                start_epoch,
                cfg.epochs,
            )
        t0 = time.monotonic()

        if resumed is not None:
            resume.restore_rng_state(
                resumed.rng_state, train_loader, test_loader, calibration_loader
            )

        stopped = False
        try:
            for epoch in range(start_epoch, cfg.epochs + 1):
                # A crash or cancellation may coincide with the stopping boundary.
                if self._autoencoder_early_stopping_reached(patience):
                    break
                # The safe point: the previous epoch's checkpoint is written and its
                # metrics emitted, so stopping here leaves the run directory whole.
                if is_cancelled(cancel_token):
                    logger.info(
                        "Run cancelled at epoch {}; keeping the best checkpoint so far.",
                        epoch,
                    )
                    stopped = True
                    break

                training_loop.set_progress_epoch(train_loader, epoch)
                epoch_lr = training_loop.current_lr(optimizer)
                train_loss = self._train_autoencoder_epoch(
                    model, train_loader, optimizer, criterion
                )
                # Before the scoring pass: NaN reconstructions make the scores
                # unusable, and a NaN loss never beats best_loss (ADR-182).
                training_loop.require_finite(
                    "train_loss", epoch, train_loss, best_epoch
                )

                normal_scores = self._collect_scores(model, calibration_loader)[0]
                test_scores, test_labels = self._collect_scores(model, test_loader)
                auroc, threshold, f1 = self._metrics(
                    normal_scores, test_scores, test_labels
                )
                # No validation split: plateau watches the loss that also picks
                # the checkpoint.
                training_loop.step_scheduler(scheduler, train_loss)
                history.append(
                    AnomalyEpochResult(epoch, train_loss, auroc, threshold, f1)
                )
                self._report_autoencoder_epoch(
                    history[-1], tb, progress_callback, t0, lr=epoch_lr
                )

                if train_loss < best_loss:
                    best_loss = train_loss
                    best_epoch = epoch
                    patience = 0
                    training_loop.save_weights(model.state_dict(), model_path)
                else:
                    patience += 1

                # Snapshot the completed epoch, including best metric and patience.
                resume.save_resume_state(
                    run_dir,
                    resume.ResumeState(
                        epoch=epoch,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        scheduler=training_loop.scheduler_state_dict(scheduler),
                        scaler=None,
                        best_metric=best_loss,
                        best_epoch=best_epoch,
                        patience_counter=patience,
                        history=[asdict(h) for h in history],
                        rng_state=resume.capture_rng_state(
                            train_loader, test_loader, calibration_loader
                        ),
                    ),
                )

                # 0 disables early stopping outright. Without this guard it
                # would mean the opposite -- the very first epoch without an
                # improvement satisfies `1 >= 0` and ends the run.
                if self._autoencoder_early_stopping_reached(patience):
                    logger.info("Early stopping at epoch {}.", epoch)
                    break
            if not is_cancelled(cancel_token):
                resume.clear_resume_state(run_dir)
            return self._build_autoencoder_result(
                model, model_path, history, best_epoch, stopped
            )
        except Exception as error:
            with training_loop.recording_failure(run_dir):
                self._record_failure(
                    error,
                    model_path,
                    history,
                    best_epoch,
                    trained=len(history) >= start_epoch,
                )
            raise

    def _report_autoencoder_epoch(
        self,
        result: AnomalyEpochResult,
        tb: TensorBoardLogger,
        progress_callback: Callable[[dict[str, Any]], None] | None,
        t0: float,
        *,
        lr: float | None = None,
    ) -> None:
        """Log reconstruction metrics and emit the completed epoch event."""
        epoch = result.epoch
        train_loss = result.train_loss
        auroc = result.test_auroc
        threshold = result.val_threshold
        f1 = result.val_image_f1
        tb.log_scalars(
            epoch,
            {
                "loss/recon_train": train_loss,
                "auroc/test": auroc,
                "image_f1/val": f1,
                "threshold/val": threshold,
            },
        )

        logger.info(
            "Epoch {}/{} | recon_loss={:.4f} auroc={} f1={}",
            epoch,
            self._config.training.epochs,
            train_loss,
            _fmt(auroc),
            _fmt(f1),
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "epoch_end",
                    "epoch": epoch,
                    "total_epochs": self._config.training.epochs,
                    "train_loss": train_loss,
                    "test_auroc": auroc,
                    "val_image_f1": f1,
                    "val_threshold": threshold,
                    **({} if lr is None else {"lr": lr}),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
            )

    def _autoencoder_early_stopping_reached(self, patience: int) -> bool:
        """Keep zero patience disabled at both epoch stopping boundaries."""
        limit = self._config.training.early_stopping_patience
        return bool(limit > 0 and patience >= limit)

    def _train_autoencoder_epoch(
        self,
        model: nn.Module,
        train_loader: Any,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ) -> float:
        """Train one reconstruction epoch and return its mean batch loss."""
        model.train()
        total = 0.0
        for inputs, _ in train_loader:
            inputs = inputs.to(self._device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            recon = model(inputs)
            loss = criterion(recon, inputs)
            loss.backward()
            optimizer.step()
            total += loss.item()
        n = len(train_loader)
        return total / n if n > 0 else 0.0

    def _record_failure(
        self,
        error: Exception,
        model_path: Path,
        history: list[AnomalyEpochResult],
        best_epoch: int,
        *,
        trained: bool,
    ) -> None:
        """Leave a failed run.json with the error and the epochs that ran (ADR-182)."""
        best = next((r for r in history if r.epoch == best_epoch), None)
        failed = AnomalyTrainResult(
            best_epoch=best_epoch,
            best_auroc=best.test_auroc if best else None,
            total_epochs=len(history),
            device_used=self._device_label,
            history=history,
            model_path=model_path,
        )
        run_dir = model_path.parent
        training_loop.record_failed_fit(
            run_dir,
            error,
            lambda: self._write_run_json(run_dir, failed),
            trained=trained,
        )

    def _build_autoencoder_result(
        self,
        model: nn.Module,
        model_path: Path,
        history: list[AnomalyEpochResult],
        best_epoch: int,
        stopped: bool,
    ) -> AnomalyTrainResult:
        """Keep the trained checkpoint and summarize reconstruction training."""
        if not history:
            # Stopped before its first epoch: there is nothing to keep, and
            # saving the untrained weights would hand the block a "result" to
            # score that nothing was trained for (ADR-111).
            return AnomalyTrainResult(
                best_epoch=0,
                best_auroc=None,
                total_epochs=0,
                device_used=self._device_label,
                model_path=model_path,
                stopped=True,
            )

        if not model_path.is_file():
            torch.save(model.state_dict(), model_path)
            best_epoch = best_epoch or len(history)
        best = next((r for r in history if r.epoch == best_epoch), history[-1])
        health = summarize([stagnant_loss([h.train_loss for h in history])])
        for warning in health:
            logger.warning("{}", warning["message"])

        return AnomalyTrainResult(
            stopped=stopped,
            warnings=health,
            best_epoch=best_epoch,
            best_auroc=best.test_auroc,
            total_epochs=len(history),
            device_used=self._device_label,
            history=history,
            model_path=model_path,
        )

    def _fit_patchcore(
        self,
        model: PatchCore,
        data_module: Any,
        model_path: Path,
        progress_callback: Callable[[dict[str, Any]], None] | None,
        tb: TensorBoardLogger,
        cancel_token: CancellationToken | None = None,
    ) -> AnomalyTrainResult:
        model.eval()
        train_loader = data_module.train_loader()
        test_loader = data_module.test_loader()
        self._loader_workers = {
            name: loader.num_workers
            for name, loader in (("train", train_loader), ("test", test_loader))
            if hasattr(loader, "num_workers")
        }
        t0 = time.monotonic()

        # PatchCore has no epochs, so the one `epoch_end` at the end used to be
        # the only output — and the memory bank takes minutes to hours to build.
        # An hour of silence reads as a hung process, so each phase reports.
        def phase(label: str, done: int, total: int) -> None:
            """Emit progress for a completed PatchCore fitting phase."""
            if progress_callback is None:
                return
            progress_callback(
                {
                    "event": "phase",
                    "label": label,
                    "done": done,
                    "total": total,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                }
            )

        # No epochs to stop at, so the stop signal is read between phases and
        # between feature-extraction batches (ADR-111). The memory bank itself
        # is one uninterruptible call: a stop that arrives while it is being
        # built lands when it is done.
        with torch.no_grad():
            patches = []
            n_batches = len(train_loader)
            phase("extraindo features", 0, n_batches)
            for i, (inputs, _) in enumerate(train_loader, start=1):
                if is_cancelled(cancel_token):
                    break
                inputs = inputs.to(self._device, non_blocking=True)
                feats = model.extract(inputs).reshape(-1, model.feature_dim)
                patches.append(feats.cpu())
                phase("extraindo features", i, n_batches)
            if is_cancelled(cancel_token):
                # A bank from part of the normals would be a different model
                # that looks like this one, so nothing is kept.
                logger.info("PatchCore stopped before its memory bank was built.")
                return AnomalyTrainResult(
                    best_epoch=0,
                    best_auroc=None,
                    total_epochs=0,
                    device_used=self._device_label,
                    model_path=model_path,
                    stopped=True,
                )
            model.fit(
                torch.cat(patches, dim=0).to(self._device),
                progress=lambda done, total: phase("montando o banco", done, total),
            )

        if is_cancelled(cancel_token):
            # The bank is the model and the expensive part, so it is kept; the
            # scoring the stop asked to skip can be done later by testing the run.
            torch.save(model.state_dict(), model_path)
            logger.info("PatchCore stopped after its memory bank; kept unscored.")
            return AnomalyTrainResult(
                best_epoch=1,
                best_auroc=None,
                total_epochs=1,
                device_used=self._device_label,
                model_path=model_path,
                stopped=True,
            )

        phase("pontuando", 0, 2)
        normal_scores = self._collect_scores(model, _calibration_loader(data_module))[0]
        phase("pontuando", 1, 2)
        test_scores, test_labels = self._collect_scores(model, test_loader)
        phase("pontuando", 2, 2)
        auroc, threshold, f1 = self._metrics(normal_scores, test_scores, test_labels)
        torch.save(model.state_dict(), model_path)
        tb.log_scalars(
            1,
            {"auroc/test": auroc, "image_f1/val": f1, "threshold/val": threshold},
        )

        logger.info("PatchCore fit | auroc={} f1={}", _fmt(auroc), _fmt(f1))
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "epoch_end",
                    "epoch": 1,
                    "total_epochs": 1,
                    "train_loss": None,
                    "test_auroc": auroc,
                    "val_image_f1": f1,
                    "val_threshold": threshold,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
            )
        return AnomalyTrainResult(
            best_epoch=1,
            best_auroc=auroc,
            total_epochs=1,
            device_used=self._device_label,
            history=[AnomalyEpochResult(1, None, auroc, threshold, f1)],
            model_path=model_path,
        )

    def _collect_scores(
        self, model: nn.Module, loader: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (scores, labels) over ``loader`` as 1-D CPU tensors."""
        model.eval()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        with torch.no_grad():
            for inputs, label in loader:
                inputs = inputs.to(self._device, non_blocking=True)
                scores.append(self._image_scores(model, inputs).cpu())
                labels.append(
                    label if isinstance(label, torch.Tensor) else torch.tensor(label)
                )
        if not scores:
            return torch.empty(0), torch.empty(0)
        return torch.cat(scores), torch.cat(labels)

    def _image_scores(self, model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        """Per-image anomaly score (reconstruction error or patch distance)."""
        return score_images(model, inputs)

    def _metrics(
        self,
        normal_scores: torch.Tensor,
        test_scores: torch.Tensor,
        test_labels: torch.Tensor,
    ) -> tuple[float | None, float, float | None]:
        auroc = compute_auroc(test_scores, test_labels)
        threshold = compute_threshold(normal_scores, self._percentile)
        preds = (test_scores >= threshold).long().cpu().numpy()
        y = test_labels.long().cpu().numpy()
        # Without an anomalous image recall is 0/0 and F1 undefined; sklearn's
        # zero_division=0 would report a measured 0.0 instead.
        f1 = float(f1_score(y, preds, zero_division=0)) if y.any() else None
        return auroc, threshold, f1

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        cfg = self._config.training
        builders: dict[str, Callable[..., torch.optim.Optimizer]] = {
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
            "adamw": torch.optim.AdamW,
        }
        return builders[cfg.optimizer](
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

    def _write_run_json(self, run_dir: Path, result: AnomalyTrainResult) -> None:
        """Write the ADR-013 run.json with anomaly metrics and history."""
        training_loop.write_task_run_json(
            self._config,
            run_dir,
            result,
            getattr(self, "_loader_workers", {}),
            best_metric="best_auroc",
            epoch_metrics={
                "auroc": "test_auroc",
                "threshold": "val_threshold",
                "image_f1": "val_image_f1",
            },
            history_fields=(
                "epoch",
                "train_loss",
                "test_auroc",
                "val_image_f1",
                "val_threshold",
            ),
            mask_empty_best=False,
        )


__all__ = [
    "AnomalyTrainer",
    "AnomalyTrainResult",
    "AnomalyEpochResult",
    "compute_auroc",
    "compute_threshold",
    "score_images",
]
