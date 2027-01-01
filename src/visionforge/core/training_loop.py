"""Shared training lifecycle helpers with explicit task-specific inputs."""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader

from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.dataset_fingerprint import fingerprint_from_config
from visionforge.core.lone_batch import settle_lone_batch
from visionforge.core.resume import (
    ResumeState,
    capture_rng_state,
    clear_resume_state,
    require_resume_state,
    restore_rng_state,
    save_resume_state,
)
from visionforge.core.resume_provenance import validate_resume_dataset
from visionforge.core.run_record_file import (
    replace_file,
    update_run_record,
    write_fit_record,
)
from visionforge.core.run_record_version import version_header
from visionforge.core.tracking import TensorBoardLogger
from visionforge.core.training_health import HealthWarning, non_finite_metric
from visionforge.core.user_code import config_user_code
from visionforge.utils.environment import capture_environment

type ParameterGroups = tuple[list[nn.Parameter], list[nn.Parameter]]


@dataclass(frozen=True)
class MetricPolicy:
    """Select the epoch metric and its checkpoint improvement direction."""

    name: str
    higher_is_better: bool = False


VAL_LOSS = "val_loss"


class NonFiniteMetricError(RuntimeError):
    """The epoch metric that ranks checkpoints came out NaN or infinite (ADR-182).

    A NaN never compares as an improvement, so without this the run trained to
    the last epoch with no best checkpoint and then failed on a missing file,
    naming neither the epoch nor the metric.
    """

    def __init__(
        self, name: str, epoch: int, value: float, best_epoch: int = 0
    ) -> None:
        self.name = name
        self.epoch = epoch
        self.value = value
        self.best_epoch = best_epoch
        kept = (
            f"the checkpoint from epoch {best_epoch} was kept"
            if best_epoch > 0
            else "no checkpoint was saved"
        )
        super().__init__(
            f"non-finite validation metric {name}={value} at epoch {epoch}; "
            f"training stopped and {kept} "
            "(the loss diverged or the model output NaN)."
        )

    def health_warning(self) -> HealthWarning:
        """The run.json warning for this failure, in the current language."""
        return non_finite_metric(self.name, self.epoch, self.value, self.best_epoch)


def require_finite(name: str, epoch: int, value: float, best_epoch: int = 0) -> None:
    """Raise :class:`NonFiniteMetricError` unless ``value`` is a finite number."""
    if not math.isfinite(value):
        raise NonFiniteMetricError(name, epoch, value, best_epoch)


@dataclass
class EpochState[Epoch]:
    """Carry completed history and stopping bookkeeping between epochs."""

    history: list[Epoch]
    best_metric: float
    best_epoch: int
    patience_counter: int
    start_epoch: int

    @property
    def trained(self) -> bool:
        """Whether an epoch ran since the loop started, or since it was continued."""
        return len(self.history) >= self.start_epoch


@dataclass(frozen=True)
class EpochRuntime:
    """Bind loaders and lifecycle boundaries for one epoch loop."""

    train_loader: DataLoader[Any] | BatchProgressLoader
    val_loader: DataLoader[Any]
    total_epochs: int
    resumed: ResumeState | None
    cancel_token: CancellationToken | None


@dataclass(frozen=True)
class CheckpointContext:
    """Bind a model's checkpoint destination and serialization adapters."""

    model: nn.Module
    model_path: Path
    save_best: Callable[
        [ThreadPoolExecutor, Future[None] | None, nn.Module, Path], Future[None]
    ]
    components: Callable[[], dict[str, Any]]


@dataclass
class CheckpointWrites:
    """Track the serial checkpoint writer and its pending best-model save."""

    pool: ThreadPoolExecutor
    future: Future[None] | None = None


@dataclass(frozen=True)
class EpochCallbacks[Epoch]:
    """Provide task computation, reporting and the early-stop boundary."""

    compute: Callable[[int], Epoch]
    report: Callable[[Epoch], None]
    early_stop: Callable[[int], bool]


def current_lr(optimizer: torch.optim.Optimizer | None) -> float | None:
    """The learning rate the config's ``learning_rate`` sets, as it is now.

    Fine-tuning with ``backbone_lr_multiplier`` puts the backbone first, at a
    scaled rate, and the head last at ``learning_rate`` (``build_optimizer``), so
    the last group is the one to read. Every other optimizer has a single group.
    """
    if optimizer is None or not optimizer.param_groups:
        return None
    lr = optimizer.param_groups[-1].get("lr")
    return float(lr) if isinstance(lr, int | float) else None


class EpochLr:
    """The learning rate an epoch trained with.

    The schedulers step at the end of the epoch, inside ``compute``, so the rate
    read when the epoch is reported is already the next one. ``around`` reads it
    before the epoch runs.
    """

    def __init__(self, optimizer: torch.optim.Optimizer | None) -> None:
        self._optimizer = optimizer
        self.value: float | None = None

    def around[Epoch](self, compute: Callable[[int], Epoch]) -> Callable[[int], Epoch]:
        def run(epoch: int) -> Epoch:
            self.value = current_lr(self._optimizer)
            return compute(epoch)

        return run

    def fields(self) -> dict[str, Any]:
        """The ``lr`` field of the epoch event, or none before the first epoch."""
        return {} if self.value is None else {"lr": self.value}


@dataclass(frozen=True)
class FitOptions:
    """Carry caller-owned optimization, progress and continuation controls."""

    optimizer: torch.optim.Optimizer | None
    progress_callback: Callable[[dict[str, Any]], None] | None
    cancel_token: CancellationToken | None
    resume_dir: Path | None


@dataclass(frozen=True)
class FitServices:
    """Provide the task's seeding, logging and checkpoint implementations."""

    seed: Callable[..., None]
    tensorboard_factory: Callable[[Path], TensorBoardLogger]
    save_best: Callable[
        [ThreadPoolExecutor, Future[None] | None, nn.Module, Path], Future[None]
    ]


@dataclass(frozen=True)
class FitResultAdapter[Result]:
    """Describe task-specific ranking and final training-result construction."""

    result_type: Callable[..., Result]
    metric: MetricPolicy
    best_field: str
    log_format: str
    ensure_checkpoint: Callable[..., tuple[int, float]] | None = None


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg_training: Any
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build the configured scheduler using validation loss for plateau mode."""
    sched_cfg = cfg_training.scheduler
    if sched_cfg.kind == "none":
        return None
    if sched_cfg.kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg_training.epochs
        )
    if sched_cfg.kind == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=sched_cfg.step_size, gamma=sched_cfg.gamma
        )
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=sched_cfg.patience,
        factor=sched_cfg.factor,
        min_lr=sched_cfg.min_lr,
    )


def make_run_dir(models_dir: Path, name: str) -> Path:
    """Create a timestamped run directory without overwriting an existing run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = models_dir / name / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def resolve_run_dir(
    resumed: ResumeState | None,
    resume_dir: Path | None,
    create_run_dir: Callable[[], Path],
) -> Path:
    """Reuse the resume directory before creating output artifacts."""
    if resumed is not None and resume_dir is not None:
        return resume_dir
    return create_run_dir()


def early_stopping_reached(patience_counter: int, patience: int) -> bool:
    """Check the stopping boundary while keeping zero patience disabled."""
    return patience > 0 and patience_counter >= patience


def step_scheduler(scheduler: Any, val_loss: float) -> None:
    """Advance plateau schedulers with loss and other schedulers by epoch."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_loss)
        return
    scheduler.step()


def scheduler_state_dict(scheduler: Any) -> dict[str, Any] | None:
    """Capture scheduler state when scheduling is enabled."""
    if scheduler is None:
        return None
    state: dict[str, Any] = scheduler.state_dict()
    return state


def restore_training_state[Epoch](
    resumed: ResumeState | None,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    run_dir: Path,
    total_epochs: int,
    result_type: Callable[..., Epoch],
    initial_best: float,
    scaler: Any = None,
) -> tuple[list[Epoch], float, int, int, int]:
    """Restore optimization state and task-specific history before loader RNG."""
    if resumed is None:
        return [], initial_best, 0, 0, 1
    model.load_state_dict(resumed.model)
    if resumed.best_epoch == resumed.epoch:
        # resume.pt may have landed before the best weights, which a thread
        # writes: a process killed in between left the file of an older epoch,
        # or none. They are the weights of this very state, so write them again.
        core = model.module if isinstance(model, nn.DataParallel) else model
        save_weights(frozen_state_dict(core.state_dict()), run_dir / "best_model.pth")
    optimizer.load_state_dict(resumed.optimizer)
    if scheduler is not None and resumed.scheduler is not None:
        scheduler.load_state_dict(resumed.scheduler)
    if scaler is not None and resumed.scaler is not None:
        scaler.load_state_dict(resumed.scaler)
    history = [result_type(**h) for h in resumed.history]
    start_epoch = resumed.epoch + 1
    logger.info(
        "Resuming {} at epoch {} of {}.", run_dir.name, start_epoch, total_epochs
    )
    return (
        history,
        resumed.best_metric,
        resumed.best_epoch,
        resumed.patience_counter,
        start_epoch,
    )


# How long an epoch may run before the stream says how far into it the run is,
# so a long epoch stops looking frozen. The epoch's last batch is reported
# regardless (see BatchProgressReporter.batch_done).
BATCH_PROGRESS_INTERVAL_S = 2.0


class BatchProgressReporter:
    """Says, now and then, how far into its epoch a training run is.

    The overlay only moved at ``epoch_end``, so an epoch of minutes (a large
    dataset, a slow device) held the progress still for that long. Shared by
    the loops VisionForge owns (through ``BatchProgressLoader``) and by the one
    Ultralytics owns (through its batch callbacks).
    """

    def __init__(
        self,
        callback: Callable[[dict[str, Any]], None],
        total_epochs: int,
        *,
        interval_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._callback = callback
        self._total_epochs = total_epochs
        self._interval_s = (
            BATCH_PROGRESS_INTERVAL_S if interval_s is None else interval_s
        )
        self._clock = clock
        self._epoch = 1
        self._last_report = clock()

    def start_epoch(self, epoch: int) -> None:
        """Begin timing ``epoch`` (1-based): a resumed run starts past 1."""
        self._epoch = epoch
        self._last_report = self._clock()

    def batch_done(self, index: int, total: int) -> None:
        """Report batch ``index`` (1-based) of ``total`` if enough time passed.

        The epoch's last batch is always reported: validation starts after it,
        and the "Código ao vivo" tab can only mark validation on its own once
        the stream says training is over (ADR-205). Before it, an epoch shorter
        than the interval showed training and validation as a group, and a
        longer one kept saying "training" through the whole validation.
        """
        now = self._clock()
        last = index >= total
        if not last and now - self._last_report < self._interval_s:
            return
        self._last_report = now
        self._callback(
            {
                "event": "batch",
                "epoch": self._epoch,
                "batch": index,
                "total_batches": total,
                "total_epochs": self._total_epochs,
            }
        )


class BatchProgressLoader:
    """A training loader whose iteration feeds a ``BatchProgressReporter``.

    Everything but iteration is delegated, so resume (loader generators) and
    worker bookkeeping still see the loader it wraps.
    """

    def __init__(self, loader: Any, reporter: BatchProgressReporter) -> None:
        self._loader = loader
        self._reporter = reporter
        # Set before each epoch (see set_progress_epoch).
        self.epoch = 1

    def __len__(self) -> int:
        return len(self._loader)

    def __getattr__(self, name: str) -> Any:
        if name == "_loader":
            raise AttributeError(name)
        return getattr(self._loader, name)

    def __iter__(self) -> Any:
        try:
            total = len(self._loader)
        except TypeError:
            # A researcher's task may hand over a plain iterable: no total, no share.
            yield from self._loader
            return
        self._reporter.start_epoch(self.epoch)
        for index, batch in enumerate(self._loader, start=1):
            yield batch
            self._reporter.batch_done(index, total)


def with_batch_progress(
    loader: Any,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    total_epochs: int,
) -> Any:
    """The loader itself without a stream, else one that reports its batches."""
    if progress_callback is None:
        return loader
    return BatchProgressLoader(
        loader, BatchProgressReporter(progress_callback, total_epochs)
    )


def set_progress_epoch(loader: Any, epoch: int) -> None:
    """Tell a ``BatchProgressLoader`` which epoch its next pass is."""
    if isinstance(loader, BatchProgressLoader):
        loader.epoch = epoch


def start_training(
    data_module: Any,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    total_epochs: int,
    device_label: str,
) -> tuple[Any, Any, dict[str, int]]:
    """Emit the start event and build each persistent loader exactly once."""
    if progress_callback is not None:
        progress_callback(
            {"event": "start", "total_epochs": total_epochs, "device": device_label}
        )
    train_loader = data_module.train_loader()
    val_loader = data_module.val_loader()
    train_loader = with_batch_progress(train_loader, progress_callback, total_epochs)
    workers = {
        name: loader.num_workers
        for name, loader in (("train", train_loader), ("val", val_loader))
        if hasattr(loader, "num_workers")
    }
    return train_loader, val_loader, workers


def checkpoint_pool(
    resumed: ResumeState | None,
    train_loader: Any,
    val_loader: Any,
) -> ThreadPoolExecutor:
    """Create the save pool before restoring randomness consumed by loaders."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt")
    if resumed is not None:
        restore_rng_state(resumed.rng_state, train_loader, val_loader)
    return pool


def cancelled_at_epoch(cancel_token: CancellationToken | None, epoch: int) -> bool:
    """Log cancellation at the safe boundary between completed epochs."""
    if not is_cancelled(cancel_token):
        return False
    logger.info("Run cancelled at epoch {}; keeping the best checkpoint so far.", epoch)
    return True


def checkpoint_components(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any = None,
    *,
    unwrap_model: bool = False,
) -> dict[str, Any]:
    """Snapshot optimization components preserving the task's model wrapping."""
    core = (
        model.module if unwrap_model and isinstance(model, nn.DataParallel) else model
    )
    return {
        "model": core.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler_state_dict(scheduler),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }


def save_epoch_checkpoint(
    metric: float,
    epoch: int,
    state: EpochState[Any],
    checkpoint: CheckpointContext,
    writes: CheckpointWrites,
    runtime: EpochRuntime,
    policy: MetricPolicy,
) -> None:
    """Save an improved checkpoint and snapshot every completed epoch for resume."""
    require_finite(policy.name, epoch, metric, state.best_epoch)
    improved = (
        metric > state.best_metric
        if policy.higher_is_better
        else metric < state.best_metric
    )
    if improved:
        state.best_metric, state.best_epoch, state.patience_counter = metric, epoch, 0
        writes.future = checkpoint.save_best(
            writes.pool, writes.future, checkpoint.model, checkpoint.model_path
        )
    else:
        state.patience_counter += 1
        if writes.future is not None:
            # This epoch's resume.pt cannot give the best weights back (see
            # restore_training_state): they have to be on disk before it.
            writes.future.result()
    save_resume_state(
        checkpoint.model_path.parent,
        ResumeState(
            epoch=epoch,
            **checkpoint.components(),
            best_metric=state.best_metric,
            best_epoch=state.best_epoch,
            patience_counter=state.patience_counter,
            history=[asdict(h) for h in state.history],
            rng_state=capture_rng_state(runtime.train_loader, runtime.val_loader),
        ),
    )


def record_fit_failure(run_dir: Path, error: Exception) -> None:
    """Mark the run.json of a run whose fit raised ``error`` as failed.

    The task's own writer produced it; the NaN and infinity left in the history
    and the sentinel best become null, which is all a JSON reader accepts.
    """

    def mark(record: dict[str, Any]) -> None:
        record["status"] = "failed"
        record["stopped"] = False
        if isinstance(error, NonFiniteMetricError):
            record["error"] = str(error)
            warning = error.health_warning().to_dict()
            record["warnings"] = [*(record.get("warnings") or []), warning]
        else:
            record["error"] = f"{type(error).__name__}: {error}"

    update_run_record(run_dir / "run.json", mark)


def record_failed_fit(
    run_dir: Path, error: Exception, write: Callable[[], None], *, trained: bool
) -> None:
    """Leave the failed run.json of a fit that raised ``error`` (ADR-182).

    ``write`` writes the task's own record of the epochs that ran. A run being
    continued that fell before it ``trained`` an epoch keeps the record it had:
    its metrics on the test split still describe the checkpoint on disk.
    """
    if trained or not (run_dir / "run.json").is_file():
        write()
    record_fit_failure(run_dir, error)


@contextlib.contextmanager
def recording_failure(run_dir: Path) -> Iterator[None]:
    """Log what goes wrong while a failure is recorded: the fit's error is raised."""
    try:
        yield
    except Exception as failure:  # noqa: BLE001 - never hides the fit's own error
        logger.warning("Could not record the failed run {}: {}", run_dir.name, failure)


def frozen_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Copy state tensors to independent CPU storage for asynchronous writes."""
    return deepcopy(
        state_dict,
        {
            id(value): value.detach().to("cpu", copy=True)
            for value in state_dict.values()
            if isinstance(value, torch.Tensor)
        },
    )


def save_weights(weights: dict[str, Any], path: Path) -> None:
    """Replace the checkpoint at ``path`` whole: a cut write keeps the one it had."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(weights, tmp)
        replace_file(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def with_checkpoint(
    model: nn.Module, model_path: Path, score: Callable[[], Any]
) -> None:
    """Call ``score`` with the checkpoint's weights in ``model``, then undo it."""
    core = model.module if isinstance(model, nn.DataParallel) else model
    own = frozen_state_dict(core.state_dict())
    core.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    try:
        score()
    finally:
        core.load_state_dict(own)


def finish_checkpoint_writes(
    run_dir: Path,
    stopped: bool,
    save_pool: ThreadPoolExecutor,
    save_future: Future[None] | None,
) -> None:
    """Clear completed resume state and wait for pending checkpoint writes.

    ``stopped`` is the loop's answer, not the token's: a stop that arrives in
    the epoch that ends the run cuts nothing (ADR-111).
    """
    if not stopped:
        clear_resume_state(run_dir)
    if save_future is not None:
        save_future.result()
    save_pool.shutdown(wait=False)


def close_training(
    tb: TensorBoardLogger,
    device: torch.device,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    total_epochs: int,
) -> None:
    """Close logging, release cached device memory and emit the end event."""
    tb.close()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if progress_callback is not None:
        progress_callback({"event": "end", "total_epochs": total_epochs})


def report_epoch(
    result: Any,
    tb: TensorBoardLogger,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    t0: float,
    total_epochs: int,
    scalar_fields: dict[str, str],
    event_fields: tuple[str, ...],
    log_format: str,
    log_fields: tuple[str, ...],
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Report an epoch using the task's scalar names, event fields and log format.

    ``extra`` goes into the progress event only: live figures such as the
    learning rate, which ``run.json`` does not keep.
    """
    tb.log_scalars(
        result.epoch,
        {name: getattr(result, field) for name, field in scalar_fields.items()},
    )
    logger.info(
        log_format,
        result.epoch,
        total_epochs,
        *(getattr(result, field) for field in log_fields),
    )
    if progress_callback is not None:
        progress_callback(
            {
                "event": "epoch_end",
                "epoch": result.epoch,
                "total_epochs": total_epochs,
                **{field: getattr(result, field) for field in event_fields},
                **(extra or {}),
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        )


def run_json_header(
    config: Any,
    run_dir: Path,
    stopped: bool,
    device_used: str,
    loader_workers: dict[str, int],
) -> dict[str, Any]:
    """Build the common ADR-013 metadata without changing task-specific fields."""
    return {
        **version_header(),
        "id": f"{config.name}_{run_dir.name}",
        "experiment": config.name,
        "timestamp": datetime.now().isoformat(),
        "status": "completed",
        "stopped": stopped,
        "device_used": device_used,
        "environment": capture_environment(),
        "runtime": {"loader_workers": loader_workers},
        "dataset_fingerprint": fingerprint_from_config(config),
        **config_user_code(config),
        "run_dir": str(run_dir.resolve()),
    }


def build_optimizer(
    model: nn.Module,
    cfg_training: Any,
    transfer_learning: Any,
    split_params: Callable[[nn.Module], tuple[list[nn.Parameter], list[nn.Parameter]]],
) -> torch.optim.Optimizer:
    """Build the optimizer with the task's transfer-learning parameter split."""
    builders: dict[str, Callable[..., torch.optim.Optimizer]] = {
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
        "adamw": torch.optim.AdamW,
    }
    builder = builders[cfg_training.optimizer]
    if transfer_learning is None:
        return builder(
            model.parameters(),
            lr=cfg_training.learning_rate,
            weight_decay=cfg_training.weight_decay,
        )
    if transfer_learning.mode == "feature_extraction":
        return builder(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg_training.learning_rate,
            weight_decay=cfg_training.weight_decay,
        )
    head, backbone = split_params(model)
    return builder(
        [
            {
                "params": backbone,
                "lr": cfg_training.learning_rate
                * transfer_learning.backbone_lr_multiplier,
                "weight_decay": cfg_training.weight_decay,
            },
            {
                "params": head,
                "lr": cfg_training.learning_rate,
                "weight_decay": cfg_training.weight_decay,
            },
        ]
    )


def apply_transfer_learning(
    model: nn.Module,
    transfer_learning: Any,
    split_params: Callable[[nn.Module], tuple[list[nn.Parameter], list[nn.Parameter]]],
) -> None:
    """Freeze the backbone using the task-specific head parameter split."""
    if transfer_learning is None or transfer_learning.mode != "feature_extraction":
        return
    head, backbone = split_params(model)
    for p in backbone:
        p.requires_grad = False
    for p in head:
        p.requires_grad = True


def frozen_parameters(model: nn.Module) -> int:
    """How many weights of ``model`` the training does not move."""
    return sum(p.numel() for p in model.parameters() if not p.requires_grad)


def prepare_model(
    model: nn.Module, device: torch.device, dp_ids: list[int]
) -> nn.Module:
    """Move the model to its device and apply the configured DataParallel wrapper."""
    model = model.to(device)
    if dp_ids:
        model = nn.DataParallel(model, device_ids=dp_ids)
    return model


def prepare_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    prepare: Callable[[nn.Module], nn.Module],
    transfer: Callable[[nn.Module], None],
    optimizer_builder: Callable[[nn.Module], torch.optim.Optimizer],
    criterion_builder: Callable[[], nn.Module],
    scheduler_builder: Callable[[torch.optim.Optimizer], Any],
) -> tuple[nn.Module, torch.optim.Optimizer, nn.Module, Any]:
    """Prepare task-specific optimization tools in their original order."""
    model = prepare(model)
    transfer(model)
    optimizer = optimizer if optimizer is not None else optimizer_builder(model)
    criterion = criterion_builder()
    scheduler = scheduler_builder(optimizer)
    return model, optimizer, criterion, scheduler


def load_resume_state(resume_dir: Path | None, config: Any) -> ResumeState | None:
    """Load resume state and validate its dataset before initializing training."""
    resumed = require_resume_state(resume_dir) if resume_dir is not None else None
    if resume_dir is not None:
        validate_resume_dataset(resume_dir, config)
    return resumed


def run_epochs[Epoch](
    state: EpochState[Epoch],
    runtime: EpochRuntime,
    checkpoint: CheckpointContext,
    callbacks: EpochCallbacks[Epoch],
    metric: MetricPolicy,
) -> tuple[CheckpointWrites, bool]:
    """Run epochs with shared stopping boundaries and checkpoint bookkeeping."""
    writes = CheckpointWrites(
        checkpoint_pool(runtime.resumed, runtime.train_loader, runtime.val_loader)
    )
    stopped = False
    try:
        for epoch in range(state.start_epoch, runtime.total_epochs + 1):
            # Resuming at a stopping boundary must not train an extra epoch.
            if callbacks.early_stop(state.patience_counter):
                break
            if cancelled_at_epoch(runtime.cancel_token, epoch):
                stopped = True
                break
            set_progress_epoch(runtime.train_loader, epoch)
            result = callbacks.compute(epoch)
            state.history.append(result)
            callbacks.report(result)
            # Segmentation ranks by mIoU, and an argmax over NaN logits is still
            # a valid class map: the score looks fine while the loss is NaN.
            val_loss = getattr(result, VAL_LOSS, None)
            if metric.name != VAL_LOSS and val_loss is not None:
                require_finite(VAL_LOSS, epoch, val_loss, state.best_epoch)
            save_epoch_checkpoint(
                getattr(result, metric.name),
                epoch,
                state,
                checkpoint,
                writes,
                runtime,
                metric,
            )
            if callbacks.early_stop(state.patience_counter):
                logger.info("Early stopping at epoch {}.", epoch)
                break
    except Exception:
        # An earlier epoch may still be writing its best checkpoint; let it
        # land before the caller records the failure. ``exception`` waits as
        # ``result`` does, and does not raise over the error on its way out.
        if writes.future is not None and (lost := writes.future.exception()):
            logger.warning("The best checkpoint could not be written: {}", lost)
        writes.pool.shutdown(wait=False)
        raise
    return writes, stopped


def seed_training(
    cfg_training: Any,
    seed: Callable[..., None],
    device_label: str,
    log_format: str,
) -> None:
    """Seed training before model preparation and report the resolved device."""
    seed(cfg_training.seed, deterministic=cfg_training.deterministic)
    logger.info(log_format, device_label)


def train_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    outputs_transform: Callable[[Any], torch.Tensor] | None = None,
    validate_targets: Callable[[torch.Tensor], None] | None = None,
) -> float:
    """Train a non-AMP epoch using explicit task output and target adapters."""
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        if validate_targets is not None:
            validate_targets(targets)
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        if outputs_transform is not None:
            outputs = outputs_transform(outputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    n = len(loader)
    return total_loss / n if n > 0 else 0.0


def fit_training[Result](
    trainer: Any,
    model: nn.Module,
    data_module: Any,
    options: FitOptions,
    services: FitServices,
    adapter: FitResultAdapter[Result],
) -> Result:
    """Fit a non-AMP task with explicit metric, checkpoint and result adapters."""
    optimizer = options.optimizer
    progress_callback = options.progress_callback
    cancel_token = options.cancel_token
    resume_dir = options.resume_dir
    resumed = load_resume_state(resume_dir, trainer._config)
    cfg = trainer._config.training
    seed_training(
        cfg,
        services.seed,
        trainer._device_label,
        adapter.log_format,
    )

    model, optimizer, criterion, scheduler = prepare_training(
        model,
        optimizer,
        trainer._prepare_model,
        trainer._apply_transfer_learning,
        trainer._build_optimizer,
        trainer._build_criterion,
        trainer._build_scheduler,
    )
    # Resolved before anything is created: a resumed run must continue in its
    # own directory, or it leaves an empty one behind and writes its
    # TensorBoard events somewhere nothing will look.
    run_dir = trainer._resolve_run_dir(resumed, resume_dir)
    model_path = run_dir / "best_model.pth"
    tb = services.tensorboard_factory(run_dir / "tensorboard")
    notes: list[dict[str, str]] = []  # what was settled before the first epoch

    # A run that fails between here and the end still releases the writer: its
    # thread and its open event file would otherwise outlive the run.
    state: EpochState[Any] | None = None
    try:
        history, best_val_loss, best_epoch, patience_counter, start_epoch = (
            trainer._restore_training_state(
                resumed, model, optimizer, scheduler, run_dir
            )
        )
        t0 = time.monotonic()
        epoch_lr = EpochLr(optimizer)

        train_loader, val_loader, trainer._loader_workers = start_training(
            data_module, progress_callback, cfg.epochs, trainer._device_label
        )
        lone_batch = settle_lone_batch(model, train_loader)
        if lone_batch is not None:
            logger.warning("{}", lone_batch.message)
            notes.append(lone_batch.to_dict())
        state = EpochState(
            history, best_val_loss, best_epoch, patience_counter, start_epoch
        )
        writes, stopped = run_epochs(
            state,
            EpochRuntime(train_loader, val_loader, cfg.epochs, resumed, cancel_token),
            CheckpointContext(
                model,
                model_path,
                services.save_best,
                lambda: checkpoint_components(model, optimizer, scheduler),
            ),
            EpochCallbacks(
                compute=epoch_lr.around(
                    lambda epoch: trainer._compute_epoch_result(
                        epoch,
                        model,
                        train_loader,
                        val_loader,
                        optimizer,
                        criterion,
                        scheduler,
                    )
                ),
                report=lambda result: trainer._report_epoch(
                    result,
                    tb,
                    progress_callback,
                    t0,
                    cfg.epochs,
                    extra=epoch_lr.fields(),
                ),
                early_stop=lambda counter: trainer._early_stopping_reached(
                    counter, cfg.early_stopping_patience
                ),
            ),
            adapter.metric,
        )
        best_val_loss, best_epoch = state.best_metric, state.best_epoch

        trainer._finish_checkpoint_writes(run_dir, stopped, writes.pool, writes.future)

        if history and model_path.is_file():
            trainer._score_best_checkpoint(model, model_path, val_loader, criterion)
        health = trainer._training_warnings(history)

        if adapter.ensure_checkpoint is not None:
            best_epoch, best_val_loss = adapter.ensure_checkpoint(
                model, model_path, history, best_epoch, best_val_loss
            )
        train_result = adapter.result_type(
            stopped=stopped,
            best_epoch=best_epoch,
            **{adapter.best_field: best_val_loss},
            total_epochs=len(history),
            device_used=trainer._device_label,
            history=history,
            model_path=model_path,
            warnings=[*notes, *health],
        )
        trainer._write_run_json(run_dir, train_result)
    except Exception as error:
        # Before the epoch loop there is no epoch to record.
        if state is not None:
            failed = adapter.result_type(
                stopped=False,
                best_epoch=state.best_epoch,
                **{adapter.best_field: state.best_metric},
                total_epochs=len(state.history),
                device_used=trainer._device_label,
                history=state.history,
                model_path=model_path,
                # The failure's own warning is added by the record, after these.
                warnings=[*notes],
            )
            with recording_failure(run_dir):
                record_failed_fit(
                    run_dir,
                    error,
                    lambda: trainer._write_run_json(run_dir, failed),
                    trained=state.trained,
                )
        tb.close()
        raise
    except BaseException:
        tb.close()
        raise
    trainer._close_training(tb, progress_callback, len(history))

    return train_result


class TrainingOutput:
    """Common device label and output paths for standalone trainers."""

    _config: Any
    _device_label: str
    # The folder a fit made, readable when it raised instead of returning it.
    run_dir: Path | None = None

    @property
    def device_label(self) -> str:
        """Human-readable label of the device actually used (or fallback)."""
        return self._device_label

    def _make_run_dir(self) -> Path:
        """Create the configured timestamped output directory."""
        self.run_dir = make_run_dir(self._config.output.models_dir, self._config.name)
        return self.run_dir


class GradientTrainerMethods(TrainingOutput):
    """Shared infrastructure for non-AMP gradient trainers."""

    _device: torch.device
    _dp_ids: list[int]
    _epoch_result_type: Callable[..., Any]
    _initial_best: float
    _epoch_fields: tuple[str, ...]
    _train_epoch: Any
    _eval_epoch: Any
    _frozen_params: int = 0  # by feature extraction, for the health warnings

    _early_stopping_reached = staticmethod(early_stopping_reached)
    _step_scheduler = staticmethod(step_scheduler)
    _scheduler_state_dict = staticmethod(scheduler_state_dict)
    _finish_checkpoint_writes = staticmethod(finish_checkpoint_writes)

    def _score_best_checkpoint(
        self,
        model: nn.Module,
        model_path: Path,
        val_loader: Any,
        criterion: nn.Module,
    ) -> None:
        """Hook for a task whose warnings read the best checkpoint's validation."""

    def _resolve_run_dir(
        self, resumed: ResumeState | None, resume_dir: Path | None
    ) -> Path:
        """Reuse the resume directory before creating output artifacts."""
        return resolve_run_dir(resumed, resume_dir, self._make_run_dir)

    def _restore_training_state(
        self,
        resumed: ResumeState | None,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        run_dir: Path,
    ) -> tuple[list[Any], float, int, int, int]:
        """Restore optimization state and task-specific epoch history."""
        return restore_training_state(
            resumed,
            model,
            optimizer,
            scheduler,
            run_dir,
            self._config.training.epochs,
            self._epoch_result_type,
            self._initial_best,
        )

    def _close_training(
        self,
        tb: TensorBoardLogger,
        progress_callback: Callable[[dict[str, Any]], None] | None,
        total_epochs: int,
    ) -> None:
        """Close logging and emit the final progress event."""
        close_training(tb, self._device, progress_callback, total_epochs)

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        """Move the model to its device and apply DataParallel when configured."""
        return prepare_model(model, self._device, self._dp_ids)

    def _apply_transfer_learning(self, model: nn.Module) -> None:
        """Freeze the backbone for feature extraction."""
        apply_transfer_learning(
            model, self._config.transfer_learning, self._split_named_params
        )
        self._frozen_params = frozen_parameters(model)

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Build the optimizer using the task-specific parameter split."""
        return build_optimizer(
            model,
            self._config.training,
            self._config.transfer_learning,
            self._split_named_params,
        )

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        """Build the configured learning-rate scheduler."""
        return build_scheduler(optimizer, self._config.training)

    @staticmethod
    def _split_named_params(model: nn.Module) -> ParameterGroups:
        """Require the task to define its head and backbone split."""
        raise NotImplementedError

    def _compute_epoch_result(
        self,
        epoch: int,
        model: nn.Module,
        train_loader: Any,
        val_loader: Any,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scheduler: Any,
    ) -> Any:
        """Compute task metrics and advance scheduling in the original order."""
        train_loss = self._train_epoch(model, train_loader, optimizer, criterion)
        val_loss, *values = self._eval_epoch(model, val_loader, criterion)
        self._step_scheduler(scheduler, val_loss)
        return self._epoch_result_type(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            **dict(zip(self._epoch_fields, values, strict=True)),
        )


def run_json_tail(result: Any, graphics: list[str] | None = None) -> dict[str, Any]:
    """Build common run artifacts and health metadata without inventing weights."""
    return {
        "artifacts": {
            # An untrained run must not advertise a checkpoint (ADR-111).
            "model": str(result.model_path) if result.model_path.is_file() else None,
            "graphics": graphics if graphics is not None else [],
            "report": None,
        },
        "tests": [],
        "warnings": result.warnings,
    }


def write_task_run_json(
    config: Any,
    run_dir: Path,
    result: Any,
    loader_workers: dict[str, int],
    *,
    best_metric: str,
    epoch_metrics: dict[str, str],
    history_fields: tuple[str, ...],
    mask_empty_best: bool = True,
) -> None:
    """Write standalone task metadata with its original metric and history order."""
    best = next((r for r in result.history if r.epoch == result.best_epoch), None)
    best_value = getattr(result, best_metric)
    run_json = {
        **run_json_header(
            config, run_dir, result.stopped, result.device_used, loader_workers
        ),
        "config": config.model_dump(mode="json"),
        "metrics": {
            # Empty runs must not turn sentinels into measured metrics (ADR-111).
            best_metric: best_value
            if result.total_epochs or not mask_empty_best
            else None,
            "best_epoch": result.best_epoch,
            "total_epochs": result.total_epochs,
            **{
                name: getattr(best, field) if best else None
                for name, field in epoch_metrics.items()
            },
        },
        "history": [
            {field: getattr(r, field) for field in history_fields}
            for r in result.history
        ],
        **run_json_tail(result),
    }
    write_fit_record(run_dir / "run.json", run_json)


def training_warnings(
    history: Any,
    summarize: Callable[..., list[dict[str, str]]],
    stagnant_loss: Callable[..., Any],
    additional: Callable[[], list[Any]] | None = None,
) -> list[dict[str, str]]:
    """Summarize and log task health checks in their original order."""
    checks = [stagnant_loss([h.train_loss for h in history])]
    if additional is not None:
        checks.extend(additional())
    health = summarize(checks)
    for warning in health:
        logger.warning("{}", warning["message"])
    return health
