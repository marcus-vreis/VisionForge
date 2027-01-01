"""Drive detection training for a `DetectionConfig` (Ultralytics or torchvision).

The Ultralytics path wraps ``YOLO.train``; the torchvision path runs a
hand-written loss-dict loop (``_fit_torchvision``, ADR-035) over any model the
factory supports (Faster R-CNN, SSD / SSDLite, RetinaNet). Both hook the same
SSE event shape the classification Trainer uses (ADR-032) and write a
``run.json`` compatible with the ADR-013 contract so detection runs appear in
``/api/runs``.
"""

from __future__ import annotations

import contextlib
import csv
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from loguru import logger
from torch.utils.data import DataLoader

from visionforge.core import training_loop
from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.detection_data import DetectionDataModule, resolve_yolo_split
from visionforge.core.detection_dataset import DetectionDataset, detection_collate
from visionforge.core.detection_metrics import mean_average_precision_50
from visionforge.core.materialized_dataset import materialize_dataset
from visionforge.core.plotter import MetricsPlotter
from visionforge.core.resume import (
    ResumeState,
    ResumeStateError,
    capture_rng_state,
    clear_resume_state,
    require_resume_state,
    restore_rng_state,
    save_resume_state,
)
from visionforge.core.resume_provenance import validate_resume_dataset
from visionforge.core.run_record_file import write_fit_record
from visionforge.core.run_record_version import load_run_record
from visionforge.core.tracking import TensorBoardLogger
from visionforge.core.trainer import _seed_everything
from visionforge.core.training_health import (
    HealthWarning,
    mps_not_deterministic,
    no_detections,
    summarize,
)
from visionforge.models.detection_factory import (
    build_torchvision_detector,
    freeze_like_pretrained,
)
from visionforge.models.factory import load_local_weights
from visionforge.utils.cuda import mps_available
from visionforge.utils.detection_config import DetectionConfig, check_detection_filters
from visionforge.utils.doctor import ultralytics_missing_message
from visionforge.utils.messages import tr
from visionforge.utils.third_party_privacy import apply_opt_outs
from visionforge.utils.workers import suggested_workers

apply_opt_outs()  # importing the module is enough to reach ultralytics

try:  # ultralytics ships with the package (ADR-243); still bound lazily.
    from ultralytics import YOLO as _YOLO  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised via monkeypatch in tests
    # The ignore matters only when ultralytics IS installed, where mypy binds
    # _YOLO to the class and rejects the None fallback.
    _YOLO = None  # type: ignore[assignment,misc]

# Module global so tests can patch it without ultralytics installed.
YOLO: Any = _YOLO

_ULTRALYTICS_CHECKPOINT = "last.pt"
# The best epoch inside a run, for both backends: Ultralytics picks the name.
_BEST_CHECKPOINT = "weights/best.pt"

# Every augmentation knob at the value that makes it do nothing. `auto_augment`
# is a policy name rather than a magnitude, so its "off" is None.
_NEUTRAL_AUGMENTATION: dict[str, Any] = {
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "auto_augment": None,
    "erasing": 0.0,
}


def _augmentation_kwargs(aug: Any) -> dict[str, Any]:
    """Ultralytics ``train`` augmentation arguments, honouring the on/off flag.

    Disabling sends neutral values rather than omitting the keys: Ultralytics
    fills an omitted argument with its own default, which augments. The config's
    own values are left untouched, so turning the flag back on restores them.
    """
    if not aug.augment:
        return dict(_NEUTRAL_AUGMENTATION)
    return {key: getattr(aug, key) for key in _NEUTRAL_AUGMENTATION}


# Ultralytics exposes its per-epoch metrics on ``trainer.metrics`` with these
# namespaced keys. Validation losses come as ``val/<component>_loss`` and the
# training losses as ``train/<component>_loss``.
_MAP50_KEY = "metrics/mAP50(B)"
_MAP5095_KEY = "metrics/mAP50-95(B)"
_PRECISION_KEY = "metrics/precision(B)"
_RECALL_KEY = "metrics/recall(B)"
_BOXLOSS_KEY = "val/box_loss"
_VAL_LOSS_KEYS = {
    "val_box_loss": "val/box_loss",
    "val_cls_loss": "val/cls_loss",
    "val_dfl_loss": "val/dfl_loss",
}
_TRAIN_LOSS_KEYS = {
    "train_box_loss": "train/box_loss",
    "train_cls_loss": "train/cls_loss",
    "train_dfl_loss": "train/dfl_loss",
}


@dataclass
class DetectionEpochResult:
    """One epoch's detection metrics.

    ``box_loss`` is the validation box loss kept for best-epoch fallback and
    backward compatibility; the namespaced loss components and precision/recall
    are populated by the Ultralytics backend (``None`` for torchvision).
    """

    epoch: int
    map50: float | None
    map50_95: float | None
    box_loss: float | None
    precision: float | None = None
    recall: float | None = None
    train_box_loss: float | None = None
    train_cls_loss: float | None = None
    train_dfl_loss: float | None = None
    val_box_loss: float | None = None
    val_cls_loss: float | None = None
    val_dfl_loss: float | None = None


@dataclass
class DetectionTrainResult:
    """Outcome of a detection training run."""

    best_epoch: int
    best_map50_95: float | None
    total_epochs: int
    device_used: str
    history: list[DetectionEpochResult]
    model_path: Path
    run_dir: Path
    # Things about this run the researcher has to be told (ADR-099/101).
    warnings: list[dict[str, str]] = field(default_factory=list)
    # True only when training was cut by the stop token (ADR-111): a run whose
    # stop arrived in its last epoch, or after it, finished and is not cut.
    stopped: bool = False


def _extract(metrics: Mapping[str, Any], key: str) -> float | None:
    """Read a float metric defensively; Ultralytics omits keys early in training."""
    value = metrics.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_present(*values: float | None, default: float) -> float:
    """Return the first non-None value, else ``default``."""
    for value in values:
        if value is not None:
            return value
    return default


def _train_loss_metrics(trainer: Any) -> dict[str, Any]:
    """Labelled training losses (``train/box_loss`` ...) of the epoch that ended.

    Empty when the trainer carries no ``tloss`` (it is ``None`` right after a
    cancelled epoch) or does not expose ``label_loss_items``.
    """
    tloss = getattr(trainer, "tloss", None)
    label = getattr(trainer, "label_loss_items", None)
    if tloss is None or label is None:
        return {}
    try:
        labelled = label(tloss, prefix="train")
    except (TypeError, ValueError) as exc:
        logger.warning("Could not read the training losses: {}", exc)
        return {}
    return labelled if isinstance(labelled, dict) else {}


def _total_loss(losses: dict[str, torch.Tensor]) -> torch.Tensor:
    """Add the loss terms of a torchvision detector into one scalar tensor."""
    # sum() starts from the int 0, which it returns only for an empty dict;
    # a detector in train mode always reports its loss terms.
    return cast(torch.Tensor, sum(losses.values()))


def _report_epoch(
    progress_callback: Callable[[dict[str, Any]], None] | None,
    event: dict[str, Any],
) -> None:
    """Hand one epoch event to the GUI, when someone is listening."""
    if progress_callback is not None:
        progress_callback(event)


def _epoch_event(
    result: DetectionEpochResult,
    total_epochs: int,
    *,
    train_loss: float | None = None,
    val_loss: float | None = None,
    lr: float | None = None,
) -> dict[str, Any]:
    """Build the SSE ``epoch_end`` payload for one detection epoch.

    Carries the detection-native metrics plus the generic
    train_loss/val_loss/val_accuracy the shared overlay reads, so the live
    monitor degrades cleanly when a field is absent (torchvision, early epochs).
    ``lr`` is the rate the epoch trained with, for the live "Results" tab.
    """
    return {
        **({} if lr is None else {"lr": lr}),
        "event": "epoch_end",
        "epoch": result.epoch,
        "total_epochs": total_epochs,
        "map50": result.map50,
        "map50_95": result.map50_95,
        "precision": result.precision,
        "recall": result.recall,
        "box_loss": result.box_loss,
        "train_box_loss": result.train_box_loss,
        "train_cls_loss": result.train_cls_loss,
        "train_dfl_loss": result.train_dfl_loss,
        "val_box_loss": result.val_box_loss,
        "val_cls_loss": result.val_cls_loss,
        "val_dfl_loss": result.val_dfl_loss,
        "train_loss": _first_present(train_loss, result.train_box_loss, default=0.0),
        "val_loss": _first_present(
            val_loss, result.val_box_loss, result.box_loss, default=0.0
        ),
        "val_accuracy": _first_present(result.map50_95, result.map50, default=0.0),
    }


def _epoch_result(
    epoch: int, metrics: Mapping[str, Any], train_metrics: Mapping[str, Any]
) -> DetectionEpochResult:
    """One epoch from Ultralytics' namespaced metrics and training losses."""
    return DetectionEpochResult(
        epoch=epoch,
        map50=_extract(metrics, _MAP50_KEY),
        map50_95=_extract(metrics, _MAP5095_KEY),
        box_loss=_extract(metrics, _BOXLOSS_KEY),
        precision=_extract(metrics, _PRECISION_KEY),
        recall=_extract(metrics, _RECALL_KEY),
        **{k: _extract(train_metrics, v) for k, v in _TRAIN_LOSS_KEYS.items()},
        **{k: _extract(metrics, v) for k, v in _VAL_LOSS_KEYS.items()},
    )


def _with_logged_epochs(
    history: list[DetectionEpochResult], run_dir: Path, last_epoch: int
) -> list[DetectionEpochResult]:
    """Complete ``history`` up to ``last_epoch`` from Ultralytics' results.csv.

    run.json is written when a fit ends, so a continuation whose process died
    left its epochs only in the log Ultralytics appends to, while ``last.pt``
    had already moved on. An epoch run.json holds is never replaced, and one
    past the checkpoint is trained again, so it is not taken.
    """
    missing = set(range(1, last_epoch + 1)) - {h.epoch for h in history}
    if not missing:
        return history
    found: dict[int, DetectionEpochResult] = {}
    try:
        with (run_dir / "results.csv").open(encoding="utf-8", newline="") as log:
            for row in csv.DictReader(log):
                # A row the kill cut short, or glued to the next one.
                if None in row or None in row.values():
                    continue
                metrics = {name.strip(): value for name, value in row.items()}
                epoch = int(metrics["epoch"])
                if epoch in missing:
                    found[epoch] = _epoch_result(epoch, metrics, metrics)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        logger.warning("Could not read the epoch log of {}: {}", run_dir, exc)
    return sorted([*history, *found.values()], key=lambda h: h.epoch)


def _ultralytics_lr(trainer: Any) -> float | None:
    """The rate of the epoch that just ended.

    Ultralytics writes ``trainer.lr`` (``{"lr/pg0": ...}``) at the end of each
    training epoch, after warmup and before its scheduler steps at the start of
    the next one, so it is this epoch's. The groups differ only in the bias
    warmup; ``pg0`` holds the weights.
    """
    rates = getattr(trainer, "lr", None)
    value = rates.get("lr/pg0") if isinstance(rates, dict) else None
    return float(value) if isinstance(value, int | float) else None


def _is_worker_spawn_crash(message: str) -> bool:
    """True when an exception message matches a DataLoader worker dying at
    startup — on Windows the near-certain cause is the page file being too
    small for N spawned workers to each reload torch's CUDA DLLs
    (WinError 1455 loading shm.dll)."""
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in (
            "1455",
            "paging file",
            "paginação",
            "shm.dll",
            "dataloader worker",
            "ran out of input",
        )
    )


def _report_ultralytics_batches(
    model: Any, reporter: training_loop.BatchProgressReporter
) -> None:
    """Feed Ultralytics' own batch loop into ``reporter``.

    Ultralytics owns the loop and keeps no batch index on the trainer, so the
    batches are counted here, restarting at each ``on_train_epoch_start``.
    """
    seen = 0

    def _on_epoch_start(trainer: Any) -> None:
        nonlocal seen
        seen = 0
        # trainer.epoch is 0-based.
        reporter.start_epoch(int(trainer.epoch) + 1)

    def _on_batch_end(trainer: Any) -> None:
        nonlocal seen
        seen += 1
        reporter.batch_done(seen, len(trainer.train_loader))

    model.add_callback("on_train_epoch_start", _on_epoch_start)
    model.add_callback("on_train_batch_end", _on_batch_end)


def resolved_workers(requested: int, *, loader_pools: int) -> int:
    """``training.workers`` with -1 resolved, capped to what the machine affords."""
    affordable = suggested_workers(loader_pools=loader_pools)
    if requested < 0:
        logger.info("workers automático: {}.", affordable)
        return affordable
    if requested > affordable:
        logger.warning(
            "workers={} excede o que esta máquina consegue reservar; usando {}.",
            requested,
            affordable,
        )
        return affordable
    return requested


def _require_training_state(checkpoint: Path, model: Any) -> None:
    """Refuse a ``last.pt`` Ultralytics would not continue from.

    It strips the optimizer and the epoch from ``last.pt`` when its loop ends, and
    ``resume=True`` over a stripped one trains from the first epoch again with
    only a line in its log.

    Raises:
        ResumeStateError: when the checkpoint ``model`` was loaded from has no
            epoch or no optimizer.
    """
    state = getattr(model, "ckpt", None)
    if isinstance(state, dict) and (
        state.get("epoch", -1) < 0 or state.get("optimizer") is None
    ):
        raise ResumeStateError(checkpoint, "checkpoint has no training state")


def _put_back(checkpoint: Path, content: bytes) -> None:
    """Restore a checkpoint whole; a failure costs the resume, never the run."""
    partial = checkpoint.with_name(checkpoint.name + ".tmp")
    try:
        partial.write_bytes(content)
        partial.replace(checkpoint)
    except OSError as exc:
        logger.warning("{} cannot be resumed: {}", checkpoint.parent.parent, exc)
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


class DetectionTrainer:
    """Wraps Ultralytics training for a `DetectionConfig`."""

    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._loader_workers: dict[str, int] = {}
        self._device_label = self._resolve_device_label()
        # Set by fit() for the duration of a run when filters produced a copy.
        self._images_root: Path | None = None
        # The folder a fit made, readable when it raised instead of returning it.
        self.run_dir: Path | None = None

    def fit(
        self,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_token: CancellationToken | None = None,
        resume_dir: Path | None = None,
    ) -> DetectionTrainResult:
        """Run training for the configured backend and return the result.

        Raises:
            RuntimeError: with an actionable message when DataLoader workers
                crash at startup on Windows (page-file exhaustion).
        """
        resumed = None
        if resume_dir is not None:
            if self._config.model.backend == "torchvision":
                resumed = require_resume_state(resume_dir)
            elif not (resume_dir / "weights" / _ULTRALYTICS_CHECKPOINT).is_file():
                raise ResumeStateError(
                    resume_dir / "weights" / _ULTRALYTICS_CHECKPOINT,
                    "checkpoint missing",
                )
            validate_resume_dataset(resume_dir, self._config)
        try:
            # Filters are applied once into a copy the backend reads from, and
            # the copy is removed when this `with` exits -- including when the
            # run raises, which is the case that used to strand things on disk
            # (ADR-081/084).
            with self._filtered_images() as images_root:
                self._images_root = images_root
                if self._config.model.backend == "torchvision":
                    return self._fit_torchvision(
                        progress_callback, cancel_token, resume_dir, resumed
                    )
                return self._fit_ultralytics(
                    progress_callback, cancel_token, resume_dir
                )
        except (OSError, RuntimeError, EOFError) as exc:
            if sys.platform == "win32" and _is_worker_spawn_crash(str(exc)):
                raise RuntimeError(
                    tr("winerror.workers_died", workers=self._config.training.workers)
                ) from exc
            raise

    @contextlib.contextmanager
    def _filtered_images(self) -> Iterator[Path | None]:
        """Yield the filtered copy of ``data.base_dir``, or None without filters.

        Raises:
            ValueError: if the filters have no dataset folder to run on, before
                anything is read or copied.
        """
        # Asked again here: `model_copy` builds a config without validating it.
        check_detection_filters(self._config)
        data = self._config.data
        steps = [step.model_dump() for step in data.preprocessing.steps]
        if not steps or data.base_dir is None:
            yield None
            return
        # An empty `base_dir` is the current folder: a folder that is not a
        # dataset is refused before it is copied, not after.
        for split in ("train", "val"):
            self._resolve_split_dirs(data.base_dir, split)
        with materialize_dataset(
            data.base_dir,
            steps,
            cache_root=self._config.output.models_dir / "_filtered",
            image_format=data.preprocessed_format,
        ) as prepared:
            yield prepared.path

    def _fit_ultralytics(
        self,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_token: CancellationToken | None = None,
        resume_dir: Path | None = None,
    ) -> DetectionTrainResult:
        """Drive Ultralytics YOLO/RT-DETR training.

        Raises:
            RuntimeError: if ultralytics is missing (a damaged install).
        """
        if YOLO is None:
            raise RuntimeError(ultralytics_missing_message())

        cfg = self._config.training

        # Ultralytics owns its loop, so it also owns its resume: `last.pt` carries
        # the optimizer, the EMA and the epoch counter, and `resume=True` reads the
        # rest from the args.yaml it wrote. Writing our own resume.pt beside it
        # would be a second, worse copy of state it already keeps.
        last_weights = (
            resume_dir / "weights" / _ULTRALYTICS_CHECKPOINT
            if resume_dir is not None
            else None
        )
        resuming = last_weights is not None and last_weights.is_file()
        history: list[DetectionEpochResult] = []
        if resuming and resume_dir is not None:
            run_dir = resume_dir
            model = YOLO(str(last_weights))
            _require_training_state(
                run_dir / "weights" / _ULTRALYTICS_CHECKPOINT, model
            )
            # Ultralytics restarts its epoch numbering from the checkpoint, so the
            # epochs already recorded have to come back from run.json or the run
            # would end up with a history that begins mid-training.
            history = self._history_from_run_json(run_dir)
            state = getattr(model, "ckpt", None)
            if isinstance(state, dict):
                # The checkpoint's epoch is 0-based.
                history = _with_logged_epochs(history, run_dir, int(state["epoch"]) + 1)
            logger.info(
                "Resuming {} at epoch {} of {}.",
                run_dir.name,
                len(history) + 1,
                cfg.epochs,
            )
        else:
            run_dir = self._make_run_dir()
            model = YOLO(self._resolve_weights())
        data_yaml = DetectionDataModule(self._config).resolve_data_yaml(
            out_dir=run_dir, images_root=self._images_root
        )

        if progress_callback is not None:
            progress_callback(
                {
                    "event": "start",
                    "total_epochs": cfg.epochs,
                    "device": self._device_label,
                }
            )

        # Ultralytics fires `on_fit_epoch_end` one extra time after the loop,
        # from `final_eval`, deliberately at `epoch + 1` -- its own comment says
        # "log best metrics at step epochs+1". That pass re-measures best.pt; it
        # is not an epoch. Recording it gave every YOLO run a phantom trailing
        # epoch (a 10-epoch run reporting 11), and when its numbers beat the real
        # ones it also made `best_epoch` point at an epoch that never ran -- a
        # 5-epoch run reporting best_epoch=6. Comparing against `cfg.epochs` is
        # not enough: a cancelled run's phantom is still within the configured
        # count, so what closes the door is the loop ending, any way it can.
        finished = False
        # Cut by the stop: only when epochs were still left to run.
        cut = False
        # `last.pt` as the last epoch of a cut run left it. Ultralytics strips the
        # optimizer and the epoch from the file once its loop ends, for a stop
        # too, and the run could not be continued.
        checkpoint = run_dir / "weights" / _ULTRALYTICS_CHECKPOINT
        resumable: bytes | None = None

        def _on_epoch_end(trainer: Any) -> None:
            nonlocal finished, cut, resumable
            if finished:
                return
            epoch = self._record_ultralytics_epoch(
                trainer, history, progress_callback, cfg.epochs
            )
            # Ultralytics owns this loop; `trainer.stop` is the same flag its own
            # early stopping sets, and the only cooperative exit it exposes.
            if is_cancelled(cancel_token):
                logger.info("Run cancelled at epoch {}; stopping after it.", epoch)
                trainer.stop = True
                finished = True
                cut = epoch < cfg.epochs
                if cut and checkpoint.is_file():
                    resumable = checkpoint.read_bytes()
            # Its early stopping ends the loop through that flag as well.
            elif epoch >= cfg.epochs or getattr(trainer, "stop", False):
                finished = True

        # Ultralytics reads `trainer.stop` only when an epoch ends, so a stop
        # that arrived during the setup above would still cost a whole epoch
        # once its loop is entered. Checked once more before handing over.
        if is_cancelled(cancel_token):
            logger.info("Run cancelled before its first epoch; nothing trained.")
            return self._finish_ultralytics_training(
                run_dir, history, True, progress_callback
            )

        model.add_callback("on_fit_epoch_end", _on_epoch_end)
        if progress_callback is not None:
            _report_ultralytics_batches(
                model,
                training_loop.BatchProgressReporter(progress_callback, cfg.epochs),
            )
        logger.info(
            "Detection training: {} ({} epochs) on {}",
            self._config.model.name,
            cfg.epochs,
            self._device_label,
        )
        recorded = len(history)
        try:
            model.train(
                data=str(data_yaml),
                imgsz=self._config.data.image_size,
                device=self._device_arg(),
                # Absolute, deliberately (ADR-079): Ultralytics resolves a *relative*
                # project under its own settings `runs_dir`, so passing
                # "outputs/models/<name>" wrote everything to
                # "runs/detect/outputs/models/<name>" instead. The run directory then
                # held only data.yaml and run.json — no plots, and no checkpoint,
                # which is why every post-training action on a detection run reported
                # a missing best.pt.
                project=str(run_dir.parent.resolve()),
                name=run_dir.name,
                exist_ok=True,
                verbose=False,
                resume=resuming,
                **self._ultralytics_train_kwargs(),
            )
        except Exception as error:
            with training_loop.recording_failure(run_dir):
                training_loop.record_failed_fit(
                    run_dir,
                    error,
                    lambda: self._write_run_json(
                        run_dir, self._build_result(run_dir, history)
                    ),
                    trained=len(history) > recorded,
                )
            raise
        if resumable is not None:
            _put_back(checkpoint, resumable)

        return self._finish_ultralytics_training(
            run_dir, history, cut, progress_callback
        )

    def _finish_ultralytics_training(
        self,
        run_dir: Path,
        history: list[DetectionEpochResult],
        stopped: bool,
        progress_callback: Callable[[dict[str, Any]], None] | None,
    ) -> DetectionTrainResult:
        """Build the detection summary and emit the final progress event."""
        result = self._build_result(run_dir, history, stopped=stopped)
        self._write_run_json(run_dir, result)
        if progress_callback is not None:
            progress_callback({"event": "end", "total_epochs": len(history)})
        return result

    def _record_ultralytics_epoch(
        self,
        trainer: Any,
        history: list[DetectionEpochResult],
        progress_callback: Callable[[dict[str, Any]], None] | None,
        total_epochs: int,
    ) -> int:
        """Record the backend metrics once per epoch and report progress."""
        epoch = int(getattr(trainer, "epoch", len(history))) + 1
        metrics: dict[str, Any] = getattr(trainer, "metrics", {}) or {}
        # `trainer.metrics` only holds what the validator returned, so the
        # training losses are not in it: Ultralytics keeps their running
        # mean in `trainer.tloss` and labels it through `label_loss_items`.
        result = _epoch_result(epoch, metrics, _train_loss_metrics(trainer))
        # On a resumed run the seeded history can overlap what Ultralytics
        # re-reports, so the epoch replaces its own record instead of
        # appending a second one under the same number.
        history[:] = [h for h in history if h.epoch < epoch]
        history.append(result)
        if progress_callback is not None:
            progress_callback(
                _epoch_event(result, total_epochs, lr=_ultralytics_lr(trainer))
            )
        return epoch

    def _history_from_run_json(self, run_dir: Path) -> list[DetectionEpochResult]:
        """Read the epochs a previous attempt recorded, or none when unreadable."""
        path = run_dir / "run.json"
        if not path.is_file():
            return []
        try:
            data = load_run_record(path)
            return [DetectionEpochResult(**h) for h in data.get("history", [])]
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Could not read the history of {}: {}", run_dir, exc)
            return []

    # ── torchvision backend ─────────────────────────────────────────────────────

    def _fit_torchvision(
        self,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_token: CancellationToken | None = None,
        resume_dir: Path | None = None,
        resume_state: ResumeState | None = None,
    ) -> DetectionTrainResult:
        """Train a torchvision detector with a loss-dict loop.

        Each epoch trains on the loss dict and selects the best checkpoint by
        validation mAP@50 (`_eval_torchvision_map`); validation loss is also
        logged, from a train-mode pass under no_grad with the BatchNorm layers
        in eval so validation never moves their running statistics. See ADR-035.

        Raises:
            ValueError: if data.base_dir is not set (YOLO layout is required).
        """
        cfg = self._config.training
        if self._config.data.base_dir is None:
            raise ValueError(
                "torchvision backend requires data.base_dir (YOLO layout); "
                "data_yaml-only is not supported yet."
            )

        # `training.seed` used to reach only Ultralytics, so torchvision runs
        # were unseeded and `seed: 42` in the config was a claim nothing backed.
        resumed = resume_state
        if resume_dir is not None and resumed is None:
            resumed = require_resume_state(resume_dir)
        _seed_everything(cfg.seed, deterministic=cfg.deterministic)

        # Resolved before anything is created: a resumed run must continue in its
        # own directory, or it leaves an empty one behind and writes its
        # TensorBoard events somewhere nothing will look.
        run_dir = (
            resume_dir
            if resumed is not None and resume_dir is not None
            else self._make_run_dir()
        )
        device = self._resolve_torch_device()

        # Build the model before the data so an unsupported model (SSD/RetinaNet)
        # fails fast with the factory's NotImplementedError.
        weights_path = self._config.model.weights_path
        model = build_torchvision_detector(
            self._config.model.name,
            self._config.model.num_classes,
            self._config.model.pretrained and weights_path is None,
        )
        if weights_path is not None and self._config.model.pretrained:
            freeze_like_pretrained(model, self._config.model.name)
        # A continued run has its own weights, in its state.
        if weights_path is not None and resumed is None:
            load_local_weights(model, weights_path, run_checkpoint=_BEST_CHECKPOINT)
        model.to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = self._build_torchvision_optimizer(params)
        model_path = run_dir / _BEST_CHECKPOINT
        model_path.parent.mkdir(parents=True, exist_ok=True)

        train_loader, val_loader = self._build_loaders(
            self._images_root or self._config.data.base_dir
        )
        train_loader = training_loop.with_batch_progress(
            train_loader, progress_callback, cfg.epochs
        )
        self._loader_workers = {
            name: loader.num_workers
            for name, loader in (("train", train_loader), ("val", val_loader))
            if hasattr(loader, "num_workers")
        }

        history, train_losses, best_map, best_epoch, start_epoch = (
            self._restore_torchvision_training(model, optimizer, resumed, run_dir)
        )

        if progress_callback is not None:
            progress_callback(
                {
                    "event": "start",
                    "total_epochs": cfg.epochs,
                    "device": self._device_label,
                }
            )

        logger.info(
            "Detection (torchvision) training: {} ({} epochs) on {}",
            self._config.model.name,
            cfg.epochs,
            self._device_label,
        )
        tb = TensorBoardLogger(run_dir / "tensorboard")
        if resumed is not None:
            restore_rng_state(resumed.rng_state, train_loader, val_loader)
        stopped = False
        try:
            for epoch in range(start_epoch, cfg.epochs + 1):
                if is_cancelled(cancel_token):
                    logger.info(
                        "Run cancelled at epoch {}; keeping the best checkpoint.",
                        epoch,
                    )
                    stopped = True
                    break
                training_loop.set_progress_epoch(train_loader, epoch)
                epoch_lr = training_loop.current_lr(optimizer)
                train_loss = self._run_torchvision_epoch(
                    model, train_loader, device, optimizer
                )
                val_loss = self._eval_torchvision_loss(model, val_loader, device)
                # Before the mAP pass: the detections of NaN weights are not
                # worth scoring, and a mAP of 0 hides the NaN loss (ADR-182).
                training_loop.require_finite(
                    training_loop.VAL_LOSS, epoch, val_loss, best_epoch
                )
                map50 = self._eval_torchvision_map(model, val_loader, device)
                training_loop.require_finite("map50", epoch, map50, best_epoch)

                epoch_result = DetectionEpochResult(
                    epoch=epoch,
                    map50=map50,
                    map50_95=None,
                    box_loss=val_loss,
                    val_box_loss=val_loss,
                )
                history.append(epoch_result)
                train_losses.append(train_loss)
                tb.log_scalars(
                    epoch,
                    {
                        "loss/train": train_loss,
                        "loss/val": val_loss,
                        "map50/val": map50,
                    },
                )
                # Select by validation mAP@50 (higher is better).
                if map50 > best_map:
                    best_map = map50
                    best_epoch = epoch
                    training_loop.save_weights(model.state_dict(), model_path)

                _report_epoch(
                    progress_callback,
                    _epoch_event(
                        epoch_result,
                        cfg.epochs,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        lr=epoch_lr,
                    ),
                )

                # Every epoch, not only on improvement: a run dies on its
                # worst epochs too, and stale state resumes into a past already
                # left.
                save_resume_state(
                    run_dir,
                    ResumeState(
                        epoch=epoch,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        scheduler=None,
                        scaler=None,
                        best_metric=best_map,
                        best_epoch=best_epoch,
                        patience_counter=0,
                        rng_state=capture_rng_state(train_loader, val_loader),
                        history=[
                            {**asdict(h), "train_loss": tl}
                            for h, tl in zip(history, train_losses, strict=False)
                        ],
                    ),
                )

            if not stopped:
                clear_resume_state(run_dir)

            result = DetectionTrainResult(
                stopped=stopped,
                best_epoch=best_epoch,
                best_map50_95=None,
                total_epochs=len(history),
                device_used=self._device_label,
                history=history,
                model_path=model_path,
                run_dir=run_dir,
            )
            self._finish_torchvision_training(model, result, train_losses, best_map)
        except Exception as error:
            with training_loop.recording_failure(run_dir):
                self._record_torchvision_failure(
                    error,
                    run_dir,
                    model_path,
                    history,
                    best_epoch,
                    trained=len(history) >= start_epoch,
                )
            raise
        finally:
            tb.close()

        if progress_callback is not None:
            progress_callback({"event": "end", "total_epochs": len(history)})
        return result

    def _record_torchvision_failure(
        self,
        error: Exception,
        run_dir: Path,
        model_path: Path,
        history: list[DetectionEpochResult],
        best_epoch: int,
        *,
        trained: bool,
    ) -> None:
        """Leave a failed run.json with the error and the epochs that ran (ADR-182)."""
        failed = DetectionTrainResult(
            stopped=False,
            best_epoch=best_epoch,
            best_map50_95=None,
            total_epochs=len(history),
            device_used=self._device_label,
            history=history,
            model_path=model_path,
            run_dir=run_dir,
        )
        training_loop.record_failed_fit(
            run_dir,
            error,
            lambda: self._write_run_json(run_dir, failed),
            trained=trained,
        )

    def _restore_torchvision_training(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        resumed: ResumeState | None,
        run_dir: Path,
    ) -> tuple[list[DetectionEpochResult], list[float | None], float, int, int]:
        """Restore weights, optimizer and recorded epochs for detection."""
        cfg = self._config.training
        history: list[DetectionEpochResult] = []
        train_losses: list[float | None] = []
        best_map = -1.0
        best_epoch = 0
        start_epoch = 1

        # Weights alone cannot continue: the optimizer comes back too, or the
        # search restarts somewhere the loss curve never was.
        if resumed is not None:
            model.load_state_dict(resumed.model)
            optimizer.load_state_dict(resumed.optimizer)
            best_map = resumed.best_metric
            best_epoch = resumed.best_epoch
            # The plot needs the train loss per epoch, which is not part of
            # DetectionEpochResult, so it rides along in the same records.
            for entry in resumed.history:
                record = dict(entry)
                train_losses.append(record.pop("train_loss", None))
                history.append(DetectionEpochResult(**record))
            start_epoch = resumed.epoch + 1
            logger.info(
                "Resuming {} at epoch {} of {}.",
                run_dir.name,
                start_epoch,
                cfg.epochs,
            )

        return history, train_losses, best_map, best_epoch, start_epoch

    def _finish_torchvision_training(
        self,
        model: torch.nn.Module,
        result: DetectionTrainResult,
        train_losses: list[float | None],
        best_map: float,
    ) -> None:
        """Keep trained weights, render history and publish detection results."""
        run_dir = result.run_dir
        model_path = result.model_path
        history = result.history
        # No epoch improved on the -1 sentinel (NaN mAP): keep the weights so
        # the run has a checkpoint. Not for a run stopped before its first
        # epoch -- those weights were never trained (ADR-111).
        if history and not model_path.exists():
            torch.save(model.state_dict(), model_path)

        # torchvision has no Ultralytics results.png, so synthesize the same
        # loss + mAP history chart the GUI shows for YOLO runs.
        self._render_torchvision_plot(run_dir, history, train_losses)

        tv_health = summarize(
            [
                no_detections(best_map if best_map >= 0 else None, len(history)),
                self._mps_warning(),
            ]
        )
        for warning in tv_health:
            logger.warning("{}", warning["message"])
        result.warnings = tv_health
        self._write_run_json(run_dir, result)

    def _run_torchvision_epoch(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        model.train()
        total = 0.0
        n = 0
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = _total_loss(loss_dict)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            n += 1
        return total / n if n else 0.0

    def _eval_torchvision_loss(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device,
    ) -> float:
        # torchvision detectors only return losses in train mode with targets.
        # Their BN is only frozen (FrozenBatchNorm2d) with pretrained weights;
        # SSDLite and any pretrained=False detector use plain BatchNorm, whose
        # running stats a train-mode pass would update with validation data.
        # So the BatchNorm layers go to eval for the pass and get their previous
        # mode back afterwards; FrozenBatchNorm2d is not a _BatchNorm, untouched.
        batch_norms = [
            (m, m.training)
            for m in model.modules()
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        ]
        model.train()
        total = 0.0
        n = 0
        try:
            for m, _ in batch_norms:
                m.eval()
            with torch.no_grad():
                for images, targets in loader:
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)
                    total += float(_total_loss(loss_dict).item())
                    n += 1
        finally:
            for m, was_training in batch_norms:
                m.train(was_training)
        return total / n if n else 0.0

    def _eval_torchvision_map(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device,
    ) -> float:
        """Validation mAP@0.5 — model.eval() predictions vs ground truth."""
        model.eval()
        preds: list[dict[str, torch.Tensor]] = []
        gts: list[dict[str, torch.Tensor]] = []
        with torch.no_grad():
            for images, targets in loader:
                outputs = model([img.to(device) for img in images])
                for out in outputs:
                    preds.append({k: v.detach().cpu() for k, v in out.items()})
                for t in targets:
                    gts.append({"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()})
        return mean_average_precision_50(preds, gts).map50

    def _resolved_workers(self) -> int:
        """The worker count to use, resolving the automatic setting (ADR-103).

        Both backends need this: Ultralytics is handed the number in its train
        kwargs, and the torchvision loop builds its own DataLoaders.
        """
        return resolved_workers(self._config.training.workers, loader_pools=2)

    def _build_loaders(self, base_dir: Path) -> tuple[DataLoader, DataLoader]:
        train_ds = DetectionDataset(*self._resolve_split_dirs(base_dir, "train"))
        val_ds = DetectionDataset(*self._resolve_split_dirs(base_dir, "val"))
        workers = self._resolved_workers()
        train_loader = DataLoader(
            train_ds,
            batch_size=self._config.training.batch_size,
            shuffle=True,
            num_workers=workers,
            collate_fn=detection_collate,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self._config.training.batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=detection_collate,
        )
        return train_loader, val_loader

    def _resolve_split_dirs(self, base: Path, split: str) -> tuple[Path, Path]:
        """Return (images_dir, labels_dir) for a split, supporting both YOLO layouts.

        Raises:
            ValueError: if the split's image folder is not found.
        """
        resolved = resolve_yolo_split(base, split)
        if resolved is None:
            raise ValueError(
                f"Could not find the '{split}' images under '{base}' "
                f"(expected 'images/{split}' or '{split}/images')."
            )
        return resolved

    def _effective_kind(self) -> str:
        """The device kind that will actually run, after the fallbacks.

        The order of ``resolve_device`` (ADR-192): what was asked for if it
        exists, else the Apple GPU, else the CPU.
        """
        kind = self._config.device.kind
        if kind == "cpu":
            return "cpu"
        if kind == "mps":
            return "mps" if mps_available() else "cpu"
        if torch.cuda.is_available():
            return kind
        return "mps" if mps_available() else "cpu"

    def _mps_warning(self) -> HealthWarning | None:
        """The run.json warning that ``deterministic`` does not hold on MPS."""
        return mps_not_deterministic(
            self._effective_kind(), self._config.training.deterministic
        )

    def _resolve_torch_device(self) -> torch.device:
        kind = self._effective_kind()
        if kind in ("cpu", "mps"):
            return torch.device(kind)
        d = self._config.device
        idx = d.gpu_ids[0] if d.gpu_ids else 0
        return torch.device(f"cuda:{idx}")

    # ── private ───────────────────────────────────────────────────────────────

    def _build_result(
        self,
        run_dir: Path,
        history: list[DetectionEpochResult],
        stopped: bool = False,
    ) -> DetectionTrainResult:
        scored = [h for h in history if h.map50_95 is not None]
        # Ultralytics rewrites best.pt when an epoch equals the best so far, so a
        # tie belongs to the last one: the epoch the checkpoint holds.
        best = max(reversed(scored), key=lambda h: h.map50_95 or 0.0, default=None)
        map50 = best.map50 if best else None
        health = summarize([no_detections(map50, len(history)), self._mps_warning()])
        for warning in health:
            logger.warning("{}", warning["message"])
        return DetectionTrainResult(
            stopped=stopped,
            warnings=health,
            best_epoch=best.epoch if best else 0,
            best_map50_95=best.map50_95 if best else None,
            total_epochs=len(history),
            device_used=self._device_label,
            history=history,
            model_path=run_dir / _BEST_CHECKPOINT,
            run_dir=run_dir,
        )

    def _ultralytics_train_kwargs(self) -> dict[str, Any]:
        """Translate the training config into Ultralytics ``train`` arguments.

        Every key here is a documented Ultralytics ``train`` hyperparameter; the
        config defaults mirror Ultralytics' own, so omitting a field trains
        identically to a bare ``YOLO.train`` call.
        """
        cfg = self._config.training
        aug = cfg.augmentation
        return {
            "epochs": cfg.epochs,
            "batch": cfg.batch_size,
            "lr0": cfg.learning_rate,
            "patience": cfg.patience,
            "seed": cfg.seed,
            "deterministic": cfg.deterministic,
            "workers": self._resolved_workers(),
            # optimizer
            "optimizer": cfg.optimizer,
            "momentum": cfg.momentum,
            "weight_decay": cfg.weight_decay,
            # schedule
            "lrf": cfg.lrf,
            "cos_lr": cfg.cos_lr,
            "warmup_epochs": cfg.warmup_epochs,
            "warmup_momentum": cfg.warmup_momentum,
            "warmup_bias_lr": cfg.warmup_bias_lr,
            # loss gains
            "box": cfg.box,
            "cls": cfg.cls,
            "dfl": cfg.dfl,
            # regularization / mechanics
            "label_smoothing": cfg.label_smoothing,
            "dropout": cfg.dropout,
            "nbs": cfg.nbs,
            "freeze": cfg.freeze,
            "amp": cfg.amp,
            "close_mosaic": cfg.close_mosaic,
            "single_cls": cfg.single_cls,
            "rect": cfg.rect,
            "multi_scale": cfg.multi_scale,
            **_augmentation_kwargs(aug),
        }

    def _build_torchvision_optimizer(
        self, params: list[torch.nn.Parameter]
    ) -> torch.optim.Optimizer:
        """Build the torchvision optimizer from the shared optimizer config.

        ``auto`` maps to SGD (the torchvision detection reference recipe). Adam-
        family choices use ``momentum`` as beta1; SGD uses it as momentum.
        """
        cfg = self._config.training
        name = cfg.optimizer
        if name in ("Adam", "AdamW", "Adamax", "NAdam", "RAdam"):
            builder = getattr(torch.optim, name)
            adam: torch.optim.Optimizer = builder(
                params,
                lr=cfg.learning_rate,
                betas=(cfg.momentum, 0.999),
                weight_decay=cfg.weight_decay,
            )
            return adam
        if name == "RMSProp":
            return torch.optim.RMSprop(
                params,
                lr=cfg.learning_rate,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
            )
        return torch.optim.SGD(
            params,
            lr=cfg.learning_rate,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )

    def _resolve_weights(self) -> str:
        """Checkpoint path, else a pretrained ``.pt`` or a scratch ``.yaml``."""
        m = self._config.model
        if m.weights_path is not None:
            return str(m.weights_path)
        return f"{m.name}{'.pt' if m.pretrained else '.yaml'}"

    def _device_arg(self) -> Any:
        kind = self._effective_kind()
        if kind in ("cpu", "mps"):
            return kind
        d = self._config.device
        if kind == "multi_cuda":
            return d.gpu_ids if d.gpu_ids else 0
        return d.gpu_ids[0] if d.gpu_ids else 0

    def _resolve_device_label(self) -> str:
        kind = self._effective_kind()
        if kind in ("cpu", "mps"):
            return kind
        d = self._config.device
        if kind == "multi_cuda":
            return f"multi_cuda:{d.gpu_ids or 'all'}"
        return f"cuda:{d.gpu_ids[0] if d.gpu_ids else 0}"

    def _make_run_dir(self) -> Path:
        """Create the configured timestamped output directory."""
        self.run_dir = training_loop.make_run_dir(
            self._config.output.models_dir, self._config.name
        )
        return self.run_dir

    def _render_torchvision_plot(
        self,
        run_dir: Path,
        history: list[DetectionEpochResult],
        train_losses: list[float | None],
    ) -> None:
        """Write a results.png (loss + mAP@50 over epochs) for a torchvision run."""
        if not history:
            return
        MetricsPlotter.detection_results(
            epochs=[h.epoch for h in history],
            train_losses=train_losses,
            val_losses=[h.box_loss for h in history],
            map50s=[h.map50 for h in history],
            save_path=run_dir / "results.png",
        )

    def _write_run_json(self, run_dir: Path, result: DetectionTrainResult) -> None:
        # Everything Ultralytics draws that answers a question about the model,
        # in the order a reader wants them. The torchvision backend synthesizes
        # results.png itself and simply has no curves, so the exists() filter is
        # what keeps one list serving both backends.
        graphics = [
            str(run_dir / p)
            for p in (
                "results.png",
                "confusion_matrix.png",
                "confusion_matrix_normalized.png",
                "BoxPR_curve.png",
                "BoxF1_curve.png",
                "BoxP_curve.png",
                "BoxR_curve.png",
                "val_batch0_pred.jpg",
            )
            if (run_dir / p).exists()
        ]
        best = next((h for h in result.history if h.epoch == result.best_epoch), None)
        run_json: dict[str, Any] = {
            **training_loop.run_json_header(
                self._config,
                run_dir,
                result.stopped,
                result.device_used,
                getattr(self, "_loader_workers", {}),
            ),
            "config": self._config.model_dump(mode="json"),
            "metrics": {
                "map50_95": result.best_map50_95,
                "map50": best.map50 if best else None,
                "precision": best.precision if best else None,
                "recall": best.recall if best else None,
                "box_loss": best.box_loss if best else None,
                "best_epoch": result.best_epoch,
                "total_epochs": result.total_epochs,
            },
            "history": [
                {
                    "epoch": h.epoch,
                    "map50": h.map50,
                    "map50_95": h.map50_95,
                    "precision": h.precision,
                    "recall": h.recall,
                    "box_loss": h.box_loss,
                    "train_box_loss": h.train_box_loss,
                    "train_cls_loss": h.train_cls_loss,
                    "train_dfl_loss": h.train_dfl_loss,
                    "val_box_loss": h.val_box_loss,
                    "val_cls_loss": h.val_cls_loss,
                    "val_dfl_loss": h.val_dfl_loss,
                }
                for h in result.history
            ],
            **training_loop.run_json_tail(result, graphics),
        }
        write_fit_record(run_dir / "run.json", run_json)


__all__ = [
    "DetectionTrainer",
    "DetectionTrainResult",
    "DetectionEpochResult",
]
