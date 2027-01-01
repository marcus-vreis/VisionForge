"""K-fold cross-validation for object detection (ADR-270).

The other task K-folds select rows of one in-memory dataset through ``Subset``.
Detection cannot: Ultralytics reads its splits from folders named in a
``data.yaml``, and the torchvision loop reads the same YOLO folders. So each
fold gets a YOLO tree of its own, ``images/{train,val}`` + ``labels/{train,val}``,
made of hardlinks to the images and labels of ``data.base_dir``'s train split
(a copy where linking is impossible), and trains through the ordinary
``DetectionTrainer`` with ``data.base_dir`` pointed at it. Both backends, the
preprocessing copy and run.json then work as in a single run. The tree is
removed when the fold ends.

The split is by image, with sklearn ``KFold`` over the train images sorted by
their path, shuffled by ``fold_seed``. It is not stratified: an image holds
boxes of several classes, so there is no single label to stratify on. A fold
whose held-out images lack a class is logged; its mAP averages over the classes
it has. The val and test splits of the dataset are not used.

Each fold's metrics are the validation row of the epoch ``select_on`` names
(ADR-242), as the trainer recorded it on the fold's held-out images: no extra
evaluation pass. A failed fold is recorded and skipped.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from loguru import logger

from visionforge.blocks import _cv_common
from visionforge.blocks._search_utils import make_trial_progress_wrapper
from visionforge.core.cancellation import (
    STOPPED,
    STOPPED_NOTE,
    CancellationToken,
    is_cancelled,
)
from visionforge.core.dataset_derived import link_or_copy
from visionforge.core.detection_data import resolve_yolo_split
from visionforge.core.detection_images import detection_image_formats
from visionforge.core.resume import discard_resume_state
from visionforge.utils.detection_config import DetectionConfig, check_detection_kfold

CrossValidationReport = _cv_common.CrossValidationReport
FoldResult = _cv_common.FoldResult

# Every detection metric a fold can report, in the report's order. The
# torchvision backend measures only map50.
METRIC_NAMES = ("map50_95", "map50", "precision", "recall")
# Class-name files a YOLO root may carry; copied so the fold names classes alike.
_NAME_FILES = ("classes.txt", "names.txt")
# Where each fold's YOLO tree is built, under output.models_dir.
FOLD_DATA_DIR = "_kfold_data"


class _Epoch(Protocol):
    """One epoch's validation row, as ``DetectionEpochResult`` records it."""

    @property
    def epoch(self) -> int: ...
    @property
    def map50(self) -> float | None: ...
    @property
    def map50_95(self) -> float | None: ...
    @property
    def precision(self) -> float | None: ...
    @property
    def recall(self) -> float | None: ...


class _TrainResult(Protocol):
    """What a fold reads from ``DetectionTrainResult``."""

    @property
    def best_epoch(self) -> int: ...
    @property
    def total_epochs(self) -> int: ...
    @property
    def history(self) -> Sequence[_Epoch]: ...
    @property
    def run_dir(self) -> Path: ...
    @property
    def stopped(self) -> bool: ...


class _Trainer(Protocol):
    """The part of ``DetectionTrainer`` a fold drives."""

    def fit(
        self,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> _TrainResult: ...


def _default_trainer(config: DetectionConfig) -> _Trainer:
    """The trainer a single detection run uses, imported when a fold starts."""
    from visionforge.core.detection_trainer import DetectionTrainer

    return DetectionTrainer(config)


def primary_metric(config: DetectionConfig) -> str:
    """map50_95, or map50 for the torchvision backend, which measures only that."""
    return "map50" if config.model.backend == "torchvision" else "map50_95"


def train_images(base_dir: Path) -> tuple[Path, Path, list[Path]]:
    """``(images_dir, labels_dir, images)`` of the train split, images sorted.

    Images are the files the trainer reads (Ultralytics' formats, subfolders
    included), as paths relative to ``images_dir``.

    Raises:
        ValueError: when the train split is missing.
    """
    base = base_dir.resolve()
    resolved = resolve_yolo_split(base, "train")
    if resolved is None:
        raise ValueError(
            f"Could not find the 'train' images under '{base}' "
            "(expected 'images/train' or 'train/images')."
        )
    images_dir, labels_dir = resolved
    formats = detection_image_formats()
    images = sorted(
        (
            p.relative_to(images_dir)
            for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower().lstrip(".") in formats
        ),
        key=lambda p: p.as_posix(),
    )
    return images_dir, labels_dir, images


def _label_of(labels_dir: Path, image: Path) -> Path:
    return labels_dir / image.with_suffix(".txt")


def _classes_in(labels_dir: Path, images: Sequence[Path]) -> set[int]:
    """Class ids with at least one box among ``images``' label files."""
    found: set[int] = set()
    for image in images:
        label = _label_of(labels_dir, image)
        try:
            text = label.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # Missing or unreadable: the warning it feeds is not worth a failed
            # K-fold; the trainer reports a label it cannot read.
            continue
        for line in text.splitlines():
            parts = line.split()
            if parts:
                try:
                    found.add(int(float(parts[0])))
                except ValueError:
                    continue
    return found


def build_fold_tree(
    target: Path,
    base_dir: Path,
    images_dir: Path,
    labels_dir: Path,
    split: dict[str, Sequence[Path]],
) -> None:
    """Write a YOLO tree at ``target`` with ``split``'s images as train and val.

    ``split`` maps "train" and "val" to image paths relative to ``images_dir``.
    An image without a label file stays without one (a background image).
    """
    for name, images in split.items():
        for image in images:
            dst = target / "images" / name / image
            dst.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(images_dir / image, dst)
            label = _label_of(labels_dir, image)
            if label.is_file():
                label_dst = target / "labels" / name / image.with_suffix(".txt")
                label_dst.parent.mkdir(parents=True, exist_ok=True)
                link_or_copy(label, label_dst)
        # Ultralytics requires the labels folder even when no image has a box.
        (target / "labels" / name).mkdir(parents=True, exist_ok=True)
    for names_file in _NAME_FILES:
        if (base_dir / names_file).is_file():
            shutil.copy2(base_dir / names_file, target / names_file)


def _selected_row(result: _TrainResult, select_on: str) -> _Epoch | None:
    """The history row of the epoch ``select_on`` names, or None if none scored."""
    if not result.history:
        return None
    if select_on == "last":
        return max(result.history, key=lambda h: h.epoch)
    return next((h for h in result.history if h.epoch == result.best_epoch), None)


def _score(result: _TrainResult, record: FoldResult, select_on: str) -> None:
    """Fill ``record`` from the fold's own validation row (ADR-242, ADR-270)."""
    row = _selected_row(result, select_on)
    if row is None:
        record.error = "No epoch of this fold was scored on its held-out images."
        return
    record.selected_epoch = row.epoch
    record.metrics = {
        name: float(value)
        for name in METRIC_NAMES
        if (value := getattr(row, name)) is not None
    }
    record.status = "success"


@dataclass(frozen=True)
class _FoldRun:
    """What every fold of one K-fold shares."""

    n_folds: int
    select_on: str
    progress_callback: Callable[[dict[str, Any]], None] | None
    cancel_token: CancellationToken | None


def _run_fold(
    config: DetectionConfig,
    fold_dir: Path,
    trainer_factory: Callable[[DetectionConfig], _Trainer],
    record: FoldResult,
    context: _FoldRun,
) -> tuple[bool, bool, _TrainResult | None]:
    """Train one fold on its tree; failures stay inside the fold's record."""
    trained = False
    cut = False
    result: _TrainResult | None = None
    trainer: _Trainer | None = None
    try:
        fold_config = config.model_copy(
            update={
                "name": f"{config.name}_fold{record.fold}",
                "data": config.data.model_copy(
                    update={"base_dir": fold_dir, "data_yaml": None}
                ),
            }
        )
        trainer = trainer_factory(fold_config)
        result = trainer.fit(
            progress_callback=make_trial_progress_wrapper(
                context.progress_callback, record.fold, context.n_folds
            ),
            cancel_token=context.cancel_token,
        )
        trained = True
        record.run_dir = str(result.run_dir)
        cut = result.stopped
        _score(result, record, context.select_on)
        if record.status == "success":
            logger.info(
                "Fold {}/{}: {}",
                record.fold + 1,
                context.n_folds,
                ", ".join(f"{k}={v:.4f}" for k, v in record.metrics.items()),
            )
    except Exception as exc:  # noqa: BLE001
        record.error = str(exc)
        record.error_type = type(exc).__name__
        cut = False
        if not trained:
            _cv_common.discard_failed_fold(trainer)
        logger.warning("Fold {}/{} failed: {}", record.fold + 1, context.n_folds, exc)
    finally:
        shutil.rmtree(fold_dir, ignore_errors=True)
    return trained, cut, result


def run_detection_cross_validation(
    config: DetectionConfig,
    *,
    n_folds: int,
    shuffle: bool = True,
    seed: int = 42,
    select_on: Literal["best", "last"] = "best",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_token: CancellationToken | None = None,
    trainer_factory: Callable[[DetectionConfig], _Trainer] | None = None,
) -> CrossValidationReport:
    """Run K-fold CV over the detection train images and aggregate the metrics.

    ``trainer_factory`` builds the trainer of a fold's config; the default is
    the ``DetectionTrainer`` of a single run.

    Raises:
        ValueError: for fewer than 2 folds, more folds than train images, a
            config without ``data.base_dir`` or a ``select_on`` ADR-242 refuses.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")
    check_detection_kfold(config, select_on)
    assert config.data.base_dir is not None  # check_detection_kfold guarantees it
    base_dir = config.data.base_dir.resolve()
    images_dir, labels_dir, images = train_images(base_dir)
    _cv_common.validate_fold_count(n_folds, len(images), "train images")

    factory = trainer_factory or _default_trainer
    context = _FoldRun(n_folds, select_on, progress_callback, cancel_token)
    all_classes = _classes_in(labels_dir, images)
    work_root = config.output.models_dir.resolve() / FOLD_DATA_DIR
    splitter = _cv_common.fold_splitter(_cv_common.FoldSplit(n_folds, shuffle, seed))
    folds: list[FoldResult] = []
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(images)):
        _cv_common._emit_fold_start(progress_callback, fold_idx, n_folds)
        record = FoldResult(
            fold=fold_idx,
            status="failed",
            select_on=select_on,
            train_size=len(train_idx),
            val_size=len(val_idx),
        )
        val_images = [images[i] for i in val_idx]
        missing = all_classes - _classes_in(labels_dir, val_images)
        if missing:
            logger.warning(
                "Fold {}/{}: class id(s) {} have no box in the held-out images; "
                "this fold's mAP averages over the classes it has.",
                fold_idx + 1,
                n_folds,
                ", ".join(str(c) for c in sorted(missing)),
            )
        work_root.mkdir(parents=True, exist_ok=True)
        # A folder of its own, so two K-folds of one name never share a tree.
        fold_dir = Path(
            tempfile.mkdtemp(prefix=f"{config.name}_fold{fold_idx}_", dir=work_root)
        )
        try:
            build_fold_tree(
                fold_dir,
                base_dir,
                images_dir,
                labels_dir,
                {"train": [images[i] for i in train_idx], "val": val_images},
            )
        except OSError as exc:
            shutil.rmtree(fold_dir, ignore_errors=True)
            record.error = str(exc)
            record.error_type = type(exc).__name__
            logger.warning("Fold {}/{} failed: {}", fold_idx + 1, n_folds, exc)
            trained, cut, result = False, False, None
        else:
            trained, cut, result = _run_fold(config, fold_dir, factory, record, context)
        if cut:
            record.status = STOPPED
            record.error = STOPPED_NOTE
            # A stopped fold cannot resume independently of its parent K-fold job.
            assert result is not None
            discard_resume_state(result.run_dir)
        folds.append(record)
        _cv_common._emit_untrained_fold_end(
            progress_callback, trained, fold_idx, n_folds, record
        )
        if is_cancelled(cancel_token):
            logger.info("K-fold stopped after {} of {} folds.", len(folds), n_folds)
            break
    _remove_if_empty(work_root)
    return CrossValidationReport(
        n_folds=n_folds,
        metric=primary_metric(config),
        folds=folds,
        aggregate=_cv_common.aggregate_folds(folds, METRIC_NAMES),
        select_on=select_on,
        # How the folds were drawn, for the group and `reproduce` (ADR-268).
        shuffle=shuffle,
        fold_seed=seed,
    )


def _remove_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass  # another K-fold is using it, or it was never made


__all__ = [
    "FOLD_DATA_DIR",
    "METRIC_NAMES",
    "build_fold_tree",
    "primary_metric",
    "run_detection_cross_validation",
    "train_images",
]
