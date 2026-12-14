from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from visionforge.core.loader_lifecycle import LoaderCache
from visionforge.core.pin_memory import pin_memory_for
from visionforge.core.preprocessing import apply_pipeline
from visionforge.utils.config import (
    ExperimentConfig,
    PreprocessingConfig,
    TransformConfig,
)
from visionforge.utils.messages import tr
from visionforge.utils.workers import suggested_workers

_LOADER_POOLS = 3


class _PreprocessingTransform:
    """Picklable callable that runs a preprocessing pipeline on a PIL image.

    Must be a top-level class (not a closure) so DataLoader workers can pickle
    the dataset transform under the Windows 'spawn' start method. An empty step
    list makes it the identity, so it is safe to use unconditionally.
    """

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self._steps = steps

    def __call__(self, img: Image.Image) -> Image.Image:
        final, _ = apply_pipeline(img, self._steps)
        return final


def _make_preprocessing_transform(
    config: PreprocessingConfig,
) -> Callable[[Image.Image], Image.Image]:
    """Bind a PreprocessingConfig into a single torchvision-compatible callable.

    Returns an identity transform when the pipeline is empty so the standard
    transforms run untouched in the default case.
    """
    return _PreprocessingTransform([s.model_dump() for s in config.steps])


def _build_transforms(
    config: TransformConfig,
    *,
    is_train: bool,
    preprocessing: PreprocessingConfig | None = None,
    normalize: bool = True,
) -> T.Compose:
    """Build a transform pipeline.

    Order: preprocessing pipeline → resize/crop → augmentation → ToTensor →
    Normalize. The preprocessing runs first so subsequent random augmentations
    (flip, rotation, jitter) operate on filtered images.

    Args:
        config: transform/augmentation settings.
        is_train: whether to include random augmentation steps.
        preprocessing: optional filter pipeline applied before everything else.
        normalize: False stops at ``ToTensor``, for a caller that changes the
            ``[0, 1]`` pixels before normalizing them itself.

    Returns:
        A composed torchvision transform.
    """
    steps: list[Callable] = []
    if preprocessing is not None and preprocessing.steps:
        steps.append(_make_preprocessing_transform(preprocessing))

    steps += [
        T.Resize(config.image_size),
        T.CenterCrop(config.image_size),
    ]

    if is_train and config.augment:
        if config.horizontal_flip:
            steps.append(T.RandomHorizontalFlip())
        if config.rotation_degrees > 0:
            steps.append(T.RandomRotation(config.rotation_degrees))
        if config.color_jitter:
            steps.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))

    steps.append(T.ToTensor())
    if normalize:
        steps.append(T.Normalize(mean=config.normalize_mean, std=config.normalize_std))
    return T.Compose(steps)


# Below this many training images, worker start-up costs more than it saves.
_SMALL_DATASET_THRESHOLD = 500


def resolve_num_workers(
    requested: int, n_samples: int, *, loader_pools: int = _LOADER_POOLS
) -> int:
    """The worker count a classification loader actually uses.

    ``requested`` is ``data.num_workers`` as configured: -1 is the automatic
    setting (ADR-103). Every loader built from that field goes through here --
    ``DataModule`` and the K-fold folds alike -- because DataLoader refuses a
    negative count, and a loader that skipped this step failed every fold.
    """
    from loguru import logger

    workers = requested
    # Auto-downgrade: multiprocessing workers have a fixed startup +
    # serialisation cost that exceeds the data-loading time on small
    # datasets.  On Windows this cost is especially high because Python
    # uses the "spawn" method.  Disable workers when there are fewer
    # images than a reasonable threshold.  The automatic setting (-1) obeys
    # this too: it used to skip the check and hand a 100-image dataset every
    # worker the machine could afford, the opposite of an explicit request.
    if workers != 0 and n_samples < _SMALL_DATASET_THRESHOLD:
        logger.info(
            "Dataset has {} images (< {}); setting num_workers=0 "
            "to avoid multiprocessing overhead.",
            n_samples,
            _SMALL_DATASET_THRESHOLD,
        )
        workers = 0

    # Cap by what this machine can commit, not by what the config asked for:
    # each spawned worker re-imports torch and its CUDA DLLs, and a request
    # for more than the budget is how a run dies with WinError 1455 before
    # its first epoch (ADR-081/098). Lowering silently would hide the
    # machine's limit, so it says so.
    affordable = suggested_workers(loader_pools=loader_pools)
    if workers < 0:
        # The automatic setting: what this machine can actually afford.
        logger.info(
            "num_workers automático: {} para {} pools de loader.",
            affordable,
            loader_pools,
        )
        return affordable
    if workers > affordable:
        logger.warning(
            "num_workers={} exceeds what this machine can commit for {} "
            "loader pools; using {}.",
            workers,
            loader_pools,
            affordable,
        )
        return affordable
    return workers


class _SplitImageFolder(ImageFolder):
    """ImageFolder whose labels come from the training split's class_to_idx (ADR-127).

    Built on its own, a split that lacks a class would renumber the others and
    score every prediction against the wrong label. A class directory the
    training split does not know is an error, even when it is empty.
    """

    def __init__(
        self,
        root: str,
        split: str,
        class_to_idx: dict[str, int],
        **kwargs: Any,
    ) -> None:
        self._split = split
        self._train_class_to_idx = class_to_idx
        # A known class may have no images here; torchvision rejects that by default.
        super().__init__(root, allow_empty=True, **kwargs)
        # allow_empty also disables torchvision's no-images check; an empty split would only fail mid-training.
        if not self.samples:
            raise ValueError(tr("data.empty_split", split=split, root=root))

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        """Reject unknown class directories and return the training vocabulary."""
        present = sorted(e.name for e in os.scandir(directory) if e.is_dir())
        unknown = [name for name in present if name not in self._train_class_to_idx]
        if unknown:
            raise ValueError(
                tr(
                    "data.unknown_classes",
                    split=self._split,
                    unknown=unknown,
                    classes=list(self._train_class_to_idx),
                )
            )
        return list(self._train_class_to_idx), dict(self._train_class_to_idx)


def _check_training_class_count(train: ImageFolder, config: ExperimentConfig) -> None:
    """Fail before any GPU time when the class folders and the model outputs disagree."""
    found = len(train.classes)
    # Binary uses a single logit for two classes (num_classes=1).
    expected = 2 if config.task == "binary" else config.model.num_classes
    if found != expected:
        raise ValueError(
            tr(
                "data.class_count_mismatch",
                found=found,
                classes=train.classes,
                task=config.task,
                num_classes=config.model.num_classes,
                expected=expected,
            )
        )


class DataModule:
    """Wraps ImageFolder datasets and exposes DataLoaders for train/val/test splits."""

    def __init__(self, config: ExperimentConfig) -> None:
        cfg = config.data
        tc = cfg.transforms
        pp = cfg.preprocessing

        train_path = cfg.base_dir / cfg.train_dir
        val_path = cfg.base_dir / cfg.val_dir
        test_path = cfg.base_dir / cfg.test_dir

        self._batch_size = config.training.batch_size
        self._num_workers = cfg.num_workers
        self._pin_memory = pin_memory_for(cfg.pin_memory, config.device)
        self._cache = LoaderCache()

        self._train = ImageFolder(
            str(train_path),
            transform=_build_transforms(tc, is_train=True, preprocessing=pp),
        )
        _check_training_class_count(self._train, config)
        self._val = _SplitImageFolder(
            str(val_path),
            "val",
            self._train.class_to_idx,
            transform=_build_transforms(tc, is_train=False, preprocessing=pp),
        )
        self._test = _SplitImageFolder(
            str(test_path),
            "test",
            self._train.class_to_idx,
            transform=_build_transforms(tc, is_train=False, preprocessing=pp),
        )

        self._num_workers = resolve_num_workers(self._num_workers, len(self._train))

    def _loader_kwargs(self, *, persistent: bool) -> dict[str, Any]:
        """Common DataLoader kwargs with GPU-friendly defaults.

        When ``num_workers > 0``:
        - ``persistent_workers`` keeps worker processes alive between epochs,
          avoiding expensive re-spawn overhead (especially on Windows). Only the
          loaders that are iterated once per epoch earn it; the test split is
          read once, so a pool that outlives it is pure cost.
        - ``prefetch_factor=2`` pre-loads the next 2×num_workers batches while
          the GPU processes the current batch, eliminating data-loading stalls.
        """
        kwargs: dict[str, Any] = {
            "batch_size": self._batch_size,
            "num_workers": self._num_workers,
            "pin_memory": self._pin_memory,
        }
        if self._num_workers > 0:
            kwargs["persistent_workers"] = persistent
            kwargs["prefetch_factor"] = 2
        return kwargs

    def train_loader(self) -> DataLoader:  # type: ignore[type-arg]
        """DataLoader for the training split (shuffled)."""
        return self._cache.cached(
            "train",
            lambda: DataLoader(
                self._train, shuffle=True, **self._loader_kwargs(persistent=True)
            ),
        )

    def val_loader(self) -> DataLoader:  # type: ignore[type-arg]
        """DataLoader for the validation split."""
        return self._cache.cached(
            "val",
            lambda: DataLoader(
                self._val, shuffle=False, **self._loader_kwargs(persistent=True)
            ),
        )

    def test_loader(self) -> DataLoader:  # type: ignore[type-arg]
        """DataLoader for the test split."""
        return self._cache.cached(
            "test",
            lambda: DataLoader(
                self._test, shuffle=False, **self._loader_kwargs(persistent=False)
            ),
        )

    def close(self) -> None:
        """Stop every worker pool this module started.

        Callers run inside a long-lived server process, where a failed run's
        traceback keeps the loaders alive and their workers with them.
        """
        self._cache.close()

    @property
    def class_names(self) -> list[str]:
        """Ordered class names from the training dataset."""
        return list(self._train.classes)  # type: ignore[arg-type]


def class_folder_test_loader(
    config: ExperimentConfig,
    folder: Path,
    class_names: list[str],
    *,
    normalize: bool = True,
) -> DataLoader:  # type: ignore[type-arg]
    """Loader for one labelled folder scored on its own, with no training split.

    Scoring a saved model needs only the vocabulary it was trained with; going
    through ``DataModule`` made the folder's parent stand in for a dataset root
    and demanded a ``train``/``val`` beside it. ``normalize=False`` yields the
    ``[0, 1]`` tensors before ``Normalize`` (the robustness suite corrupts them).
    """
    cfg = config.data
    dataset = _SplitImageFolder(
        str(folder),
        "test",
        {name: index for index, name in enumerate(class_names)},
        transform=_build_transforms(
            cfg.transforms,
            is_train=False,
            preprocessing=cfg.preprocessing,
            normalize=normalize,
        ),
    )
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=resolve_num_workers(cfg.num_workers, len(dataset)),
        pin_memory=pin_memory_for(cfg.pin_memory, config.device),
    )


__all__ = ["DataModule", "class_folder_test_loader"]
