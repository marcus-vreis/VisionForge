"""Batch prediction for regression, anomaly and segmentation runs (shared core helper).

Classification batch-predict goes through ``BatchPredictionBlock``; the other
tasks reuse the task-agnostic ``core.batch_predict`` helper, building the model
from the task's factory + the run's checkpoint (``pretrained=False`` so it never
triggers an ImageNet download) and writing one CSV row per image: continuous
targets, anomaly score + decision, or a mask path + per-class pixel fractions.
Mirrors ``torch_onnx_export`` (per-task function, shared core).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode

from visionforge.core.anomaly_trainer import score_images
from visionforge.core.batch_predict import (
    BatchPredictionSummary,
    collect_image_paths,
    predict_folder_to_csv,
)
from visionforge.core.data import _build_transforms, _make_preprocessing_transform
from visionforge.models.anomaly_factory import AnomalyModelFactory
from visionforge.models.regression_factory import RegressionModelFactory
from visionforge.models.segmentation_factory import (
    SegmentationModelFactory,
    segmentation_logits,
)
from visionforge.utils.anomaly_config import AnomalyConfig
from visionforge.utils.config import TransformConfig
from visionforge.utils.cuda import check_cuda
from visionforge.utils.messages import tr
from visionforge.utils.regression_config import RegressionConfig
from visionforge.utils.segmentation_config import SegmentationConfig


def _inference_transform(tc: TransformConfig) -> T.Compose:
    """Resize + centre-crop + normalise — no augmentation for inference."""
    return T.Compose(
        [
            T.Resize(tc.image_size),
            T.CenterCrop(tc.image_size),
            T.ToTensor(),
            T.Normalize(mean=tc.normalize_mean, std=tc.normalize_std),
        ]
    )


def batch_predict_regression_run(
    *,
    run_name: str,
    data: dict[str, Any],
    input_dir: Path,
    output_csv: Path,
    recursive: bool,
) -> BatchPredictionSummary:
    """Run a regression checkpoint over a folder, writing target predictions to CSV.

    The CSV columns are ``filename`` followed by the run's ``target_columns``.
    """
    config = RegressionConfig.model_validate(data["config"])
    checkpoint = data.get("artifacts", {}).get("model")
    if not checkpoint:
        raise FileNotFoundError(
            f"Run '{run_name}' has no checkpoint recorded in artifacts.model."
        )

    model_cfg = config.model.model_copy(
        update={"pretrained": False, "weights_path": None}
    )
    model: nn.Module = RegressionModelFactory.create(model_cfg)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # type: ignore[arg-type]
    model.eval()

    device = torch.device("cuda" if check_cuda().available else "cpu")
    model.to(device)

    targets = config.data.target_columns

    def infer(tensor: torch.Tensor, _path: Path) -> dict[str, Any]:
        values = model(tensor).squeeze(0).tolist()
        if isinstance(values, float):  # single-target → scalar after squeeze
            values = [values]
        return {col: f"{val:.6f}" for col, val in zip(targets, values, strict=True)}

    return predict_folder_to_csv(
        input_dir=input_dir,
        output_csv=output_csv,
        transform=_inference_transform(config.data.transforms),
        infer=infer,
        fieldnames=["filename", *targets],
        device=device,
        recursive=recursive,
    )


def _anomaly_threshold(data: dict[str, Any]) -> float:
    """Decision threshold from the run's metrics (test value, then fit value)."""
    metrics = data.get("metrics", {})
    for key in ("test_threshold", "threshold"):
        value = metrics.get(key)
        if value is not None:
            return float(value)
    return 0.0


def batch_predict_anomaly_run(
    *,
    run_name: str,
    data: dict[str, Any],
    input_dir: Path,
    output_csv: Path,
    recursive: bool,
) -> BatchPredictionSummary:
    """Score a folder with an anomaly checkpoint, writing score + decision to CSV.

    Columns are ``filename,anomaly_score,is_anomaly``; ``is_anomaly`` applies the
    run's stored decision threshold. The eval transform mirrors the data module so
    scores share the threshold's basis. PatchCore reloads into a fresh instance via
    its ``_load_from_state_dict`` buffer-resize hook.
    """
    config = AnomalyConfig.model_validate(data["config"])
    checkpoint = data.get("artifacts", {}).get("model")
    if not checkpoint:
        raise FileNotFoundError(
            f"Run '{run_name}' has no checkpoint recorded in artifacts.model."
        )

    model_cfg = config.model.model_copy(update={"pretrained": False})
    model: nn.Module = AnomalyModelFactory.create(model_cfg)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # type: ignore[arg-type]
    model.eval()

    device = torch.device("cuda" if check_cuda().available else "cpu")
    model.to(device)

    threshold = _anomaly_threshold(data)
    # Match the data module's eval transform (image_size lives on data, not transforms).
    tc = config.data.transforms.model_copy(
        update={"image_size": config.data.image_size}
    )
    transform = _build_transforms(
        tc, is_train=False, preprocessing=config.data.preprocessing
    )

    def infer(tensor: torch.Tensor, _path: Path) -> dict[str, Any]:
        score = float(score_images(model, tensor).squeeze(0).item())
        return {
            "anomaly_score": f"{score:.6f}",
            "is_anomaly": str(int(score >= threshold)),
        }

    return predict_folder_to_csv(
        input_dir=input_dir,
        output_csv=output_csv,
        transform=transform,
        infer=infer,
        fieldnames=["filename", "anomaly_score", "is_anomaly"],
        device=device,
        recursive=recursive,
    )


def _mask_path(masks_dir: Path, input_dir: Path, image: Path) -> Path:
    """Where an image's mask goes: its folder mirrored, its stem, ``.png``."""
    return masks_dir / image.relative_to(input_dir).with_suffix(".png")


def _refuse_mask_clashes(input_dir: Path, masks_dir: Path, *, recursive: bool) -> None:
    """Refuse a folder where two images would write the same mask file.

    Masks pair with their image by stem, as the segmentation dataset reads
    them, so ``a.jpg`` and ``a.png`` side by side would overwrite each other.

    Raises:
        ValueError: naming both images, before any file is written.
    """
    seen: dict[Path, Path] = {}
    for image in collect_image_paths(input_dir, recursive=recursive):
        mask = _mask_path(masks_dir, input_dir, image)
        first = seen.setdefault(mask, image)
        if first != image:
            raise ValueError(
                tr(
                    "testrun.batch_mask_clash",
                    first=first.relative_to(input_dir).as_posix(),
                    second=image.relative_to(input_dir).as_posix(),
                    mask=mask.name,
                )
            )


def _save_index_mask(
    ids: torch.Tensor, size: tuple[int, int], num_classes: int, path: Path
) -> np.ndarray:
    """Resize predicted class ids to the source ``(width, height)`` and save a PNG.

    Nearest-neighbour keeps every value a class id. Up to 256 classes the PNG
    is 8-bit (mode ``L``), past that 16-bit, so a class id never wraps.
    """
    width, height = size
    resized = F.interpolate(
        ids[None, None].float(), size=(height, width), mode="nearest-exact"
    )[0, 0]
    dtype = np.uint8 if num_classes <= 256 else np.uint16
    array = resized.to(torch.int64).cpu().numpy().astype(dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return array


def _class_fractions(ids: np.ndarray, num_classes: int) -> dict[str, str]:
    """Share of the mask's pixels predicted as each class, one column per class."""
    counts = np.bincount(ids.ravel(), minlength=num_classes)
    return {
        f"fraction_{cls}": f"{count / ids.size:.6f}" for cls, count in enumerate(counts)
    }


def batch_predict_segmentation_run(
    *,
    run_name: str,
    data: dict[str, Any],
    input_dir: Path,
    output_csv: Path,
    recursive: bool,
) -> BatchPredictionSummary:
    """Segment a folder with a segmentation checkpoint: index masks + one CSV row each.

    Masks go to ``<output_csv stem>_masks/`` beside the CSV, mirroring the
    input folders, one single-channel PNG of class ids per image at the
    image's own size. Columns are ``filename,mask_path,fraction_0..K-1``. The
    image goes through the data module's eval path (preprocessing, square
    resize to ``data.image_size``, normalisation).
    """
    config = SegmentationConfig.model_validate(data["config"])
    checkpoint = data.get("artifacts", {}).get("model")
    if not checkpoint:
        raise FileNotFoundError(
            f"Run '{run_name}' has no checkpoint recorded in artifacts.model."
        )

    masks_dir = output_csv.with_name(f"{output_csv.stem}_masks")
    _refuse_mask_clashes(input_dir, masks_dir, recursive=recursive)

    model_cfg = config.model.model_copy(
        update={"pretrained": False, "weights_path": None}
    )
    model: nn.Module = SegmentationModelFactory.create(model_cfg)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # type: ignore[arg-type]
    model.eval()

    device = torch.device("cuda" if check_cuda().available else "cpu")
    model.to(device)

    num_classes = config.model.num_classes
    side = config.data.image_size
    transform = T.Compose(
        [
            _make_preprocessing_transform(config.data.preprocessing),
            T.Resize([side, side], interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(
                mean=config.data.transforms.normalize_mean,
                std=config.data.transforms.normalize_std,
            ),
        ]
    )

    def infer(tensor: torch.Tensor, path: Path) -> dict[str, Any]:
        ids = segmentation_logits(model(tensor)).argmax(dim=1)[0]
        with Image.open(path) as source:
            size = source.size
        mask_path = _mask_path(masks_dir, input_dir, path)
        mask = _save_index_mask(ids, size, num_classes, mask_path)
        return {"mask_path": str(mask_path), **_class_fractions(mask, num_classes)}

    return predict_folder_to_csv(
        input_dir=input_dir,
        output_csv=output_csv,
        transform=transform,
        infer=infer,
        fieldnames=[
            "filename",
            "mask_path",
            *(f"fraction_{cls}" for cls in range(num_classes)),
        ],
        device=device,
        recursive=recursive,
    )


__all__ = [
    "batch_predict_anomaly_run",
    "batch_predict_regression_run",
    "batch_predict_segmentation_run",
]
