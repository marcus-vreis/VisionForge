"""Per-model test for detection runs: evaluate a saved checkpoint on a new set.

The detection analogue of ``evaluation_routes._execute_run_test``
(classification): it loads the run's best checkpoint, runs it over a new YOLO
dataset, computes mAP@0.5, and appends the result to ``run.json``'s ``tests[]``
(ADR-013 test-history contract).

Backend split mirrors the trainer (ADR-033/034): the torchvision path rebuilds
the detector + DataLoader and reuses ``detection_metrics`` (CPU, dependency-light);
the Ultralytics path drives ``YOLO(...).val`` (patchable module global, like the
trainer) and reads mAP off its results.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from visionforge.core.materialized_dataset import materialize_dataset
from visionforge.core.run_record_file import append_run_tests
from visionforge.gui.api.schemas import RunTestRequest, RunTestResponse
from visionforge.utils.detection_config import DetectionConfig
from visionforge.utils.doctor import ultralytics_missing_message
from visionforge.utils.messages import tr

# Preferred evaluation split order: a held-out split first, train last.
_EVAL_SPLITS = ("val", "test", "train")


def evaluate_detection_run(
    run_dir: Path, req: RunTestRequest, data: dict[str, Any]
) -> RunTestResponse:
    """Evaluate a detection run's checkpoint on ``req.data_dir`` and record mAP.

    Raises:
        FileNotFoundError: if the run has no usable checkpoint on disk.
        ValueError: if the new dataset has no resolvable YOLO split.
    """
    config = _config_for_new_dataset(data["config"], req.data_dir)

    checkpoint = data.get("artifacts", {}).get("model")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(
            tr("testrun.no_checkpoint", run=run_dir.name, model=repr(checkpoint))
        )

    steps = [step.model_dump() for step in config.data.preprocessing.steps]
    if steps:
        # Before the copy: an empty path is the current folder, whatever it holds.
        _evaluation_split(Path(req.data_dir))

    # The filters of the training apply here too, through the same kind of copy
    # (ADR-084). It lives in the models folder the run is in, which may not be the
    # one its config names (an imported run).
    with materialize_dataset(
        Path(req.data_dir),
        steps,
        cache_root=run_dir.parent.parent / "_filtered",
        image_format=config.data.preprocessed_format,
    ) as prepared:
        images_root = prepared.path if prepared.filtered else None
        if config.model.backend == "torchvision":
            metrics = _evaluate_torchvision(config, Path(checkpoint), req, images_root)
        else:
            metrics = _evaluate_ultralytics(
                config, Path(checkpoint), run_dir, images_root
            )

    timestamp = datetime.now()
    test_id = f"test_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}"
    label = req.label or Path(req.data_dir).name or "test"
    base_dir_str = str(Path(req.data_dir).resolve())
    record: dict[str, Any] = {
        "test_id": test_id,
        "label": label,
        "base_dir": base_dir_str,
        "timestamp": timestamp.isoformat(),
        "metrics": metrics,
        "artifacts": {},
    }
    append_run_tests(run_dir / "run.json", [record])

    return RunTestResponse(
        test_id=test_id,
        run_id=run_dir.name,
        label=label,
        base_dir=base_dir_str,
        timestamp=timestamp,
        metrics=metrics,
        artifacts={},
    )


def _config_for_new_dataset(
    config_dict: dict[str, Any], base_dir: str
) -> DetectionConfig:
    """Clone the run's config but pointed at the new dataset root."""
    cloned = dict(config_dict)
    cloned["data"] = {
        **(config_dict.get("data") or {}),
        "base_dir": base_dir,
        "data_yaml": None,  # force base_dir resolution against the new set
    }
    return DetectionConfig.model_validate(cloned)


def _evaluation_split(base: Path) -> tuple[Path, Path]:
    """The ``(images, labels)`` folders of the split a test reads.

    Raises:
        ValueError: if ``base`` has no YOLO split.
    """
    from visionforge.core.detection_data import resolve_yolo_split

    for split in _EVAL_SPLITS:
        resolved = resolve_yolo_split(base, split)
        if resolved is not None:
            return resolved
    raise ValueError(
        f"Nenhum split YOLO encontrado em '{base}' "
        f"(esperado 'images/<split>' ou '<split>/images')."
    )


def _evaluate_torchvision(
    config: DetectionConfig,
    checkpoint: Path,
    req: RunTestRequest,
    images_root: Path | None,
) -> dict[str, Any]:
    """Rebuild the detector, load the checkpoint, and compute mAP@0.5 (CPU).

    ``images_root`` is the filtered copy of ``req.data_dir``, if there is one.
    """
    import torch
    from torch.utils.data import DataLoader

    from visionforge.core.detection_dataset import DetectionDataset, detection_collate
    from visionforge.core.detection_metrics import mean_average_precision_50
    from visionforge.models.detection_factory import (
        build_torchvision_detector,
        freeze_like_pretrained,
    )

    base = Path(req.data_dir)
    images_dir, labels_dir = _evaluation_split(base)
    if images_root is not None:
        images_dir = images_root / images_dir.relative_to(base)
        labels_dir = images_root / labels_dir.relative_to(base)
    loader = DataLoader(
        DetectionDataset(images_dir, labels_dir),
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate,
    )

    model = build_torchvision_detector(
        config.model.name, config.model.num_classes, pretrained=False
    )
    # The checkpoint does not say which BatchNorm trained it, and loads in either.
    if config.model.pretrained:
        freeze_like_pretrained(model, config.model.name)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    preds: list[dict[str, torch.Tensor]] = []
    gts: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for images, targets in loader:
            for out in model(list(images)):
                preds.append({k: v.detach().cpu() for k, v in out.items()})
            for t in targets:
                gts.append({"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()})

    from visionforge.core.metric_ci import bootstrap_detection_cis

    result: dict[str, Any] = {"map50": mean_average_precision_50(preds, gts).map50}
    # mAP is a property of the whole set, so the interval costs one recomputation
    # per resample rather than a cheap accumulation (ADR-087).
    cis = bootstrap_detection_cis(preds, gts)
    if cis:
        result["metric_cis"] = {k: v.to_dict() for k, v in cis.items()}
    return result


def _evaluate_ultralytics(
    config: DetectionConfig,
    checkpoint: Path,
    run_dir: Path,
    images_root: Path | None,
) -> dict[str, Any]:
    """Drive ``YOLO(checkpoint).val`` over a synthesized data.yaml and read mAP."""
    from visionforge.core import detection_trainer
    from visionforge.core.detection_data import DetectionDataModule

    if detection_trainer.YOLO is None:
        raise RuntimeError(ultralytics_missing_message())

    data_yaml = DetectionDataModule(config).resolve_data_yaml(
        out_dir=run_dir / "tests", images_root=images_root
    )
    model = detection_trainer.YOLO(str(checkpoint))
    # Without project/name Ultralytics writes runs/detect/val[-N] under the
    # process cwd, scattering folders outside the run. Absolute and pinned to the
    # run's tests folder for the same reason as training (ADR-079).
    results = model.val(
        data=str(data_yaml),
        verbose=False,
        project=str((run_dir / "tests").resolve()),
        name="val",
        exist_ok=True,
        # Ultralytics' own defaults are 16 images and 8 processes, whatever the run
        # asked for.
        batch=config.training.batch_size,
        workers=detection_trainer.resolved_workers(
            config.training.workers, loader_pools=1
        ),
    )
    box = results.box
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }


__all__ = ["evaluate_detection_run"]
