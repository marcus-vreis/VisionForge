"""ONNX export for detection runs (Ultralytics-native).

The detection analogue of ``ExportONNXBlock`` (classification). Ultralytics ships
its own ONNX exporter (``YOLO(...).export(format="onnx")``), so we drive that for
the primary backend. The torchvision detection export path is intentionally not
supported yet (its ONNX tracing needs model-specific handling); it raises a clear
error so the GUI can keep the action hidden for those runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visionforge.core.run_record_file import update_run_record
from visionforge.gui.api.schemas import ExportOnnxRequest, ExportOnnxResponse
from visionforge.utils.doctor import ultralytics_missing_message
from visionforge.utils.messages import tr


def export_detection_run(
    run_dir: Path, req: ExportOnnxRequest, data: dict[str, Any]
) -> ExportOnnxResponse:
    """Export a detection run's checkpoint to ONNX.

    Raises:
        FileNotFoundError: if the run has no usable checkpoint.
        ValueError: for the (unsupported) torchvision backend.
        RuntimeError: if ultralytics is missing (a damaged install).
    """
    config: dict[str, Any] = data.get("config", {})
    backend = (config.get("model") or {}).get("backend", "ultralytics")

    checkpoint = data.get("artifacts", {}).get("model")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(
            tr("testrun.no_checkpoint", run=run_dir.name, model=repr(checkpoint))
        )

    if backend != "ultralytics":
        raise ValueError(tr("export.torchvision_detection"))

    from visionforge.core import detection_trainer

    if detection_trainer.YOLO is None:
        raise RuntimeError(ultralytics_missing_message())

    model = detection_trainer.YOLO(str(checkpoint))
    # simplify=False: the ultralytics default (True) runs check_requirements(install=True)
    # for onnxslim, which pip-installs into the user's venv.
    exported = Path(
        model.export(
            format="onnx",
            opset=req.opset_version,
            dynamic=req.dynamic_axes,
            simplify=False,
        )
    )

    # Honour an explicit output path by moving the Ultralytics output there.
    if req.output_onnx:
        target = Path(req.output_onnx)
        target.parent.mkdir(parents=True, exist_ok=True)
        if exported.resolve() != target.resolve():
            exported.replace(target)
        exported = target

    # Record the exported artifact on the run so it shows up next time. The record
    # is read again: the export takes a while, and `data` dates from before it.
    def add_onnx(record: dict[str, Any]) -> None:
        record.setdefault("artifacts", {})["onnx"] = str(exported.resolve())

    update_run_record(run_dir / "run.json", add_onnx)

    size = exported.stat().st_size if exported.is_file() else 0
    return ExportOnnxResponse(
        output_onnx=str(exported.resolve()),
        file_size_bytes=size,
        validation=None,
        benchmark=None,
    )


__all__ = ["export_detection_run"]
