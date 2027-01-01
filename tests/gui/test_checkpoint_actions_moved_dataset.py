"""Batch prediction and ONNX export need the checkpoint, not what training read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import nn

from visionforge.gui.api.evaluation_routes import (
    _execute_batch_predict,
    _execute_onnx_export,
)
from visionforge.gui.api.schemas import BatchPredictRequest, ExportOnnxRequest
from visionforge.models.anomaly_factory import AnomalyModelFactory
from visionforge.models.factory import ModelFactory
from visionforge.models.regression_factory import RegressionModelFactory
from visionforge.models.segmentation_factory import SegmentationModelFactory
from visionforge.utils.anomaly_config import AnomalyModelConfig
from visionforge.utils.config import ModelConfig
from visionforge.utils.regression_config import RegressionModelConfig
from visionforge.utils.segmentation_config import SegmentationModelConfig

# Task -> its factory, its model schema and the smallest model of it.
_MODELS: dict[str, tuple[Any, Any, dict[str, Any]]] = {
    "multiclass": (ModelFactory, ModelConfig, {"name": "resnet18", "num_classes": 2}),
    "regression": (
        RegressionModelFactory,
        RegressionModelConfig,
        {"name": "resnet18", "num_targets": 1},
    ),
    "segmentation": (
        SegmentationModelFactory,
        SegmentationModelConfig,
        {"name": "unet", "num_classes": 2},
    ),
    "anomaly": (AnomalyModelFactory, AnomalyModelConfig, {"name": "autoencoder"}),
}


def _model(task: str) -> tuple[dict[str, Any], nn.Module]:
    factory, schema, fields = _MODELS[task]
    config = {**fields, "pretrained": False}
    return config, factory.create(schema.model_validate(config))


def _run(tmp: Path, task: str, gone: str) -> Path:
    run_dir = tmp / "run"
    run_dir.mkdir()
    model_config, model = _model(task)
    torch.save(model.state_dict(), run_dir / "best_model.pth")
    base_dir = tmp
    if gone == "weights_path":
        model_config["weights_path"] = str(tmp / "deleted.pth")
    else:
        base_dir = tmp / "renamed_dataset"
    data: dict[str, Any] = {"base_dir": str(base_dir), "transforms": {"image_size": 32}}
    if task in ("segmentation", "anomaly"):
        data["image_size"] = 32
    record = {
        # pretrained as most runs record it: the action must not download for it.
        "config": {
            "name": "e",
            "task": task,
            "model": {**model_config, "pretrained": True},
            "data": data,
        },
        "artifacts": {"model": str(run_dir / "best_model.pth")},
    }
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


@pytest.fixture(autouse=True)
def _no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("pretrained weights were asked for")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", refuse)
    monkeypatch.setattr("torchvision.models._api.load_state_dict_from_url", refuse)


CASES = [
    ("multiclass", "base_dir"),
    ("multiclass", "weights_path"),
    ("regression", "base_dir"),
    ("regression", "weights_path"),
    ("segmentation", "base_dir"),
    ("segmentation", "weights_path"),
    ("anomaly", "base_dir"),
]


@pytest.mark.parametrize(("task", "gone"), CASES)
def test_batch_prediction_runs(tmp_path: Path, task: str, gone: str) -> None:
    run_dir = _run(tmp_path, task, gone)
    folder = tmp_path / "s"
    folder.mkdir()
    Image.new("RGB", (40, 40)).save(folder / "a.png")
    resp = _execute_batch_predict(run_dir, BatchPredictRequest(input_dir=str(folder)))
    assert (resp.total_processed, resp.failed_count) == (1, 0)


@pytest.mark.parametrize(("task", "gone"), CASES)
def test_onnx_export_runs(tmp_path: Path, task: str, gone: str) -> None:
    run_dir = _run(tmp_path, task, gone)
    before = (run_dir / "run.json").read_bytes()
    resp = _execute_onnx_export(run_dir, ExportOnnxRequest(benchmark=False))
    assert resp.validation is not None
    assert resp.validation["passed"]
    # The record still says what the run trained with.
    assert (run_dir / "run.json").read_bytes() == before
