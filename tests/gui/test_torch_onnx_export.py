from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from visionforge.core.anomaly_trainer import score_images
from visionforge.gui.api.evaluation_routes import _execute_onnx_export
from visionforge.gui.api.schemas import ExportOnnxRequest
from visionforge.gui.api.torch_onnx_export import (
    export_anomaly_run,
    export_regression_run,
    export_segmentation_run,
)
from visionforge.models.anomaly_factory import ConvAutoencoder, PatchCore
from visionforge.models.regression_factory import RegressionModelFactory
from visionforge.models.segmentation_factory import SegmentationModelFactory
from visionforge.utils.messages import tr
from visionforge.utils.regression_config import RegressionModelConfig
from visionforge.utils.segmentation_config import SegmentationModelConfig


def _write_run(run_dir: Path, config: dict, model: torch.nn.Module) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best.pt"
    torch.save(model.state_dict(), ckpt)
    data = {"config": config, "artifacts": {"model": str(ckpt)}}
    (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def test_regression_export_creates_validated_onnx(tmp_path: Path) -> None:
    model = RegressionModelFactory.create(
        RegressionModelConfig(name="resnet18", num_targets=1, pretrained=False)
    )
    config = {
        "name": "reg",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {
            "base_dir": str(tmp_path),
            "target_columns": ["t"],
            "transforms": {"image_size": 64},
        },
        "training": {"epochs": 1, "batch_size": 8, "learning_rate": 0.001},
        "output": {"models_dir": str(tmp_path / "models")},
    }
    run_dir = tmp_path / "reg_run"
    data = _write_run(run_dir, config, model)

    resp = export_regression_run(run_dir, ExportOnnxRequest(benchmark=False), data)
    assert Path(resp.output_onnx).exists()
    assert resp.file_size_bytes > 0
    assert resp.validation is not None
    assert resp.validation["passed"] is True


def test_segmentation_export_handles_dict_output(tmp_path: Path) -> None:
    model = SegmentationModelFactory.create(
        SegmentationModelConfig(name="unet", num_classes=2, pretrained=False)
    )
    config = {
        "name": "seg",
        "task": "segmentation",
        "model": {"name": "unet", "num_classes": 2, "pretrained": False},
        "data": {"base_dir": str(tmp_path), "image_size": 64},
        "training": {"epochs": 1, "batch_size": 4, "learning_rate": 0.001},
        "output": {"models_dir": str(tmp_path / "models")},
    }
    run_dir = tmp_path / "seg_run"
    data = _write_run(run_dir, config, model)

    resp = export_segmentation_run(run_dir, ExportOnnxRequest(benchmark=False), data)
    assert Path(resp.output_onnx).exists()
    assert resp.file_size_bytes > 0
    assert resp.validation is not None
    assert resp.validation["passed"] is True


def _regression_run(tmp_path: Path) -> tuple[Path, dict]:
    model = RegressionModelFactory.create(
        RegressionModelConfig(name="resnet18", num_targets=1, pretrained=False)
    )
    config = {
        "name": "reg",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {
            "base_dir": str(tmp_path),
            "target_columns": ["t"],
            "transforms": {"image_size": 64},
        },
        "training": {"epochs": 1, "batch_size": 8, "learning_rate": 0.001},
        "output": {"models_dir": str(tmp_path / "models")},
    }
    run_dir = tmp_path / "reg_run"
    return run_dir, _write_run(run_dir, config, model)


def test_export_request_provider_reaches_the_benchmark(tmp_path: Path) -> None:
    run_dir, data = _regression_run(tmp_path)
    req = ExportOnnxRequest(validate=False, benchmark_runs=5)
    assert req.benchmark_provider == "CPUExecutionProvider"

    resp = export_regression_run(run_dir, req, data)

    assert resp.benchmark is not None
    assert resp.benchmark["provider_requested"] == "CPUExecutionProvider"
    assert resp.benchmark["providers_used"] == ["CPUExecutionProvider"]


def test_export_request_with_unavailable_provider_is_refused(tmp_path: Path) -> None:
    run_dir, data = _regression_run(tmp_path)
    req = ExportOnnxRequest(validate=False, benchmark_provider="NopeExecutionProvider")

    with pytest.raises(ValueError, match="NopeExecutionProvider"):
        export_regression_run(run_dir, req, data)


def _anomaly_config(tmp_path: Path, model: dict) -> dict:
    return {
        "name": "anom",
        "task": "anomaly",
        "model": model,
        "data": {"base_dir": str(tmp_path), "image_size": 64},
        "training": {"epochs": 1, "batch_size": 4},
        "output": {"models_dir": str(tmp_path / "models")},
    }


def _onnx_scores(onnx_path: str, x: torch.Tensor) -> np.ndarray:
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out: np.ndarray = session.run(None, {"input": x.numpy()})[0]
    return out


def test_anomaly_run_routes_to_its_own_export(tmp_path: Path) -> None:
    # Anomaly used to fall into the classification branch, whose ExperimentConfig
    # rejects task="anomaly" before any export happens.
    torch.manual_seed(0)
    model = ConvAutoencoder(latent_dim=8)
    config = _anomaly_config(tmp_path, {"name": "autoencoder", "latent_dim": 8})
    run_dir = tmp_path / "ae_run"
    _write_run(run_dir, config, model)

    resp = _execute_onnx_export(run_dir, ExportOnnxRequest(benchmark=False))

    assert Path(resp.output_onnx).exists()
    assert resp.validation is not None
    assert resp.validation["passed"] is True


def test_autoencoder_onnx_outputs_the_reconstruction_score(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = ConvAutoencoder(latent_dim=8)
    config = _anomaly_config(tmp_path, {"name": "autoencoder", "latent_dim": 8})
    run_dir = tmp_path / "ae_run"
    data = _write_run(run_dir, config, model)

    resp = export_anomaly_run(run_dir, ExportOnnxRequest(benchmark=False), data)

    # A batch of 3 random images, not the all-zeros dummy the export validates on.
    x = torch.randn(3, 3, 64, 64)
    model.eval()
    with torch.no_grad():
        expected = score_images(model, x).numpy()
    got = _onnx_scores(resp.output_onnx, x)
    assert got.shape == (3,)
    np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)


def _fitted_patchcore() -> PatchCore:
    torch.manual_seed(0)
    model = PatchCore(backbone="resnet18", pretrained=False, coreset_ratio=0.1)
    model.eval()
    with torch.no_grad():
        feats = model.extract(torch.randn(2, 3, 64, 64))
    model.fit(feats.reshape(-1, model.feature_dim))
    return model


def test_patchcore_onnx_matches_memory_bank_score(tmp_path: Path) -> None:
    model = _fitted_patchcore()
    config = _anomaly_config(
        tmp_path,
        {
            "name": "patchcore",
            "backbone": "resnet18",
            "coreset_ratio": 0.1,
            "pretrained": False,
        },
    )
    run_dir = tmp_path / "pc_run"
    data = _write_run(run_dir, config, model)

    resp = export_anomaly_run(run_dir, ExportOnnxRequest(benchmark=False), data)

    assert resp.validation is not None
    assert resp.validation["passed"] is True
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = model.score(x).numpy()
    got = _onnx_scores(resp.output_onnx, x)
    assert got.shape == (2,)
    np.testing.assert_allclose(got, expected, atol=1e-3, rtol=1e-4)


def test_unfitted_patchcore_is_refused_before_export(tmp_path: Path) -> None:
    model = PatchCore(backbone="resnet18", pretrained=False)
    config = _anomaly_config(
        tmp_path,
        {"name": "patchcore", "backbone": "resnet18", "pretrained": False},
    )
    run_dir = tmp_path / "pc_empty"
    data = _write_run(run_dir, config, model)

    with pytest.raises(ValueError) as excinfo:
        export_anomaly_run(run_dir, ExportOnnxRequest(benchmark=False), data)

    assert str(excinfo.value) == tr("export.anomaly_unfitted", run="pc_empty")
    assert not (run_dir / "best_model.onnx").exists()
