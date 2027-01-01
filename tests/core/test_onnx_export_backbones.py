"""ONNX export of the built-in backbones the exporter stumbled on."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from torch import nn

from visionforge.core.onnx_export import export_to_onnx
from visionforge.models.factory import ModelFactory
from visionforge.utils.config import ModelConfig


def _assert_same_outputs(model: nn.Module, onnx_path: Path, size: int) -> None:
    """A random batch of 3, so neither the batch axis nor a zero input hides a gap."""
    batch = torch.randn(3, 3, size, size)
    with torch.no_grad():
        expected = model(batch).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": batch.numpy()})[0]
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize(
    ("name", "image_size"), [("vit_b_16", 224), ("vgg16", 48), ("alexnet", 128)]
)
def test_the_backbone_exports_with_the_same_outputs(
    tmp_path: Path, name: str, image_size: int
) -> None:
    torch.manual_seed(0)
    config = ModelConfig.model_validate(
        {"name": name, "num_classes": 2, "pretrained": False}
    )
    model = ModelFactory.create(config).eval()
    fastpath = torch.backends.mha.get_fastpath_enabled()

    report = export_to_onnx(model, image_size, tmp_path / "m.onnx", benchmark=False)

    assert report["validation"]["passed"]
    assert torch.backends.mha.get_fastpath_enabled() == fastpath
    _assert_same_outputs(model, tmp_path / "m.onnx", image_size)


@pytest.mark.parametrize("output_size", [5, (3, 4), (None, 3), (7, 2)])
def test_a_pool_that_does_not_divide_its_input_exports(
    tmp_path: Path, output_size: int | tuple[int | None, int]
) -> None:
    pool = nn.AdaptiveAvgPool2d(output_size)  # type: ignore[arg-type]
    model = nn.Sequential(nn.Conv2d(3, 2, 3, padding=1), pool, nn.Flatten())

    export_to_onnx(model, 16, tmp_path / "m.onnx", benchmark=False)

    assert "forward" not in vars(pool)  # the model comes back as it was
    _assert_same_outputs(model, tmp_path / "m.onnx", 16)


def test_a_failed_export_leaves_the_model_as_it_was(tmp_path: Path) -> None:
    pool = nn.AdaptiveAvgPool2d(5)
    model = nn.Sequential(pool, nn.Linear(7, 2))  # the pool gives 5, not 7
    fastpath = torch.backends.mha.get_fastpath_enabled()
    with pytest.raises(RuntimeError):
        export_to_onnx(model, 16, tmp_path / "m.onnx", benchmark=False)
    assert "forward" not in vars(pool)
    assert torch.backends.mha.get_fastpath_enabled() == fastpath
