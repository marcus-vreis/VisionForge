from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import onnxruntime as ort
import pytest
import torch
from torch import nn

from visionforge.core.onnx_export import export_to_onnx
from visionforge.utils.messages import using_lang

CPU = "CPUExecutionProvider"
AZURE = "AzureExecutionProvider"


class _Tiny(nn.Module):
    """Linear head on a 32x32 input, small enough to export in milliseconds."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc(x.flatten(1)))


def _export(tmp_path: Path, **kwargs: object) -> dict:
    return export_to_onnx(
        _Tiny(),
        32,
        tmp_path / "m.onnx",
        validate=False,
        benchmark_runs=5,
        **kwargs,  # type: ignore[arg-type]
    )


def test_benchmark_defaults_to_cpu_and_records_providers(tmp_path: Path) -> None:
    bench = _export(tmp_path)["benchmark"]
    assert bench["provider_requested"] == CPU
    assert bench["providers_used"] == [CPU]
    saved = json.loads((tmp_path / "onnx_benchmark.json").read_text("utf-8"))
    assert saved["provider_requested"] == CPU
    assert saved["providers_used"] == [CPU]


def test_unavailable_provider_is_refused_before_exporting(tmp_path: Path) -> None:
    assert "NopeExecutionProvider" not in ort.get_available_providers()
    with pytest.raises(ValueError, match="NopeExecutionProvider") as exc:
        _export(tmp_path, benchmark_provider="NopeExecutionProvider")
    assert CPU in str(exc.value)
    assert not (tmp_path / "m.onnx").exists()


@pytest.mark.skipif(
    AZURE not in ort.get_available_providers(),
    reason="needs an onnxruntime build that lists AzureExecutionProvider",
)
def test_providers_used_comes_from_the_session_not_the_request(
    tmp_path: Path,
) -> None:
    """ORT appends CPU as fallback, so requested and effective providers differ."""
    bench = _export(tmp_path, benchmark_provider=AZURE)["benchmark"]
    assert bench["provider_requested"] == AZURE
    assert bench["providers_used"] == [AZURE, CPU]
    saved = json.loads((tmp_path / "onnx_benchmark.json").read_text("utf-8"))
    assert saved["provider_requested"] == AZURE
    assert saved["providers_used"] == [AZURE, CPU]


@pytest.mark.parametrize(
    ("lang", "fragment"),
    [("pt", "não está disponível"), ("en", "is not available")],
)
def test_unavailable_provider_message_is_localized(
    tmp_path: Path, lang: str, fragment: str
) -> None:
    with using_lang(lang), pytest.raises(ValueError, match=fragment):  # type: ignore[arg-type]
        _export(tmp_path, benchmark_provider="NopeExecutionProvider")


def test_provider_is_ignored_when_benchmark_is_off(tmp_path: Path) -> None:
    report = export_to_onnx(
        _Tiny(),
        32,
        tmp_path / "m.onnx",
        validate=True,
        benchmark=False,
        benchmark_provider="NopeExecutionProvider",
    )
    assert report["benchmark"] is None
    assert report["validation"]["passed"] is True
