"""Export any image model to ONNX, with optional validation + latency benchmark.

Task-agnostic: operates on any ``nn.Module`` taking a ``(1, 3, H, W)`` float
input. Shared by classification (``ExportONNXBlock``) and the standalone-task
export endpoints — each task's factory builds the model; this module only knows
how to trace, validate and time it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from loguru import logger
from torch import nn

from visionforge.utils.messages import tr

DEFAULT_PROVIDER = "CPUExecutionProvider"


def export_to_onnx(
    model: nn.Module,
    image_size: int,
    output_onnx: Path,
    *,
    opset_version: int = 17,
    dynamic_axes: bool = True,
    validate: bool = True,
    benchmark: bool = True,
    benchmark_runs: int = 50,
    tolerance: float = 1e-3,
    benchmark_provider: str = DEFAULT_PROVIDER,
) -> dict[str, Any]:
    """Trace ``model`` to ONNX and return file size + optional validation/benchmark.

    Validation always runs on CPU; ``benchmark_provider`` only selects the
    onnxruntime provider the latency benchmark asks for.

    Raises:
        ValueError: if ``benchmark_provider`` is not available on this machine.
    """
    if benchmark:
        _require_provider(benchmark_provider)
    model.eval()
    output_onnx = Path(output_onnx)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, image_size, image_size)

    _export(model, dummy, output_onnx, opset_version, dynamic_axes)

    validation = _validate(model, dummy, output_onnx, tolerance) if validate else None
    bench = (
        _benchmark(model, image_size, output_onnx, benchmark_runs, benchmark_provider)
        if benchmark
        else None
    )

    file_size = output_onnx.stat().st_size
    logger.info("ONNX export complete: {} ({} bytes)", output_onnx, file_size)
    return {
        "file_size_bytes": file_size,
        "validation": validation,
        "benchmark": bench,
    }


def _require_provider(provider: str) -> None:
    """Refuse a provider this machine's onnxruntime build does not offer."""
    available = ort.get_available_providers()
    if provider not in available:
        raise ValueError(
            tr(
                "export.provider_unavailable",
                provider=provider,
                available=", ".join(available),
            )
        )


def _window_means(size: int, bins: int) -> torch.Tensor:
    """``[bins, size]`` matrix whose row ``i`` averages the pool's window ``i``."""
    weights = torch.zeros(bins, size)
    for i in range(bins):
        start, end = i * size // bins, -(-(i + 1) * size // bins)
        weights[i, start:end] = 1.0 / (end - start)
    return weights


def _adaptive_avg_pool(pool: nn.AdaptiveAvgPool2d, x: torch.Tensor) -> torch.Tensor:
    """The pool's own output, in operations the exporter knows for any size."""
    height, width = int(x.shape[-2]), int(x.shape[-1])
    size = pool.output_size
    rows, cols = size if isinstance(size, tuple) else (size, size)
    rows, cols = rows or height, cols or width
    if height % rows == 0 and width % cols == 0:
        return nn.functional.adaptive_avg_pool2d(x, size)
    # The graph's height and width are fixed, so the windows are constants.
    pooled: torch.Tensor = _window_means(height, rows) @ x
    return pooled @ _window_means(width, cols).T


@contextmanager
def _exportable(model: nn.Module) -> Iterator[None]:
    """Keep the trace off two operators the exporter lacks, then undo it.

    Attention in eval mode takes a fused kernel (``vit_b_16``), and an adaptive
    pool whose output does not divide its input has no ONNX counterpart (VGG and
    AlexNet away from 224 px). Both have an equivalent slower form.
    """
    pools = [m for m in model.modules() if isinstance(m, nn.AdaptiveAvgPool2d)]
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        for pool in pools:
            pool.forward = partial(_adaptive_avg_pool, pool)  # type: ignore[method-assign]
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
        for pool in pools:
            vars(pool).pop("forward", None)


def _export(
    model: nn.Module,
    dummy: torch.Tensor,
    output_onnx: Path,
    opset_version: int,
    dynamic_axes: bool,
) -> None:
    """Write the ONNX file, with an optional dynamic batch axis."""
    axes: dict[str, dict[int, str]] | None = None
    if dynamic_axes:
        axes = {"input": {0: "batch_size"}, "output": {0: "batch_size"}}

    with torch.no_grad(), _exportable(model):
        # dynamo=False forces the legacy TorchScript exporter (stable, no
        # onnxscript dep); args must be a tuple in torch 2.9+.
        torch.onnx.export(
            model,
            (dummy,),
            str(output_onnx),
            opset_version=opset_version,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=axes,
            dynamo=False,
        )


def _validate(
    model: nn.Module, dummy: torch.Tensor, output_onnx: Path, tolerance: float
) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime outputs on the dummy input."""
    with torch.no_grad():
        pt_out: np.ndarray = model(dummy).numpy()

    session = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out: np.ndarray = session.run(None, {input_name: dummy.numpy()})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    passed = bool(np.allclose(pt_out, ort_out, atol=tolerance))
    result: dict[str, Any] = {"passed": passed, "max_abs_diff": max_diff}

    (output_onnx.parent / "onnx_validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    logger.info("ONNX validation: passed={}, max_abs_diff={:.6e}", passed, max_diff)
    return result


def _benchmark(
    model: nn.Module,
    image_size: int,
    output_onnx: Path,
    benchmark_runs: int,
    provider: str = DEFAULT_PROVIDER,
) -> dict[str, Any]:
    """Benchmark onnxruntime vs PyTorch latency on the same dummy input."""
    dummy_np = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    session = ort.InferenceSession(str(output_onnx), providers=[provider])
    input_name = session.get_inputs()[0].name

    warmup = 3
    latencies_ms: list[float] = []
    for i in range(benchmark_runs + warmup):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_np})
        if i >= warmup:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    torch_mean_ms = _benchmark_torch(model, dummy_np, benchmark_runs, warmup)

    arr = np.array(latencies_ms)
    onnx_mean = float(arr.mean())
    result: dict[str, Any] = {
        "mean_ms": onnx_mean,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "torch_mean_ms": torch_mean_ms,
        "speedup": (torch_mean_ms / onnx_mean) if onnx_mean > 0 else 0.0,
        "runs": benchmark_runs,
        # What was asked vs. what the session ended up with (ORT can fall back).
        "provider_requested": provider,
        "providers_used": list(session.get_providers()),
    }
    (output_onnx.parent / "onnx_benchmark.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    logger.info(
        "ONNX benchmark: onnx={:.2f}ms torch={:.2f}ms speedup={:.2f}x",
        result["mean_ms"],
        result["torch_mean_ms"],
        result["speedup"],
    )
    return result


def _benchmark_torch(
    model: nn.Module, dummy_np: np.ndarray, benchmark_runs: int, warmup: int
) -> float:
    """Mean PyTorch inference latency (ms) over ``benchmark_runs`` passes."""
    tensor = torch.from_numpy(dummy_np)
    latencies_ms: list[float] = []
    with torch.no_grad():
        for i in range(benchmark_runs + warmup):
            t0 = time.perf_counter()
            model(tensor)
            if i >= warmup:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.array(latencies_ms).mean())


__all__ = ["export_to_onnx"]
