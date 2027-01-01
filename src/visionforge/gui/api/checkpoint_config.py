"""The stored config of a run, for actions that need only its checkpoint.

Batch prediction and ONNX export rebuild the architecture and load the trained
weights. The dataset folder, the initial weights and the ImageNet ones were read
by the training alone, so their absence must not block either action (ADR-053
settled the same for Grad-CAM).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def without_training_inputs(data: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Copy a run record whose config names nothing that only training read.

    Args:
        data: the run record; it is not changed.
        folder: an existing folder that stands in for ``data.base_dir``, which
            the config schema requires and these actions never open.
    """
    config = data["config"]
    model = {**config.get("model", {}), "pretrained": False}
    model.pop("weights_path", None)
    dataset = {**config.get("data", {}), "base_dir": str(folder)}
    return {**data, "config": {**config, "model": model, "data": dataset}}


__all__ = ["without_training_inputs"]
