"""Feature extraction over a network that was never trained says so (ADR-101).

The check existed and no trainer called it: the run froze millions of random
weights and its record had nothing to say about the numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from visionforge.blocks.transfer_learning import TransferLearningBlock
from visionforge.core.regression_trainer import RegressionTrainer
from visionforge.core.segmentation_trainer import SegmentationTrainer
from visionforge.core.training_health import frozen_backbone
from visionforge.utils.config import ExperimentConfig
from visionforge.utils.regression_config import RegressionConfig
from visionforge.utils.segmentation_config import SegmentationConfig

CODE = "frozen_random_backbone"


class _Loaders:
    """The same four images for training and validation."""

    def __init__(self, targets: torch.Tensor) -> None:
        self._data = TensorDataset(torch.rand(4, 3, 32, 32), targets)

    def train_loader(self) -> DataLoader[Any]:
        return DataLoader(self._data, batch_size=2)

    val_loader = train_loader


def _raw(tmp_path: Path, model: dict[str, Any], mode: str | None) -> dict[str, Any]:
    (tmp_path / "ds").mkdir(exist_ok=True)
    return {
        "name": "r",
        "model": {"pretrained": False} | model,
        "training": {"batch_size": 2, "epochs": 1},
        "data": {"base_dir": str(tmp_path / "ds")},
        "output": {"models_dir": str(tmp_path / "models")},
        "device": {"kind": "cpu"},
        "transfer_learning": mode and {"mode": mode},
    }


@pytest.mark.parametrize(
    ("mode", "warned"), [("feature_extraction", True), ("fine_tuning", False)]
)
def test_the_classification_run_records_it(
    tmp_path: Path, mode: str, warned: bool
) -> None:
    raw = _raw(tmp_path, {"name": "resnet18", "num_classes": 3}, mode)
    for split in ("train", "val", "test"):
        for i in range(3):
            folder = tmp_path / "ds" / split / f"c{i}"
            folder.mkdir(parents=True)
            for n in range(2):
                Image.new("RGB", (32, 32), (80 * i, 20 * n, 0)).save(
                    folder / f"{n}.png"
                )
    raw["data"] |= {"image_size": 32, "num_workers": 0}
    raw |= {"task": "multiclass", "block": "transfer_learning"}
    block = TransferLearningBlock()
    block.setup(ExperimentConfig.model_validate(raw))

    block.run()

    (record,) = (tmp_path / "models").rglob("run.json")
    warnings = json.loads(record.read_text(encoding="utf-8"))["warnings"]
    assert [w["code"] for w in warnings].count(CODE) == warned
    if warned:  # every weight of the network but its head's
        (message,) = [w["message"] for w in warnings if w["code"] == CODE]
        assert "11.176.512" in message or "11,176,512" in message


@pytest.mark.parametrize("mode", ["feature_extraction", "fine_tuning", None])
def test_the_regression_run_records_it(tmp_path: Path, mode: str | None) -> None:
    raw = _raw(tmp_path, {"name": "resnet18", "num_targets": 1}, mode)
    raw["data"]["target_columns"] = ["t"]
    model = nn.Sequential(nn.Flatten(), nn.Linear(3072, 2), nn.Linear(2, 1))

    result = RegressionTrainer(RegressionConfig.model_validate(raw)).fit(
        model, _Loaders(torch.rand(4, 1))
    )

    codes = [w["code"] for w in result.warnings]
    assert (CODE in codes) == (mode == "feature_extraction")


@pytest.mark.parametrize("mode", ["feature_extraction", "fine_tuning", None])
def test_the_segmentation_run_records_it(tmp_path: Path, mode: str | None) -> None:
    """A U-Net ignores ``pretrained``: there are no weights to start from."""
    raw = _raw(tmp_path, {"name": "unet", "num_classes": 2, "pretrained": True}, mode)
    model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.Conv2d(4, 2, 1))

    result = SegmentationTrainer(SegmentationConfig.model_validate(raw)).fit(
        model, _Loaders(torch.randint(0, 2, (4, 32, 32)))
    )

    codes = [w["code"] for w in result.warnings]
    assert (CODE in codes) == (mode == "feature_extraction")


@pytest.mark.parametrize(
    ("model", "warned"),
    [
        ({"name": "resnet18", "pretrained": True}, False),
        ({"timm_model": "mobilenetv3_small_050", "pretrained": True}, False),
        ({"custom_model": "my_net", "pretrained": True}, True),
        ({"name": "resnet18", "weights_path": "w.pth"}, False),
        ({"custom_model": "my_net", "weights_path": "w.pth"}, False),
    ],
)
def test_what_counts_as_trained_weights(
    tmp_path: Path, model: dict[str, Any], warned: bool
) -> None:
    if "weights_path" in model:
        (tmp_path / "w.pth").touch()
        model = model | {"weights_path": str(tmp_path / "w.pth")}
    raw = _raw(tmp_path, {"num_classes": 3} | model, "feature_extraction")
    config = ExperimentConfig.model_validate(
        raw | {"task": "multiclass", "block": "transfer_learning"}
    )

    assert (frozen_backbone(config, 100) is not None) == warned
    assert frozen_backbone(config, 0) is None
