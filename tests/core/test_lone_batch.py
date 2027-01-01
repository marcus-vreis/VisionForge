"""A last training batch of one image, for models that cannot train on it (ADR-050)."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from visionforge.blocks.regression import RegressionBlock
from visionforge.blocks.segmentation import SegmentationBlock
from visionforge.core import training_loop
from visionforge.core.lone_batch import settle_lone_batch
from visionforge.utils.regression_config import RegressionConfig
from visionforge.utils.segmentation_config import SegmentationConfig


class _PooledNorm(nn.Module):
    """BatchNorm after global pooling, as in DeepLabV3's ASPP: one value a channel."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)
        self.norm = nn.BatchNorm2d(4)
        self.drop = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.conv(x).mean(dim=(2, 3), keepdim=True)
        return cast(torch.Tensor, self.drop(self.norm(pooled)))


class _MapNorm(nn.Module):
    """BatchNorm over whole maps, as in a U-Net: a batch of one trains fine."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)
        self.norm = nn.BatchNorm2d(4)
        self.drop = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.drop(self.norm(self.conv(x))))


def _loader(n: int, batch_size: int, *, drop_last: bool = False) -> DataLoader[Any]:
    data = TensorDataset(torch.randn(n, 3, 8, 8), torch.zeros(n))
    return DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=drop_last)


def _sizes(loader: DataLoader[Any]) -> list[int]:
    return [len(batch[0]) for batch in loader]


def test_the_lone_batch_goes_when_the_model_cannot_train_on_it() -> None:
    loader = _loader(9, 4)
    warning = settle_lone_batch(_PooledNorm(), loader)
    assert _sizes(loader) == [4, 4]
    assert len(loader) == 2
    assert warning is not None and warning.code == "lone_batch_dropped"
    # 9 images in batches of 3 leave no image alone.
    assert "9" in warning.message and "3" in warning.message


def test_a_model_that_trains_on_one_image_keeps_every_batch() -> None:
    loader = _loader(9, 4)
    assert settle_lone_batch(_MapNorm(), loader) is None
    assert _sizes(loader) == [4, 4, 1]


def test_asking_the_model_changes_neither_it_nor_the_random_numbers() -> None:
    models: tuple[nn.Module, ...] = (_PooledNorm(), _MapNorm())
    for model in models:
        before = {k: v.clone() for k, v in model.state_dict().items()}
        model.eval()
        loader = _loader(9, 4)
        python, numpy = random.getstate(), np.random.get_state(legacy=False)
        torch_state = torch.get_rng_state()
        settle_lone_batch(model, loader)
        assert random.getstate() == python
        assert repr(np.random.get_state(legacy=False)) == repr(numpy)
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert not model.training
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key]), key


@pytest.mark.parametrize(("n", "drop_last"), [(8, False), (10, False), (9, True)])
def test_the_model_is_not_asked_when_no_image_is_left_alone(
    n: int, drop_last: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*_: Any) -> None:
        raise AssertionError("the model ran")

    monkeypatch.setattr(_PooledNorm, "forward", never)
    loader = _loader(n, 4, drop_last=drop_last)
    before = len(loader)
    assert settle_lone_batch(_PooledNorm(), loader) is None
    assert len(loader) == before


def test_a_model_that_fails_for_another_reason_is_left_to_fail_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: Any) -> None:
        raise ValueError("wrong shape")

    monkeypatch.setattr(_PooledNorm, "forward", broken)
    loader = _loader(9, 4)
    assert settle_lone_batch(_PooledNorm(), loader) is None
    assert len(loader) == 3


def test_a_loader_it_does_not_know_is_left_alone() -> None:
    batches = [(torch.randn(1, 3, 8, 8), torch.zeros(1))]
    assert settle_lone_batch(_PooledNorm(), batches) is None


@pytest.mark.parametrize(("n", "batch_size"), [(1, 4), (6, 1), (1, 1)])
def test_a_training_of_lone_images_only_is_refused_with_what_to_change(
    n: int, batch_size: int
) -> None:
    expected = "2 imagens de treino" if n == 1 else "batch_size de 2"
    with pytest.raises(ValueError, match=expected):
        settle_lone_batch(_PooledNorm(), _loader(n, batch_size))
    # A model that accepts one image still trains on batches of one.
    assert settle_lone_batch(_MapNorm(), _loader(n, batch_size)) is None


def _write_segmentation(root: Path, n: int) -> Path:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for sub in ("images", "masks"):
            (root / split / sub).mkdir(parents=True)
        for i in range(n):
            pixels = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / split / "images" / f"{i}.png")
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[:, 16:] = 1
            Image.fromarray(mask).save(root / split / "masks" / f"{i}.png")
    return root


def _segment(
    root: Path, out: Path, model: str, *, epochs: int = 1
) -> tuple[dict[str, Any], dict[str, Any], list[int]]:
    """Train on CPU: (run.json, train report, size of every training batch)."""
    block = SegmentationBlock()
    block.setup(
        SegmentationConfig.model_validate(
            {
                "model": {"name": model, "pretrained": False},
                "data": {"base_dir": str(root), "image_size": 32, "num_workers": 0},
                "training": {"epochs": epochs, "batch_size": 8, "seed": 3},
                "output": {"models_dir": str(out)},
                "device": {"kind": "cpu"},
            }
        )
    )
    sizes: list[int] = []
    original = training_loop.train_epoch

    def spy(model: nn.Module, loader: Any, *args: Any, **kwargs: Any) -> float:
        def count(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            sizes.append(len(inputs[0]))

        handle = model.register_forward_pre_hook(count)
        try:
            return cast(float, original(model, loader, *args, **kwargs))
        finally:
            handle.remove()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training_loop, "train_epoch", spy)
        block.run()
    (record,) = out.rglob("run.json")
    run = json.loads(record.read_text(encoding="utf-8"))
    return run, block.report()["train"], sizes


def test_deeplab_trains_with_one_image_over_and_the_run_says_so(tmp_path: Path) -> None:
    root = _write_segmentation(tmp_path / "ds", 9)
    run, train, sizes = _segment(
        root, tmp_path / "out", "deeplabv3_mobilenet_v3_large", epochs=2
    )
    assert train["total_epochs"] == 2
    assert sizes == [8, 8]
    assert "lone_batch_dropped" in [w["code"] for w in run["warnings"]]


def test_a_run_that_fails_after_the_batch_went_still_says_it_went(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_segmentation(tmp_path / "ds", 9)

    def fall(*_: Any, **__: Any) -> float:
        raise RuntimeError("the disk went away")

    monkeypatch.setattr(training_loop, "train_epoch", fall)
    with pytest.raises(RuntimeError, match="the disk went away"):
        _segment(root, tmp_path / "out", "deeplabv3_mobilenet_v3_large")

    (record,) = (tmp_path / "out").rglob("run.json")
    run = json.loads(record.read_text(encoding="utf-8"))
    assert run["status"] == "failed"
    assert "lone_batch_dropped" in [w["code"] for w in run["warnings"]]


def test_a_unet_with_one_image_over_trains_exactly_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_segmentation(tmp_path / "ds", 9)
    run, _, sizes = _segment(root, tmp_path / "now", "unet", epochs=2)
    assert sizes == [8, 1, 8, 1]
    assert "lone_batch_dropped" not in [w["code"] for w in run["warnings"]]

    # The same training with the check taken out is the one of before.
    monkeypatch.setattr(training_loop, "settle_lone_batch", lambda *_: None)
    before, _, old_sizes = _segment(root, tmp_path / "before", "unet", epochs=2)
    assert old_sizes == sizes
    assert before["history"] == run["history"]
    assert before["metrics"] == run["metrics"]


def test_regression_on_small_images_trains_with_one_over(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    for split in ("train", "val"):
        with (root / f"{split}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image", "target"])
            for i in range(9):
                name = f"{split}{i}.png"
                pixels = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(root / "images" / name)
                writer.writerow([name, i / 9])
    block = RegressionBlock()
    block.setup(
        RegressionConfig.model_validate(
            {
                "model": {"name": "resnet18", "pretrained": False},
                "data": {
                    "base_dir": str(root),
                    "num_workers": 0,
                    "transforms": {"image_size": 32},
                },
                "training": {"epochs": 1, "batch_size": 8},
                "output": {"models_dir": str(tmp_path / "out")},
                "device": {"kind": "cpu"},
            }
        )
    )
    block.run()
    (record,) = (tmp_path / "out").rglob("run.json")
    run = json.loads(record.read_text(encoding="utf-8"))
    assert run["metrics"]["total_epochs"] == 1
    assert "lone_batch_dropped" in [w["code"] for w in run["warnings"]]
