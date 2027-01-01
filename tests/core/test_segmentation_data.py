from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from visionforge.core.segmentation_data import (
    SegmentationDataModule,
    SegmentationDataset,
)
from visionforge.utils.segmentation_config import SegmentationConfig


def _make_split(
    base: Path,
    split: str,
    n: int,
    *,
    num_classes: int = 3,
    img_size: int = 32,
    images_subdir: str = "images",
    masks_subdir: str = "masks",
    write_mask: bool = True,
) -> None:
    """Write ``n`` paired image/mask PNGs into ``base/split/{images,masks}``."""
    img_dir = base / split / images_subdir
    mask_dir = base / split / masks_subdir
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        stem = f"img{i:03d}"
        arr = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / f"{stem}.jpg")
        if write_mask:
            mask = rng.integers(
                0, num_classes, size=(img_size, img_size), dtype=np.uint8
            )
            Image.fromarray(mask, mode="L").save(mask_dir / f"{stem}.png")


def _config(base: Path, overrides: dict | None = None) -> SegmentationConfig:
    raw: dict = {
        "name": "seg_test",
        "model": {"name": "fcn_resnet50", "num_classes": 3},
        "data": {"base_dir": str(base), "image_size": 32, "num_workers": 0},
        "training": {"epochs": 1, "batch_size": 2, "learning_rate": 0.001},
    }
    if overrides:
        for k, v in overrides.items():
            raw[k] = {**raw.get(k, {}), **v} if isinstance(v, dict) else v
    return SegmentationConfig.model_validate(raw)


# ── dataset ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ignore_index", [255, -1, -100])
@pytest.mark.parametrize("mode", ["L", "1", "P"])
def test_the_corners_a_rotation_opens_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, ignore_index: int
) -> None:
    """A 1-bit mask turned 255 into class 1, and an 8-bit one -1 into class 0."""
    for split in ("train", "val"):
        for sub in ("images", "masks"):
            (tmp_path / split / sub).mkdir(parents=True)
        Image.new("RGB", (64, 64)).save(tmp_path / split / "images" / "a.png")
        ids = np.zeros((64, 64), dtype=np.uint8)
        ids[28:36, 28:36] = 1  # a small object, far from the corners
        mask = Image.fromarray(ids * 255 if mode == "1" else ids)
        if mode == "P":
            mask.putpalette([0, 0, 0, 128, 0, 0])
        elif mode == "1":
            mask = mask.convert("1")
        assert mask.mode == mode
        mask.save(tmp_path / split / "masks" / "a.png")
    monkeypatch.setattr(random, "uniform", lambda a, b: 10.0)
    cfg = _config(
        tmp_path,
        {
            "data": {
                "image_size": 64,
                "ignore_index": ignore_index,
                "transforms": {"horizontal_flip": False},
            }
        },
    )

    _, target = next(iter(SegmentationDataModule(cfg).train_loader()))

    assert int(target[0, 0, 0]) == ignore_index
    assert set(target.unique().tolist()) == {0, 1, ignore_index}
    assert int((target == 1).sum()) < 100  # the 64-pixel object only


class TestSegmentationDataset:
    def test_pairs_by_stem_and_len(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 5)
        ds = SegmentationDataset(
            tmp_path / "train" / "images",
            tmp_path / "train" / "masks",
            image_size=32,
            ignore_index=255,
            transform_cfg=_config(tmp_path).data.transforms,
            preprocessing_cfg=_config(tmp_path).data.preprocessing,
            is_train=False,
        )
        assert len(ds) == 5

    def test_getitem_shapes_and_dtypes(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 3)
        d = _config(tmp_path).data
        ds = SegmentationDataset(
            tmp_path / "train" / "images",
            tmp_path / "train" / "masks",
            image_size=32,
            ignore_index=255,
            transform_cfg=d.transforms,
            preprocessing_cfg=d.preprocessing,
            is_train=False,
        )
        img, mask = ds[0]
        assert img.shape == (3, 32, 32)
        assert img.dtype == torch.float32
        assert mask.shape == (32, 32)
        assert mask.dtype == torch.long

    def test_mask_values_are_class_ids_not_normalized(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 2, num_classes=3)
        d = _config(tmp_path).data
        ds = SegmentationDataset(
            tmp_path / "train" / "images",
            tmp_path / "train" / "masks",
            image_size=32,
            ignore_index=255,
            transform_cfg=d.transforms,
            preprocessing_cfg=d.preprocessing,
            is_train=False,
        )
        _, mask = ds[0]
        # Nearest-neighbour resize preserves integer class ids in 0..num_classes-1.
        assert set(mask.unique().tolist()).issubset({0, 1, 2})

    def test_missing_mask_raises(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 2, write_mask=False)
        d = _config(tmp_path).data
        with pytest.raises(FileNotFoundError, match="mask"):
            SegmentationDataset(
                tmp_path / "train" / "images",
                tmp_path / "train" / "masks",
                image_size=32,
                ignore_index=255,
                transform_cfg=d.transforms,
                preprocessing_cfg=d.preprocessing,
                is_train=False,
            )

    def test_empty_split_raises(self, tmp_path: Path) -> None:
        (tmp_path / "train" / "images").mkdir(parents=True)
        (tmp_path / "train" / "masks").mkdir(parents=True)
        d = _config(tmp_path).data
        with pytest.raises(ValueError, match="[Nn]o image"):
            SegmentationDataset(
                tmp_path / "train" / "images",
                tmp_path / "train" / "masks",
                image_size=32,
                ignore_index=255,
                transform_cfg=d.transforms,
                preprocessing_cfg=d.preprocessing,
                is_train=False,
            )

    def test_rgb_mask_raises_informative_error(self, tmp_path: Path) -> None:
        img_dir = tmp_path / "train" / "images"
        mask_dir = tmp_path / "train" / "masks"
        img_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr, "RGB").save(img_dir / "a.jpg")
        Image.fromarray(arr, "RGB").save(mask_dir / "a.png")  # 3-channel mask
        d = _config(tmp_path).data
        ds = SegmentationDataset(
            img_dir,
            mask_dir,
            image_size=32,
            ignore_index=255,
            transform_cfg=d.transforms,
            preprocessing_cfg=d.preprocessing,
            is_train=False,
        )
        with pytest.raises(ValueError, match="single-channel") as caught:
            _ = ds[0]
        # It names the conversion instead of calling the map "not implemented".
        assert "dataset_rgb_masks" in str(caught.value)

    def test_dataset_is_picklable(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 2)
        d = _config(tmp_path).data
        ds = SegmentationDataset(
            tmp_path / "train" / "images",
            tmp_path / "train" / "masks",
            image_size=32,
            ignore_index=255,
            transform_cfg=d.transforms,
            preprocessing_cfg=d.preprocessing,
            is_train=True,
        )
        restored = pickle.loads(pickle.dumps(ds))
        assert len(restored) == 2

    @pytest.mark.parametrize(("seed", "flipped"), [(1, True), (2, False)])
    def test_joint_hflip_keeps_image_and_mask_aligned(
        self, tmp_path: Path, seed: int, flipped: bool
    ) -> None:
        images = tmp_path / "train/images"
        masks = tmp_path / "train/masks"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        labels = np.zeros((32, 32), dtype=np.uint8)
        labels[2:12, 3:9] = 1
        labels[19:28, 17:30] = 2
        pixels = np.stack([labels == 1, labels == 2, labels == 0], axis=-1)
        pixels = pixels.astype(np.uint8) * 255
        Image.fromarray(pixels).save(images / "sample.png")
        Image.fromarray(labels).save(masks / "sample.png")
        d = _config(
            tmp_path,
            {
                "data": {
                    "transforms": {
                        "horizontal_flip": True,
                        "rotation_degrees": 0,
                        "color_jitter": False,
                        "normalize_mean": [0.0, 0.0, 0.0],
                        "normalize_std": [1.0, 1.0, 1.0],
                    }
                }
            },
        ).data
        ds = SegmentationDataset(
            images,
            masks,
            image_size=32,
            ignore_index=255,
            transform_cfg=d.transforms,
            preprocessing_cfg=d.preprocessing,
            is_train=True,
        )
        state = random.getstate()
        try:
            random.seed(seed)
            image, mask = ds[0]
            random.seed(seed)
            repeated_image, repeated_mask = ds[0]
        finally:
            random.setstate(state)

        expected_pixels = pixels[:, ::-1] if flipped else pixels
        expected_labels = labels[:, ::-1] if flipped else labels
        expected_image = (
            torch.from_numpy(expected_pixels.copy()).permute(2, 0, 1).float() / 255
        )
        expected_mask = torch.from_numpy(expected_labels.copy()).long()
        assert torch.equal(image, expected_image)
        assert torch.equal(mask, expected_mask)
        assert torch.equal(image[0], (mask == 1).float())
        assert torch.equal(image[1], (mask == 2).float())
        assert torch.equal(image[2], (mask == 0).float())
        assert torch.equal(image, repeated_image)
        assert torch.equal(mask, repeated_mask)
        assert mask.shape == (32, 32)


# ── datamodule ────────────────────────────────────────────────────────────────


class TestSegmentationDataModule:
    def test_train_val_loaders_yield_batches(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 4)
        _make_split(tmp_path, "val", 2)
        dm = SegmentationDataModule(_config(tmp_path))
        xb, yb = next(iter(dm.train_loader()))
        assert xb.shape == (2, 3, 32, 32)
        assert yb.shape == (2, 32, 32)
        assert yb.dtype == torch.long
        assert next(iter(dm.val_loader())) is not None

    def test_test_loader_none_when_absent(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 2)
        _make_split(tmp_path, "val", 2)
        dm = SegmentationDataModule(_config(tmp_path))
        assert dm.test_loader() is None

    def test_test_loader_present_when_split_exists(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 2)
        _make_split(tmp_path, "val", 2)
        _make_split(tmp_path, "test", 2)
        dm = SegmentationDataModule(_config(tmp_path))
        assert dm.test_loader() is not None

    def test_training_still_needs_the_train_split_up_front(
        self, tmp_path: Path
    ) -> None:
        _make_split(tmp_path, "val", 2)
        config = _config(tmp_path)
        with pytest.raises(FileNotFoundError, match="train"):
            SegmentationDataModule(config)

    def test_training_still_needs_the_val_split_up_front(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "train", 2)
        config = _config(tmp_path)
        with pytest.raises(FileNotFoundError, match="val"):
            SegmentationDataModule(config)


class TestSegmentationDataModuleEvaluationOnly:
    def test_scores_the_test_split_without_train_or_val(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "test", 3)
        dm = SegmentationDataModule(_config(tmp_path), evaluation_only=True)
        loader = dm.test_loader()
        assert loader is not None
        assert sum(len(xb) for xb, _ in loader) == 3

    def test_has_no_train_or_val_loader(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "test", 2)
        dm = SegmentationDataModule(_config(tmp_path), evaluation_only=True)
        with pytest.raises(RuntimeError, match="train"):
            dm.train_loader()
        with pytest.raises(RuntimeError, match="val"):
            dm.val_loader()

    def test_small_test_set_downgrades_workers(self, tmp_path: Path) -> None:
        _make_split(tmp_path, "test", 2)
        dm = SegmentationDataModule(
            _config(tmp_path, {"data": {"num_workers": 4}}), evaluation_only=True
        )
        assert dm._num_workers == 0

    def test_without_a_test_split_there_is_no_loader(self, tmp_path: Path) -> None:
        dm = SegmentationDataModule(
            _config(tmp_path, {"data": {"num_workers": 4}}), evaluation_only=True
        )
        assert dm.test_loader() is None


# ── augment flag (ADR-083) ────────────────────────────────────────────────────


class TestAugmentFlag:
    """``transforms.augment: false`` must turn off every random step.

    The flag is how a baseline and a tuned run differ by one field. Segmentation
    read the three augmentation fields directly and never the flag, so the
    baseline trained augmented while its run.json said it did not.
    """

    def _dataset(self, tmp_path: Path, *, augment: bool) -> SegmentationDataset:
        _make_split(tmp_path, "train", 2)
        cfg = _config(
            tmp_path,
            {
                "data": {
                    "base_dir": str(tmp_path),
                    "image_size": 32,
                    "num_workers": 0,
                    "transforms": {
                        "augment": augment,
                        "horizontal_flip": True,
                        "rotation_degrees": 30,
                        "color_jitter": True,
                    },
                }
            },
        )
        return SegmentationDataset(
            tmp_path / "train" / "images",
            tmp_path / "train" / "masks",
            image_size=32,
            ignore_index=255,
            transform_cfg=cfg.data.transforms,
            preprocessing_cfg=cfg.data.preprocessing,
            is_train=True,
        )

    def test_augment_off_reads_the_same_item_identically(self, tmp_path: Path) -> None:
        ds = self._dataset(tmp_path, augment=False)
        torch.manual_seed(0)
        random.seed(0)

        first_img, first_mask = ds[0]
        for _ in range(8):
            img, mask = ds[0]
            assert torch.equal(img, first_img)
            assert torch.equal(mask, first_mask)

    def test_augment_on_still_varies_the_item(self, tmp_path: Path) -> None:
        ds = self._dataset(tmp_path, augment=True)
        torch.manual_seed(0)
        random.seed(0)

        first_img, _ = ds[0]
        assert any(not torch.equal(ds[0][0], first_img) for _ in range(8))
