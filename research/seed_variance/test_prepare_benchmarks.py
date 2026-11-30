from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from prepare_benchmarks import layout_flowers, layout_pets, pet_listing
from scipy.io import savemat

BREEDS = ("Abyssinian", "american_pit_bull_terrier")


def _pets(raw: Path, trainval: int = 10, test: int = 3) -> Path:
    (raw / "images").mkdir(parents=True)
    (raw / "annotations").mkdir()
    lines: dict[str, list[str]] = {"trainval": [], "test": []}
    for class_id, breed in enumerate(BREEDS, start=1):
        for i in range(trainval + test):
            stem = f"{breed}_{i + 1}"
            (raw / "images" / f"{stem}.jpg").write_bytes(stem.encode())
            split = "trainval" if i < trainval else "test"
            lines[split].append(f"{stem} {class_id} 1 {class_id}")
    for split, rows in lines.items():
        (raw / "annotations" / f"{split}.txt").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )
    return raw


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.rglob("*.jpg"))


class TestPets:
    def test_the_breed_is_the_image_name_without_its_number(
        self, tmp_path: Path
    ) -> None:
        raw = _pets(tmp_path / "raw")

        pairs = pet_listing(raw / "annotations" / "test.txt", raw / "images")

        assert pairs[0] == (raw / "images" / "Abyssinian_11.jpg", "Abyssinian")
        assert pairs[-1][1] == "american_pit_bull_terrier"

    def test_val_is_a_fifth_of_each_breed_and_shares_nothing_with_train(
        self, tmp_path: Path
    ) -> None:
        dst = tmp_path / "dst"

        counts = layout_pets(_pets(tmp_path / "raw"), dst)

        assert counts["val"] == dict.fromkeys(BREEDS, 2)
        assert counts["train"] == dict.fromkeys(BREEDS, 8)
        assert not set(_names(dst / "train")) & set(_names(dst / "val"))
        assert len(_names(dst / "train")) + len(_names(dst / "val")) == 20

    def test_the_test_split_is_the_published_one(self, tmp_path: Path) -> None:
        dst = tmp_path / "dst"

        layout_pets(_pets(tmp_path / "raw"), dst)

        assert _names(dst / "test" / "Abyssinian") == [
            f"Abyssinian_{i}.jpg" for i in (11, 12, 13)
        ]
        assert len(_names(dst / "test")) == 6

    def test_the_same_seed_holds_out_the_same_images(self, tmp_path: Path) -> None:
        raw = _pets(tmp_path / "raw")

        layout_pets(raw, tmp_path / "one")
        layout_pets(raw, tmp_path / "two")
        layout_pets(raw, tmp_path / "other", seed=7)

        assert _names(tmp_path / "one" / "val") == _names(tmp_path / "two" / "val")
        assert _names(tmp_path / "one" / "val") != _names(tmp_path / "other" / "val")

    def test_the_folder_says_how_it_was_made(self, tmp_path: Path) -> None:
        dst = tmp_path / "dst"

        counts = layout_pets(_pets(tmp_path / "raw"), dst, val_fraction=0.3)

        record = json.loads((dst / "prepared.json").read_text(encoding="utf-8"))
        assert record["seed"] == 2026
        assert record["val_fraction"] == 0.3
        assert record["counts"] == counts
        assert set(record["md5"]) == {"images.tar.gz", "annotations.tar.gz"}

    def test_an_existing_folder_is_not_drawn_again(self, tmp_path: Path) -> None:
        raw = _pets(tmp_path / "raw")
        layout_pets(raw, tmp_path / "dst")

        with pytest.raises(FileExistsError, match="laid out once"):
            layout_pets(raw, tmp_path / "dst")

    @pytest.mark.parametrize("fraction", [0.0, 1.0])
    def test_a_fraction_that_leaves_a_split_empty_is_refused(
        self, tmp_path: Path, fraction: float
    ) -> None:
        with pytest.raises(ValueError, match="val_fraction"):
            layout_pets(
                _pets(tmp_path / "raw"), tmp_path / "dst", val_fraction=fraction
            )


def _flowers(raw: Path) -> Path:
    (raw / "jpg").mkdir(parents=True)
    # Six images, labels by image number; ids are 1-based, as published.
    labels = [1, 1, 2, 2, 102, 102]
    for i in range(1, len(labels) + 1):
        (raw / "jpg" / f"image_{i:05d}.jpg").write_bytes(bytes([i]))
    savemat(str(raw / "imagelabels.mat"), {"labels": np.array([labels])})
    savemat(
        str(raw / "setid.mat"),
        {
            "trnid": np.array([[1, 3]]),
            "valid": np.array([[5]]),
            "tstid": np.array([[2, 4, 6]]),
        },
    )
    return raw


class TestFlowers:
    def test_each_image_lands_in_its_published_split_and_class(
        self, tmp_path: Path
    ) -> None:
        dst = tmp_path / "dst"

        counts = layout_flowers(_flowers(tmp_path / "raw"), dst)

        assert counts == {
            "train": {"class_001": 1, "class_002": 1},
            "val": {"class_102": 1},
            "test": {"class_001": 1, "class_002": 1, "class_102": 1},
        }
        assert _names(dst / "train" / "class_002") == ["image_00003.jpg"]
        assert _names(dst / "test" / "class_102") == ["image_00006.jpg"]
        assert (dst / "val" / "class_102" / "image_00005.jpg").read_bytes() == b"\x05"

    def test_the_folder_says_how_it_was_made(self, tmp_path: Path) -> None:
        dst = tmp_path / "dst"

        counts = layout_flowers(_flowers(tmp_path / "raw"), dst)

        record = json.loads((dst / "prepared.json").read_text(encoding="utf-8"))
        assert record["counts"] == counts
        assert "setid.mat" in record["splits"]

    def test_an_existing_folder_is_not_laid_out_again(self, tmp_path: Path) -> None:
        raw = _flowers(tmp_path / "raw")
        layout_flowers(raw, tmp_path / "dst")

        with pytest.raises(FileExistsError, match="laid out once"):
            layout_flowers(raw, tmp_path / "dst")
