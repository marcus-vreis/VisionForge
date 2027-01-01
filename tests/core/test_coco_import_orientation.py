"""Photos whose EXIF tag turns them on their side, in the COCO import (ADR-169).

The stored image is 80x40; with orientation 5 to 8 it is shown 40x80. The JSON's
width and height say which of the two the boxes were drawn on.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageOps

from visionforge.core.dataset_coco_import import (
    ImportAnalysis,
    analyze_coco_import,
    build_coco_import,
    plan_import,
)

STORED = (80, 40)
SHOWN = (40, 80)
# The object as the annotator sees it on the shown image: x, y, width, height.
BOX = [4, 50, 16, 20]


def _photo(path: Path, orientation: int, size: tuple[int, int] = STORED) -> None:
    """A black photo, stored ``size``, white where BOX is once it is shown."""
    turned = orientation in (5, 6, 7, 8)
    shown = Image.new("RGB", size[::-1] if turned else size)
    x, y, w, h = BOX
    shown.paste((255, 255, 255), (x, y, x + w, y + h))
    # The opposite turn of 6 is 8; every other orientation undoes itself.
    undo = Image.Exif()
    undo[0x0112] = {6: 8, 8: 6}.get(orientation, orientation)
    path.parent.mkdir(parents=True, exist_ok=True)
    shown.save(path.with_suffix(".shown.png"), exif=undo)
    with Image.open(path.with_suffix(".shown.png")) as source:
        stored = ImageOps.exif_transpose(source)
    path.with_suffix(".shown.png").unlink()
    assert stored.size == size
    exif = Image.Exif()
    exif[0x0112] = orientation
    options: dict[str, Any] = {"quality": 95} if path.suffix == ".jpg" else {}
    stored.save(path, exif=exif, **options)


def _analyze(
    root: Path,
    declared: tuple[int, int] | None,
    name: str = "p.jpg",
    box: list[int] | None = None,
) -> ImportAnalysis:
    entry: dict[str, Any] = {"id": 1, "file_name": name}
    if declared is not None:
        entry |= {"width": declared[0], "height": declared[1]}
    (root / "instances_train.json").write_text(
        json.dumps(
            {
                "images": [entry],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": box or BOX,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 1, "name": "x"}],
            }
        ),
        encoding="utf-8",
    )
    analysis = analyze_coco_import(root)
    assert analysis is not None
    return analysis


def _normalized(size: tuple[int, int]) -> tuple[float, ...]:
    """BOX over an image of ``size``: class, centre, width and height."""
    x, y, w, h = BOX
    return (1, (x + w / 2) / size[0], (y + h / 2) / size[1], w / size[0], h / size[1])


@pytest.mark.parametrize("orientation", [5, 6, 7, 8])
@pytest.mark.parametrize("suffix", [".jpg", ".png"])
def test_boxes_drawn_on_the_shown_photo_land_on_the_object_in_training(
    tmp_path: Path, orientation: int, suffix: str
) -> None:
    from ultralytics.utils.patches import imread

    root = tmp_path / "coco"
    photo = root / "images" / "train" / f"p{suffix}"
    _photo(photo, orientation)
    before = hashlib.sha256(photo.read_bytes()).hexdigest()

    analysis = _analyze(root, SHOWN, photo.name)
    (source,) = analysis.sources
    assert source.images[0].boxes[0] == pytest.approx(_normalized(SHOWN))
    assert source.report.adjusted == {}  # the JSON and the photo agree

    built = build_coco_import(analysis, plan_import(analysis), "out")
    assert built is not None
    out = Path(built["path"]) / "images" / "train" / photo.name
    assert hashlib.sha256(out.read_bytes()).hexdigest() == before  # never re-encoded

    # What the training opens, with the label the import wrote.
    pixels = imread(str(out))
    assert pixels is not None
    height, width = pixels.shape[:2]
    label = Path(built["path"]) / "labels" / "train" / "p.txt"
    _, cx, cy, w, h = (float(v) for v in label.read_text(encoding="utf-8").split())
    left, right = round((cx - w / 2) * width), round((cx + w / 2) * width)
    top, bottom = round((cy - h / 2) * height), round((cy + h / 2) * height)
    inside = pixels[top:bottom, left:right].mean()
    assert inside > 240
    assert np.isclose(pixels.sum(), pixels[top:bottom, left:right].sum(), rtol=0.05)


def test_boxes_drawn_on_the_stored_photo_keep_their_numbers_and_are_reported(
    tmp_path: Path,
) -> None:
    root = tmp_path / "coco"
    _photo(root / "images" / "train" / "p.jpg", 6)
    (source,) = _analyze(root, STORED, box=[8, 4, 16, 20]).sources
    assert source.images[0].boxes[0] == pytest.approx((1, 0.2, 0.35, 0.2, 0.5))
    # Ultralytics turns the photo and not the box.
    assert source.report.adjusted == {"orientation_mismatch": 1}
    assert source.report.listed[0]["item"] == "p.jpg"


@pytest.mark.parametrize(
    ("declared", "adjusted"),
    [
        (None, {"ambiguous_orientation": 1}),
        ((640, 480), {"ambiguous_orientation": 1, "size_mismatch": 1}),
    ],
)
def test_a_size_that_matches_neither_is_read_as_before_and_reported(
    tmp_path: Path,
    declared: tuple[int, int] | None,
    adjusted: dict[str, int],
) -> None:
    root = tmp_path / "coco"
    _photo(root / "images" / "train" / "p.jpg", 6)
    (source,) = _analyze(root, declared, box=[8, 4, 16, 20]).sources
    assert source.images[0].boxes[0] == pytest.approx((1, 0.2, 0.35, 0.2, 0.5))
    assert source.report.adjusted == adjusted


def test_a_square_photo_is_ambiguous(tmp_path: Path) -> None:
    root = tmp_path / "coco"
    _photo(root / "images" / "train" / "p.jpg", 6, size=(80, 80))
    (source,) = _analyze(root, (80, 80)).sources
    assert source.images[0].boxes[0] == pytest.approx(_normalized((80, 80)))
    assert source.report.adjusted == {"ambiguous_orientation": 1}


@pytest.mark.parametrize("orientation", [1, 2, 3, 4])
def test_a_photo_that_is_not_on_its_side_is_read_as_before(
    tmp_path: Path, orientation: int
) -> None:
    root = tmp_path / "coco"
    _photo(root / "images" / "train" / "p.jpg", orientation)
    box = [8, 4, 16, 20]
    (source,) = _analyze(root, STORED, box=box).sources
    assert source.images[0].boxes[0] == pytest.approx((1, 0.2, 0.35, 0.2, 0.5))
    assert source.report.adjusted == {}
    # A JSON with the sides swapped is a wrong JSON here: the real size counts.
    (swapped,) = _analyze(root, SHOWN, box=box).sources
    assert swapped.images[0].boxes == source.images[0].boxes
    assert swapped.report.adjusted == {"size_mismatch": 1}


def test_a_tiff_is_already_opened_as_it_is_shown(tmp_path: Path) -> None:
    root = tmp_path / "coco"
    _photo(root / "images" / "train" / "p.tif", 6)
    with Image.open(root / "images" / "train" / "p.tif") as opened:
        assert opened.size == SHOWN
    (source,) = _analyze(root, SHOWN, "p.tif").sources
    assert source.images[0].boxes[0] == pytest.approx(_normalized(SHOWN))
    assert source.report.adjusted == {}


def test_a_webp_the_training_does_not_turn_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "coco"
    _photo(root / "images" / "train" / "p.webp", 6)
    (source,) = _analyze(root, SHOWN, "p.webp").sources
    assert source.images[0].boxes[0] == pytest.approx(_normalized(SHOWN))
    assert source.report.adjusted == {"orientation_mismatch": 1}
    (stored,) = _analyze(root, STORED, "p.webp", box=[8, 4, 16, 20]).sources
    assert stored.report.adjusted == {}


def test_a_photo_with_a_broken_exif_block_is_still_imported(tmp_path: Path) -> None:
    root = tmp_path / "coco"
    path = root / "images" / "train" / "p.jpg"
    path.parent.mkdir(parents=True)
    Image.new("RGB", STORED).save(path, exif=b"Exif\x00\x00garbage")
    (source,) = _analyze(root, STORED, box=[8, 4, 16, 20]).sources
    assert source.images[0].boxes[0] == pytest.approx((1, 0.2, 0.35, 0.2, 0.5))
    assert source.report.adjusted == {}
