"""COCO polygons imported as index masks (ADR-285), on hand-counted pixels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from visionforge.core.cancellation import CancellationToken
from visionforge.core.dataset_coco import CocoError
from visionforge.core.dataset_coco_import import (
    BAD_POLYGON,
    NO_POLYGON,
    RLE_SEGMENTATION,
    ImportAnalysis,
    analyze_coco_import,
    build_coco_import,
    plan_import,
)
from visionforge.core.dataset_coco_masks import (
    build_coco_mask_import,
    paint_mask,
    rasterize_polygon,
)
from visionforge.core.dataset_derived import REGISTRY_NAME
from visionforge.core.segmentation_data import SegmentationDataset
from visionforge.utils.messages import message
from visionforge.utils.segmentation_config import SegmentationConfig

Json = dict[str, Any]
W = H = 8
X = 255  # ignore_index

# What image one becomes: cat (id 1) and dog (id 2) meet on two pixels of row 2,
# which neither gets; the crowd strip on row 0 is ignored too.
ONE = np.array(
    [
        [1, 1, 1, 1, 0, 0, X, X],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, X, X, 2, 2, 0, 0],
        [0, 0, 2, 2, 2, 2, 0, 0],
        [0, 0, 2, 2, 2, 2, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (W, H), (40, 80, 120)).save(path)


def _ann(ann_id: int, image_id: int, cat: int, segmentation: Any, **extra: Any) -> Json:
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": cat,
        "bbox": [0, 0, 1, 1],
        "segmentation": segmentation,
        **extra,
    }


def _coco(root: Path, annotations: list[Json], names: list[str]) -> None:
    images = []
    for image_id, name in enumerate(names, start=1):
        _png(root / "val2017" / name)
        images.append({"id": image_id, "file_name": name, "width": W, "height": H})
    path = root / "annotations" / "instances_val2017.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    cats = [{"id": 1, "name": "cat"}, {"id": 3, "name": "dog"}]
    path.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": cats}),
        encoding="utf-8",
    )


@pytest.fixture
def coco(tmp_path: Path) -> Path:
    root = tmp_path / "cocoset"
    _coco(
        root,
        [
            _ann(1, 1, 1, [_rect(0, 0, 4, 3)]),
            _ann(2, 1, 3, [_rect(2, 2, 6, 5)]),
            _ann(3, 1, 1, [_rect(6, 0, 8, 1)], iscrowd=1),
        ],
        ["one.png", "two.png"],
    )
    return root


def _analyze(root: Path) -> ImportAnalysis:
    analysis = analyze_coco_import(root, masks=True)
    assert analysis is not None
    return analysis


def _build(root: Path, **kwargs: Any) -> Json:
    analysis = _analyze(root)
    result = build_coco_mask_import(
        analysis, plan_import(analysis), "cocoset-masks", **kwargs
    )
    assert result is not None
    return result


def _mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        assert image.mode == "L"
        return np.asarray(image)


# ── drawing ───────────────────────────────────────────────────────────────────


def test_a_polygon_with_integer_corners_covers_exactly_its_area() -> None:
    drawn = rasterize_polygon(_rect(1, 1, 4, 3), 6, 5)

    expected = np.zeros((5, 6), dtype=bool)
    expected[1:3, 1:4] = True
    np.testing.assert_array_equal(drawn, expected)
    assert drawn.sum() == 3 * 2


def test_a_centre_on_the_right_or_bottom_edge_is_out() -> None:
    # Hypotenuse x = 4 - y: row 0 (y = 0.5) keeps x < 3.5, so the centre 3.5 is out.
    drawn = rasterize_polygon([0, 0, 4, 0, 0, 4], 4, 4)

    expected = np.array(
        [[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=bool
    )
    np.testing.assert_array_equal(drawn, expected)


def test_a_centre_on_a_left_or_top_edge_is_in_and_on_a_right_or_bottom_edge_out() -> (
    None
):
    # Centres at 0.5, 1.5, 2.5: the left edge 0.5 and the right edge 2.5 sit on them.
    across = rasterize_polygon(_rect(0.5, 0, 2.5, 1), 3, 1)
    down = rasterize_polygon(_rect(0, 0.5, 1, 2.5), 1, 3)

    np.testing.assert_array_equal(across, [[True, True, False]])
    np.testing.assert_array_equal(down, [[True], [True], [False]])


def test_a_pixel_counts_when_its_centre_is_inside() -> None:
    around_centres = rasterize_polygon(_rect(0.4, 0.4, 1.6, 1.6), 3, 3)
    between_centres = rasterize_polygon(_rect(0.6, 0.6, 1.4, 1.4), 3, 3)

    assert around_centres[:2, :2].all()
    assert around_centres.sum() == 4
    assert not between_centres.any()


def test_a_polygon_leaving_the_image_is_cut_at_the_border() -> None:
    drawn = rasterize_polygon(_rect(-2, -2, 3, 2), 4, 4)

    expected = np.zeros((4, 4), dtype=bool)
    expected[0:2, 0:3] = True
    np.testing.assert_array_equal(drawn, expected)
    assert not rasterize_polygon(_rect(5, 5, 9, 9), 4, 4).any()


def test_two_categories_on_one_pixel_make_it_ignored_whatever_the_order() -> None:
    cat = (1, False, (tuple(_rect(0, 0, 3, 1)),))
    dog = (3, False, (tuple(_rect(2, 0, 4, 1)),))
    ids = {1: 1, 3: 2}

    forward, overlaps = paint_mask([cat, dog], ids, 4, 1, X)
    backward, _ = paint_mask([dog, cat], ids, 4, 1, X)

    np.testing.assert_array_equal(forward, [[1, 1, X, 2]])
    np.testing.assert_array_equal(backward, forward)
    assert overlaps == 1


def test_one_category_twice_keeps_it_and_polygons_of_one_annotation_unite() -> None:
    twice = [
        (1, False, (tuple(_rect(0, 0, 2, 1)),)),
        (1, False, (tuple(_rect(1, 0, 3, 1)),)),
    ]
    parts = [(1, False, (tuple(_rect(0, 0, 1, 1)), tuple(_rect(3, 0, 4, 1))))]

    label, overlaps = paint_mask(twice, {1: 1}, 4, 1, X)
    united, _ = paint_mask(parts, {1: 1}, 4, 1, X)

    np.testing.assert_array_equal(label, [[1, 1, 1, 0]])
    assert overlaps == 0
    np.testing.assert_array_equal(united, [[1, 0, 0, 1]])


def test_a_crowd_region_is_ignored_over_a_category() -> None:
    regions = [
        (1, False, (tuple(_rect(0, 0, 4, 1)),)),
        (1, True, (tuple(_rect(1, 0, 3, 1)),)),
    ]

    label, overlaps = paint_mask(regions, {1: 1}, 4, 1, X)

    np.testing.assert_array_equal(label, [[1, X, X, 1]])
    assert overlaps == 0


# ── the import ────────────────────────────────────────────────────────────────


def test_import_draws_each_mask_pixel_by_pixel(coco: Path) -> None:
    result = _build(coco)
    out = coco.parent / "cocoset-masks"

    np.testing.assert_array_equal(_mask(out / "val" / "masks" / "one.png"), ONE)
    np.testing.assert_array_equal(
        _mask(out / "val" / "masks" / "two.png"), np.zeros((H, W), np.uint8)
    )
    assert (out / "val" / "images" / "one.png").is_file()
    assert (out / "classes.txt").read_text(encoding="utf-8") == "background\ncat\ndog\n"
    assert result["num_classes"] == 3
    assert result["images"] == 2
    assert result["regions"] == 3


def test_the_segmentation_reader_takes_the_result(coco: Path) -> None:
    _build(coco)
    out = coco.parent / "cocoset-masks"
    config = SegmentationConfig.model_validate(
        {
            "name": "coco_masks",
            "model": {"name": "fcn_resnet50", "num_classes": 3},
            "data": {"base_dir": str(out), "num_workers": 0},
            "training": {"epochs": 1, "batch_size": 1, "learning_rate": 0.001},
        }
    )
    # The image's own size, so the reader's nearest-neighbour resize moves nothing.
    dataset = SegmentationDataset(
        out / "val" / "images",
        out / "val" / "masks",
        image_size=W,
        ignore_index=config.data.ignore_index,
        transform_cfg=config.data.transforms,
        preprocessing_cfg=config.data.preprocessing,
        is_train=False,
    )

    _, mask = dataset[0]

    np.testing.assert_array_equal(mask.numpy(), ONE.astype(np.int64))


def test_import_registry_records_ids_overlaps_and_rules(coco: Path) -> None:
    _build(coco)
    registry = json.loads(
        (coco.parent / "cocoset-masks" / REGISTRY_NAME).read_text(encoding="utf-8")
    )

    assert registry["kind"] == "coco_mask_import"
    assert registry["task"] == "segmentation"
    assert registry["ignore_index"] == X
    assert registry["classes"] == ["background", "cat", "dog"]
    assert [(m["coco_id"], m["mask_id"]) for m in registry["mapping"]] == [
        (1, 1),
        (3, 2),
    ]
    counts = registry["counts"]
    assert counts["overlap_images"] == 1
    assert counts["overlap_pixels"] == 2
    assert counts["overlap_listed"] == [
        {"split": "val", "image": "one.png", "pixels": 2}
    ]
    assert counts["per_split"]["val"] == {"images": 2, "regions": 3}
    assert registry["sources"][0]["regions"] == 3


def test_import_honours_another_ignore_index(coco: Path) -> None:
    _build(coco, ignore_index=3)

    mask = _mask(coco.parent / "cocoset-masks" / "val" / "masks" / "one.png")
    np.testing.assert_array_equal(mask, np.where(ONE == X, 3, ONE))


@pytest.mark.parametrize("ignore_index", [0, 2, 256])
def test_import_refuses_an_ignore_index_that_is_a_class_or_not_8_bit(
    coco: Path, ignore_index: int
) -> None:
    analysis = _analyze(coco)

    with pytest.raises(CocoError) as caught:
        build_coco_mask_import(
            analysis, plan_import(analysis), "x", ignore_index=ignore_index
        )

    assert caught.value.code == "coco.bad_ignore_index"
    assert caught.value.params == {"ignore": ignore_index, "num_classes": 3, "last": 2}
    assert not (coco.parent / "x").exists()


@pytest.mark.parametrize(
    ("segmentation", "reason"),
    [
        ({"counts": [0, 64], "size": [H, W]}, RLE_SEGMENTATION),
        ({"counts": "PPYo0", "size": [H, W]}, RLE_SEGMENTATION),
        ([], NO_POLYGON),
        (None, NO_POLYGON),
        ([[0, 0, 4, 0, 4]], BAD_POLYGON),
        ([[0, 0, 4, 0]], BAD_POLYGON),
        ([[0, 0, 4, 0, "4", 4]], BAD_POLYGON),
        ([[0, 0, 4, 0, True, 4]], BAD_POLYGON),
        ([[0, 0, 4, 0, float("nan"), 4]], BAD_POLYGON),
        (["0, 0, 4, 0, 4, 4"], BAD_POLYGON),
    ],
)
def test_an_image_that_cannot_be_drawn_whole_is_left_out_and_reported(
    tmp_path: Path, segmentation: Any, reason: str
) -> None:
    root = tmp_path / "cocoset"
    _coco(
        root,
        [
            _ann(1, 1, 1, [_rect(0, 0, 2, 2)]),
            _ann(2, 2, 1, [_rect(0, 0, 2, 2)]),
            _ann(3, 2, 3, segmentation),
        ],
        ["one.png", "two.png"],
    )

    analysis = _analyze(root)

    source = analysis.sources[0]
    assert [image.file_name for image in source.images] == ["one.png"]
    assert source.report.skipped == {reason: 1}
    assert source.report.listed[0]["item"] == "two.png (annotation 3)"


def test_an_unknown_category_is_skipped_and_the_image_kept(tmp_path: Path) -> None:
    root = tmp_path / "cocoset"
    _coco(
        root,
        [_ann(1, 1, 1, [_rect(0, 0, 2, 2)]), _ann(2, 1, 9, [_rect(4, 4, 6, 6)])],
        ["one.png"],
    )

    source = _analyze(root).sources[0]

    assert len(source.images) == 1
    assert [r[0] for r in source.images[0].regions] == [1]
    assert source.report.skipped == {"unknown_category": 1}


def test_import_without_any_polygon_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "cocoset"
    _coco(root, [_ann(1, 1, 1, {"counts": [0, 64], "size": [H, W]})], ["one.png"])
    analysis = _analyze(root)

    with pytest.raises(CocoError) as caught:
        build_coco_mask_import(analysis, plan_import(analysis), "cocoset-masks")

    assert caught.value.code == "coco.no_polygons"
    assert "RLE" in message("pt", "coco.no_polygons")
    assert not (tmp_path / "cocoset-masks").exists()


def test_each_analysis_goes_only_to_its_own_build(coco: Path) -> None:
    boxes = analyze_coco_import(coco)
    masks = _analyze(coco)
    assert boxes is not None

    with pytest.raises(ValueError, match="masks=True"):
        build_coco_mask_import(boxes, plan_import(boxes), "a")
    with pytest.raises(ValueError, match="build_coco_mask_import"):
        build_coco_import(masks, plan_import(masks), "b")
    assert boxes.sources[0].images[0].regions == ()
    assert masks.sources[0].images[0].boxes == ()


def test_import_cancel_leaves_nothing_behind(coco: Path) -> None:
    analysis = _analyze(coco)
    token = CancellationToken()
    token.cancel()

    result = build_coco_mask_import(
        analysis, plan_import(analysis), "cocoset-masks", token=token
    )

    assert result is None
    assert sorted(p.name for p in coco.parent.iterdir()) == ["cocoset"]
