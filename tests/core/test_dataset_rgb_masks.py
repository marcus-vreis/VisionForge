"""Color (RGB) masks converted to id masks with an explicit map (ADR-285)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from tests.quality_images import save_broken_png
from visionforge.core.cancellation import CancellationToken
from visionforge.core.dataset_derived import REGISTRY_NAME
from visionforge.core.dataset_rgb_masks import (
    MAX_COLORS_LISTED,
    NO_IMAGE,
    NO_MASK,
    UNREADABLE_MASK,
    RgbMaskAnalysis,
    RgbMaskChangedError,
    RgbMaskError,
    analyze_rgb_masks,
    build_rgb_mask_import,
    colors_to_ids,
    describe_colors,
    load_color_map,
    parse_color,
    parse_color_map,
)
from visionforge.core.segmentation_data import SegmentationDataset
from visionforge.utils.messages import message
from visionforge.utils.segmentation_config import SegmentationConfig

K, R, G = (0, 0, 0), (255, 0, 0), (0, 255, 0)
MAP = {K: 0, R: 1, G: 2}
# Mask "a" as colors, and the ids it must become under MAP.
A_COLORS = [[K, R, R], [G, G, K], [R, K, G]]
A_IDS = np.array([[0, 1, 1], [2, 2, 0], [1, 0, 2]], dtype=np.uint8)
# Mask "c" is RGBA: the alpha (opaque, clear, clear, half) must not matter.
C_RGBA = [[(*R, 255), (*R, 0)], [(*K, 0), (*G, 128)]]
C_IDS = np.array([[1, 1], [0, 2]], dtype=np.uint8)
# Black 3 + 1, red 3 + 2, green 3 + 1, over masks "a" and "c".
FOUND = "#ff0000 (5 px), #000000 (4 px), #00ff00 (4 px)"


def _save(path: Path, pixels: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.array(pixels, dtype=np.uint8)).save(path)


def _image(path: Path, size: int) -> None:
    _save(path, np.full((size, size, 3), 90, dtype=np.uint8))


@pytest.fixture
def ds(tmp_path: Path) -> Path:
    """``train``: an RGB mask, an id mask, an image without a mask; ``val``: RGBA."""
    root = tmp_path / "ds"
    _image(root / "train" / "images" / "a.png", 3)
    _save(root / "train" / "masks" / "a.png", A_COLORS)
    _image(root / "train" / "images" / "b.png", 2)
    _save(root / "train" / "masks" / "b.png", [[0, 1], [1, 0]])
    _image(root / "train" / "images" / "orphan.png", 2)
    _image(root / "val" / "images" / "c.png", 2)
    _save(root / "val" / "masks" / "c.png", C_RGBA)
    _save(root / "val" / "masks" / "lonely.png", [[0]])
    return root


def _analyze(root: Path, **kwargs: Any) -> RgbMaskAnalysis:
    analysis = analyze_rgb_masks(root, **kwargs)
    assert analysis is not None
    return analysis


def _ids(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        assert image.mode == "L"
        return np.asarray(image)


def _refusal(analysis: RgbMaskAnalysis, color_map: Any) -> RgbMaskError:
    with pytest.raises(RgbMaskError) as caught:
        build_rgb_mask_import(analysis, color_map, "ds-ids")
    # The pre-commit mypy has no pytest stubs, so ``caught`` is Any there.
    error: RgbMaskError = caught.value
    return error


# ── the map ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text", ["#FF8000", "#ff8000", "255,128,0", " 255 , 128 , 0 "])
def test_a_color_is_hex_or_a_triple(text: str) -> None:
    assert parse_color(text) == (255, 128, 0)


@pytest.mark.parametrize("text", ["#ff80", "ff8000", "256,0,0", "1,2", "red", ""])
def test_a_malformed_color_is_refused(text: str) -> None:
    with pytest.raises(RgbMaskError) as caught:
        parse_color(text)

    assert caught.value.code == "rgbmask.bad_color"
    assert caught.value.params == {"color": text}


def test_two_colors_may_share_an_id() -> None:
    assert parse_color_map({"#000000": 0, "255,0,0": 1, "#00ff00": 1}) == {
        K: 0,
        R: 1,
        G: 1,
    }


@pytest.mark.parametrize("value", [-1, 256, "1", True, 1.0, None])
def test_an_id_outside_8_bits_or_not_an_integer_is_refused(value: Any) -> None:
    with pytest.raises(RgbMaskError) as caught:
        parse_color_map({"#ff0000": value})

    assert caught.value.code == "rgbmask.bad_id"
    assert caught.value.params == {"color": "#ff0000", "id": str(value)}


def test_one_color_written_twice_is_refused() -> None:
    with pytest.raises(RgbMaskError) as caught:
        parse_color_map({"#ff0000": 1, "255,0,0": 2})

    assert caught.value.code == "rgbmask.duplicate_color"
    assert caught.value.params == {"color": "#ff0000"}


def test_a_map_file_is_one_json_object(tmp_path: Path) -> None:
    path = tmp_path / "colors.json"
    path.write_text('{"#000000": 0, "255,0,0": 1}', encoding="utf-8")

    assert load_color_map(path) == {K: 0, R: 1}


@pytest.mark.parametrize("content", ["not json", '[["#000000", 0]]', None])
def test_an_unreadable_map_file_is_refused(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "colors.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    with pytest.raises(RgbMaskError) as caught:
        load_color_map(path)

    assert caught.value.code == "rgbmask.color_map_unreadable"
    assert caught.value.params == {"path": str(path)}


def test_colors_become_ids_pixel_by_pixel() -> None:
    ids = colors_to_ids(np.array(A_COLORS, dtype=np.uint8), MAP)

    assert ids.dtype == np.uint8
    np.testing.assert_array_equal(ids, A_IDS)


@pytest.mark.parametrize(
    ("color_map", "count", "colors"),
    [
        ({K: 0, R: 1}, 1, "#00ff00 (3 px)"),
        ({}, 3, "#000000 (3 px), #00ff00 (3 px), #ff0000 (3 px)"),
    ],
)
def test_a_pixel_of_a_color_off_the_map_is_refused_not_guessed(
    color_map: dict[tuple[int, int, int], int], count: int, colors: str
) -> None:
    with pytest.raises(RgbMaskError) as caught:
        colors_to_ids(np.array(A_COLORS, dtype=np.uint8), color_map)

    assert caught.value.code == "rgbmask.unmapped_colors"
    assert caught.value.params == {"count": count, "colors": colors}


def test_an_error_lists_the_twenty_most_frequent_colors_then_an_ellipsis() -> None:
    pixels = {(i, 0, 0): 100 - i for i in range(21)}

    text = describe_colors(pixels)

    shown = text.split(", ")
    assert len(shown) == MAX_COLORS_LISTED + 1
    assert shown[0] == "#000000 (100 px)"
    assert shown[-2] == "#130000 (81 px)"
    assert shown[-1] == "…"


# ── the analysis ──────────────────────────────────────────────────────────────


def test_analysis_counts_the_colors_of_the_color_masks(ds: Path) -> None:
    analysis = _analyze(ds)

    assert [(p.split, p.mask_rel, p.color) for p in analysis.pairs] == [
        ("train", "train/masks/a.png", True),
        ("train", "train/masks/b.png", False),
        ("val", "val/masks/c.png", True),
    ]
    assert analysis.colors == {K: 4, G: 4, R: 5}
    assert analysis.skipped == {NO_MASK: 1, NO_IMAGE: 1}
    summary = analysis.summary()
    assert summary["color_masks"] == 2
    assert summary["id_masks"] == 1
    assert summary["colors"][0] == {"color": "#ff0000", "pixels": 5}


def test_analysis_reports_an_unreadable_mask(ds: Path) -> None:
    (ds / "train" / "masks" / "b.png").write_bytes(b"not a png")

    analysis = _analyze(ds)

    assert [p.mask_rel for p in analysis.pairs] == [
        "train/masks/a.png",
        "val/masks/c.png",
    ]
    assert analysis.skipped[UNREADABLE_MASK] == 1


def test_a_mask_with_a_broken_chunk_is_unreadable_and_the_rest_is_analyzed(
    ds: Path,
) -> None:
    """Pillow raises SyntaxError for it, unlike for a file that is not an image."""
    save_broken_png(ds / "train" / "masks" / "b.png")

    analysis = _analyze(ds)

    assert [p.mask_rel for p in analysis.pairs] == [
        "train/masks/a.png",
        "val/masks/c.png",
    ]
    assert analysis.skipped[UNREADABLE_MASK] == 1
    assert describe_colors(analysis.colors) == FOUND


def test_analysis_refuses_a_missing_folder_or_one_without_pairs(tmp_path: Path) -> None:
    with pytest.raises(RgbMaskError) as missing:
        analyze_rgb_masks(tmp_path / "nowhere")
    _image(tmp_path / "empty" / "train" / "images" / "a.png", 2)
    with pytest.raises(RgbMaskError) as empty:
        analyze_rgb_masks(tmp_path / "empty")

    assert missing.value.code == "rgbmask.source_missing"
    assert empty.value.code == "rgbmask.no_pairs"


# ── the build ─────────────────────────────────────────────────────────────────


def test_without_a_map_the_error_lists_the_colors_found(ds: Path) -> None:
    error = _refusal(_analyze(ds), None)

    assert error.code == "rgbmask.no_color_map"
    assert error.params == {"count": 3, "colors": FOUND}
    for lang in ("pt", "en"):
        assert FOUND in message(lang, error.code, **error.params)
    assert not (ds.parent / "ds-ids").exists()


def test_a_map_missing_a_color_lists_what_is_missing(ds: Path) -> None:
    error = _refusal(_analyze(ds), {K: 0, R: 1})

    assert error.code == "rgbmask.unmapped_colors"
    assert error.params == {"count": 1, "colors": "#00ff00 (4 px)"}


def test_a_dataset_without_color_masks_has_nothing_to_convert(ds: Path) -> None:
    _save(ds / "train" / "masks" / "a.png", [[0]])
    _save(ds / "val" / "masks" / "c.png", [[0]])

    error = _refusal(_analyze(ds), MAP)

    assert error.code == "rgbmask.nothing_to_convert"


def test_build_writes_id_masks_and_links_the_rest(ds: Path) -> None:
    result = build_rgb_mask_import(_analyze(ds), MAP, "ds-ids")
    assert result is not None
    out = ds.parent / "ds-ids"

    np.testing.assert_array_equal(_ids(out / "train" / "masks" / "a.png"), A_IDS)
    np.testing.assert_array_equal(_ids(out / "val" / "masks" / "c.png"), C_IDS)
    assert (out / "train" / "masks" / "b.png").read_bytes() == (
        ds / "train" / "masks" / "b.png"
    ).read_bytes()
    assert (out / "train" / "images" / "a.png").is_file()
    assert not (out / "train" / "images" / "orphan.png").exists()
    assert not (out / "val" / "masks" / "lonely.png").exists()
    assert result["pairs"] == 3
    assert result["converted"] == 2
    assert result["path"] == str(out)


def test_the_original_is_left_as_it_was(ds: Path) -> None:
    before = {p: p.read_bytes() for p in ds.rglob("*") if p.is_file()}

    build_rgb_mask_import(_analyze(ds), MAP, "ds-ids")

    assert {p: p.read_bytes() for p in ds.rglob("*") if p.is_file()} == before


def test_build_registry_records_the_map_and_what_was_left_out(ds: Path) -> None:
    build_rgb_mask_import(_analyze(ds), MAP, "ds-ids")
    registry = json.loads(
        (ds.parent / "ds-ids" / REGISTRY_NAME).read_text(encoding="utf-8")
    )

    assert registry["kind"] == "rgb_mask_import"
    assert registry["task"] == "segmentation"
    assert registry["alpha"] == "dropped"
    assert registry["color_map"] == [
        {"color": "#000000", "id": 0, "pixels": 4},
        {"color": "#ff0000", "id": 1, "pixels": 5},
        {"color": "#00ff00", "id": 2, "pixels": 4},
    ]
    counts = registry["counts"]
    assert counts["per_split"] == {
        "train": {"pairs": 2, "converted": 1},
        "val": {"pairs": 1, "converted": 1},
        "test": {"pairs": 0, "converted": 0},
    }
    assert counts["skipped_by_reason"] == {NO_IMAGE: 1, NO_MASK: 1}


def test_the_segmentation_reader_takes_the_result(ds: Path) -> None:
    build_rgb_mask_import(_analyze(ds), MAP, "ds-ids")
    out = ds.parent / "ds-ids"
    config = SegmentationConfig.model_validate(
        {
            "name": "rgb_masks",
            "model": {"name": "fcn_resnet50", "num_classes": 3},
            "data": {"base_dir": str(out), "num_workers": 0},
            "training": {"epochs": 1, "batch_size": 1, "learning_rate": 0.001},
        }
    )
    # The mask's own size, so the reader's nearest-neighbour resize moves nothing.
    dataset = SegmentationDataset(
        out / "train" / "images",
        out / "train" / "masks",
        image_size=3,
        ignore_index=config.data.ignore_index,
        transform_cfg=config.data.transforms,
        preprocessing_cfg=config.data.preprocessing,
        is_train=False,
    )

    _, mask = dataset[0]

    np.testing.assert_array_equal(mask.numpy(), A_IDS.astype(np.int64))


def test_build_keeps_a_custom_layout(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _image(root / "training" / "img" / "a.png", 3)
    _save(root / "training" / "gt" / "a.png", A_COLORS)
    analysis = _analyze(
        root, split_dirs={"train": "training"}, images_subdir="img", masks_subdir="gt"
    )

    build_rgb_mask_import(analysis, MAP, "ds-ids")

    out = tmp_path / "ds-ids" / "training"
    assert (out / "img" / "a.png").is_file()
    np.testing.assert_array_equal(_ids(out / "gt" / "a.png"), A_IDS)


def test_build_refuses_a_taken_destination_or_a_changed_dataset(ds: Path) -> None:
    analysis = _analyze(ds)
    (ds.parent / "taken").mkdir()

    with pytest.raises(RgbMaskError) as taken:
        build_rgb_mask_import(analysis, MAP, "taken")
    _save(ds / "train" / "masks" / "a.png", [[R, R], [R, R]])
    with pytest.raises(RgbMaskChangedError) as changed:
        build_rgb_mask_import(analysis, MAP, "ds-ids")

    assert taken.value.code == "rgbmask.dest_exists"
    assert changed.value.code == "rgbmask.base_changed"
    assert not (ds.parent / "ds-ids").exists()


def test_build_cancel_leaves_nothing_behind(ds: Path) -> None:
    token = CancellationToken()
    token.cancel()

    assert build_rgb_mask_import(_analyze(ds), MAP, "ds-ids", token=token) is None
    assert sorted(p.name for p in ds.parent.iterdir()) == ["ds"]
    assert analyze_rgb_masks(ds, token=token) is None
