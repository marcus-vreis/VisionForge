"""Images in subfolders of a YOLO split: counted and listed, never lost in silence.

Ultralytics and the K-fold read ``images/<split>`` with its subfolders; the
explorer, the merge and the COCO export read the first level (ADR-165, ADR-167).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from visionforge.blocks.detection_cv import train_images
from visionforge.core import dataset_explorer
from visionforge.core.dataset_coco import (
    CocoError,
    analyze_coco_export,
    build_coco_export,
)
from visionforge.core.dataset_explorer import IN_SUBFOLDER, build_index, summarize
from visionforge.core.dataset_merge import (
    MergeError,
    analyze_merge,
    build_merged_dataset,
    plan_merge,
)


def _add(root: Path, split: str, stem: str, shade: int, suffix: str = ".png") -> None:
    image = root / "images" / split / f"{stem}{suffix}"
    label = root / "labels" / split / f"{stem}.txt"
    for path in (image, label):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (shade, 0, 0)).save(image)
    label.write_text("0 .5 .5 .1 .1\n", encoding="utf-8")


def _dataset(root: Path, shade: int = 0, *, flat: bool = False) -> Path:
    """Two images at the first level; unless ``flat``, three more below it."""
    _add(root, "train", "x", shade)
    _add(root, "val", "v", shade + 1)
    if not flat:
        _add(root, "train", "cam1/y", shade + 2)
        _add(root, "train", "cam1/night/z", shade + 3, ".jpg")
        _add(root, "val", "cam2/w", shade + 4)
    (root / "classes.txt").write_text("cat\n", encoding="utf-8")
    return root


NESTED = [
    "images/train/cam1/night/z.jpg",
    "images/train/cam1/y.png",
    "images/val/cam2/w.png",
]


def test_the_explorer_says_how_many_more_the_training_reads(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "a")
    summary = summarize(build_index(root, "detection"))
    # The counts of what it indexes do not move.
    assert summary["total_images"] == 2
    assert summary["splits"]["train"]["images"] == 1

    assert summary["splits"]["train"]["in_subfolders"] == 2
    assert summary["splits"]["val"]["in_subfolders"] == 1
    left_out = summary["left_out"]
    assert left_out["count"] == 3
    assert left_out["by_reason"] == {IN_SUBFOLDER: 3}
    assert [e["path"] for e in left_out["listed"]] == NESTED
    assert left_out["listed"][0] == {
        "path": NESTED[0],
        "split": "train",
        "reason": IN_SUBFOLDER,
    }
    (warning,) = summary["warnings"]
    assert warning["code"] == "images_in_subfolders"
    assert " 3 " in warning["message"]


def test_the_count_is_what_the_trainers_read(tmp_path: Path) -> None:
    from ultralytics.data.base import BaseDataset

    root = _dataset(tmp_path / "a")
    train = root / "images" / "train"
    # Not images for the training either: a note, a hidden folder, a hidden file.
    (train / "cam1" / "notes.txt").write_text("x", encoding="utf-8")
    (train / ".thumbs").mkdir()
    Image.new("RGB", (16, 16)).save(train / ".thumbs" / "t.png")
    Image.new("RGB", (16, 16)).save(train / "cam1" / "._y.png")
    index = build_index(root, "detection")
    indexed = [i for i in index.images if i.split == "train"]
    below = [i for i in index.left_out if i.split == "train"]

    reader = BaseDataset.__new__(BaseDataset)
    reader.prefix, reader.fraction = "", 1.0
    read = reader.get_img_files(str(train))
    assert {Path(f).relative_to(root).as_posix() for f in read} == (
        {i.rel for i in indexed} | {i.rel for i in below}
    )


def test_the_kfold_reads_the_same_images(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "a")
    index = build_index(root, "detection")
    _, _, images = train_images(root)
    train = summarize(index)["splits"]["train"]
    assert len(images) == train["images"] + train["in_subfolders"] == 3


def test_a_dataset_without_subfolders_says_nothing_and_asks_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never() -> frozenset[str]:
        raise AssertionError("loaded Ultralytics to open a flat dataset")

    monkeypatch.setattr(dataset_explorer, "detection_image_formats", never)
    root = _dataset(tmp_path / "a", flat=True)
    index = build_index(root, "detection")
    assert index.left_out == []
    summary = summarize(index)
    assert summary["left_out"] == {"count": 0, "by_reason": {}, "listed": []}
    assert summary["warnings"] == []


def test_class_subfolders_of_a_classification_dataset_are_all_read(
    tmp_path: Path,
) -> None:
    path = tmp_path / "train" / "cat" / "cam1" / "x.png"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(path)
    summary = summarize(build_index(tmp_path, "classification"))
    assert summary["total_images"] == 1
    assert summary["left_out"]["count"] == 0


def test_the_merge_lists_them_as_dropped(tmp_path: Path) -> None:
    a, b = _dataset(tmp_path / "a"), _dataset(tmp_path / "b", 100)
    analysis = analyze_merge(a, "detection", b)
    assert analysis is not None
    plan = plan_merge(analysis, None)
    summary = plan.summary()
    assert summary["images_total"] == 4
    assert summary["dropped_count"] == 6
    assert summary["dropped_by_reason"] == {IN_SUBFOLDER: 6}
    assert [d.path for d in plan.dropped if d.side == "b"] == NESTED

    built = build_merged_dataset(analysis, plan, "out")
    assert built is not None
    counts = built["registry"]["counts"]
    assert counts["found"] == {"a": 5, "b": 5}
    assert counts["images"] + sum(counts["images_dropped"].values()) == 10
    # Names and folders of the result are the ones of before.
    written = {
        p.relative_to(built["path"]).as_posix()
        for p in (Path(built["path"]) / "images").rglob("*.png")
    }
    assert len(written) == 4
    assert all(len(Path(p).parts) == 3 for p in written)


def test_the_coco_export_lists_them_as_excluded(tmp_path: Path) -> None:
    analysis = analyze_coco_export(_dataset(tmp_path / "a"))
    assert analysis is not None
    summary = analysis.summary()
    assert summary["images"] == 2
    assert summary["excluded"] == 3
    assert summary["excluded_by_reason"] == {IN_SUBFOLDER: 3}
    assert [e["path"] for e in summary["excluded_listed"]] == NESTED
    built = build_coco_export(analysis, "out")
    assert built is not None
    assert built["registry"]["counts"]["excluded_by_reason"] == {IN_SUBFOLDER: 3}


def test_a_dataset_with_nothing_at_the_first_level_is_refused_saying_why(
    tmp_path: Path,
) -> None:
    only = tmp_path / "only"
    _add(only, "train", "cam1/y", 1)
    with pytest.raises(MergeError) as merge:
        analyze_merge(_dataset(tmp_path / "a", 50), "detection", only)
    assert merge.value.code == "merge.only_subfolders"
    with pytest.raises(CocoError) as export:
        analyze_coco_export(only)
    assert export.value.code == "coco.only_subfolders"
