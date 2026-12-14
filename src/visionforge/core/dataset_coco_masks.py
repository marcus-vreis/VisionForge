"""Import the polygons of a COCO folder as a segmentation dataset (ADR-285).

The detection import (:mod:`visionforge.core.dataset_coco_import`, ADR-169) keeps
only boxes. Read with ``analyze_coco_import(root, masks=True)``, the analysis keeps
each annotation's polygons instead, and :func:`build_coco_mask_import` draws them
into one 8-bit PNG of class ids per image, in the layout the segmentation trainer
reads: ``<split>/images`` and ``<split>/masks``, paired by file stem. Finding the
files, the splits and the numbering of the categories are the detection import's;
the category with YOLO id ``k`` gets mask id ``k + 1``, because 0 is background.

How the pixels are decided (each rule is a test on hand-counted pixels):

* A pixel belongs to a polygon when its centre ``(x + 0.5, y + 0.5)`` is inside it
  by the even-odd rule. A centre on a left or top edge is in, on a right or bottom
  edge is out, so a polygon with integer corners covers exactly its area. The
  polygons of one annotation are united.
* A pixel claimed by two different categories becomes ``ignore_index``; the same
  category twice keeps it. The order of the annotations decides nothing.
* A crowd region (``iscrowd`` 1) becomes ``ignore_index`` over any category: COCO
  marks it as a group of objects whose pixels evaluation ignores.
* RLE is not decoded. An image with an annotation in RLE (what crowd regions
  usually are), without a polygon or with a malformed one is left out and
  reported by the analysis; drawing the others would teach background where the
  missing object is.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.dataset_coco import MAX_REPORTED, CocoError
from visionforge.core.dataset_coco_import import (
    ImportAnalysis,
    ImportPlan,
    ImportRegion,
    SourcePlan,
    check_import_unchanged,
)
from visionforge.core.dataset_derived import (
    CLASSES_TXT,
    REGISTRY_SCHEMA,
    ProgressCounter,
    claim_name,
    link_or_copy,
    prepare_destination,
    publish,
    write_registry,
)
from visionforge.core.dataset_explorer import SPLIT_NAMES

BACKGROUND_ID = 0
BACKGROUND_NAME = "background"
# The default of SegmentationConfig.data.ignore_index.
DEFAULT_IGNORE_INDEX = 255
# Masks are 8-bit ``L`` PNGs.
MAX_MASK_ID = 255

_BAD_DEST = "coco.bad_dest_name"
_DEST_EXISTS = "coco.dest_exists"
_UTF8 = "utf-8"


# ── drawing ───────────────────────────────────────────────────────────────────


def rasterize_polygon(polygon: Sequence[float], width: int, height: int) -> np.ndarray:
    """Boolean ``[height, width]`` mask of the pixels whose centre is inside ``polygon``.

    ``polygon`` is COCO's flat ``x0, y0, x1, y1, ...`` in pixels, closed implicitly.
    Even-odd rule on each row of pixel centres; an edge spans the rows whose centre
    ``y`` satisfies ``min(y0, y1) <= y < max(y0, y1)``, and between two crossings
    ``xa <= x < xb`` is inside. Parts outside the image are cut off.
    """
    xs = np.asarray(polygon[0::2], dtype=np.float64)
    ys = np.asarray(polygon[1::2], dtype=np.float64)
    first = max(0, math.ceil(float(ys.min()) - 0.5))
    stop = min(height, math.ceil(float(ys.max()) - 0.5))
    if first >= stop or width <= 0:
        return np.zeros((height, width), dtype=bool)
    xe, ye = np.roll(xs, -1), np.roll(ys, -1)
    rows = np.arange(first, stop)
    centre = rows[:, None] + 0.5
    spans = (np.minimum(ys, ye) <= centre) & (centre < np.maximum(ys, ye))
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = xs + (centre - ys) * (xe - xs) / (ye - ys)
    crossings = np.sort(np.where(spans, crossings, np.inf), axis=1)
    # A closed polygon crosses each row an even number of times, at most len - 1
    # when the vertex count is odd, so the pairs fit in the first 2 * (n // 2).
    pairs = 2 * (len(xs) // 2)
    starts, ends = crossings[:, 0:pairs:2], crossings[:, 1:pairs:2]
    lo = np.clip(np.ceil(starts - 0.5), 0, width)
    hi = np.clip(np.ceil(ends - 0.5), 0, width)
    filled = np.isfinite(ends) & (hi > lo)
    row_ids = np.broadcast_to(rows[:, None] - first, starts.shape)[filled]
    # +1 where a run starts, -1 where it ends: the running sum is the inside.
    edges = np.zeros((stop - first, width + 1), dtype=np.int32)
    np.add.at(edges, (row_ids, lo[filled].astype(np.intp)), 1)
    np.add.at(edges, (row_ids, hi[filled].astype(np.intp)), -1)
    inside = np.zeros((height, width), dtype=bool)
    inside[first:stop] = np.cumsum(edges, axis=1)[:, :width] > 0
    return inside


def paint_mask(
    regions: Sequence[ImportRegion],
    ids: Mapping[int, int],
    width: int,
    height: int,
    ignore_index: int,
) -> tuple[np.ndarray, int]:
    """The ``uint8`` id mask of one image, and how many pixels two categories claimed.

    ``ids`` maps a COCO category id to its mask id. Unclaimed pixels are
    background (0); see the module docstring for overlaps and crowd regions.
    """
    label = np.zeros((height, width), dtype=np.uint8)
    conflict = np.zeros((height, width), dtype=bool)
    crowd = np.zeros((height, width), dtype=bool)
    for cid, is_crowd, polygons in regions:
        drawn = np.zeros((height, width), dtype=bool)
        for polygon in polygons:
            drawn |= rasterize_polygon(polygon, width, height)
        if is_crowd:
            crowd |= drawn
            continue
        mask_id = ids[cid]
        conflict |= drawn & (label != BACKGROUND_ID) & (label != mask_id)
        label[drawn & (label == BACKGROUND_ID)] = mask_id
    label[conflict] = ignore_index
    label[crowd] = ignore_index
    return label, int(conflict.sum())


# ── writing ───────────────────────────────────────────────────────────────────


def mask_ids(plan: ImportPlan) -> dict[int, int]:
    """COCO category id → mask id: the YOLO numbering moved up one for background."""
    return {m.coco_id: m.yolo_id + 1 for m in plan.mapping}


def _check_ignore_index(plan: ImportPlan, ignore_index: int) -> None:
    num_classes = len(plan.mapping) + 1
    if not num_classes <= ignore_index <= MAX_MASK_ID:
        raise CocoError(
            "coco.bad_ignore_index",
            ignore=ignore_index,
            num_classes=num_classes,
            last=num_classes - 1,
        )


def build_coco_mask_import(
    analysis: ImportAnalysis,
    plan: ImportPlan,
    dest_name: str,
    *,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    token: CancellationToken | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    link: Callable[[Path, Path], None] = os.link,
    parent: Path | None = None,
) -> dict[str, Any] | None:
    """Write the segmentation dataset next to the picked folder. ``None`` if cancelled.

    ``analysis`` must come from ``analyze_coco_import(root, masks=True)``.
    ``parent`` is the folder the result is created in; ``None`` means next to the
    source.

    Raises:
        CocoError: the plan is not ready; no image kept has a polygon;
            ``ignore_index`` is a class id or above 255; bad or existing
            destination name; the folder changed since the analysis.
    """
    if not analysis.masks:
        raise ValueError(
            "build_coco_mask_import needs analyze_coco_import(masks=True)."
        )
    plan.require_ready()
    if not any(image.regions for e in plan.active for image in e.source.images):
        raise CocoError("coco.no_polygons")
    _check_ignore_index(plan, ignore_index)
    root = analysis.root
    parent = parent if parent is not None else root.parent
    dest = prepare_destination(
        parent,
        dest_name,
        error=CocoError,
        bad_name_code=_BAD_DEST,
        exists_code=_DEST_EXISTS,
    )
    check_import_unchanged(analysis)

    def write(tmp: Path) -> dict[str, Any] | None:
        return _write(analysis, plan, ignore_index, tmp, token, on_progress, link)

    result: dict[str, Any] | None = publish(
        parent, dest, write, error=CocoError, exists_code=_DEST_EXISTS
    )
    if result is None:
        return None
    result["path"] = str(dest)
    return result


class _Tally:
    """What the write found: files linked or copied, regions, overlaps."""

    def __init__(self) -> None:
        self.methods: Counter[str] = Counter()
        self.per_split = {s: {"images": 0, "regions": 0} for s in SPLIT_NAMES}
        self.overlap_images = 0
        self.overlap_pixels = 0
        self.overlap_listed: list[dict[str, Any]] = []

    def overlap(self, split: str, name: str, pixels: int) -> None:
        self.overlap_images += 1
        self.overlap_pixels += pixels
        if len(self.overlap_listed) < MAX_REPORTED:
            self.overlap_listed.append(
                {"split": split, "image": name, "pixels": pixels}
            )


def _write_split(
    analysis: ImportAnalysis,
    entry: SourcePlan,
    ids: Mapping[int, int],
    ignore_index: int,
    tmp: Path,
    tally: _Tally,
    step: Callable[[], bool],
    link: Callable[[Path, Path], None],
) -> bool:
    """Link one JSON's images and draw their masks. ``False`` if cancelled."""
    split = str(entry.split)
    images_dir = tmp / split / "images"
    masks_dir = tmp / split / "masks"
    images_dir.mkdir(parents=True)
    masks_dir.mkdir(parents=True)
    # Marking each stem's ``.txt`` as taken keeps stems unique: masks pair by stem.
    taken: set[str] = set()
    for image in entry.source.images:
        if not step():
            return False
        digest = hashlib.sha256(image.file_name.encode(_UTF8)).hexdigest()
        name = claim_name(taken, Path(image.file_name).name, digest, with_label=True)
        tally.methods[
            link_or_copy(analysis.root / image.src_rel, images_dir / name, link=link)
        ] += 1
        width, height = image.size
        label, overlaps = paint_mask(image.regions, ids, width, height, ignore_index)
        Image.fromarray(label).save(masks_dir / f"{Path(name).stem}.png")
        tally.per_split[split]["images"] += 1
        tally.per_split[split]["regions"] += len(image.regions)
        if overlaps:
            tally.overlap(split, name, overlaps)
    return True


def _write(
    analysis: ImportAnalysis,
    plan: ImportPlan,
    ignore_index: int,
    tmp: Path,
    token: CancellationToken | None,
    on_progress: Callable[[int, int], None] | None,
    link: Callable[[Path, Path], None],
) -> dict[str, Any] | None:
    progress = ProgressCounter(
        sum(len(e.source.images) for e in plan.active), on_progress
    )
    tally = _Tally()
    ids = mask_ids(plan)

    def step() -> bool:
        if is_cancelled(token):
            return False
        progress.tick()
        return True

    tmp.mkdir()
    for entry in plan.active:
        if not _write_split(analysis, entry, ids, ignore_index, tmp, tally, step, link):
            return None
    classes = [BACKGROUND_NAME, *plan.classes]
    (tmp / CLASSES_TXT).write_text(
        "\n".join(classes) + "\n", encoding=_UTF8, newline="\n"
    )
    registry = _registry(analysis, plan, ignore_index, classes, tally)
    write_registry(tmp, registry)
    if is_cancelled(token):
        return None
    return {
        "registry": registry,
        "images": registry["counts"]["images"],
        "regions": registry["counts"]["regions"],
        "classes": classes,
        "num_classes": len(classes),
        "ignore_index": ignore_index,
        "files_linked": tally.methods.get("link", 0),
        "files_copied": tally.methods.get("copy", 0),
    }


def _registry(
    analysis: ImportAnalysis,
    plan: ImportPlan,
    ignore_index: int,
    classes: list[str],
    tally: _Tally,
) -> dict[str, Any]:
    skipped: Counter[str] = Counter()
    adjusted: Counter[str] = Counter()
    listed: list[dict[str, str]] = []
    for entry in plan.active:
        skipped.update(entry.source.report.skipped)
        adjusted.update(entry.source.report.adjusted)
        listed.extend(entry.source.report.listed)
    ids = mask_ids(plan)
    return {
        "schema_version": REGISTRY_SCHEMA,
        "kind": "coco_mask_import",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": "segmentation",
        "derived_from": {
            "path": str(analysis.root),
            "fingerprint": analysis.fingerprint,
        },
        "classes": classes,
        "num_classes": len(classes),
        "ignore_index": ignore_index,
        "mapping": [
            {
                "coco_id": m.coco_id,
                "mask_id": ids[m.coco_id],
                "name": m.name,
                "original_name": m.original_name,
            }
            for m in plan.mapping
        ],
        "sources": [
            {
                "json": e.source.name,
                "split": e.split,
                "images_dir": e.source.images_dir,
                "images_listed": e.source.images_listed,
                "images_kept": len(e.source.images),
                "annotations": e.source.annotations,
                "regions": sum(len(i.regions) for i in e.source.images),
            }
            for e in plan.active
        ],
        "skipped_json": [e.source.name for e in plan.entries if e.skipped],
        "ignored_json": analysis.ignored,
        "counts": {
            "images": sum(s["images"] for s in tally.per_split.values()),
            "regions": sum(s["regions"] for s in tally.per_split.values()),
            "per_split": tally.per_split,
            "overlap_images": tally.overlap_images,
            "overlap_pixels": tally.overlap_pixels,
            "overlap_listed": tally.overlap_listed,
            "skipped_by_reason": dict(sorted(skipped.items())),
            "adjusted_by_reason": dict(sorted(adjusted.items())),
            "listed": listed[:MAX_REPORTED],
        },
        "files_linked": tally.methods.get("link", 0),
        "files_copied": tally.methods.get("copy", 0),
    }


__all__ = [
    "BACKGROUND_ID",
    "BACKGROUND_NAME",
    "DEFAULT_IGNORE_INDEX",
    "MAX_MASK_ID",
    "build_coco_mask_import",
    "mask_ids",
    "paint_mask",
    "rasterize_polygon",
]
