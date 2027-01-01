"""Read-only dataset explorer: index, distributions, thumbnails and integrity scan.

Phase 1 of the datasets surface (ADR-165). Two layouts are understood, the two the
GUI already accepts: an ImageFolder (``<split>/<class>/<image>``) and a YOLO
detection dataset (``images/<split>`` + ``labels/<split>`` or the transposed one,
resolved by :func:`resolve_yolo_split`). Nothing here writes to the dataset.

Two costs are kept apart on purpose:

* :func:`build_index` only lists directories and reads label files. It is cheap
  enough to run on every open, and it feeds the gallery and the class/split counts.
* :func:`scan_integrity` opens and hashes every image. It is the expensive pass, so
  it takes a cancellation token, reports progress and stops at ``max_images``.
"""

from __future__ import annotations

import glob
import io
import math
import os
import threading
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from visionforge.core.box_stats import BoxTally
from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.dataset_audit import _verified_image_digest
from visionforge.core.detection_data import resolve_yolo_split
from visionforge.core.detection_images import detection_image_formats
from visionforge.core.image_quality import ImageQuality, QualityTally, measure_quality
from visionforge.core.near_duplicates import (
    MAX_DISTANCE as NEAR_MAX_DISTANCE,
)
from visionforge.core.near_duplicates import (
    NearImage,
    difference_hash,
    near_duplicate_groups,
)
from visionforge.utils.messages import tr

ExplorerTask = Literal["classification", "detection"]

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
SPLIT_NAMES = ("train", "val", "test")

DEFAULT_SCAN_LIMIT = 20_000
MAX_SCAN_LIMIT = 500_000
MAX_REPORTED = 200
MAX_PAGE = 200
# Why an image of a split is not in the index; the code the page translates.
IN_SUBFOLDER = "in_subfolder"
THUMB_MIN, THUMB_MAX = 32, 512

# Longest-side buckets and width/height buckets, as (lo, hi) half-open ranges.
_SIDE_EDGES = (0, 64, 128, 256, 512, 1024, 2048, math.inf)
_ASPECT_EDGES = (0.0, 0.5, 0.75, 0.9, 1.1, 1.34, 1.78, 2.5, math.inf)


@dataclass(frozen=True)
class ExplorerImage:
    """One image of the dataset. ``rel`` is POSIX and relative to the dataset root."""

    split: str
    rel: str
    # Classification: the single folder name. Detection: one entry per box, in
    # file order (so a repeated name is a repeated box).
    classes: tuple[str, ...] = ()
    label_rel: str | None = None


@dataclass(frozen=True)
class LeftOut:
    """An image of a split that the index does not read, and why."""

    split: str
    rel: str
    reason: str = IN_SUBFOLDER

    def to_dict(self) -> dict[str, str]:
        return {"path": self.rel, "split": self.split, "reason": self.reason}


@dataclass
class DatasetIndex:
    """Everything the gallery and the counts need, with no image opened."""

    root: Path
    task: ExplorerTask
    class_names: list[str]
    images: list[ExplorerImage] = field(default_factory=list)
    # split -> (is present on disk)
    present: dict[str, bool] = field(default_factory=dict)
    unlabeled: dict[str, int] = field(default_factory=dict)
    # Detection: images in subfolders of a split. Ultralytics trains on them.
    left_out: list[LeftOut] = field(default_factory=list)


# ── class names ───────────────────────────────────────────────────────────────


def read_yolo_class_names(base: Path) -> list[str]:
    """Names from ``classes.txt``/``names.txt``, else the ``names`` of ``data.yaml``."""
    for candidate in ("classes.txt", "names.txt"):
        path = base / candidate
        if path.is_file():
            names = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if names:
                return names
    for candidate in ("data.yaml", "data.yml"):
        path = base / candidate
        if path.is_file():
            names = _names_from_yaml(path)
            if names:
                return names
    return []


def _names_from_yaml(path: Path) -> list[str]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        return [str(n) for n in names]
    if isinstance(names, dict):
        try:
            ordered = sorted(names.items(), key=lambda kv: int(kv[0]))
        except (TypeError, ValueError):
            return []
        return [str(v) for _, v in ordered]
    return []


# ── index ─────────────────────────────────────────────────────────────────────


def build_index(
    root: Path,
    task: ExplorerTask,
    split_dirs: Mapping[str, str] | None = None,
) -> DatasetIndex:
    """List the dataset without opening a single image.

    ``split_dirs`` maps ``train``/``val``/``test`` to the folder name of an
    ImageFolder dataset (defaults to the same names). YOLO layouts ignore it.

    Raises:
        ValueError: if ``root`` is not a directory or ``task`` is unknown.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Dataset root is not a directory: {root}")
    if task == "classification":
        return _index_classification(root, split_dirs or {})
    if task == "detection":
        return _index_detection(root)
    raise ValueError(f"Unknown explorer task: {task}")


def _image_files(directory: Path, recursive: bool) -> list[Path]:
    """Image files of a directory, sorted; recursive like torchvision's ImageFolder."""
    found: list[Path] = []
    if recursive:
        for current, dirs, files in os.walk(directory, followlinks=False):
            dirs.sort()
            found.extend(
                Path(current) / n
                for n in sorted(files)
                if Path(n).suffix.lower() in IMAGE_EXTS
            )
        return found
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return []
    return [p for p in entries if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def _images_in_subfolders(directory: Path) -> list[str]:
    """Images below the first level of ``directory``, POSIX and relative to it.

    The pattern and the formats are the ones Ultralytics lists a split with
    (``BaseDataset.get_img_files``), which skip hidden files and folders. A flat
    folder costs one listing and never loads Ultralytics for its formats.
    """
    try:
        if not any(entry.is_dir() for entry in directory.iterdir()):
            return []
    except OSError:
        return []
    formats = detection_image_formats()
    found = (
        Path(rel) for rel in glob.glob("**/*.*", root_dir=directory, recursive=True)
    )
    return sorted(
        path.as_posix()
        for path in found
        if len(path.parts) > 1
        and path.suffix.lower().lstrip(".") in formats
        and (directory / path).is_file()
    )


def _index_classification(root: Path, split_dirs: Mapping[str, str]) -> DatasetIndex:
    index = DatasetIndex(root=root, task="classification", class_names=[])
    names: set[str] = set()
    for split in SPLIT_NAMES:
        directory = root / split_dirs.get(split, split)
        index.present[split] = directory.is_dir()
        if not directory.is_dir():
            continue
        for class_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
            names.add(class_dir.name)
            for path in _image_files(class_dir, recursive=True):
                index.images.append(
                    ExplorerImage(
                        split=split,
                        rel=path.relative_to(root).as_posix(),
                        classes=(class_dir.name,),
                    )
                )
    index.class_names = sorted(names)
    return index


def _read_label_ids(label_path: Path) -> list[int]:
    """Class ids of the valid five-field rows (same rule as the trainer's reader)."""
    if not label_path.is_file():
        return []
    ids: list[int] = []
    try:
        text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            ids.append(int(float(parts[0])))
        except ValueError:
            continue
    return ids


def _index_detection(root: Path) -> DatasetIndex:
    declared = read_yolo_class_names(root)
    index = DatasetIndex(root=root, task="detection", class_names=[])
    raw: list[tuple[str, Path, Path, list[int]]] = []
    max_id = -1
    for split in SPLIT_NAMES:
        resolved = resolve_yolo_split(root, split)
        index.present[split] = resolved is not None
        if resolved is None:
            continue
        images_dir, labels_dir = resolved
        index.unlabeled[split] = 0
        for path in _image_files(images_dir, recursive=False):
            label = labels_dir / f"{path.stem}.txt"
            ids = _read_label_ids(label)
            if not ids:
                index.unlabeled[split] += 1
            else:
                max_id = max(max_id, *ids)
            raw.append((split, path, label, ids))
        folder = images_dir.relative_to(root).as_posix()
        index.left_out += [
            LeftOut(split, f"{folder}/{rel}")
            for rel in _images_in_subfolders(images_dir)
        ]
    count = max(len(declared), max_id + 1)
    index.class_names = [
        declared[i] if i < len(declared) else f"class_{i}" for i in range(count)
    ]
    for split, path, label, ids in raw:
        index.images.append(
            ExplorerImage(
                split=split,
                rel=path.relative_to(root).as_posix(),
                classes=tuple(
                    index.class_names[i] if 0 <= i < count else f"class_{i}"
                    for i in ids
                ),
                label_rel=label.relative_to(root).as_posix()
                if label.is_file()
                else None,
            )
        )
    return index


# ── counts and gallery ────────────────────────────────────────────────────────


def summarize(index: DatasetIndex) -> dict[str, Any]:
    """Images per class and split; for detection, boxes per class as well.

    ``left_out`` and ``warnings`` say which images the training reads and these
    counts do not hold.
    """
    below = Counter(entry.split for entry in index.left_out)
    splits: dict[str, dict[str, Any]] = {}
    for split in SPLIT_NAMES:
        in_split = [im for im in index.images if im.split == split]
        per_class: Counter[str] = Counter()
        boxes: Counter[str] = Counter()
        for im in in_split:
            if index.task == "classification":
                per_class.update(im.classes)
            else:
                per_class.update(set(im.classes))
                boxes.update(im.classes)
        splits[split] = {
            "present": index.present.get(split, False),
            "images": len(in_split),
            "per_class": dict(sorted(per_class.items())),
            "boxes": dict(sorted(boxes.items())),
            "unlabeled": index.unlabeled.get(split, 0),
            "in_subfolders": below[split],
        }
    return {
        "task": index.task,
        "class_names": index.class_names,
        "total_images": len(index.images),
        "splits": splits,
        "left_out": {
            "count": len(index.left_out),
            "by_reason": dict(Counter(entry.reason for entry in index.left_out)),
            "listed": [entry.to_dict() for entry in index.left_out[:MAX_REPORTED]],
        },
        "warnings": [
            {
                "code": "images_in_subfolders",
                "message": tr("explorer.images_in_subfolders", n=len(index.left_out)),
            }
        ]
        if index.left_out
        else [],
    }


def select_images(
    index: DatasetIndex,
    *,
    split: str | None = None,
    class_name: str | None = None,
    offset: int = 0,
    limit: int = 60,
) -> tuple[int, list[ExplorerImage]]:
    """One page of the gallery: ``(total matching, the page)``."""
    limit = max(1, min(limit, MAX_PAGE))
    offset = max(0, offset)
    matches = [
        im
        for im in index.images
        if (split is None or im.split == split)
        and (class_name is None or class_name in im.classes)
    ]
    return len(matches), matches[offset : offset + limit]


# ── thumbnails ────────────────────────────────────────────────────────────────


def contained_path(root: Path, rel: str) -> Path:
    """``root / rel`` resolved, refusing anything that leaves ``root``.

    Raises:
        ValueError: on an absolute path, a ``..`` segment or an escaping link.
    """
    if not rel or Path(rel).is_absolute() or ".." in rel.replace("\\", "/").split("/"):
        raise ValueError("path must be relative to the dataset root")
    resolved = (root / rel).resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("path escapes the dataset root")
    return resolved


def render_thumbnail(
    image_path: Path, size: int, label_path: Path | None = None
) -> bytes:
    """A JPEG no larger than ``size`` px on its longest side, boxes drawn if labeled."""
    size = max(THUMB_MIN, min(size, THUMB_MAX))
    with Image.open(image_path) as source:
        source.draft("RGB", (size, size))  # JPEG: decode at reduced scale
        image = source.convert("RGB")
    image.thumbnail((size, size))
    if label_path is not None and label_path.is_file():
        draw = ImageDraw.Draw(image)
        w, h = image.size
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                _, cx, cy, bw, bh = (float(p) for p in parts)
            except ValueError:
                continue
            draw.rectangle(
                (
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                ),
                outline=(255, 64, 64),
                width=2,
            )
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=80)
    return out.getvalue()


# ── integrity scan ────────────────────────────────────────────────────────────


def _bucket(value: float, edges: tuple[float, ...]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i
    return len(edges) - 2


def _edge_label(lo: float, hi: float) -> dict[str, float | None]:
    return {"lo": lo, "hi": None if math.isinf(hi) else hi}


@dataclass
class _SizeTally:
    """Width, height and shape counts of the images that open."""

    widths: list[int] = field(default_factory=list)
    heights: list[int] = field(default_factory=list)
    sizes: Counter[tuple[int, int]] = field(default_factory=Counter)
    side_hist: list[int] = field(default_factory=lambda: [0] * (len(_SIDE_EDGES) - 1))
    aspect_hist: list[int] = field(
        default_factory=lambda: [0] * (len(_ASPECT_EDGES) - 1)
    )

    def add(self, path: Path) -> tuple[int, int] | None:
        """Count the size of ``path``; None (and not counted) if it cannot be opened."""
        try:
            with Image.open(path) as im:
                w, h = im.size
        except (OSError, ValueError, Image.DecompressionBombError):
            w = h = 0
        if w > 0 and h > 0:
            self.widths.append(w)
            self.heights.append(h)
            self.sizes[(w, h)] += 1
            self.side_hist[_bucket(max(w, h), _SIDE_EDGES)] += 1
            self.aspect_hist[_bucket(w / h, _ASPECT_EDGES)] += 1
            return w, h
        return None


def scan_integrity(
    index: DatasetIndex,
    *,
    max_images: int = DEFAULT_SCAN_LIMIT,
    token: CancellationToken | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    near_duplicates: bool = False,
) -> dict[str, Any]:
    """Open and hash images: corrupted files, duplicates, leakage, sizes, quality.

    ``near_duplicates`` adds a second pass that decodes every readable image of
    the first and groups visual near-copies across splits (ADR-228, ADR-231).
    Progress then counts both passes; an image that verifies but fails to decode
    is reported as corrupted.

    At most ``max_images`` are read. Past that limit the scan takes an evenly
    spaced subset (``sampled`` is true), so every split is still represented. A
    duplicate or a leak found in a sample is real; its absence proves nothing, and
    the report says so.

    Cancelling returns what was gathered so far with ``cancelled`` true.
    """
    max_images = max(1, min(max_images, MAX_SCAN_LIMIT))
    total = len(index.images)
    step = max(1, math.ceil(total / max_images)) if total else 1
    chosen = index.images[::step]
    passes = 2 if near_duplicates else 1
    report = _reporter(on_progress, passes * len(chosen))
    report(0)

    root = index.root.resolve()
    found = _Findings()
    if index.task == "detection":
        declared = len(read_yolo_class_names(index.root))
        found.boxes = BoxTally(list(index.class_names), declared)
    scanned, cancelled = _hash_pass(root, chosen, found, token, report)
    near: list[dict[str, Any]] | None = None
    if near_duplicates and not cancelled:
        hashed, cancelled = _near_hashes(
            root,
            found.readable,
            token,
            found.current,
            found.record,
            lambda done: report(len(chosen) + done),
        )
        near = None if cancelled else near_duplicate_groups(hashed)
    duplicate_groups, leakage_groups = _group_report(found.by_hash)
    sampled = step > 1
    return {
        "task": index.task,
        "total_images": total,
        "scanned": scanned,
        "limit": max_images,
        "sampled": sampled,
        "sample_step": step,
        "cancelled": cancelled,
        "complete": not sampled and not cancelled,
        "hash_algorithm": "sha256",
        "corrupted_count": found.corrupted_count,
        "corrupted": found.corrupted,
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_file_count": sum(len(g["files"]) - 1 for g in duplicate_groups),
        "duplicate_groups": duplicate_groups[:MAX_REPORTED],
        "leakage_group_count": len(leakage_groups),
        "leakage_groups": leakage_groups[:MAX_REPORTED],
        # None when not looked for, or when cancelled before the search ended.
        "near_checked": near is not None,
        "near_max_distance": NEAR_MAX_DISTANCE,
        "near_group_count": len(near or []),
        "near_groups": (near or [])[:MAX_REPORTED],
        "sizes": _size_report(
            found.tally.widths,
            found.tally.heights,
            found.tally.sizes,
            found.tally.side_hist,
            found.tally.aspect_hist,
        ),
        # Detection only (ADR-233): what the boxes of the scanned images look like.
        "boxes": found.boxes.report() if found.boxes is not None else None,
        # Brightness, contrast and sharpness outliers (ADR-238).
        "quality": found.quality.report(),
    }


@dataclass
class _Findings:
    """What the hashing pass gathers; ``current`` is the image being read."""

    corrupted: list[dict[str, str]] = field(default_factory=list)
    corrupted_count: int = 0
    by_hash: dict[str, list[ExplorerImage]] = field(
        default_factory=lambda: defaultdict(list)
    )
    tally: _SizeTally = field(default_factory=lambda: _SizeTally())
    readable: list[tuple[ExplorerImage, str]] = field(default_factory=list)
    current: list[ExplorerImage] = field(default_factory=list)
    boxes: BoxTally | None = None
    quality: QualityTally = field(default_factory=lambda: QualityTally())

    def record(self, path: Path, reason: str) -> None:
        """Count a file that does not open; keep the first ``MAX_REPORTED``."""
        self.corrupted_count += 1
        if len(self.corrupted) < MAX_REPORTED:
            item = self.current[0]
            self.corrupted.append(
                {"split": item.split, "path": item.rel, "reason": reason}
            )


def _reporter(
    on_progress: Callable[[int, int], None] | None, total: int
) -> Callable[[int], None]:
    """Progress as ``done`` of ``total``; a no-op when nobody listens."""
    if on_progress is None:
        return lambda done: None
    return lambda done: on_progress(done, total)


def _hash_pass(
    root: Path,
    chosen: list[ExplorerImage],
    found: _Findings,
    token: CancellationToken | None,
    report: Callable[[int], None],
) -> tuple[int, bool]:
    """Verify and hash each image; how many were read, and whether cancelled."""
    scanned = 0
    for item in chosen:
        if is_cancelled(token):
            return scanned, True
        found.current[:] = [item]
        digest = _verified_image_digest(root, root / item.rel, found.record)
        scanned += 1
        quality = None if digest is None else _quality(root / item.rel, found.record)
        if digest is not None and quality is not None:
            found.quality.add(item.split, item.rel, quality)
            found.by_hash[digest].append(item)
            found.readable.append((item, digest))
            size = found.tally.add(root / item.rel)
            if found.boxes is not None:
                label = root / item.label_rel if item.label_rel else None
                found.boxes.add(item.split, item.rel, label, size)
        report(scanned)
    return scanned, False


def _quality(path: Path, record: Callable[[Path, str], None]) -> ImageQuality | None:
    """Measure an image that verified; one that still fails to decode is corrupted."""
    try:
        return measure_quality(path)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        record(path, type(error).__name__)
        return None


def _near_hashes(
    root: Path,
    readable: list[tuple[ExplorerImage, str]],
    token: CancellationToken | None,
    current: list[ExplorerImage],
    record: Callable[[Path, str], None],
    advance: Callable[[int], None],
) -> tuple[list[NearImage], bool]:
    """Decode and dHash the images the first pass could read; True if cancelled."""
    hashed: list[NearImage] = []
    for done, (item, digest) in enumerate(readable, start=1):
        if is_cancelled(token):
            return hashed, True
        current[:] = [item]
        try:
            value = difference_hash(root / item.rel)
        except (
            OSError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as error:
            record(root / item.rel, type(error).__name__)
        else:
            hashed.append(NearImage(item.split, item.rel, value, digest))
        advance(done)
    return hashed, False


def _group_report(
    by_hash: Mapping[str, list[ExplorerImage]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Groups of identical content: all of them, and those spanning several splits."""
    duplicates: list[dict[str, Any]] = []
    leaks: list[dict[str, Any]] = []
    for digest, items in sorted(by_hash.items()):
        if len(items) < 2:
            continue
        splits = sorted({it.split for it in items})
        classes = sorted({c for it in items for c in set(it.classes)})
        group = {
            "hash": digest,
            "splits": splits,
            "classes": classes,
            "files": [{"split": it.split, "path": it.rel} for it in items],
            # Same bytes labeled as different classes: worse than a plain copy.
            "label_conflict": _label_conflict(items),
        }
        duplicates.append(group)
        if len(splits) > 1:
            leaks.append(group)
    return duplicates, leaks


def _label_conflict(items: list[ExplorerImage]) -> bool:
    """True if identical images disagree on their class set."""
    return len({tuple(sorted(set(it.classes))) for it in items}) > 1


def _size_report(
    widths: list[int],
    heights: list[int],
    sizes: Counter[tuple[int, int]],
    side_hist: list[int],
    aspect_hist: list[int],
) -> dict[str, Any]:
    if not widths:
        return {"count": 0}

    def stats(values: list[int]) -> dict[str, float]:
        ordered = sorted(values)
        mid = len(ordered) // 2
        median = (
            ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
        )
        return {
            "min": ordered[0],
            "max": ordered[-1],
            "mean": sum(ordered) / len(ordered),
            "median": median,
        }

    return {
        "count": len(widths),
        "width": stats(widths),
        "height": stats(heights),
        "distinct_sizes": len(sizes),
        "top_sizes": [
            {"width": w, "height": h, "count": n} for (w, h), n in sizes.most_common(8)
        ],
        "side_bins": [
            {**_edge_label(_SIDE_EDGES[i], _SIDE_EDGES[i + 1]), "count": n}
            for i, n in enumerate(side_hist)
        ],
        "aspect_bins": [
            {**_edge_label(_ASPECT_EDGES[i], _ASPECT_EDGES[i + 1]), "count": n}
            for i, n in enumerate(aspect_hist)
        ],
    }


# ── small index cache ─────────────────────────────────────────────────────────


class IndexCache:
    """The last few indexes, so paging the gallery does not re-walk the disk.

    ``put`` is called by the summary (which always rebuilds), ``get`` by the
    gallery. A miss means the caller rebuilds.
    """

    def __init__(self, capacity: int = 4) -> None:
        self._capacity = capacity
        self._items: OrderedDict[tuple[Any, ...], DatasetIndex] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> DatasetIndex | None:
        with self._lock:
            index = self._items.get(key)
            if index is not None:
                self._items.move_to_end(key)
            return index

    def put(self, key: tuple[Any, ...], index: DatasetIndex) -> None:
        with self._lock:
            self._items[key] = index
            self._items.move_to_end(key)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)


__all__ = [
    "DEFAULT_SCAN_LIMIT",
    "IN_SUBFOLDER",
    "MAX_SCAN_LIMIT",
    "DatasetIndex",
    "ExplorerImage",
    "ExplorerTask",
    "IndexCache",
    "LeftOut",
    "build_index",
    "contained_path",
    "read_yolo_class_names",
    "render_thumbnail",
    "scan_integrity",
    "select_images",
    "summarize",
]
