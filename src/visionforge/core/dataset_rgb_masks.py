"""Convert color (RGB) segmentation masks to masks of class ids, as a new dataset (ADR-285).

The segmentation trainer reads a mask as one class id per pixel (mode ``L`` or
``P``) and refuses an RGB one: a color names no id until someone says which. This
module takes that color → id map explicitly and writes a sibling dataset whose
masks are ids. As with the other derived datasets (ADR-166 to 169) the original is
only read, and the result is published with one rename.

* :func:`analyze_rgb_masks` pairs images and masks the way the mask analysis does
  (:func:`visionforge.core.mask_stats.list_pairs`) and opens every mask once,
  counting the pixels of each color in the RGB ones.
* :func:`build_rgb_mask_import` refuses without a map, and with a map that leaves
  out a color the masks have, listing the colors with their pixel counts; it never
  picks the nearest color. Then it links the images, writes each RGB mask as an
  8-bit PNG of ids and links the masks that already hold ids.

An RGBA mask is matched on its RGB: the alpha channel is dropped. Only paired
files are written; images without a mask and masks without an image are left out
and reported.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from PIL import Image

from visionforge.core.cancellation import CancellationToken, is_cancelled
from visionforge.core.dataset_derived import (
    REGISTRY_SCHEMA,
    DerivedError,
    ProgressCounter,
    ensure_unchanged,
    link_or_copy,
    prepare_destination,
    publish,
    write_registry,
)
from visionforge.core.dataset_explorer import SPLIT_NAMES
from visionforge.core.dataset_fingerprint import fingerprint_dataset
from visionforge.core.image_quality import DECODE_ERRORS
from visionforge.core.mask_stats import list_pairs

Color = tuple[int, int, int]

COLOR_MODES = ("RGB", "RGBA")
# Masks are 8-bit ``L`` PNGs.
MAX_MASK_ID = 255
MAX_REPORTED = 200
# How many colors an error lists; the count says how many there are in all.
MAX_COLORS_LISTED = 20

# Why a file stays out. The codes are the keys a page translates.
NO_MASK = "no_mask"
NO_IMAGE = "no_image"
UNREADABLE_MASK = "unreadable_mask"

_HEX = re.compile(r"^#([0-9a-fA-F]{6})$")
_TRIPLE = re.compile(r"^\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*$")
_UTF8 = "utf-8"


class RgbMaskError(DerivedError):
    """A refusal with a code the API turns into a translated message."""


class RgbMaskChangedError(RgbMaskError):
    """The dataset changed between the analysis and the write."""


# ── the color map ─────────────────────────────────────────────────────────────


def format_color(color: Color) -> str:
    """``#rrggbb``."""
    return "#{:02x}{:02x}{:02x}".format(*color)


def parse_color(text: str) -> Color:
    """``"#rrggbb"`` or ``"r,g,b"`` as an RGB triple.

    Raises:
        RgbMaskError: ``rgbmask.bad_color`` for anything else.
    """
    if match := _HEX.match(text.strip()):
        return _unpack(int(match.group(1), 16))
    if (match := _TRIPLE.match(text)) and all(int(g) <= 255 for g in match.groups()):
        r, g, b = (int(v) for v in match.groups())
        return r, g, b
    raise RgbMaskError("rgbmask.bad_color", color=text)


def parse_color_map(raw: Mapping[str, object]) -> dict[Color, int]:
    """Color → class id from ``{"#rrggbb" or "r,g,b": id}``.

    Two colors may share an id (that merges them); one color may not appear twice.
    Ids are 0..255, since the masks written are 8-bit.

    Raises:
        RgbMaskError: a bad color, a bad id or a color given twice.
    """
    parsed: dict[Color, int] = {}
    for key, value in raw.items():
        color = parse_color(str(key))
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value <= MAX_MASK_ID
        ):
            raise RgbMaskError("rgbmask.bad_id", color=str(key), id=str(value))
        if color in parsed:
            raise RgbMaskError("rgbmask.duplicate_color", color=format_color(color))
        parsed[color] = value
    return parsed


def load_color_map(path: Path) -> dict[Color, int]:
    """:func:`parse_color_map` of a JSON file holding one object.

    Raises:
        RgbMaskError: unreadable or not a JSON object, or what
            :func:`parse_color_map` refuses.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RgbMaskError("rgbmask.color_map_unreadable", path=str(path)) from exc
    if not isinstance(raw, dict):
        raise RgbMaskError("rgbmask.color_map_unreadable", path=str(path))
    return parse_color_map(raw)


def _pack(rgb: np.ndarray) -> np.ndarray:
    """One ``uint32`` per pixel, ``0xRRGGBB``."""
    channels = rgb.astype(np.uint32)
    packed: np.ndarray = (
        (channels[..., 0] << 16) | (channels[..., 1] << 8) | channels[..., 2]
    )
    return packed


def _packed_color(color: Color) -> int:
    return (color[0] << 16) | (color[1] << 8) | color[2]


def _unpack(value: int) -> Color:
    return (value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF


def describe_colors(pixels: Mapping[Color, int]) -> str:
    """The most frequent colors with their pixel counts, for an error message."""
    ranked = sorted(pixels.items(), key=lambda item: (-item[1], item[0]))
    shown = [f"{format_color(c)} ({n} px)" for c, n in ranked[:MAX_COLORS_LISTED]]
    if len(ranked) > MAX_COLORS_LISTED:
        shown.append("…")
    return ", ".join(shown)


def colors_to_ids(rgb: np.ndarray, color_map: Mapping[Color, int]) -> np.ndarray:
    """The ``uint8`` id mask of an ``[H, W, 3]`` RGB array.

    Raises:
        RgbMaskError: ``rgbmask.unmapped_colors`` if a pixel's color is not in
            ``color_map``.
    """
    packed = _pack(rgb)
    order = sorted(color_map, key=_packed_color)
    keys = np.array([_packed_color(c) for c in order], dtype=np.uint32)
    found = np.isin(packed, keys)
    if not found.all():
        values, counts = np.unique(packed[~found], return_counts=True)
        missing = {_unpack(int(v)): int(n) for v, n in zip(values, counts, strict=True)}
        raise RgbMaskError(
            "rgbmask.unmapped_colors",
            count=len(missing),
            colors=describe_colors(missing),
        )
    ids = np.array([color_map[c] for c in order], dtype=np.uint8)
    out: np.ndarray = ids[np.searchsorted(keys, packed)]
    return out


# ── the analysis ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class MaskPairFile:
    """One image/mask pair, by path relative to the dataset."""

    split: str
    image_rel: str
    mask_rel: str
    color: bool


@dataclass
class RgbMaskAnalysis:
    """What reading the dataset found; input of :func:`build_rgb_mask_import`."""

    root: Path
    fingerprint: dict[str, Any]
    split_dirs: dict[str, str]
    images_subdir: str
    masks_subdir: str
    pairs: list[MaskPairFile]
    # Pixels of each color over every RGB mask.
    colors: dict[Color, int]
    skipped: Counter[str] = field(default_factory=Counter)
    listed: list[dict[str, str]] = field(default_factory=list)

    @property
    def color_masks(self) -> int:
        return sum(1 for p in self.pairs if p.color)

    def skip(self, reason: str, split: str, item: str) -> None:
        self.skipped[reason] += 1
        if len(self.listed) < MAX_REPORTED:
            self.listed.append({"split": split, "item": item, "reason": reason})

    def summary(self) -> dict[str, Any]:
        ranked = sorted(self.colors.items(), key=lambda item: (-item[1], item[0]))
        return {
            "base_dir": str(self.root),
            "pairs": len(self.pairs),
            "color_masks": self.color_masks,
            "id_masks": len(self.pairs) - self.color_masks,
            "colors": [{"color": format_color(c), "pixels": n} for c, n in ranked],
            "skipped_by_reason": dict(sorted(self.skipped.items())),
            "listed": self.listed,
        }


def _mask_colors(path: Path) -> tuple[bool, dict[int, int]] | None:
    """``(is color, pixels per packed color)`` of one mask; ``None`` if unreadable."""
    try:
        # The dataset is the user's own pick in the local GUI; it is only read.
        with Image.open(path) as mask:  # NOSONAR pythonsecurity:S6549
            if mask.mode not in COLOR_MODES:
                mask.load()
                return False, {}
            rgb = np.asarray(mask.convert("RGB"))
    except DECODE_ERRORS:
        logger.warning("Could not open {}", path.name)
        return None
    values, counts = np.unique(_pack(rgb), return_counts=True)
    return True, {int(v): int(n) for v, n in zip(values, counts, strict=True)}


def analyze_rgb_masks(
    root: Path,
    split_dirs: Mapping[str, str] | None = None,
    *,
    images_subdir: str = "images",
    masks_subdir: str = "masks",
    token: CancellationToken | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> RgbMaskAnalysis | None:
    """Pair images and masks and count the colors of the RGB masks. ``None`` if cancelled.

    ``split_dirs`` maps a split to its folder; by default ``train``, ``val`` and
    ``test`` are folders of the same name.

    Raises:
        RgbMaskError: the folder is missing or has no image/mask pair.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise RgbMaskError("rgbmask.source_missing", path=str(root))
    dirs = dict(split_dirs or {s: s for s in SPLIT_NAMES})
    fingerprint = fingerprint_dataset(root).to_dict()
    pairs, splits = list_pairs(root, dirs, images_subdir, masks_subdir)
    if not pairs:
        raise RgbMaskError("rgbmask.no_pairs", path=str(root))
    analysis = RgbMaskAnalysis(
        root, fingerprint, dirs, images_subdir, masks_subdir, [], {}
    )
    for split, info in splits.items():
        for stem in info["no_mask"]:
            analysis.skip(NO_MASK, split, stem)
        for stem in info["no_image"]:
            analysis.skip(NO_IMAGE, split, stem)
    packed: Counter[int] = Counter()
    progress = ProgressCounter(len(pairs), on_progress)
    for pair in pairs:
        if is_cancelled(token):
            return None
        read = _mask_colors(pair.mask)
        mask_rel = pair.mask.relative_to(root).as_posix()
        if read is None:
            analysis.skip(UNREADABLE_MASK, pair.split, mask_rel)
        else:
            packed.update(read[1])
            analysis.pairs.append(
                MaskPairFile(
                    pair.split,
                    pair.image.relative_to(root).as_posix(),
                    mask_rel,
                    read[0],
                )
            )
        progress.tick()
    analysis.colors = {_unpack(v): n for v, n in sorted(packed.items())}
    return analysis


# ── writing ───────────────────────────────────────────────────────────────────


def _checked_map(
    analysis: RgbMaskAnalysis, color_map: Mapping[Color, int] | None
) -> Mapping[Color, int]:
    """``color_map``, once it covers every color the masks have."""
    if not analysis.color_masks:
        raise RgbMaskError("rgbmask.nothing_to_convert")
    if not color_map:
        raise RgbMaskError(
            "rgbmask.no_color_map",
            count=len(analysis.colors),
            colors=describe_colors(analysis.colors),
        )
    missing = {c: n for c, n in analysis.colors.items() if c not in color_map}
    if missing:
        raise RgbMaskError(
            "rgbmask.unmapped_colors",
            count=len(missing),
            colors=describe_colors(missing),
        )
    return color_map


def build_rgb_mask_import(
    analysis: RgbMaskAnalysis,
    color_map: Mapping[Color, int] | None,
    dest_name: str,
    *,
    token: CancellationToken | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    link: Callable[[Path, Path], None] = os.link,
    parent: Path | None = None,
) -> dict[str, Any] | None:
    """Write the dataset with id masks next to the original. ``None`` if cancelled.

    ``parent`` is the folder the result is created in; ``None`` means next to the
    source.

    Raises:
        RgbMaskError: no RGB mask to convert; no map, or a map missing a color
            the masks have (both list the colors); bad or existing destination
            name; the dataset changed since the analysis.
    """
    checked = _checked_map(analysis, color_map)
    parent = parent if parent is not None else analysis.root.parent
    dest = prepare_destination(
        parent,
        dest_name,
        error=RgbMaskError,
        bad_name_code="rgbmask.bad_dest_name",
        exists_code="rgbmask.dest_exists",
    )

    def changed() -> RgbMaskChangedError:
        return RgbMaskChangedError("rgbmask.base_changed")

    ensure_unchanged(analysis.root, analysis.fingerprint, error=changed)

    def write(tmp: Path) -> dict[str, Any] | None:
        return _write(analysis, checked, tmp, token, on_progress, link)

    result: dict[str, Any] | None = publish(
        parent, dest, write, error=RgbMaskError, exists_code="rgbmask.dest_exists"
    )
    if result is None:
        return None
    result["path"] = str(dest)
    return result


def _write(
    analysis: RgbMaskAnalysis,
    color_map: Mapping[Color, int],
    tmp: Path,
    token: CancellationToken | None,
    on_progress: Callable[[int, int], None] | None,
    link: Callable[[Path, Path], None],
) -> dict[str, Any] | None:
    progress = ProgressCounter(len(analysis.pairs), on_progress)
    methods: Counter[str] = Counter()
    per_split = {s: {"pairs": 0, "converted": 0} for s in analysis.split_dirs}
    root = analysis.root
    tmp.mkdir()
    for pair in analysis.pairs:
        if is_cancelled(token):
            return None
        folder = tmp / analysis.split_dirs[pair.split]
        images_dir = folder / analysis.images_subdir
        masks_dir = folder / analysis.masks_subdir
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        image = Path(pair.image_rel)
        methods[link_or_copy(root / image, images_dir / image.name, link=link)] += 1
        mask = Path(pair.mask_rel)
        if pair.color:
            # A color the analysis did not see (the fingerprint may be unavailable)
            # raises rgbmask.unmapped_colors here, and publish removes the folder.
            with Image.open(root / mask) as source:  # NOSONAR pythonsecurity:S6549
                ids = colors_to_ids(np.asarray(source.convert("RGB")), color_map)
            Image.fromarray(ids).save(masks_dir / f"{mask.stem}.png")
            per_split[pair.split]["converted"] += 1
        else:
            methods[link_or_copy(root / mask, masks_dir / mask.name, link=link)] += 1
        per_split[pair.split]["pairs"] += 1
        progress.tick()
    registry = _registry(analysis, color_map, per_split, methods)
    write_registry(tmp, registry)
    if is_cancelled(token):
        return None
    return {
        "registry": registry,
        "pairs": registry["counts"]["pairs"],
        "converted": registry["counts"]["converted"],
        "files_linked": methods.get("link", 0),
        "files_copied": methods.get("copy", 0),
    }


def _registry(
    analysis: RgbMaskAnalysis,
    color_map: Mapping[Color, int],
    per_split: dict[str, dict[str, int]],
    methods: Counter[str],
) -> dict[str, Any]:
    return {
        "schema_version": REGISTRY_SCHEMA,
        "kind": "rgb_mask_import",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": "segmentation",
        "derived_from": {
            "path": str(analysis.root),
            "fingerprint": analysis.fingerprint,
        },
        "color_map": [
            {
                "color": format_color(color),
                "id": class_id,
                "pixels": analysis.colors.get(color, 0),
            }
            for color, class_id in sorted(
                color_map.items(), key=lambda item: (item[1], item[0])
            )
        ],
        "alpha": "dropped",
        "counts": {
            "pairs": sum(s["pairs"] for s in per_split.values()),
            "converted": sum(s["converted"] for s in per_split.values()),
            "per_split": per_split,
            "skipped_by_reason": dict(sorted(analysis.skipped.items())),
            "listed": analysis.listed,
        },
        "files_linked": methods.get("link", 0),
        "files_copied": methods.get("copy", 0),
    }


__all__ = [
    "COLOR_MODES",
    "MAX_COLORS_LISTED",
    "MAX_MASK_ID",
    "NO_IMAGE",
    "NO_MASK",
    "UNREADABLE_MASK",
    "Color",
    "MaskPairFile",
    "RgbMaskAnalysis",
    "RgbMaskChangedError",
    "RgbMaskError",
    "analyze_rgb_masks",
    "build_rgb_mask_import",
    "colors_to_ids",
    "describe_colors",
    "format_color",
    "load_color_map",
    "parse_color",
    "parse_color_map",
]
