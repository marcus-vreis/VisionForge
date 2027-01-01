"""Read-only checks for exact image duplicates and subject leakage across splits."""

from __future__ import annotations

import csv
import hashlib
import os
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from PIL import Image

from visionforge.core.near_duplicates import (
    MAX_DISTANCE as NEAR_MAX_DISTANCE,
)
from visionforge.core.near_duplicates import (
    NearImage,
    difference_hash,
    near_duplicate_groups,
)
from visionforge.utils.messages import tr

_IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".ppm",
    ".bmp",
    ".pgm",
    ".tif",
    ".tiff",
    ".webp",
}


def _relative_path(value: str) -> Path:
    path = Path(value)
    if (
        not value
        or value.startswith("/")
        or path.is_absolute()
        or PureWindowsPath(value).drive
        or ".." in path.parts
        or "\\" in value
    ):
        raise ValueError(f"Expected a safe relative POSIX path: {value!r}")
    return path


def load_group_manifest(
    root: Path,
    manifest: Path,
    image_paths: Sequence[Path],
    *,
    allow_other_images: bool = False,
    unreadable: Collection[str] = (),
) -> list[str]:
    """Read an exact path,group CSV mapping in the supplied image order.

    Args:
        unreadable: relative paths the caller found in the dataset but could not
            read; a row for one of them is accepted and left out of the result.

    Raises:
        ValueError: if the manifest or paths escape root, or CSV coverage is not exact.
    """
    root = root.absolute()
    resolved_root = root.resolve(strict=True)
    expected = _expected_manifest_images(root, resolved_root, image_paths)
    manifest_path = (root / manifest).resolve()  # absolute manifests replace root
    if not manifest_path.is_relative_to(resolved_root):
        raise ValueError(tr("audit.manifest_outside_root", path=manifest, root=root))
    groups: dict[str, str] = {}
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["path", "group"]:
            raise ValueError("Group manifest must have exactly the columns path,group")
        for number, row in enumerate(reader, start=2):
            raw_path = row.get("path") or ""
            relative = _relative_path(raw_path).as_posix()
            group = (row.get("group") or "").strip()
            if None in row or not group:
                raise ValueError(f"Invalid group manifest row {number}: group required")
            if relative in groups:
                raise ValueError(f"Duplicate group manifest path: {relative}")
            if (
                relative not in expected
                and relative not in unreadable
                and not _allowed_manifest_image(
                    root, resolved_root, relative, allow_other_images
                )
            ):
                raise ValueError(f"Unknown group manifest path: {relative}")
            groups[relative] = group
    missing = sorted(expected.keys() - groups.keys())
    if missing:
        raise ValueError(f"Missing group manifest entries: {missing[:5]}")
    return [
        groups[path.absolute().relative_to(root).as_posix()] for path in image_paths
    ]


def _expected_manifest_images(
    root: Path, resolved_root: Path, image_paths: Sequence[Path]
) -> dict[str, Path]:
    """Index expected image paths after checking dataset containment."""
    expected: dict[str, Path] = {}
    for path in image_paths:
        if not path.resolve(strict=True).is_relative_to(resolved_root):
            raise ValueError(f"Image path escapes dataset root: {path}")
        relative = path.absolute().relative_to(root).as_posix()
        expected[relative] = path
    return expected


def _allowed_manifest_image(
    root: Path, resolved_root: Path, relative: str, allow_other_images: bool
) -> bool:
    """Check whether an extra manifest entry names a contained image."""
    candidate = root / relative
    return (
        allow_other_images
        and candidate.resolve().is_relative_to(resolved_root)
        and candidate.is_file()
        and candidate.suffix.lower() in _IMAGE_SUFFIXES
    )


@dataclass
class _AuditScan:
    """What the per-split pass of ``audit_dataset`` collects."""

    root: Path
    max_issues: int
    counts: dict[str, int]
    missing: list[str] = field(default_factory=list)
    absent_optional: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    issues: list[dict[str, str]] = field(default_factory=list)
    unreadable_count: int = 0
    # Every path in ``issues`` and those past its limit, for the group manifest.
    unreadable: set[str] = field(default_factory=set)
    hashes: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    images: list[Path] = field(default_factory=list)
    memberships: list[str] = field(default_factory=list)
    digests: list[str] = field(default_factory=list)

    def record_issue(self, path: Path, reason: str) -> None:
        """Count every unreadable image while bounding the reported details."""
        self.unreadable_count += 1
        shown = _shown_path(self.root, path)
        self.unreadable.add(shown)
        if len(self.issues) < self.max_issues:
            self.issues.append({"path": shown, "reason": reason})

    def add_split(self, split: str, found: Iterable[tuple[Path, str]]) -> None:
        """Record the images of one present split."""
        self.present.append(split)
        for path, digest in found:
            relative = path.relative_to(self.root).as_posix()
            self.counts[split] += 1
            self.hashes[digest].append((split, relative))
            self.images.append(path)
            self.memberships.append(split)
            self.digests.append(digest)


def _scan_splits(
    root: Path,
    names: list[str],
    split_images: Mapping[str, Sequence[Path] | None] | None,
    split_paths: Mapping[str, str],
    optional_splits: Collection[str],
    max_issues: int,
) -> _AuditScan:
    """Hash the images of every split into an ``_AuditScan``."""
    scan = _AuditScan(root, max_issues, dict.fromkeys(names, 0))
    for split in names:
        found = (
            _listed_split_images(root, split_images[split], scan.record_issue)
            if split_images is not None
            else _folder_split_images(root, split_paths[split], scan.record_issue)
        )
        if found is _ESCAPED:
            continue
        if found is not None:
            scan.add_split(split, found)
        elif split in optional_splits:
            scan.absent_optional.append(split)
            del scan.counts[split]
        else:
            scan.missing.append(split)
    return scan


def audit_dataset(
    root: Path,
    splits: Mapping[str, str] | None = None,
    *,
    group_manifest: Path | None = None,
    strict_groups: bool = False,
    max_issues: int = 100,
    near_duplicates: bool = False,
    split_images: Mapping[str, Sequence[Path] | None] | None = None,
    optional_splits: Collection[str] = (),
) -> dict[str, Any]:
    """Return a deterministic JSON report without changing the dataset.

    ``near_duplicates`` also decodes every image to find visual near-copies
    across splits (ADR-228); an image that fails to decode counts as unreadable.
    ``split_images`` replaces ``splits`` for a dataset whose splits are lists of
    files rather than folders (a regression CSV, ADR-230): each split names its
    images, or None when its list is missing. A split in ``optional_splits``
    that does not exist is listed in ``absent_optional_splits`` and is no
    finding: training runs without it (a regression or segmentation test set).

    Raises:
        ValueError: if root, split paths, or a supplied group manifest are invalid.
    """
    root = Path(root).resolve(strict=True)
    _validate_audit_options(root, group_manifest, strict_groups, max_issues)
    split_paths = (
        dict(splits)
        if splits is not None
        else {"train": "train", "val": "val", "test": "test"}
    )
    names = list(split_images if split_images is not None else split_paths)
    if not names:
        raise ValueError("At least one split is required")
    scan = _scan_splits(
        root, names, split_images, split_paths, optional_splits, max_issues
    )
    counts, missing, present = scan.counts, scan.missing, scan.present
    images, memberships, digests = scan.images, scan.memberships, scan.digests
    record_issue = scan.record_issue
    duplicates = _cross_split_groups(scan.hashes, "sha256")
    near = (
        _near_groups(root, images, memberships, digests, record_issue)
        if near_duplicates
        else []
    )
    overlaps: list[dict[str, Any]] = []
    if group_manifest is not None:
        overlaps = _group_overlaps(
            root, Path(group_manifest), images, memberships, scan.unreadable
        )
    empty = [split for split in present if counts[split] == 0]
    return {
        "ok": not _has_findings(
            duplicates,
            near,
            scan.unreadable_count,
            missing,
            empty,
            strict_groups and overlaps,
        ),
        "root": str(root),
        "hash_algorithm": "sha256",
        "visual_similarity_checked": near_duplicates,
        "near_duplicate_groups": near,
        "near_duplicate_max_distance": NEAR_MAX_DISTANCE,
        "image_counts": counts,
        "duplicate_groups": duplicates,
        "missing_splits": missing,
        "absent_optional_splits": scan.absent_optional,
        "empty_splits": empty,
        "unreadable_count": scan.unreadable_count,
        "unreadable": scan.issues,
        "group_manifest": str(group_manifest) if group_manifest is not None else None,
        "strict_groups": strict_groups,
        "group_overlaps": overlaps,
    }


def _has_findings(*findings: object) -> bool:
    """True when any finding is truthy (a non-empty list or a non-zero count)."""
    return any(findings)


def _near_groups(
    root: Path,
    images: list[Path],
    memberships: list[str],
    digests: list[str],
    record_issue: Callable[[Path, str], None],
) -> list[dict[str, Any]]:
    """Decode and hash every image, then group the near ones across splits."""
    hashed: list[NearImage] = []
    for path, split, digest in zip(images, memberships, digests, strict=True):
        try:
            value = difference_hash(path)
        except (
            OSError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as error:
            record_issue(path, type(error).__name__)
            continue
        hashed.append(
            NearImage(split, path.relative_to(root).as_posix(), value, digest)
        )
    return near_duplicate_groups(hashed)


_SplitImages = Iterator[tuple[Path, str]]
# A split folder outside the root is reported once and is neither present nor missing.
_ESCAPED: _SplitImages = iter(())


def _shown_path(root: Path, path: Path) -> str:
    """The path relative to the root, or as given when a listed one is outside it."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _folder_split_images(
    root: Path, directory: str, record_issue: Callable[[Path, str], None]
) -> _SplitImages | None:
    """Walk one split folder; None when it does not exist."""
    split_root = root / _relative_path(directory)
    if not split_root.resolve().is_relative_to(root):
        record_issue(split_root, "path escapes dataset root")
        return _ESCAPED
    if not split_root.is_dir():
        return None
    return _walk_split_images(root, split_root, record_issue)


def _listed_split_images(
    root: Path,
    listed: Sequence[Path] | None,
    record_issue: Callable[[Path, str], None],
) -> _SplitImages | None:
    """Verify the images a split lists; None when the list itself is missing."""
    if listed is None:
        return None
    # A file listed twice is one image: counting it twice would invent a
    # duplicate inside the split, and hashing it twice is wasted work.
    unique = sorted({Path(path) for path in listed})
    return (
        (path, digest)
        for path in unique
        if (digest := _verified_image_digest(root, path, record_issue)) is not None
    )


def _validate_audit_options(
    root: Path, group_manifest: Path | None, strict_groups: bool, max_issues: int
) -> None:
    """Reject invalid audit inputs before traversing the dataset."""
    if not root.is_dir():
        raise ValueError(f"Dataset root is not a directory: {root}")
    if max_issues < 0:
        raise ValueError("max_issues must be non-negative")
    if strict_groups and group_manifest is None:
        raise ValueError("strict_groups requires a group manifest")


def _prune_linked_directories(
    root: Path,
    current: str,
    directories: list[str],
    record_issue: Callable[[Path, str], None],
) -> None:
    """Keep traversal inside the root without following directory links."""
    # Snapshot the names because rejected directories are removed during traversal.
    for name in tuple(directories):
        path = Path(current) / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            directories.remove(name)
            record_issue(path, "directory link is not followed")


def _verified_image_digest(
    root: Path, path: Path, record_issue: Callable[[Path, str], None]
) -> str | None:
    """Hash a readable contained image and record any verification failure."""
    try:
        if not path.resolve(strict=True).is_relative_to(root):
            record_issue(path, "path escapes dataset root")
            return None
        with path.open("rb") as stream, Image.open(stream) as image:
            image.verify()
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as error:
        record_issue(path, type(error).__name__)
        return None


def _walk_split_images(
    root: Path, split_root: Path, record_issue: Callable[[Path, str], None]
) -> Iterator[tuple[Path, str]]:
    """Yield verified image paths and hashes in deterministic traversal order."""

    def walk_error(error: OSError, directory: Path = split_root) -> None:
        """Report traversal failures against their filename or split directory."""
        record_issue(Path(error.filename or directory), type(error).__name__)

    for current, directories, files in os.walk(
        split_root, followlinks=False, onerror=walk_error
    ):
        directories.sort()
        _prune_linked_directories(root, current, directories, record_issue)
        for name in sorted(files):
            path = Path(current) / name
            if path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            digest = _verified_image_digest(root, path, record_issue)
            if digest is not None:
                yield path, digest


def _cross_split_groups(
    grouped: Mapping[str, list[tuple[str, str]]], key: str
) -> list[dict[str, Any]]:
    """Describe groups whose entries belong to more than one split."""
    return [
        {
            key: identifier,
            "splits": sorted({split for split, _ in entries}),
            "paths": sorted(path for _, path in entries),
        }
        for identifier, entries in sorted(grouped.items())
        if len({split for split, _ in entries}) > 1
    ]


def _group_overlaps(
    root: Path,
    manifest: Path,
    images: list[Path],
    memberships: list[str],
    unreadable: Collection[str],
) -> list[dict[str, Any]]:
    """Load image groups and describe their overlap across dataset splits."""
    groups = load_group_manifest(root, manifest, images, unreadable=unreadable)
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for path, split, group in zip(images, memberships, groups, strict=True):
        grouped[group].append((split, path.relative_to(root).as_posix()))
    return _cross_split_groups(grouped, "group")
