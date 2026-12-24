"""Server mode: the checkpoints a person may name, listed (ADR-258).

A local install picks a weights file with the native dialog; a server has none.
This route lists what ``confine_config`` would accept for ``model.weights_path``
inside the person's own folder: the checkpoints of the runs the server wrote and,
for the tasks that read a checkpoint as data, the ones in a dataset they sent.
On a local install nobody has such a folder: the list is empty.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from visionforge.core.resume import RESUME_FILENAME
from visionforge.gui.api.config_scope import a_run_of_the_server, is_server_run_name
from visionforge.gui.api.dataset_scope import current_scope
from visionforge.gui.api.http_responses import TAG_DATASETS

router = APIRouter(tags=[TAG_DATASETS])

# Entries returned, newest first; the walk stops after MAX_SCANNED files.
MAX_ENTRIES = 200
MAX_SCANNED = 20_000
# Folders below the run (or the dataset) the walk goes into.
MAX_DEPTH = 6

# ``torch.load`` reads these for classification, regression and segmentation
# (``load_local_weights``); a .safetensors file would fail there. Ultralytics
# takes ``.pt`` only.
_TORCH_SUFFIXES = frozenset({".pth", ".pt"})
_ULTRALYTICS_SUFFIXES = frozenset({".pt"})
# Tasks whose config has no ``weights_path``.
_NO_CHECKPOINT = frozenset({"anomaly"})

Task = Literal["classification", "regression", "segmentation", "detection", "anomaly"]
Source = Literal["run", "dataset"]


class OwnCheckpoint(BaseModel):
    """One checkpoint file the person may name as ``model.weights_path``."""

    path: str
    label: str
    source: Source
    size_bytes: int
    modified_at: float


class OwnCheckpointsResponse(BaseModel):
    """The listing, newest first; ``truncated`` when the bounds cut it."""

    checkpoints: list[OwnCheckpoint]
    truncated: bool = False


@dataclass
class _Walk:
    """What one listing has found so far."""

    found: list[OwnCheckpoint]
    scanned: int = 0

    @property
    def full(self) -> bool:
        return self.scanned >= MAX_SCANNED


def _suffixes(task: Task) -> frozenset[str]:
    return _ULTRALYTICS_SUFFIXES if task == "detection" else _TORCH_SUFFIXES


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def _entry(file: Path, root: Path, source: Source) -> OwnCheckpoint | None:
    """``file`` as an entry when it is a real file that resolves inside ``root``."""
    try:
        if file.is_symlink() or not _inside(file, root):
            return None
        info = file.stat()
    except OSError:
        return None
    return OwnCheckpoint(
        path=str(file),
        label=file.relative_to(root).as_posix(),
        source=source,
        size_bytes=info.st_size,
        modified_at=info.st_mtime,
    )


def _scan(
    top: Path, root: Path, source: Source, suffixes: frozenset[str], walk: _Walk
) -> None:
    """Add the checkpoints under ``top``, going down at most ``MAX_DEPTH`` folders."""
    base = len(top.parts)
    for here, folders, files in os.walk(top, followlinks=False):
        if len(Path(here).parts) - base >= MAX_DEPTH:
            folders.clear()
        # A junction is not a symlink to older Pythons: ask where it leads.
        folders[:] = [f for f in folders if _inside(Path(here) / f, root)]
        for name in sorted(files):
            walk.scanned += 1
            if walk.full:
                return
            if Path(name).suffix.lower() not in suffixes or name == RESUME_FILENAME:
                continue
            entry = _entry(Path(here) / name, root, source)
            if entry is not None:
                walk.found.append(entry)


def _runs(models: Path, root: Path, suffixes: frozenset[str], walk: _Walk) -> None:
    """The checkpoints of the runs the server wrote under ``models``."""
    try:
        folders = sorted(p for p in models.iterdir() if p.is_dir())
    except OSError:
        return
    for folder in folders:
        if folder.is_symlink() or not is_server_run_name(folder.name):
            continue
        _scan(folder, root, "run", suffixes, walk)


def listed(root: Path, task: Task) -> tuple[list[OwnCheckpoint], bool]:
    """The checkpoints of ``task`` inside the profile folder ``root``, newest first."""
    if task in _NO_CHECKPOINT:
        return [], False
    root = root.resolve()
    suffixes = _suffixes(task)
    walk = _Walk(found=[])
    _runs(root / "models", root, suffixes, walk)
    if task != "detection" and not walk.full:
        # Ultralytics unpickles a checkpoint, so a file the person sent is not
        # one it may take (ADR-256).
        datasets = root / "datasets"
        if datasets.is_dir() and not datasets.is_symlink():
            _scan(datasets, root, "dataset", suffixes, walk)
    runs = (root / "models").resolve()
    found = [
        e
        for e in walk.found
        if e.source == "dataset" or a_run_of_the_server(Path(e.path), runs)
    ]
    found.sort(key=lambda e: (-e.modified_at, e.label))
    return found[:MAX_ENTRIES], walk.full or len(found) > MAX_ENTRIES


@router.get("/checkpoints/own")
async def list_own_checkpoints(task: Task) -> OwnCheckpointsResponse:
    """The checkpoint files the signed-in person may name for ``task``."""
    scope = current_scope()
    if scope is None or scope.own is None:
        return OwnCheckpointsResponse(checkpoints=[])
    found, truncated = await asyncio.to_thread(listed, scope.own.parent, task)
    return OwnCheckpointsResponse(checkpoints=found, truncated=truncated)
