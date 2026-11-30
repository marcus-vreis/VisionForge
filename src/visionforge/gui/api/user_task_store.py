"""A person's own task files on a server, and what a child said they define (ADR-255).

On a server the task files a person brings sit in ``<profile>/tasks/``, one
``<name>.py`` each. The server never imports them: a child process behind the
operator's sandbox does (``user_task_child``), and what it reports is written
to ``.index.json`` beside the files. The task list, the form schema, the code
tour and a run's start read that index, which is data and is validated as data
here. The keys whose tab the person hid are in ``.hidden.json``, beside it.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field, ValidationError, model_validator

from visionforge.tasks.registry import BUILTIN_TASK_KEYS
from visionforge.utils.messages import tr

TASKS_DIRNAME = "tasks"
INDEX_NAME = ".index.json"
# A task file is code a person types, not data; the scaffold's is under 8 KiB.
MAX_SOURCE_BYTES = 256 * 1024
MAX_SOURCES = 32
# What the index of one person may weigh: 32 files of a few tasks each, every
# task with its form schema.
MAX_INDEX_BYTES = 4 * 1024 * 1024
HIDDEN_NAME = ".hidden.json"
# Only keys of the index are kept hidden, and an index holds a few per file.
MAX_HIDDEN = 256
MAX_HIDDEN_BYTES = 64 * 1024
# A section of the code tour shows one hook; the child trims a longer one.
TOUR_MAX_LINES = 2000
TOUR_MAX_LINE_CHARS = 1000

_NAME = r"[a-z][a-z0-9_]{0,39}"
_NAME_RE = re.compile(_NAME)
_BAD_ANSWER = "user_task.bad_answer"
# Windows opens a device, not a file, for these names whatever the extension.
_DEVICES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{n}" for n in range(1, 10)}
    | {f"lpt{n}" for n in range(1, 10)}
)


class UserTaskError(ValueError):
    """A task file or its name cannot be taken as given."""


class StoredSection(BaseModel):
    """What the child read of one hook of a task for its code tour, without wording."""

    id: Literal["data", "model", "loss", "validate", "train"]
    name: str = Field(max_length=300)
    file: str = Field(max_length=300)
    first_line: int = Field(ge=1, le=10_000_000)
    lines: list[str] = Field(min_length=1, max_length=TOUR_MAX_LINES)
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    readable: bool

    @model_validator(mode="after")
    def _bounded(self) -> StoredSection:
        if any(len(line) > TOUR_MAX_LINE_CHARS for line in self.lines):
            raise ValueError(f"a line above {TOUR_MAX_LINE_CHARS} characters")
        if not self.first <= self.last < len(self.lines):
            raise ValueError("the note's lines are not lines of the section")
        return self


class StoredTask(BaseModel):
    """One task a person's file registers, as the inspecting child reported it."""

    key: str = Field(pattern=rf"^{_NAME}$")
    label: str = Field(min_length=1, max_length=80)
    accent: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    description: str = Field(default="", max_length=500)
    metrics: dict[str, Literal["higher", "lower"]] = Field(min_length=1)
    primary_metric: str
    owns_loop: bool = False
    source: str = Field(pattern=rf"^{_NAME}\.py$")
    config_schema: dict[str, Any]
    # Empty in an index written before the tour was read at inspection.
    code_tour: list[StoredSection] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def _consistent(self) -> StoredTask:
        if self.key in BUILTIN_TASK_KEYS:
            raise ValueError(f"'{self.key}' is a built-in task")
        if self.primary_metric not in self.metrics:
            raise ValueError("primary_metric is not one of the metrics")
        return self


def tasks_dir(root: Path) -> Path:
    """The folder of the task files of the person whose profile folder is ``root``."""
    return root / TASKS_DIRNAME


def source_path(root: Path, name: str) -> Path:
    """Where the task file ``name`` (without ``.py``) is kept.

    Raises:
        UserTaskError: for a name that is not one lowercase identifier.
    """
    if not _NAME_RE.fullmatch(name) or name in _DEVICES:
        raise UserTaskError(tr("user_task.bad_name", name=name))
    return tasks_dir(root) / f"{name}.py"


def sources(root: Path) -> list[str]:
    """The names (without ``.py``) of the task files kept, sorted."""
    folder = tasks_dir(root)
    if not folder.is_dir():
        return []
    return sorted(
        path.stem
        for path in folder.glob("*.py")
        if path.is_file()
        and _NAME_RE.fullmatch(path.stem)
        and path.stem not in _DEVICES
    )


def read_source(root: Path, name: str) -> str | None:
    """The text of the task file ``name``; None when there is none."""
    path = source_path(root, name)
    return path.read_text(encoding="utf-8") if path.is_file() else None


def write_source(root: Path, name: str, text: str) -> Path:
    """Keep ``text`` as the task file ``name``.

    Raises:
        UserTaskError: a bad name, a text above ``MAX_SOURCE_BYTES``, or one
            file more than ``MAX_SOURCES``.
    """
    path = source_path(root, name)
    if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise UserTaskError(tr("user_task.too_large", limit=MAX_SOURCE_BYTES // 1024))
    if not path.is_file() and len(sources(root)) >= MAX_SOURCES:
        raise UserTaskError(tr("user_task.too_many", limit=MAX_SOURCES))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def remove_source(root: Path, name: str) -> bool:
    """Delete the task file ``name``; False when there was none."""
    path = source_path(root, name)
    if not path.is_file():
        return False
    path.unlink()
    return True


def stored_tasks(described: Any) -> list[StoredTask]:
    """The tasks an inspecting child reported, each checked field by field.

    Raises:
        UserTaskError: when what the child sent is not a list of tasks.
    """
    if not isinstance(described, list):
        raise UserTaskError(tr(_BAD_ANSWER, detail="not a list"))
    try:
        tasks = [StoredTask.model_validate(item) for item in described]
        # A form schema is JSON; anything else (a path a forged answer
        # carried) could not be written to the index.
        json.dumps([task.config_schema for task in tasks])
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        detail = f"{where}: {first['msg']}"
        raise UserTaskError(tr(_BAD_ANSWER, detail=detail)) from None
    except (TypeError, ValueError) as exc:
        raise UserTaskError(tr(_BAD_ANSWER, detail=str(exc))) from None
    # Two files that register one key: the last file read wins, as in the
    # registry of a local install.
    return list({task.key: task for task in tasks}.values())


def write_index(root: Path, tasks: list[StoredTask]) -> None:
    """Replace the index with ``tasks``.

    Raises:
        UserTaskError: when the index would be above ``MAX_INDEX_BYTES``.
    """
    text = json.dumps([task.model_dump() for task in tasks], indent=1)
    if len(text.encode("utf-8")) > MAX_INDEX_BYTES:
        raise UserTaskError(tr("user_task.index_too_large"))
    folder = tasks_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / INDEX_NAME).write_text(text, encoding="utf-8", newline="\n")


def read_index(root: Path) -> list[StoredTask]:
    """The tasks of the index; none when it is missing or is not what was written."""
    path = tasks_dir(root) / INDEX_NAME
    if not path.is_file():
        return []
    try:
        return stored_tasks(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        logger.warning("Task index {} cannot be read: {}", path, exc)
        return []


def stored_task(root: Path, key: str) -> StoredTask | None:
    """The task ``key`` of the index, if this person has it."""
    return next((task for task in read_index(root) if task.key == key), None)


def trimmed_tour(parts: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The parts of a code tour cut to what ``StoredSection`` keeps."""
    trimmed = []
    for part in parts:
        lines = [line[:TOUR_MAX_LINE_CHARS] for line in part["lines"][:TOUR_MAX_LINES]]
        end = len(lines) - 1
        first = min(part["first"], end)
        trimmed.append(
            {**part, "lines": lines, "first": first, "last": min(part["last"], end)}
        )
    return trimmed


def read_hidden(root: Path) -> set[str]:
    """The keys whose tab the person hid; none when the file is not what was written."""
    path = tasks_dir(root) / HIDDEN_NAME
    try:
        if path.stat().st_size > MAX_HIDDEN_BYTES:
            raise ValueError("too large")
        keys = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    except (OSError, ValueError) as exc:
        logger.warning("Hidden tasks {} cannot be read: {}", path, exc)
        return set()
    if (
        not isinstance(keys, list)
        or len(keys) > MAX_HIDDEN
        or not all(isinstance(k, str) and _NAME_RE.fullmatch(k) for k in keys)
    ):
        logger.warning("Hidden tasks {} are not a list of task keys", path)
        return set()
    return set(keys)


def write_hidden(root: Path, keys: Iterable[str]) -> None:
    """Keep ``keys``, those of the index only, as the hidden ones, in one replace."""
    known = {task.key for task in read_index(root)}
    kept = sorted(set(keys) & known)[:MAX_HIDDEN]
    folder = tasks_dir(root)
    path = folder / HIDDEN_NAME
    if not kept:
        path.unlink(missing_ok=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    # Written aside and renamed over: a reader sees the old list or the new one.
    fd, temporary = tempfile.mkstemp(dir=folder, prefix=".hidden-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(kept, handle)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def set_hidden(root: Path, key: str, hidden: bool) -> bool:
    """Hide or restore the tab of ``key``; True when that changed anything."""
    keys = read_hidden(root)
    if (key in keys) == hidden:
        return False
    write_hidden(root, keys | {key} if hidden else keys - {key})
    return True


def prune_hidden(root: Path) -> None:
    """Forget the hidden keys the index no longer has (a file re-sent or deleted)."""
    keys = read_hidden(root)
    if keys:
        write_hidden(root, keys)


__all__ = [
    "HIDDEN_NAME",
    "INDEX_NAME",
    "MAX_INDEX_BYTES",
    "MAX_SOURCES",
    "MAX_SOURCE_BYTES",
    "TASKS_DIRNAME",
    "StoredSection",
    "StoredTask",
    "UserTaskError",
    "prune_hidden",
    "read_hidden",
    "read_index",
    "read_source",
    "remove_source",
    "set_hidden",
    "source_path",
    "sources",
    "stored_task",
    "stored_tasks",
    "tasks_dir",
    "trimmed_tour",
    "write_hidden",
    "write_index",
    "write_source",
]
