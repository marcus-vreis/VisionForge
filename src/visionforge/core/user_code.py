"""Hash of the researcher's own code that trained a run (ADR-266).

A run of a task from ``user_tasks/`` or of a model from ``user_models/`` is
produced by a file the experiment bundle does not carry (ADR-135, ADR-259).
``run.json`` therefore records, under ``user_code``, one entry per such file: its
kind, its name, where it lay (relative to the working folder when it was
inside, else the bare file name, so a public bundle leaks no local path) and a
SHA-256 of its text with CRLF read as LF, so the same file checked out on
Windows and on Linux hashes alike. The field is optional: a run that used no
such file does not write it, and a record from before ADR-266 does not have it.

``visionforge reproduce`` compares the recorded entries with the ones the new
run wrote and reports the difference. It never refuses or changes a verdict on
account of it. Only the file that holds the task or the model is hashed; a
module it imports from the same folder is not.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from loguru import logger

USER_CODE_KEY = "user_code"
# Names the rule that makes a hash, so a later rule cannot be read as a mismatch.
HASH_RULE = "sha256-lf"
TASK = "task"
MODEL = "model"

_ENTRY_KEYS = ("kind", "name", "file", "sha256")

SAME = "same"
DIFFERENT = "different"
NO_RECORD = "no_record"
UNKNOWN = "unknown"
NONE = "none"


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes with every CRLF replaced by LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _shown_path(path: Path) -> str:
    """The path relative to the working folder, or the bare name outside it."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (OSError, ValueError):
        return path.name


def source_file(obj: Any) -> Path | None:
    """The file that defines a class or function, or None when it has none."""
    try:
        found = inspect.getsourcefile(obj)
    except (TypeError, OSError):
        return None
    return Path(found) if found else None


def code_entry(kind: str, name: str, path: Path | None) -> dict[str, str] | None:
    """One ``user_code`` entry, or None when the file is unknown or unreadable."""
    if path is None:
        return None
    try:
        digest = file_sha256(path)
    except OSError as exc:
        logger.debug("Could not hash {} for run.json: {}", path, exc)
        return None
    return {"kind": kind, "name": name, "file": _shown_path(path), "sha256": digest}


def model_entries(config: Any) -> list[dict[str, str]]:
    """The entry of the ``model.custom_model`` a config names, if it is registered."""
    name = getattr(getattr(config, "model", None), "custom_model", None)
    if not isinstance(name, str) or not name:
        return []
    from visionforge.models.registry import custom_model_source

    entry = code_entry(MODEL, name, custom_model_source(name))
    return [entry] if entry else []


def user_code_block(entries: Iterable[dict[str, str] | None]) -> dict[str, Any] | None:
    """The ``user_code`` value for run.json, or None when no file was used."""
    files = sorted(
        (e for e in entries if e), key=lambda e: (e["kind"], e["name"], e["sha256"])
    )
    return {"hash": HASH_RULE, "files": files} if files else None


def config_user_code(config: Any) -> dict[str, dict[str, Any]]:
    """``{"user_code": block}`` for a run's config, or ``{}`` to spread into run.json."""
    block = user_code_block(model_entries(config))
    return {USER_CODE_KEY: block} if block else {}


def merge_user_code(blocks: Iterable[Any]) -> dict[str, Any] | None:
    """One block with the distinct entries of several runs, as a group records."""
    seen: dict[tuple[str, str, str], dict[str, str]] = {}
    for block in blocks:
        if not isinstance(block, Mapping) or block.get("hash") != HASH_RULE:
            continue
        for entry in block.get("files") or []:
            if isinstance(entry, Mapping) and _is_entry(entry):
                key = (entry["kind"], entry["name"], entry["sha256"])
                seen.setdefault(key, {k: str(entry[k]) for k in _ENTRY_KEYS})
    return user_code_block(seen.values())


def _is_entry(entry: Mapping[str, Any]) -> bool:
    return all(isinstance(entry.get(key), str) for key in _ENTRY_KEYS)


def _by_file(block: Any) -> dict[tuple[str, str], dict[str, Any]]:
    """Entries of a block by ``(kind, name)``: every hash seen and the shown path."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    if not isinstance(block, Mapping):
        return grouped
    for entry in block.get("files") or []:
        if not isinstance(entry, Mapping) or not _is_entry(entry):
            continue
        slot = grouped.setdefault(
            (entry["kind"], entry["name"]), {"file": entry["file"], "hashes": set()}
        )
        slot["hashes"].add(entry["sha256"])
    return grouped


def compare_user_code(recorded: Any, current: Iterable[Any]) -> dict[str, Any]:
    """Recorded ``user_code`` against the ones the new runs wrote.

    ``status``: ``same`` or ``different`` when every file has a hash on both
    sides, ``no_record`` when the record has none and the new run used code,
    ``unknown`` when a side lacks a hash for a file or the hash rules differ,
    ``none`` when neither side used a file of the researcher's. A file is
    ``same`` when each local hash is among the recorded ones (a group whose
    seeds ran different versions lists them all).
    """
    merged = merge_user_code(current)
    old, new = _by_file(recorded), _by_file(merged)
    if not old and not new:
        return {"status": NONE, "hash": HASH_RULE, "files": []}
    status = NO_RECORD if not old else ""
    comparable = isinstance(recorded, Mapping) and recorded.get("hash") == HASH_RULE
    rows: list[dict[str, Any]] = []
    for key in sorted({*old, *new}):
        before, after = old.get(key), new.get(key)
        recorded_hashes = sorted(before["hashes"]) if before else []
        current_hashes = sorted(after["hashes"]) if after else []
        same: bool | None = None
        if comparable and recorded_hashes and current_hashes:
            same = set(current_hashes) <= set(recorded_hashes)
        rows.append(
            {
                "kind": key[0],
                "name": key[1],
                "file": (after or before or {}).get("file"),
                "recorded": recorded_hashes,
                "current": current_hashes,
                "same": same,
            }
        )
    if not status:
        flags = [row["same"] for row in rows]
        if False in flags:
            status = DIFFERENT
        elif None in flags:
            status = UNKNOWN
        else:
            status = SAME
    return {"status": status, "hash": HASH_RULE, "files": rows}


def log_user_code(report: Mapping[str, Any]) -> None:
    """Say on the log what ``compare_user_code`` found; it never raises."""
    status = report["status"]
    if status == NONE:
        return
    if status == NO_RECORD:
        logger.info(
            "The record has no hash of the researcher's code (written before "
            "ADR-266): the local code is not compared with it."
        )
        return
    for row in report["files"]:
        if row["same"] is False:
            logger.warning(
                "The {} '{}' in {} differs from the code that trained the "
                "record (recorded {}, local {}). The verdict is unchanged.",
                row["kind"],
                row["name"],
                row["file"],
                ", ".join(h[:12] for h in row["recorded"]),
                ", ".join(h[:12] for h in row["current"]),
            )
        elif row["same"] is None:
            logger.info(
                "The {} '{}' could not be compared with the record: a hash is "
                "missing on one side.",
                row["kind"],
                row["name"],
            )
    if status == SAME:
        logger.info("The researcher's code is the one that trained the record.")


__all__ = [
    "DIFFERENT",
    "HASH_RULE",
    "MODEL",
    "NONE",
    "NO_RECORD",
    "SAME",
    "TASK",
    "UNKNOWN",
    "USER_CODE_KEY",
    "code_entry",
    "compare_user_code",
    "config_user_code",
    "file_sha256",
    "log_user_code",
    "merge_user_code",
    "model_entries",
    "source_file",
    "user_code_block",
]
