"""Write a ``run.json`` whole, so a failed write never costs the run (ADR-013).

A record is rewritten long after the training: a test, a robustness suite, a
group tag. Writing over it in place truncates it first, and a full disk or a
crash in the middle would lose the metrics and the history with it.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from visionforge.core.run_record_version import load_run_record
from visionforge.core.strict_json import dumps_strict

# Windows refuses to replace a file that somebody has open: History reading it, an
# antivirus, the indexer. They hold it for a moment.
_RETRIES = 10
_RETRY_WAIT_S = 0.1
# One writer at a time in this process: every write of a record uses the same
# staging name.
_lock = threading.RLock()


def write_run_record(path: Path, record: dict[str, Any]) -> None:
    """Replace the run.json at ``path`` with ``record``, or leave it as it was.

    Raises:
        OSError: the file could not be written or replaced.
        TypeError: ``record`` holds a value JSON has no form for.
    """
    text = dumps_strict(record)
    tmp = path.with_name(path.name + ".tmp")
    with _lock:
        try:
            # The run folder comes from the outputs root, never from a request.
            tmp.write_text(text, encoding="utf-8")  # NOSONAR pythonsecurity:S2083
            replace_file(tmp, path)
        except OSError:
            # Do not leave the half step behind: the next reader of this folder
            # would find a stray file next to a run.json that never changed.
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise


def update_run_record(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Apply ``change`` to the run.json at ``path``, read and replaced as one step.

    The record is read here, not taken from the caller: what another job wrote
    since the caller read it must not be lost. The lock keeps two updates of
    this process apart.

    Raises:
        OSError: the file could not be read or written.
        ValueError: the record cannot be read (``load_run_record``).
    """
    with _lock:
        record = load_run_record(path)
        change(record)
        write_run_record(path, record)


def append_run_tests(path: Path, entries: list[dict[str, Any]]) -> None:
    """Add ``entries`` to the ``tests`` of the run.json at ``path``.

    An evaluation lasts minutes, so the record is read again when it ends
    (``update_run_record``, whose errors it raises).
    """
    update_run_record(path, lambda run: run.setdefault("tests", []).extend(entries))


def write_fit_record(path: Path, record: dict[str, Any]) -> None:
    """Write the run.json a fit ended with, keeping the ``tests`` already there.

    Only a continued run has any (ADR-092). It may have replaced the best
    checkpoint since, so each one is marked ``before_resume``: it describes the
    checkpoint of that moment. The errors are those of ``write_run_record``.
    """
    with _lock:
        earlier = [{**test, "before_resume": True} for test in _recorded_tests(path)]
        write_run_record(path, {**record, "tests": [*earlier, *record["tests"]]})


def _recorded_tests(path: Path) -> list[dict[str, Any]]:
    """The ``tests`` of the run.json at ``path``; none when it cannot be read.

    The training that just ended matters more than a record already lost.
    """
    if not path.is_file():
        return []
    try:
        tests = load_run_record(path).get("tests")
    except (OSError, ValueError) as error:
        logger.warning("Could not keep the tests recorded in {}: {}", path, error)
        return []
    if not isinstance(tests, list):
        return []
    return [test for test in tests if isinstance(test, dict)]


def replace_file(tmp: Path, path: Path) -> None:
    """Move ``tmp`` over ``path``, waiting for whoever has it open (Windows)."""
    for _ in range(_RETRIES - 1):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(_RETRY_WAIT_S)
    tmp.replace(path)


__all__ = [
    "append_run_tests",
    "replace_file",
    "update_run_record",
    "write_fit_record",
    "write_run_record",
]
