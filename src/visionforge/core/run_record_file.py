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
            _replace(tmp, path)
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


def _replace(tmp: Path, path: Path) -> None:
    for _ in range(_RETRIES - 1):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(_RETRY_WAIT_S)
    tmp.replace(path)


__all__ = ["append_run_tests", "update_run_record", "write_run_record"]
