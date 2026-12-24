"""The version of the ``run.json`` contract a record follows (ADR-275).

``record_version`` is a top-level integer that every writer stamps and every
reader checks. It moves only when a change breaks the contract (a field
removed, renamed or given another type); adding a field does not move it. A
record without it predates the field and is version 1, the contract the
records of earlier releases already follow. A record of a newer version is
refused with a message that says so, never read as if it were this one.

``config.schema_version`` (ADR-039) versions the config inside the record; this
versions the record around it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from visionforge.utils.messages import tr

RECORD_VERSION_KEY = "record_version"
CURRENT_RECORD_VERSION = 1
# What a record without the field is: every record written before ADR-275.
_IMPLICIT_RECORD_VERSION = 1


class UnsupportedRecordVersionError(ValueError):
    """A run.json declares a version of the contract this build cannot read."""


def record_version(record: Mapping[str, Any]) -> int:
    """The contract version of ``record``; 1 when it has no ``record_version``.

    Raises:
        UnsupportedRecordVersionError: the version is newer than this build reads,
            or is not a positive integer.
    """
    if RECORD_VERSION_KEY not in record:
        return _IMPLICIT_RECORD_VERSION
    version = record[RECORD_VERSION_KEY]
    # ``True`` is an int to Python and 1 to JSON readers; it is not a version.
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise UnsupportedRecordVersionError(
            tr("run.record_version_invalid", version=json.dumps(version))
        )
    if version > CURRENT_RECORD_VERSION:
        raise UnsupportedRecordVersionError(
            tr(
                "run.record_newer",
                version=version,
                supported=CURRENT_RECORD_VERSION,
            )
        )
    return version


def checked_record(record: Any) -> dict[str, Any]:
    """``record`` itself, once it is an object of a version this build reads.

    Raises:
        ValueError: it is not a JSON object.
        UnsupportedRecordVersionError: as ``record_version``.
    """
    if not isinstance(record, dict):
        raise ValueError(tr("run.record_not_object"))
    record_version(record)
    return record


def load_run_record(path: Path) -> dict[str, Any]:
    """Read the run.json at ``path`` and check its version.

    Raises:
        OSError: the file cannot be read.
        ValueError: it is not JSON, not an object, or of a version this build
            cannot read (``UnsupportedRecordVersionError``).
    """
    return checked_record(json.loads(path.read_text(encoding="utf-8")))


def version_header() -> dict[str, int]:
    """The field a writer puts first in a new run.json."""
    return {RECORD_VERSION_KEY: CURRENT_RECORD_VERSION}


__all__ = [
    "CURRENT_RECORD_VERSION",
    "RECORD_VERSION_KEY",
    "UnsupportedRecordVersionError",
    "checked_record",
    "load_run_record",
    "record_version",
    "version_header",
]
