"""Whether a reproduction trained on the record's dataset (ADR-210).

``run.json`` carries a fingerprint of the dataset folder (ADR-061) and so does
the run a reproduction writes. ``compare_dataset`` puts one against the other
in the report of ``visionforge reproduce`` and ``log_dataset`` says it on the
log. It is information, like ``user_code`` (ADR-266): nothing is refused and the
verdict does not change. What cannot be told is ``unknown``, with the reason.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any

from loguru import logger

from visionforge.core.dataset_fingerprint import same_dataset
from visionforge.core.user_code import DIFFERENT, SAME, UNKNOWN

DATASET_KEY = "dataset"
FINGERPRINT_KEY = "dataset_fingerprint"
_SHOWN = ("digest", "method", "n_files", "total_bytes")
# Ultralytics writes ``labels/<split>.cache`` inside the dataset, so the folder's
# fingerprint covers it, and its size follows the length of the folder's path: a
# byte-for-byte copy elsewhere has another digest. At most one file per split.
_MAX_CACHES = 3
_CACHE_REASON = (
    "the fingerprints differ, but Ultralytics keeps a label cache inside the "
    "dataset whose size depends on the folder's path, so a copy of the same "
    "images differs too; compare n_files and total_bytes"
)


def _fingerprint(run: Mapping[str, Any]) -> dict[str, Any]:
    found = run.get(FINGERPRINT_KEY)
    return dict(found) if isinstance(found, Mapping) else {}


def _files(fingerprint: Mapping[str, Any]) -> int:
    count = fingerprint.get("n_files")
    return count if isinstance(count, int) else 0


def _writes_cache(record: Mapping[str, Any]) -> bool:
    """Whether the recorded run is an Ultralytics detection, by its config."""
    config = record.get("config")
    if not isinstance(config, Mapping) or config.get("task") != "detection":
        return False
    model = config.get("model")
    backend = model.get("backend") if isinstance(model, Mapping) else None
    return backend != "torchvision"


def _holds_its_outputs(run: Mapping[str, Any], *, here: bool) -> bool:
    """Whether the run's own folder is inside the dataset root it fingerprinted.

    Such a fingerprint also covers the run's files. ``here`` resolves a relative
    root against this process's folder; the record's is read only when absolute.
    """
    root, run_dir = _fingerprint(run).get("root"), run.get("run_dir")
    if not isinstance(root, str) or not isinstance(run_dir, str) or not root:
        return False
    if here:
        return Path(run_dir).resolve().is_relative_to(Path(root).resolve())
    # Written on any platform: PureWindowsPath reads both separators.
    base = PureWindowsPath(root)
    return bool(base.root) and PureWindowsPath(run_dir).is_relative_to(base)


def _judge(
    record: Mapping[str, Any], current: Sequence[Mapping[str, Any]]
) -> tuple[str, str | None]:
    """The status and, for ``unknown``, its reason."""
    recorded = _fingerprint(record)
    if not recorded.get("digest"):
        return UNKNOWN, "the record holds no fingerprint of its dataset"
    runs = [_fingerprint(run) for run in current]
    if not runs or not all(run.get("digest") for run in runs):
        return UNKNOWN, "a new run holds no fingerprint of its dataset"
    answers = [same_dataset(recorded, run) for run in runs]
    if None in answers:
        return UNKNOWN, "the two fingerprints were made by different methods"
    if all(answers):
        return SAME, None
    if _holds_its_outputs(record, here=False) or any(
        _holds_its_outputs(run, here=True) for run in current
    ):
        return UNKNOWN, "the dataset folder holds the runs' own output"
    if _writes_cache(record) and all(
        abs(_files(run) - _files(recorded)) <= _MAX_CACHES for run in runs
    ):
        return UNKNOWN, _CACHE_REASON
    return DIFFERENT, None


def compare_dataset(
    record: Mapping[str, Any],
    current: Sequence[Mapping[str, Any]],
    *,
    not_comparable: str | None = None,
) -> dict[str, Any]:
    """The record's dataset fingerprint against the new runs', for the report.

    ``status`` is ``same`` when every new run read what the record describes,
    ``different`` when one did not and ``unknown`` with a ``reason`` otherwise.
    ``not_comparable`` says why the record's own fingerprint answers for none of
    its runs (a group whose runs read different folders).
    """
    status, reason = (
        (UNKNOWN, not_comparable) if not_comparable else _judge(record, current)
    )

    def shown(run: Mapping[str, Any]) -> dict[str, Any]:
        found = _fingerprint(run)
        return {key: found.get(key) for key in _SHOWN}

    return {
        "status": status,
        "reason": reason,
        "recorded": shown(record),
        "current": [shown(run) for run in current],
    }


def log_dataset(report: Mapping[str, Any]) -> None:
    """Say on the log what ``compare_dataset`` found; it never raises."""
    if report["status"] == SAME:
        logger.info(
            "The dataset has the fingerprint of the record's ({}).",
            report["recorded"]["method"],
        )
        return
    sizes = "recorded {} files and {} bytes; now {}".format(
        report["recorded"]["n_files"],
        report["recorded"]["total_bytes"],
        ", ".join(
            f"{run['n_files']} files and {run['total_bytes']} bytes"
            for run in report["current"]
        ),
    )
    if report["status"] == DIFFERENT:
        logger.warning(
            "The dataset of this reproduction is not the one the record was "
            "trained on ({}): a delta or a verdict here also measures the change "
            "of data. The verdict itself is not changed by this.",
            sizes,
        )
    elif report["reason"] == _CACHE_REASON:
        logger.warning(
            "Whether the dataset is the record's is not known: {} ({}).",
            report["reason"],
            sizes,
        )
    else:
        logger.info(
            "Whether the dataset is the record's is not known: {}.", report["reason"]
        )


__all__ = ["DATASET_KEY", "FINGERPRINT_KEY", "compare_dataset", "log_dataset"]
