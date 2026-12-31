"""A run.json is replaced whole: a write that fails leaves the previous one."""

from __future__ import annotations

import errno
import json
from pathlib import Path
from typing import Any

import pytest

from visionforge.core import run_record_file
from visionforge.core.run_record_file import write_run_record

_OLD = {"status": "completed", "metrics": {"r2": 0.5}}


@pytest.fixture
def record(tmp_path: Path) -> Path:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(_OLD), encoding="utf-8")
    return path


def test_the_record_is_written_as_strict_utf8_json(record: Path) -> None:
    write_run_record(record, {"name": "maçã", "loss": float("nan")})

    assert json.loads(record.read_text(encoding="utf-8")) == {
        "name": "maçã",
        "loss": None,
    }
    assert [path.name for path in record.parent.iterdir()] == ["run.json"]


def test_a_full_disk_leaves_the_previous_record(
    record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.write_text

    def disk_full(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        real(self, data[: len(data) // 2], *args, **kwargs)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_text", disk_full)

    with pytest.raises(OSError, match="No space left"):
        write_run_record(record, {"status": "failed"})

    assert json.loads(record.read_text(encoding="utf-8")) == _OLD
    assert [path.name for path in record.parent.iterdir()] == ["run.json"]


def test_a_value_json_cannot_hold_leaves_the_previous_record(record: Path) -> None:
    with pytest.raises(TypeError):
        write_run_record(record, {"status": object()})

    assert json.loads(record.read_text(encoding="utf-8")) == _OLD


@pytest.mark.parametrize("held_for", [2, None])
def test_a_record_another_process_holds_is_tried_again(
    record: Path, monkeypatch: pytest.MonkeyPatch, held_for: int | None
) -> None:
    """Windows refuses to replace a file somebody has open, a reader included."""
    real = Path.replace
    calls = 0

    def replace(self: Path, target: Any) -> Path:
        nonlocal calls
        calls += 1
        if held_for is None or calls <= held_for:
            raise PermissionError(13, "held by another process")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(run_record_file, "_RETRY_WAIT_S", 0.001)

    if held_for is None:
        with pytest.raises(PermissionError):
            write_run_record(record, {"status": "stopped"})
        assert json.loads(record.read_text(encoding="utf-8")) == _OLD
        assert [path.name for path in record.parent.iterdir()] == ["run.json"]
    else:
        write_run_record(record, {"status": "stopped"})
        assert json.loads(record.read_text(encoding="utf-8")) == {"status": "stopped"}
