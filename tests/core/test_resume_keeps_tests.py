"""Continuing a run keeps the tests recorded while it was stopped (ADR-080, ADR-092).

The continuation may replace the best checkpoint, so each entry it finds is
marked ``before_resume``: it describes the checkpoint of that moment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import visionforge.core.detection_trainer as detection_mod
from tests.core.test_detection_trainer import TestUltralyticsResume as _YoloResume
from tests.core.test_detection_trainer import _config as _yolo_config
from tests.core.test_failed_fit import BUILT_IN, _crash_at, _only_run, _stop_at
from visionforge.core.detection_trainer import DetectionTrainer
from visionforge.core.run_record_file import append_run_tests, write_fit_record


def _entry(test_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "test_id": test_id,
        "label": "field",
        "base_dir": "field",
        "timestamp": "2026-12-31T10:00:00",
        "metrics": {"accuracy": 0.9},
        "artifacts": {},
        **extra,
    }


def _yolo_that_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(detection_mod, "YOLO", _YoloResume._yolo_that_checkpoints())
    config = _yolo_config(tmp_path)
    config.training.epochs = 4
    return DetectionTrainer(config).fit


@pytest.mark.parametrize("task", [*BUILT_IN[:-1], _yolo_that_checkpoints])
def test_a_continued_run_keeps_the_tests_it_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    task(tmp_path, monkeypatch)(**_stop_at(2))
    run_dir, data = _only_run(tmp_path)
    assert data["tests"] == []
    append_run_tests(run_dir / "run.json", [_entry("test_1"), _entry("test_2")])

    task(tmp_path, monkeypatch)(resume_dir=run_dir, **_stop_at(3))
    append_run_tests(run_dir / "run.json", [_entry("test_3")])
    _, again = _only_run(tmp_path)
    assert again["tests"] == [
        _entry("test_1", before_resume=True),
        _entry("test_2", before_resume=True),
        _entry("test_3"),
    ]

    task(tmp_path, monkeypatch)(resume_dir=run_dir)
    _, finished = _only_run(tmp_path)
    assert [h["epoch"] for h in finished["history"]] == [1, 2, 3, 4]
    assert finished["tests"] == [
        _entry(f"test_{n}", before_resume=True) for n in (1, 2, 3)
    ]
    # An added field: the record keeps its version (ADR-275).
    assert finished["record_version"] == data["record_version"]


def test_a_test_recorded_while_the_run_continues_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = BUILT_IN[0]
    task(tmp_path, monkeypatch)(**_stop_at(2))
    run_dir, _ = _only_run(tmp_path)

    def append_during(event: dict[str, Any]) -> None:
        if event["event"] == "epoch_end" and event["epoch"] == 3:
            append_run_tests(run_dir / "run.json", [_entry("late")])

    task(tmp_path, monkeypatch)(resume_dir=run_dir, progress_callback=append_during)

    _, finished = _only_run(tmp_path)
    assert finished["tests"] == [_entry("late", before_resume=True)]


def test_a_continuation_that_falls_keeps_the_tests_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = BUILT_IN[0]
    task(tmp_path, monkeypatch)(**_stop_at(1))
    run_dir, _ = _only_run(tmp_path)
    append_run_tests(run_dir / "run.json", [_entry("test_1")])

    with pytest.raises(RuntimeError):
        task(tmp_path, monkeypatch)(resume_dir=run_dir, progress_callback=_crash_at(3))

    _, failed = _only_run(tmp_path)
    assert failed["status"] == "failed"
    assert failed["tests"] == [_entry("test_1", before_resume=True)]


@pytest.mark.parametrize(
    "previous",
    [
        "{not json",
        '{"record_version": 99, "tests": [{"test_id": "x"}]}',
        '{"tests": 3}',
    ],
    ids=["broken", "newer", "no list"],
)
def test_a_record_that_cannot_be_read_never_costs_the_training(
    tmp_path: Path, previous: str
) -> None:
    path = tmp_path / "run.json"
    path.write_text(previous, encoding="utf-8")

    write_fit_record(path, {"status": "completed", "tests": []})

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record == {"status": "completed", "tests": []}
