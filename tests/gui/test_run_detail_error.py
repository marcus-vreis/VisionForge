"""The run detail says why a failed run failed (``error`` in ``run.json``, ADR-182).

The records here are synthetic: only the fields the route needs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from torch._utils import ExceptionWrapper

import visionforge.gui.api.routes as routes_mod
from visionforge.core.training_loop import record_fit_failure
from visionforge.gui.server import app

_RUN_ID = "20270101_100000_000000"


def _run_dir(models: Path, **fields: Any) -> Path:
    run_dir = models / "exp1" / _RUN_ID
    run_dir.mkdir(parents=True)
    record = {
        "experiment": "exp1",
        "timestamp": "2027-01-01T10:00:00",
        "status": "completed",
        "config": {},
        "metrics": {},
        "history": [],
        "artifacts": {},
        "tests": [],
        **fields,
    }
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def _detail(models: Path) -> dict[str, Any]:
    with patch.object(routes_mod, "_MODELS_DIR", models):
        response = TestClient(app).get(f"/api/runs/{_RUN_ID}")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _failed(models: Path, error: Exception) -> str:
    """The cause the page receives for a fit that raised ``error``."""
    record_fit_failure(_run_dir(models), error)
    body = _detail(models)
    assert body["status"] == "failed"
    cause: str = body["error"]
    return cause


def test_the_cause_recorded_by_the_fit_arrives_as_written(tmp_path: Path) -> None:
    error = RuntimeError("CUDA out of memory.\nTried to allocate 2.00 GiB.")
    assert (
        _failed(tmp_path, error)
        == "RuntimeError: CUDA out of memory.\nTried to allocate 2.00 GiB."
    )


def test_a_loader_worker_keeps_its_cause_and_loses_its_traceback(
    tmp_path: Path,
) -> None:
    """torch puts the worker's whole traceback in the message it raises again."""
    try:
        raise OSError("image file is truncated")
    except OSError:
        wrapped = ExceptionWrapper(where="in DataLoader worker process 0")
    with pytest.raises(OSError, match="Traceback") as raised:
        wrapped.reraise()

    assert _failed(tmp_path, raised.value) == (
        "OSError: Caught OSError in DataLoader worker process 0.\n"
        "OSError: image file is truncated"
    )


def test_the_native_stack_of_a_torch_error_is_left_out(tmp_path: Path) -> None:
    message = (
        "shape mismatch\n"
        "Exception raised from check at C:\\b\\x.cpp:12 (most recent call first):\n"
        "frame #0: c10::Error::Error (0x7f in C:\\b\\c10.dll)\n"
        "#1 <unknown>"
    )
    assert _failed(tmp_path, RuntimeError(message)) == "RuntimeError: shape mismatch"


@pytest.mark.parametrize(
    "path", ["C:\\Users\\ana\\ds\\train\\a.png", "/home/ana/ds/train/a.png"]
)
def test_a_local_path_is_reduced_to_the_name_of_the_file(
    tmp_path: Path, path: str
) -> None:
    error = FileNotFoundError(2, "No such file or directory", path)
    assert (
        _failed(tmp_path, error)
        == "FileNotFoundError: [Errno 2] No such file or directory: 'a.png'"
    )


def test_a_record_without_the_field_has_no_cause(tmp_path: Path) -> None:
    _run_dir(tmp_path, status="failed")
    assert _detail(tmp_path)["error"] is None


@pytest.mark.parametrize("damaged", [None, "", " \n", 3, True, ["x"], {"error": "x"}])
def test_a_field_that_is_not_a_text_is_read_as_none(
    tmp_path: Path, damaged: object
) -> None:
    _run_dir(tmp_path, status="failed", error=damaged)
    assert _detail(tmp_path)["error"] is None
