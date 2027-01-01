"""The run detail hands over the warnings that ``run.json`` records (ADR-099).

The records here are synthetic: only the fields the route needs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import visionforge.gui.api.routes as routes_mod
from visionforge.gui.server import app

_RUN_ID = "20270101_100000_000000"
_LONE = {"code": "lone_batch_dropped", "message": "9 imagens e lote 8."}
_NAN = {"code": "non_finite_metric", "message": "val_loss nan na época 2."}


def _detail(models: Path, **fields: Any) -> dict[str, Any]:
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
    with patch.object(routes_mod, "_MODELS_DIR", models):
        response = TestClient(app).get(f"/api/runs/{_RUN_ID}")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def test_the_recorded_warnings_arrive_as_written_and_in_order(tmp_path: Path) -> None:
    body = _detail(tmp_path, status="failed", warnings=[_LONE, _NAN])
    assert body["status"] == "failed"
    assert body["warnings"] == [_LONE, _NAN]


def test_a_record_without_the_field_has_no_warnings(tmp_path: Path) -> None:
    assert _detail(tmp_path)["warnings"] == []


@pytest.mark.parametrize(
    "damaged",
    [None, "text", 3, {"code": "x", "message": "y"}, ["text", 1, None], [[_LONE]]],
)
def test_a_field_that_is_not_a_list_of_objects_is_read_as_none(
    tmp_path: Path, damaged: object
) -> None:
    assert _detail(tmp_path, warnings=damaged)["warnings"] == []


def test_a_damaged_entry_does_not_hide_the_others(tmp_path: Path) -> None:
    damaged = [{"code": "no_message"}, {"code": 1, "message": "x"}, "text"]
    assert _detail(tmp_path, warnings=[*damaged, _NAN])["warnings"] == [_NAN]
