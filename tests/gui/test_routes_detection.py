from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import visionforge.gui.api.execution as execution_mod
import visionforge.gui.api.strategies as strategies
from tests.helpers import wait_experiment_done, wait_until
from visionforge.utils.selftest_data import build_detection_dataset

from .conftest import occupy_queue, release_queue

# Any: the tests swap its orchestrators and executors for fakes.
strategies_mod: Any = strategies


@pytest.fixture
def app_and_routes():  # type: ignore[return]
    import visionforge.gui.api.routes as routes_mod
    from visionforge.gui.server import app

    return app, routes_mod


def _payload(tmp_path: Path) -> dict:
    base = build_detection_dataset(tmp_path / "ds")
    return {
        "name": "det_run",
        "model": {"backend": "ultralytics", "name": "yolo11n", "num_classes": 2},
        "data": {"base_dir": str(base), "image_size": 640},
        "training": {"epochs": 1, "batch_size": 8, "learning_rate": 0.01},
        "output": {
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
        },
    }


class TestDetectionSchema:
    def test_schema_exposes_detection_config(self, app_and_routes: tuple) -> None:
        app, _ = app_and_routes
        client = TestClient(app, raise_server_exceptions=True)
        resp = client.get("/api/detection/schema")
        assert resp.status_code == 200
        schema = resp.json()
        assert "properties" in schema
        assert {"model", "data", "training"} <= set(schema["properties"])


class TestDetectionRun:
    def test_run_dispatches_detection_block_with_callback(
        self, app_and_routes: tuple, tmp_path: Path
    ) -> None:
        from visionforge.blocks.detection import DetectionBlock

        app, routes_mod = app_and_routes
        execution_mod._JOB_STATES.clear()

        captured: dict[str, object] = {}
        orig_setup = DetectionBlock.setup
        orig_run = DetectionBlock.run
        orig_report = DetectionBlock.report

        def fake_setup(self, config: object) -> None:  # type: ignore[no-untyped-def]
            captured["class"] = type(self).__name__
            captured["model"] = config.model.name  # type: ignore[attr-defined]

        def fake_run(self) -> None:  # type: ignore[no-untyped-def]
            captured["has_callback"] = self._progress_callback is not None

        def fake_report(self) -> dict[str, object]:  # type: ignore[no-untyped-def]
            return {"detection": {"best_map50_95": 0.4, "run_dir": None}}

        DetectionBlock.setup = fake_setup  # type: ignore[method-assign]
        DetectionBlock.run = fake_run  # type: ignore[method-assign]
        DetectionBlock.report = fake_report  # type: ignore[method-assign]

        try:
            with TestClient(app, raise_server_exceptions=True) as client:
                resp = client.post("/api/detection/run", json=_payload(tmp_path))
                assert resp.status_code == 200, resp.text

                # Wait for run(), not setup(): has_callback is written in run, and
                # waiting on setup's key raced the assert below.
                wait_until(
                    lambda: "has_callback" in captured,
                    message='"has_callback" in captured',
                )
                assert captured.get("class") == "DetectionBlock"
                assert captured.get("model") == "yolo11n"
                assert captured.get("has_callback") is True
        finally:
            DetectionBlock.setup = orig_setup  # type: ignore[method-assign]
            DetectionBlock.run = orig_run  # type: ignore[method-assign]
            DetectionBlock.report = orig_report  # type: ignore[method-assign]
            execution_mod._JOB_STATES.clear()

    def test_queues_behind_a_running_job(
        self, app_and_routes: tuple, tmp_path: Path
    ) -> None:
        app, routes_mod = app_and_routes
        occupy_queue(execution_mod)
        try:
            client = TestClient(app, raise_server_exceptions=True)
            resp = client.post("/api/detection/run", json=_payload(tmp_path))
            assert resp.status_code == 200
            assert resp.json()["status"] == "queued"
        finally:
            release_queue(execution_mod)

    def test_run_rejects_invalid_config(
        self, app_and_routes: tuple, tmp_path: Path
    ) -> None:
        app, routes_mod = app_and_routes
        execution_mod._JOB_STATES.clear()
        payload = _payload(tmp_path)
        payload["model"] = {"backend": "ultralytics", "name": "not_a_model"}
        client = TestClient(app, raise_server_exceptions=True)
        resp = client.post("/api/detection/run", json=payload)
        assert resp.status_code == 422

    def test_run_refuses_filters_over_a_data_yaml(
        self, app_and_routes: tuple, tmp_path: Path
    ) -> None:
        """The form sends both; the filters would not reach the images (ADR-084)."""
        app, routes_mod = app_and_routes
        execution_mod._JOB_STATES.clear()
        spec = tmp_path / "data.yaml"
        spec.write_text("train: t\nval: v\nnames: [a]\n", encoding="utf-8")
        payload = _payload(tmp_path)
        payload["data"] = {
            "data_yaml": str(spec),
            "preprocessing": {"steps": [{"kind": "grayscale"}]},
        }
        client = TestClient(app, raise_server_exceptions=True)
        resp = client.post("/api/detection/run", json=payload)
        assert resp.status_code == 422
        assert "data.base_dir" in resp.text
        assert execution_mod._JOB_STATES == {}


class TestDetectionCompareSweep:
    def test_compare_dispatches_and_reports(
        self,
        app_and_routes: tuple,
        live_client: TestClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from visionforge.core.comparison import ComparisonTrial

        app, routes_mod = app_and_routes
        execution_mod._JOB_STATES.clear()

        def fake_compare(
            runner, config_dict, model_names, metric, progress_callback=None
        ):  # type: ignore[no-untyped-def]
            return [
                ComparisonTrial("yolo11s", "success", {"map50_95": 0.5}),
                ComparisonTrial("yolo11n", "success", {"map50_95": 0.4}),
            ]

        monkeypatch.setattr(strategies_mod, "run_model_comparison", fake_compare)
        try:
            client = live_client
            payload = {
                "config": _payload(tmp_path),
                "model_names": ["yolo11n", "yolo11s"],
            }
            resp = client.post("/api/detection/compare", json=payload)
            assert resp.status_code == 200, resp.text
            run_id = resp.json()["run_id"]

            status = wait_experiment_done(client)
            assert status["status"] == "completed", status

            report = client.get(f"/api/experiment/result/{run_id}").json()["report"]
            assert report["metric"] == "map50_95"  # defaulted from primary_metric
            assert report["top_3"][0]["model_arch"] == "yolo11s"
        finally:
            execution_mod._JOB_STATES.clear()

    def test_sweep_dispatches_and_reports(
        self,
        app_and_routes: tuple,
        live_client: TestClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from visionforge.core.sweep import SweepTrial

        app, routes_mod = app_and_routes
        execution_mod._JOB_STATES.clear()

        def fake_sweep(
            runner, base, space, *, mode, metric, n_trials, seed, progress_callback=None
        ):  # type: ignore[no-untyped-def]
            return [
                SweepTrial(
                    0, {"training.learning_rate": 0.01}, "success", {"map50_95": 0.6}
                )
            ]

        monkeypatch.setattr(strategies_mod, "run_sweep", fake_sweep)
        try:
            client = live_client
            payload = {
                "config": _payload(tmp_path),
                "mode": "grid",
                "search_space": {"training.learning_rate": [0.01, 0.001]},
            }
            resp = client.post("/api/detection/sweep", json=payload)
            assert resp.status_code == 200, resp.text
            run_id = resp.json()["run_id"]

            status = wait_experiment_done(client)
            assert status["status"] == "completed", status

            report = client.get(f"/api/experiment/result/{run_id}").json()["report"]
            assert report["mode"] == "grid"
            assert report["metric"] == "map50_95"
        finally:
            execution_mod._JOB_STATES.clear()
