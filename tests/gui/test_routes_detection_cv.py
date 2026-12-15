"""``POST /api/detection/cv`` (ADR-270): queues the K-fold, refuses what it cannot run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import visionforge.gui.api.execution as execution_mod
import visionforge.gui.api.strategies as strategies
from tests.helpers import wait_experiment_done
from visionforge.utils.messages import message

# Any: the tests swap its K-fold front for a fake.
strategies_mod: Any = strategies


def _payload(tmp_path: Path) -> dict[str, Any]:
    base = tmp_path / "ds"
    base.mkdir(parents=True, exist_ok=True)
    return {
        "name": "det_cv",
        "model": {"name": "yolo11n", "num_classes": 1, "pretrained": False},
        "data": {"base_dir": str(base), "image_size": 64},
        "training": {"epochs": 1, "batch_size": 2},
        "output": {
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
        },
    }


@pytest.fixture
def no_kfold(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """A K-fold front that records being called; a refused request never is."""
    calls: list[Any] = []

    def fake_cv(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))
        raise AssertionError("a refused K-fold must not start")

    monkeypatch.setattr(strategies_mod, "run_detection_cross_validation", fake_cv)
    return calls


class TestDetectionCv:
    def test_cv_dispatches_and_reports_the_fold_table(
        self,
        live_client: TestClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from visionforge.blocks._cv_common import CrossValidationReport, FoldResult

        execution_mod._JOB_STATES.clear()
        captured: dict[str, Any] = {}

        def fake_cv(  # type: ignore[no-untyped-def]
            config,
            *,
            n_folds,
            shuffle,
            seed,
            select_on="best",
            progress_callback=None,
            cancel_token=None,
        ):
            captured.update(
                n_folds=n_folds,
                seed=seed,
                select_on=select_on,
                config_type=type(config).__name__,
            )
            folds = [
                FoldResult(0, "success", 4, 2, {"map50_95": 0.3, "map50": 0.5}),
                FoldResult(1, "success", 4, 2, {"map50_95": 0.5, "map50": 0.7}),
            ]
            return CrossValidationReport(
                n_folds=n_folds,
                metric="map50_95",
                folds=folds,
                aggregate={"map50_95": {"mean": 0.4, "std": 0.14, "n": 2}},
                select_on=select_on,
            )

        monkeypatch.setattr(strategies_mod, "run_detection_cross_validation", fake_cv)
        try:
            resp = live_client.post(
                "/api/detection/cv",
                json={"config": _payload(tmp_path), "n_folds": 2, "fold_seed": 9},
            )
            assert resp.status_code == 200, resp.text
            run_id = resp.json()["run_id"]

            status = wait_experiment_done(live_client)
            assert status["status"] == "completed", status
            assert captured == {
                "n_folds": 2,
                "seed": 9,
                "select_on": "best",
                "config_type": "DetectionConfig",
            }

            report = live_client.get(f"/api/experiment/result/{run_id}").json()[
                "report"
            ]
            assert report["metric"] == "map50_95"
            assert report["successful_folds"] == 2
            assert report["aggregate"]["map50_95"]["mean"] == 0.4
            assert (Path(report["report_dir"]) / "cv_summary.json").exists()
        finally:
            execution_mod._JOB_STATES.clear()

    def test_refuses_a_data_yaml_config_before_queuing(
        self, live_client: TestClient, tmp_path: Path, no_kfold: list[Any]
    ) -> None:
        cfg = _payload(tmp_path)
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text("train: images/train\n", encoding="utf-8")
        cfg["data"]["data_yaml"] = str(data_yaml)

        resp = live_client.post(
            "/api/detection/cv",
            json={"config": cfg, "n_folds": 2},
            headers={"X-VF-Lang": "en"},
        )

        assert resp.status_code == 422, resp.text
        assert resp.json()["detail"] == message("en", "cv.detection_needs_base_dir")
        assert no_kfold == []

    def test_refuses_last_under_early_stopping_before_queuing(
        self, live_client: TestClient, tmp_path: Path, no_kfold: list[Any]
    ) -> None:
        cfg = _payload(tmp_path)
        cfg["training"]["patience"] = 7

        resp = live_client.post(
            "/api/detection/cv",
            json={"config": cfg, "n_folds": 2, "select_on": "last"},
            headers={"X-VF-Lang": "en"},
        )

        assert resp.status_code == 422, resp.text
        assert resp.json()["detail"] == message(
            "en", "cv.detection_last_patience", patience=7
        )
        assert no_kfold == []

    def test_rejects_an_invalid_config(
        self, live_client: TestClient, tmp_path: Path, no_kfold: list[Any]
    ) -> None:
        cfg = _payload(tmp_path)
        cfg["model"]["name"] = "fasterrcnn_resnet50_fpn"  # not an Ultralytics model

        resp = live_client.post("/api/detection/cv", json={"config": cfg, "n_folds": 2})

        assert resp.status_code == 422
        assert no_kfold == []
