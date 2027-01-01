"""``POST /api/runs/{id}/robustness``: a saved classifier scored under corruptions.

End to end on the CPU: a real ImageFolder split in ``tmp_path``, a ResNet-18
checkpoint saved with random weights (no download), the route's handler and the
``tests[]`` entries it appends to ``run.json``. Nothing under test is mocked.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from visionforge.core.corruptions import CORRUPTION_NAMES, MAX_SEVERITY
from visionforge.core.robustness import CLEAN, CORRUPTION_SEED, relative_drop
from visionforge.gui.api import model_card, runs_routes
from visionforge.gui.api.robustness_run import (
    RobustnessRequest,
    execute_robustness,
)
from visionforge.gui.server_mode import READY, ROUTE_CLASSES, answers
from visionforge.utils import selftest_data

ROUTE = "POST /api/runs/{run_id}/robustness"
BASE_KEYS = {"test_id", "label", "base_dir", "timestamp", "metrics", "artifacts"}
ROBUSTNESS_KEYS = {
    "suite_id",
    "perturbation",
    "severity",
    "seed",
    "metric",
    "value",
    "clean_value",
    "relative_drop",
}
METRICS = {"accuracy", "f1", "precision", "recall", "auc_roc"}
CI_KEYS = {
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "confidence",
    "n_resamples",
    "n_samples",
}


def _make_run(tmp_path: Path, *, per_class: int = 10, task: str = "binary") -> Path:
    """A completed classification run whose test split has ``2 * per_class`` images."""
    from visionforge.models.factory import ModelFactory
    from visionforge.utils.config import ModelConfig

    base = selftest_data.build_classification_dataset(
        tmp_path / "ds", per_class=per_class
    )
    run_dir = tmp_path / "models" / "robust" / "20261214_120000_000000"
    run_dir.mkdir(parents=True)
    torch.manual_seed(0)
    model = ModelFactory.create(
        ModelConfig(name="resnet18", num_classes=1, pretrained=False)
    )
    checkpoint = run_dir / "best_model.pth"
    torch.save(model.state_dict(), checkpoint)
    record = {
        "record_version": 1,
        "id": "robust_20261214_120000_000000",
        "experiment": "robust",
        "timestamp": "2026-12-14T12:00:00",
        "status": "completed",
        "device_used": "cpu",
        "run_dir": str(run_dir.resolve()),
        "class_names": ["class_a", "class_b"],
        "config": {
            "name": "robust",
            "task": task,
            # As trained: the suite must not download the pretrained weights.
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": True},
            "training": {"epochs": 1, "batch_size": 8, "seed": 0},
            "data": {
                "base_dir": str(base),
                "num_workers": 0,
                "pin_memory": False,
                "transforms": {"image_size": 32},
            },
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        },
        "metrics": {"best_epoch": 1, "total_epochs": 1, "test_accuracy": 0.5},
        "history": [],
        "artifacts": {"model": str(checkpoint), "graphics": []},
        "tests": [],
        "warnings": [],
    }
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def _read(run_dir: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((run_dir / "run.json").read_text("utf-8"))
    return loaded


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return _make_run(tmp_path)


class TestTheEntries:
    def test_a_clean_entry_then_one_per_corruption_and_severity(
        self, run_dir: Path
    ) -> None:
        request = RobustnessRequest(
            perturbations=["gaussian_noise", "jpeg"], severities=[1, 5]
        )
        response = execute_robustness(run_dir, request)

        entries = _read(run_dir)["tests"]
        assert [
            (e["robustness"]["perturbation"], e["robustness"]["severity"])
            for e in entries
        ] == [
            (CLEAN, 0),
            ("gaussian_noise", 1),
            ("gaussian_noise", 5),
            ("jpeg", 1),
            ("jpeg", 5),
        ]
        assert response.tests == entries
        assert response.run_id == run_dir.name
        assert response.metric == "accuracy"

    def test_each_entry_has_the_holdout_keys_plus_the_suite(
        self, run_dir: Path
    ) -> None:
        response = execute_robustness(
            run_dir, RobustnessRequest(perturbations=["contrast"], severities=[3])
        )
        test_split = str(
            (Path(_read(run_dir)["config"]["data"]["base_dir"]) / "test").resolve()
        )
        for entry in _read(run_dir)["tests"]:
            assert set(entry) == BASE_KEYS | {"robustness", "metric_cis"}
            assert set(entry["robustness"]) == ROBUSTNESS_KEYS
            assert set(entry["metrics"]) == METRICS
            assert entry["base_dir"] == test_split
            assert entry["artifacts"] == {}
            assert entry["robustness"]["suite_id"] == response.suite_id
            assert entry["robustness"]["seed"] == CORRUPTION_SEED
            assert entry["robustness"]["metric"] == "accuracy"
            assert entry["test_id"].startswith(response.suite_id)
        clean, contrast = _read(run_dir)["tests"]
        assert (clean["label"], contrast["label"]) == ("clean", "contrast s3")
        assert clean["test_id"] != contrast["test_id"]

    def test_the_value_its_interval_and_the_drop_agree(self, run_dir: Path) -> None:
        execute_robustness(
            run_dir,
            RobustnessRequest(perturbations=["brightness", "gaussian_blur"]),
        )
        clean, *corrupted = _read(run_dir)["tests"]
        clean_value = clean["metrics"]["accuracy"]
        for entry in [clean, *corrupted]:
            suite = entry["robustness"]
            assert suite["value"] == entry["metrics"]["accuracy"]
            assert suite["clean_value"] == clean_value
            assert suite["relative_drop"] == relative_drop(clean_value, suite["value"])
            interval = entry["metric_cis"]["accuracy"]
            assert set(interval) == CI_KEYS
            assert interval["value"] == pytest.approx(suite["value"])
            assert interval["ci_low"] <= interval["value"] <= interval["ci_high"]
            assert interval["n_samples"] == 20
        assert clean["robustness"]["relative_drop"] in (0.0, None)
        assert len(corrupted) == 2 * MAX_SEVERITY

    def test_the_default_suite_is_every_corruption_at_every_severity(
        self, run_dir: Path
    ) -> None:
        execute_robustness(run_dir, RobustnessRequest())
        entries = _read(run_dir)["tests"]
        assert len(entries) == 1 + len(CORRUPTION_NAMES) * MAX_SEVERITY
        assert {e["robustness"]["perturbation"] for e in entries[1:]} == set(
            CORRUPTION_NAMES
        )

    def test_the_same_suite_twice_gives_the_same_numbers(self, run_dir: Path) -> None:
        request = RobustnessRequest(perturbations=["gaussian_noise"], severities=[4])
        execute_robustness(run_dir, request)
        execute_robustness(run_dir, request)
        first, second = _read(run_dir)["tests"][:2], _read(run_dir)["tests"][2:]
        assert [e["metrics"] for e in first] == [e["metrics"] for e in second]
        assert [e["metric_cis"] for e in first] == [e["metric_cis"] for e in second]
        assert first[0]["robustness"]["suite_id"] != second[0]["robustness"]["suite_id"]

    def test_entries_already_there_are_kept(self, run_dir: Path) -> None:
        record = _read(run_dir)
        holdout = {"test_id": "test_20261201_000000_000000", "label": "holdout"}
        record["tests"] = [holdout]
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        before = _read(run_dir)

        execute_robustness(
            run_dir, RobustnessRequest(perturbations=["jpeg"], severities=[2])
        )

        after = _read(run_dir)
        assert after["tests"][0] == holdout
        assert len(after["tests"]) == 3
        assert {k: v for k, v in after.items() if k != "tests"} == {
            k: v for k, v in before.items() if k != "tests"
        }

    def test_a_tiny_split_writes_no_interval(self, tmp_path: Path) -> None:
        run_dir = _make_run(tmp_path, per_class=3)
        execute_robustness(
            run_dir, RobustnessRequest(perturbations=["jpeg"], severities=[1])
        )
        assert all("metric_cis" not in e for e in _read(run_dir)["tests"])

    def test_the_run_page_and_the_model_card_read_them(self, run_dir: Path) -> None:
        execute_robustness(
            run_dir, RobustnessRequest(perturbations=["jpeg"], severities=[5])
        )
        record = _read(run_dir)
        detail = runs_routes._build_run_detail(run_dir, record, None)
        assert detail.tests == record["tests"]
        card = model_card.render_run_markdown(run_dir, record)
        assert "### clean" in card
        assert "### jpeg s5" in card
        assert "| accuracy |" in card


class TestWhatIsRefused:
    @pytest.mark.parametrize("task", ["regression", "detection"])
    def test_a_run_of_another_task(self, tmp_path: Path, task: str) -> None:
        run_dir = _make_run(tmp_path)
        record = _read(run_dir)
        record["config"]["task"] = task
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="classifica"):
            execute_robustness(run_dir, RobustnessRequest())
        assert _read(run_dir)["tests"] == []

    def test_a_run_without_a_checkpoint(self, run_dir: Path) -> None:
        (run_dir / "best_model.pth").unlink()
        with pytest.raises(FileNotFoundError, match="checkpoint"):
            execute_robustness(run_dir, RobustnessRequest())

    def test_a_run_whose_test_split_is_gone(self, run_dir: Path) -> None:
        base = Path(_read(run_dir)["config"]["data"]["base_dir"])
        shutil.rmtree(base / "test")
        with pytest.raises(FileNotFoundError, match=re.escape(str(base / "test"))):
            execute_robustness(run_dir, RobustnessRequest())

    def test_a_run_that_kept_no_dataset_folder(self, run_dir: Path) -> None:
        record = _read(run_dir)
        del record["config"]["data"]["base_dir"]
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="base_dir"):
            execute_robustness(run_dir, RobustnessRequest())

    def test_a_record_of_a_newer_contract(self, run_dir: Path) -> None:
        record = _read(run_dir)
        record["record_version"] = 99
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="99"):
            execute_robustness(run_dir, RobustnessRequest())


class TestTheRequest:
    def test_repeats_are_dropped_in_the_order_asked(self) -> None:
        request = RobustnessRequest(
            perturbations=["jpeg", "contrast", "jpeg"], severities=[3, 1, 3]
        )
        assert request.perturbations == ["jpeg", "contrast"]
        assert request.severities == [3, 1]

    @pytest.mark.parametrize(
        "body",
        [
            {"perturbations": ["fog"]},
            {"perturbations": []},
            {"severities": [0]},
            {"severities": [MAX_SEVERITY + 1]},
            {"severities": []},
        ],
    )
    def test_what_is_not_part_of_the_suite_is_refused(
        self, body: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            RobustnessRequest.model_validate(body)


class TestTheRoute:
    def test_it_appends_the_suite(self, run_dir: Path) -> None:
        from visionforge.gui.server import app

        with patch("visionforge.gui.api.routes._MODELS_DIR", run_dir.parent.parent):
            response = TestClient(app).post(
                f"/api/runs/{run_dir.name}/robustness",
                json={"perturbations": ["gaussian_noise"], "severities": [2]},
            )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["tests"] == _read(run_dir)["tests"]
        assert len(body["tests"]) == 2

    def test_it_does_not_need_the_initial_weights_of_the_training(
        self, run_dir: Path
    ) -> None:
        """The checkpoint holds every weight; the file the run started from may be gone."""
        from visionforge.gui.server import app

        record = _read(run_dir)
        gone = str(run_dir / "deleted.pth")
        record["config"]["model"]["weights_path"] = gone
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        with patch("visionforge.gui.api.routes._MODELS_DIR", run_dir.parent.parent):
            response = TestClient(app).post(
                f"/api/runs/{run_dir.name}/robustness",
                json={"perturbations": ["jpeg"], "severities": [1]},
            )
        assert response.status_code == 200, response.text
        after = _read(run_dir)
        assert len(after["tests"]) == 2
        # The record still says what the run trained with.
        assert after["config"] == record["config"]

    def test_404_on_an_unknown_run(self, tmp_path: Path) -> None:
        from visionforge.gui.server import app

        with patch("visionforge.gui.api.routes._MODELS_DIR", tmp_path):
            response = TestClient(app).post("/api/runs/nothing/robustness", json={})
        assert response.status_code == 404

    def test_400_for_a_run_of_another_task(self, run_dir: Path) -> None:
        from visionforge.gui.server import app

        record = _read(run_dir)
        record["config"]["task"] = "regression"
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        with patch("visionforge.gui.api.routes._MODELS_DIR", run_dir.parent.parent):
            response = TestClient(app).post(
                f"/api/runs/{run_dir.name}/robustness", json={}
            )
        assert response.status_code == 400

    def test_a_server_does_not_answer_it_until_it_is_reviewed(self) -> None:
        assert ROUTE_CLASSES[ROUTE] == "owner"
        assert ROUTE not in READY
        assert not answers(ROUTE)


def test_a_run_that_kept_no_class_names_reads_them_from_its_test_split(
    run_dir: Path,
) -> None:
    """Older records have no ``class_names``; with ``train/`` gone too, the test split names them."""
    record = _read(run_dir)
    del record["class_names"]
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    shutil.rmtree(Path(record["config"]["data"]["base_dir"]) / "train")

    execute_robustness(
        run_dir, RobustnessRequest(perturbations=["jpeg"], severities=[1])
    )

    clean, _ = _read(run_dir)["tests"]
    assert clean["metric_cis"]["accuracy"]["n_samples"] == 20
