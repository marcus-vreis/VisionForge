"""Coverage for ``_open_native_folder_dialog`` and ``_execute_run_test``.

These two routes.py helpers carry the heaviest uncovered code in PR #32. The
folder picker uses tkinter; the test runner loads a saved checkpoint and runs a
fresh Evaluator pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from visionforge.gui.api.datasets_routes import _open_native_folder_dialog
from visionforge.gui.api.evaluation_routes import (
    _execute_batch_predict,
    _execute_onnx_export,
    _execute_run_test,
)
from visionforge.gui.api.schemas import (
    BatchPredictRequest,
    ExportOnnxRequest,
    RunTestRequest,
)

# ── dataset + checkpoint helpers ────────────────────────────────────────────


class _TinyBinaryModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc(x.flatten(1)))


def _make_dataset(root: Path) -> Path:
    for split in ("train", "val", "test"):
        for cls in ("class_a", "class_b"):
            folder = root / split / cls
            folder.mkdir(parents=True)
            img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
            img.save(folder / "image.png")
    return root


def _make_run_dir(tmp: Path, dataset_root: Path) -> Path:
    """Create a fake completed-run directory: best_model.pth + run.json."""
    run_dir = tmp / "models" / "exp1" / "20260522_120000_000000"
    run_dir.mkdir(parents=True)

    # Save a state_dict that matches ModelFactory("resnet18", num_classes=1).
    from visionforge.models.factory import ModelFactory
    from visionforge.utils.config import ModelConfig

    real_model = ModelFactory.create(
        ModelConfig(name="resnet18", num_classes=1, pretrained=False)
    )
    ckpt_path = run_dir / "best_model.pth"
    torch.save(real_model.state_dict(), ckpt_path)

    run_json = {
        "id": "exp1_20260522_120000_000000",
        "experiment": "exp1",
        "timestamp": "2026-05-22T12:00:00",
        "status": "completed",
        "device_used": "cpu",
        "run_dir": str(run_dir.resolve()),
        "config": {
            "name": "exp1",
            "task": "binary",
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
            "training": {
                "learning_rate": 0.001,
                "epochs": 1,
                "batch_size": 2,
                "seed": 0,
            },
            "data": {
                "base_dir": str(dataset_root),
                "num_workers": 0,
                "pin_memory": False,
                "transforms": {"image_size": 32},
            },
            "output": {
                "models_dir": str(tmp / "models"),
                "graphics_dir": str(tmp / "graphics"),
                "logs_dir": str(tmp / "logs"),
                "reports_dir": str(tmp / "reports"),
            },
            "device": {"kind": "cpu"},
        },
        "metrics": {
            "best_val_loss": 0.5,
            "best_epoch": 1,
            "total_epochs": 1,
        },
        "history": [],
        "artifacts": {"model": str(ckpt_path), "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    return run_dir


# ── _open_native_folder_dialog ───────────────────────────────────────────────


class TestOpenNativeFolderDialog:
    def test_returns_resolved_path_on_success(self, tmp_path: Path) -> None:
        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askdirectory", return_value=str(tmp_path)),
        ):
            resp = _open_native_folder_dialog()
        assert resp.cancelled is False
        assert Path(resp.path) == tmp_path.resolve()

    def test_returns_cancelled_when_user_dismisses(self) -> None:
        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askdirectory", return_value=""),
        ):
            resp = _open_native_folder_dialog()
        assert resp.cancelled is True
        assert resp.path == ""
        assert resp.message  # human message present

    def test_container_says_why_instead_of_failing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Inside Docker there is no display, so the dialog can never open.

        Letting Tk fail and reporting its error reads like a bug; naming the
        cause and the mounted path the user should type reads like the expected
        consequence of running headless (ADR-042 part 2).
        """
        monkeypatch.setenv("VISIONFORGE_CONTAINER", "1")
        with patch("tkinter.Tk", side_effect=AssertionError("must not be called")):
            resp = _open_native_folder_dialog()
        assert resp.cancelled is True
        assert "container" in (resp.message or "")
        assert "/work/datasets" in (resp.message or "")

    def test_outside_a_container_the_dialog_is_still_attempted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("VISIONFORGE_CONTAINER", raising=False)
        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askdirectory", return_value=str(tmp_path)),
        ):
            resp = _open_native_folder_dialog()
        assert resp.cancelled is False

    def test_returns_cancelled_when_tk_raises(self) -> None:
        with patch("tkinter.Tk", side_effect=RuntimeError("no display")):
            resp = _open_native_folder_dialog()
        assert resp.cancelled is True
        assert "Falha" in (resp.message or "")

    def test_returns_cancelled_when_tkinter_not_installed(self) -> None:
        """Drop ``tkinter`` from sys.modules and block re-import."""
        # Stash the real tkinter so we can restore it after the test.
        saved = {
            name: sys.modules.pop(name)
            for name in list(sys.modules)
            if name == "tkinter" or name.startswith("tkinter.")
        }
        try:
            with patch.dict(sys.modules, {"tkinter": None}):  # noqa: PTH118
                resp = _open_native_folder_dialog()
            assert resp.cancelled is True
            assert "tkinter" in (resp.message or "").lower()
        finally:
            sys.modules.update(saved)


# ── _execute_run_test ────────────────────────────────────────────────────────


@pytest.fixture
def configured_run(tmp_path: Path) -> tuple[Path, Path]:
    """Return (run_dir, dataset_root) for a completed-looking run."""
    dataset_root = _make_dataset(tmp_path / "ds")
    run_dir = _make_run_dir(tmp_path, dataset_root)
    return run_dir, dataset_root


class TestExecuteRunTest:
    def test_appends_test_record_to_run_json(
        self, configured_run: tuple[Path, Path]
    ) -> None:
        run_dir, dataset_root = configured_run
        # ADR-080: one folder — the evaluation set itself, not a dataset root
        # with split names.
        req = RunTestRequest(data_dir=str(dataset_root / "test"), label="smoke")
        resp = _execute_run_test(run_dir, req)
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert len(data["tests"]) == 1
        rec = data["tests"][0]
        assert rec["label"] == "smoke"
        assert rec["test_id"] == resp.test_id
        assert Path(rec["base_dir"]) == (dataset_root / "test").resolve()
        assert "accuracy" in rec["metrics"]
        assert Path(rec["artifacts"]["confusion_matrix"]).exists()
        # Per-test plot set must mirror the training-time evaluation outputs.
        assert Path(rec["artifacts"]["confusion_matrix_normalized"]).exists()
        if "roc_curve" in rec["artifacts"]:
            assert Path(rec["artifacts"]["roc_curve"]).exists()
        if "precision_recall_curve" in rec["artifacts"]:
            assert Path(rec["artifacts"]["precision_recall_curve"]).exists()

    def test_label_defaults_to_dataset_name_when_omitted(
        self, configured_run: tuple[Path, Path]
    ) -> None:
        run_dir, dataset_root = configured_run
        req = RunTestRequest(data_dir=str(dataset_root / "test"))
        resp = _execute_run_test(run_dir, req)
        # Falls back to the chosen folder's own name.
        assert resp.label == "test"

    def test_multiple_calls_accumulate_history(
        self, configured_run: tuple[Path, Path]
    ) -> None:
        run_dir, dataset_root = configured_run
        for label in ("a", "b", "c"):
            _execute_run_test(
                run_dir,
                RunTestRequest(data_dir=str(dataset_root / "test"), label=label),
            )
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        labels = [t["label"] for t in data["tests"]]
        assert labels == ["a", "b", "c"]

    def test_a_test_that_ends_during_another_is_kept(
        self, configured_run: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from visionforge.core.evaluator import Evaluator

        run_dir, dataset_root = configured_run
        real = Evaluator.evaluate
        nested = iter([True])

        def evaluate(self: Any, model: Any, loader: Any) -> Any:
            if next(nested, False):  # a second test starts and ends during the first
                _execute_run_test(run_dir, _request("quick"))
            return real(self, model, loader)

        def _request(label: str) -> RunTestRequest:
            return RunTestRequest(data_dir=str(dataset_root / "test"), label=label)

        monkeypatch.setattr(Evaluator, "evaluate", evaluate)
        _execute_run_test(run_dir, _request("slow"))

        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert [t["label"] for t in data["tests"]] == ["quick", "slow"]

    def test_a_run_with_no_checkpoint_says_so(
        self, configured_run: tuple[Path, Path]
    ) -> None:
        """A run stopped before its first epoch records no model (ADR-111)."""
        run_dir, dataset_root = configured_run
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        data["artifacts"]["model"] = None
        (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")

        request = RunTestRequest(data_dir=str(dataset_root / "test"))
        with pytest.raises(FileNotFoundError, match="não tem um checkpoint utilizável"):
            _execute_run_test(run_dir, request)

    def test_a_folder_with_no_training_split_beside_it_is_scored(
        self, configured_run: tuple[Path, Path], tmp_path: Path
    ) -> None:
        """The chosen folder is the whole evaluation set, wherever it lives.

        Regression: the test used to build a full DataModule with base_dir set to
        the folder's parent, so it demanded ``<parent>/train`` and ``<parent>/val``
        and failed with WinError 3 on any folder not sitting beside them.
        """
        run_dir, _ = configured_run
        holdout = tmp_path / "Classification - USK-COFFEE ção" / "holdout 2026"
        for cls in ("class_a", "class_b"):
            (holdout / cls).mkdir(parents=True)
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(
                holdout / cls / "img.png"
            )
        assert not (holdout.parent / "train").exists()

        resp = _execute_run_test(run_dir, RunTestRequest(data_dir=str(holdout)))

        assert resp.label == "holdout 2026"
        rec = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["tests"][0]
        assert Path(rec["base_dir"]) == holdout.resolve()
        assert rec["metrics"]["accuracy"] in (0.0, 0.5, 1.0)

    def test_the_training_dataset_may_be_gone(
        self, configured_run: tuple[Path, Path], tmp_path: Path
    ) -> None:
        """Class names come from run.json; the training folder is not read."""
        import shutil

        run_dir, dataset_root = configured_run
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        data["class_names"] = ["class_a", "class_b"]
        (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")
        holdout = tmp_path / "holdout"
        shutil.copytree(dataset_root / "test", holdout)
        shutil.rmtree(dataset_root)

        resp = _execute_run_test(run_dir, RunTestRequest(data_dir=str(holdout)))

        assert resp.label == "holdout"

    def test_a_single_class_folder_says_which_folder_to_choose(
        self, configured_run: tuple[Path, Path]
    ) -> None:
        """Picking ``test/class_a`` (images, no sub-folders) is a user error."""
        run_dir, dataset_root = configured_run
        request = RunTestRequest(data_dir=str(dataset_root / "test" / "class_a"))
        with pytest.raises(ValueError, match="uma subpasta por classe"):
            _execute_run_test(run_dir, request)

    def test_a_missing_folder_names_the_path(
        self, configured_run: tuple[Path, Path], tmp_path: Path
    ) -> None:
        run_dir, _ = configured_run
        missing = tmp_path / "não existe"
        request = RunTestRequest(data_dir=str(missing))
        with pytest.raises(FileNotFoundError, match="não existe"):
            _execute_run_test(run_dir, request)


# ── /api/runs/{id}/test endpoint integration ─────────────────────────────────


class TestRunTestEndpoint:
    def test_404_on_unknown_run(self, tmp_path: Path) -> None:
        from visionforge.gui.server import app

        with patch("visionforge.gui.api.routes._MODELS_DIR", tmp_path):
            client = TestClient(app, raise_server_exceptions=True)
            resp = client.post(
                "/api/runs/does_not_exist/test",
                json={"data_dir": str(tmp_path)},
            )
        assert resp.status_code == 404

    def test_400_when_dataset_layout_invalid(
        self, tmp_path: Path, configured_run: tuple[Path, Path]
    ) -> None:
        """An ExperimentConfig validation error must surface as HTTP 400."""
        from visionforge.gui.server import app

        run_dir, _ = configured_run
        models_dir = run_dir.parent.parent  # tmp / models
        with patch("visionforge.gui.api.routes._MODELS_DIR", models_dir):
            client = TestClient(app, raise_server_exceptions=True)
            resp = client.post(
                f"/api/runs/{run_dir.name}/test",
                json={"data_dir": str(tmp_path / "nonexistent")},
            )
        assert resp.status_code == 400


# ── /api/dataset/pick endpoint integration ───────────────────────────────────


class TestClassificationOnlyActionsRejectDetection:
    """Batch inference + ONNX export stay classification-only (detection 400s).

    The per-model test is now detection-aware (brick D2); batch/ONNX are not.
    """

    @staticmethod
    def _make_detection_run(tmp_path: Path) -> Path:
        run_dir = tmp_path / "models" / "det1" / "20260601_120000_000000"
        run_dir.mkdir(parents=True)
        run_json = {
            "id": "det1_20260601_120000_000000",
            "experiment": "det1",
            "timestamp": "2026-06-01T12:00:00",
            "status": "completed",
            "run_dir": str(run_dir.resolve()),
            "config": {
                "name": "det1",
                "task": "detection",
                "model": {"name": "yolo11n"},
            },
            "metrics": {"map50": 0.5, "total_epochs": 1},
            "history": [],
            "artifacts": {
                "model": str(run_dir / "weights" / "best.pt"),
                "graphics": [],
            },
            "tests": [],
        }
        (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
        return run_dir

    def test_batch_predict_rejects_detection(self, tmp_path: Path) -> None:
        run_dir = self._make_detection_run(tmp_path)
        request = BatchPredictRequest(input_dir=str(tmp_path))
        with pytest.raises(ValueError, match="detection"):
            _execute_batch_predict(run_dir, request)

    def test_onnx_export_rejects_torchvision_detection(self, tmp_path: Path) -> None:
        # Ultralytics detection export is supported (brick F); torchvision is not.
        run_dir = self._make_detection_run(tmp_path)
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        data["config"]["model"]["backend"] = "torchvision"
        data["config"]["model"]["name"] = "fasterrcnn_resnet50_fpn"
        ckpt = run_dir / "best.pt"
        ckpt.write_bytes(b"fake")
        data["artifacts"]["model"] = str(ckpt)
        (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")
        request = ExportOnnxRequest()
        with pytest.raises(ValueError, match="torchvision"):
            _execute_onnx_export(run_dir, request)


class TestDatasetPickEndpoint:
    def test_returns_path_when_dialog_succeeds(self, tmp_path: Path) -> None:
        from visionforge.gui.server import app

        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askdirectory", return_value=str(tmp_path)),
        ):
            client = TestClient(app, raise_server_exceptions=True)
            resp = client.post("/api/dataset/pick")
        assert resp.status_code == 200
        body = resp.json()
        assert body["cancelled"] is False
        assert Path(body["path"]) == tmp_path.resolve()


class TestDetectionYamlPickEndpoint:
    def test_returns_path_when_dialog_succeeds(self, tmp_path: Path) -> None:
        from visionforge.gui.server import app

        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text("nc: 1\n", encoding="utf-8")
        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askopenfilename", return_value=str(data_yaml)),
        ):
            client = TestClient(app, raise_server_exceptions=True)
            resp = client.post("/api/detection/dataset/pick_yaml")
        assert resp.status_code == 200
        body = resp.json()
        assert body["cancelled"] is False
        assert Path(body["path"]) == data_yaml.resolve()

    def test_cancelled_when_dialog_dismissed(self) -> None:
        from visionforge.gui.server import app

        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askopenfilename", return_value=""),
        ):
            client = TestClient(app, raise_server_exceptions=True)
            resp = client.post("/api/detection/dataset/pick_yaml")
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True


class TestRunTestRoute:
    @staticmethod
    def _setup(tmp_path, monkeypatch, raises):  # type: ignore[no-untyped-def]
        import json

        from fastapi.testclient import TestClient

        from visionforge.gui.api import evaluation_routes
        from visionforge.gui.api import routes as routes_mod
        from visionforge.gui.server import app

        run_dir = tmp_path / "models" / "e" / "20260923_000000_000000"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(
            json.dumps({"experiment": "e", "config": {"task": "multiclass"}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(routes_mod, "_MODELS_DIR", tmp_path / "models")

        calls: list[Path] = []

        def boom(got_run_dir, _req):  # type: ignore[no-untyped-def]
            calls.append(got_run_dir)
            raise raises

        monkeypatch.setattr(evaluation_routes, "_execute_run_test", boom)
        return TestClient(app), run_dir, calls

    @pytest.mark.parametrize(
        "exc", [FileNotFoundError("sem checkpoint"), ValueError("pasta errada")]
    )
    def test_user_errors_are_400(self, tmp_path, monkeypatch, exc) -> None:  # type: ignore[no-untyped-def]
        client, run_dir, calls = self._setup(tmp_path, monkeypatch, exc)

        resp = client.post(f"/api/runs/{run_dir.name}/test", json={"data_dir": "x"})

        assert resp.status_code == 400
        assert resp.json()["detail"] == str(exc)
        assert calls == [run_dir]

    def test_anything_else_is_a_500_that_names_the_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, run_dir, calls = self._setup(tmp_path, monkeypatch, KeyError("model"))

        resp = client.post(f"/api/runs/{run_dir.name}/test", json={"data_dir": "x"})

        assert resp.status_code == 500
        assert resp.json()["detail"] == (
            "Algo deu errado no servidor. Detalhe técnico: KeyError: 'model'"
        )
        assert calls == [run_dir]
