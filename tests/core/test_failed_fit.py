"""A fit that raises leaves a run.json that says so (ADR-182).

The epochs trained before the exception are on disk, ``resume.pt`` and the best
checkpoint included, and without a record the History could neither list the
run nor continue it. Tiny synthetic data on CPU; the detector and YOLO are the
doubles of ``test_detection_trainer``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import visionforge.core.detection_trainer as detection_mod
from tests.core.test_anomaly_trainer import FakeAnomalyDataModule
from tests.core.test_anomaly_trainer import _config as _anomaly_config
from tests.core.test_detection_trainer import _config as _yolo_config
from tests.core.test_detection_trainer import (
    _FakeDetector,
    _make_fake_yolo,
    _tv_config,
)
from tests.core.test_regression_trainer import DummyRegressor, FakeRegressionDataModule
from tests.core.test_regression_trainer import _config as _regression_config
from tests.core.test_segmentation_trainer import FakeSegDataModule, TinySegModel
from tests.core.test_segmentation_trainer import _config as _segmentation_config
from tests.core.test_trainer import DummyBinaryModel, FakeDataModule
from tests.tasks.test_engine import _config as _custom_config
from tests.tasks.test_engine import _register_toy
from visionforge.core.anomaly_trainer import AnomalyTrainer
from visionforge.core.cancellation import CancellationToken
from visionforge.core.detection_trainer import DetectionTrainer
from visionforge.core.public_run_record import without_local_paths
from visionforge.core.regression_trainer import RegressionTrainer
from visionforge.core.segmentation_trainer import SegmentationTrainer
from visionforge.core.trainer import Trainer
from visionforge.gui.api.run_history import load_runs
from visionforge.models.anomaly_factory import ConvAutoencoder
from visionforge.tasks import clear_task_registry, get_task
from visionforge.tasks.engine import GenericTaskEngine
from visionforge.utils.config import ExperimentConfig

EPOCHS = 4
Fit = Callable[..., Any]


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    clear_task_registry()
    yield
    clear_task_registry()


def _classification_config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "run",
            "task": "binary",
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
            "training": {"epochs": EPOCHS, "early_stopping_patience": 0},
            "data": {"base_dir": str(tmp_path)},
            "device": {"kind": "cpu"},
            "output": {
                "models_dir": str(tmp_path / "models"),
                "graphics_dir": str(tmp_path / "graphics"),
                "logs_dir": str(tmp_path / "logs"),
                "reports_dir": str(tmp_path / "reports"),
            },
        }
    )


def _classification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    trainer = Trainer(_classification_config(tmp_path))
    return lambda **kw: trainer.fit(DummyBinaryModel(), FakeDataModule(), **kw)


_LONG = {"training": {"epochs": EPOCHS, "early_stopping_patience": 0}}


def _regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    trainer = RegressionTrainer(_regression_config(tmp_path, _LONG))
    return lambda **kw: trainer.fit(DummyRegressor(), FakeRegressionDataModule(), **kw)


def _segmentation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    trainer = SegmentationTrainer(_segmentation_config(tmp_path, _LONG))
    return lambda **kw: trainer.fit(TinySegModel(), FakeSegDataModule(), **kw)


def _anomaly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    trainer = AnomalyTrainer(_anomaly_config(tmp_path, _LONG))
    return lambda **kw: trainer.fit(
        ConvAutoencoder(latent_dim=8), FakeAnomalyDataModule(), **kw
    )


def _torchvision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    monkeypatch.setattr(
        detection_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
    )
    config = _tv_config(tmp_path)
    config.training.epochs = EPOCHS
    return DetectionTrainer(config).fit


def _yolo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    fake = _make_fake_yolo({})
    train = fake.train  # type: ignore[attr-defined]

    def train_with_last(self: Any, **kwargs: Any) -> object:
        weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        (weights / "last.pt").write_bytes(b"fake")
        return train(self, **kwargs)

    fake.train = train_with_last  # type: ignore[attr-defined]
    monkeypatch.setattr(detection_mod, "YOLO", fake)
    config = _yolo_config(tmp_path)
    config.training.epochs = EPOCHS
    return DetectionTrainer(config).fit


def _custom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fit:
    _register_toy()
    config = _custom_config(tmp_path, epochs=EPOCHS, early_stopping_patience=0)
    return GenericTaskEngine(get_task("toyreg"), config).run


BUILT_IN = [
    _classification,
    _regression,
    _segmentation,
    _anomaly,
    _torchvision,
    _yolo,
]


def _crash_at(epoch: int) -> Callable[[dict[str, Any]], None]:
    def callback(event: dict[str, Any]) -> None:
        if event["event"] == "epoch_end" and event["epoch"] == epoch:
            raise RuntimeError(r"CUDA out of memory in C:\Users\ana\dados\x.png")

    return callback


def _stop_at(epoch: int) -> dict[str, Any]:
    token = CancellationToken()

    def callback(event: dict[str, Any]) -> None:
        if event["event"] == "epoch_end" and event["epoch"] == epoch:
            token.cancel()

    return {"cancel_token": token, "progress_callback": callback}


def _only_run(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    [path] = (tmp_path / "models").rglob("run.json")
    return path.parent, json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("task", [*BUILT_IN, _custom])
def test_a_crash_in_the_middle_leaves_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    fit = task(tmp_path, monkeypatch)

    with pytest.raises(RuntimeError, match="out of memory"):
        fit(progress_callback=_crash_at(3))

    _, data = _only_run(tmp_path)
    assert data["status"] == "failed"
    assert data["stopped"] is False
    assert data["error"].startswith("RuntimeError: CUDA out of memory")
    assert [h["epoch"] for h in data["history"]] == [1, 2, 3]
    assert data["metrics"]["total_epochs"] == 3
    assert Path(data["artifacts"]["model"]).is_file()
    # What leaves the machine carries no folder of the account (ADR-174).
    assert without_local_paths(data)["error"].endswith("in x.png")

    [summary] = load_runs(tmp_path / "models")
    assert summary.status == "failed"
    assert summary.resumable is (task is not _custom)


@pytest.mark.parametrize("task", BUILT_IN[:-1])
def test_a_failed_run_continues_from_its_last_saved_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    with pytest.raises(RuntimeError):
        task(tmp_path, monkeypatch)(progress_callback=_crash_at(3))
    run_dir, _ = _only_run(tmp_path)

    epochs: list[int] = []
    task(tmp_path, monkeypatch)(
        resume_dir=run_dir,
        progress_callback=lambda e: (
            epochs.append(e["epoch"]) if e["event"] == "epoch_end" else None
        ),
    )

    # Epoch 3 raised before its state was saved, so it is trained again.
    assert epochs == [3, 4]
    same_dir, data = _only_run(tmp_path)
    assert same_dir == run_dir
    assert data["status"] == "completed"
    assert "error" not in data
    assert [h["epoch"] for h in data["history"]] == [1, 2, 3, 4]


@pytest.mark.parametrize("task", BUILT_IN[:-1])
def test_a_continuation_that_trains_nothing_keeps_the_record_it_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    """The metrics on the test split still describe the checkpoint on disk."""
    task(tmp_path, monkeypatch)(**_stop_at(1))
    run_dir, stopped = _only_run(tmp_path)
    assert stopped["stopped"] is True
    stopped["metrics"]["test_score"] = 0.75
    (run_dir / "run.json").write_text(json.dumps(stopped), encoding="utf-8")

    def crash_before_the_epoch_ends(event: dict[str, Any]) -> None:
        if event["event"] == "batch":
            raise RuntimeError("a corrupt image")

    monkeypatch.setattr("visionforge.core.training_loop.BATCH_PROGRESS_INTERVAL_S", 0.0)
    with pytest.raises(RuntimeError, match="corrupt image"):
        task(tmp_path, monkeypatch)(
            resume_dir=run_dir, progress_callback=crash_before_the_epoch_ends
        )

    _, data = _only_run(tmp_path)
    changed = {k for k in stopped if data[k] != stopped[k]}
    assert changed == {"status", "stopped"}
    assert data["status"] == "failed"
    assert data["error"] == "RuntimeError: a corrupt image"


def test_the_error_of_the_fit_is_the_one_raised_when_the_record_fails_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = Trainer(_classification_config(tmp_path))

    def full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(trainer, "_write_run_json", full_disk)
    with pytest.raises(RuntimeError, match="out of memory"):
        trainer.fit(
            DummyBinaryModel(), FakeDataModule(), progress_callback=_crash_at(2)
        )


@pytest.mark.parametrize("task", [_classification, _regression])
def test_an_interrupted_process_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    def interrupt(event: dict[str, Any]) -> None:
        if event["event"] == "epoch_end":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        task(tmp_path, monkeypatch)(progress_callback=interrupt)

    assert not list((tmp_path / "models").rglob("run.json"))


def test_a_custom_task_that_falls_in_its_last_scoring_keeps_its_epochs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _register_toy()
    scored = task.compute_metrics
    calls: list[int] = []

    def score(self: Any, model: Any, loader: Any, cfg: Any) -> dict[str, float]:
        calls.append(1)
        if len(calls) > EPOCHS:
            raise ValueError("the test split has no target")
        return dict(scored(self, model, loader, cfg))

    task.compute_metrics = score
    config = _custom_config(tmp_path, epochs=EPOCHS, early_stopping_patience=0)

    with pytest.raises(ValueError, match="no target"):
        GenericTaskEngine(get_task("toyreg"), config).run()

    _, data = _only_run(tmp_path)
    assert data["status"] == "failed"
    assert data["metrics"]["total_epochs"] == EPOCHS
