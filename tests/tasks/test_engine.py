from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from visionforge.core import training_loop
from visionforge.tasks import (
    BaseTaskConfig,
    TaskSpec,
    clear_task_registry,
    get_task,
    register_task,
)
from visionforge.tasks.engine import GenericTaskEngine, TaskRunContext


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_task_registry()
    yield
    clear_task_registry()


def _make_batches(n: int = 4) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(0)
    return [
        (torch.randn(4, 3, generator=gen), torch.randn(4, 1, generator=gen))
        for _ in range(n)
    ]


def _register_toy(key: str = "toyreg") -> Any:
    @register_task(
        key=key,
        label="Toy",
        accent="#2dd4bf",
        metrics={"mae": "lower"},
        primary_metric="mae",
    )
    class ToyTask(TaskSpec):
        def build_model(self, cfg: Any) -> nn.Module:
            return nn.Linear(3, 1)

        def build_loaders(self, cfg: Any):
            return _make_batches(), _make_batches(2), _make_batches(1)

        def compute_loss(self, model: nn.Module, batch: Any, cfg: Any):
            inputs, targets = batch
            return nn.functional.mse_loss(model(inputs), targets)

        def compute_metrics(self, model: nn.Module, loader: Any, cfg: Any):
            errs = [(model(x) - y).abs().mean().item() for x, y in loader]
            return {"mae": sum(errs) / len(errs)}

    return ToyTask


def _config(tmp_path: Path, **training: Any) -> BaseTaskConfig:
    return BaseTaskConfig.model_validate(
        {
            "name": "toy_run",
            "data": {"base_dir": str(tmp_path)},
            "training": {"epochs": 3, "batch_size": 4, **training},
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }
    )


def test_sgd_preserves_the_zero_momentum_optimization_recipe(tmp_path: Path) -> None:
    """Three updates follow plain SGD with the configured weight decay."""
    _register_toy()
    engine = GenericTaskEngine(
        get_task("toyreg"),
        _config(tmp_path, optimizer="sgd", learning_rate=0.07, weight_decay=0.03),
    )
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(2.0)
    optimizer = engine._build_optimizer(model)
    inputs = torch.tensor([[1.5]], dtype=torch.float64)
    target = torch.tensor([[0.25]], dtype=torch.float64)
    expected = 2.0
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        nn.functional.mse_loss(model(inputs), target).backward()
        optimizer.step()
        expected -= 0.07 * (2 * (1.5 * expected - 0.25) * 1.5 + 0.03 * expected)
        assert model.weight.item() == pytest.approx(expected, rel=1e-14, abs=1e-15)


class TestGenericTaskEngineLevel1:
    def test_a_slow_epoch_streams_its_batches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(training_loop, "BATCH_PROGRESS_INTERVAL_S", 0.0)
        _register_toy()
        events: list[dict[str, Any]] = []
        GenericTaskEngine(get_task("toyreg"), _config(tmp_path)).run(events.append)

        batches = [e for e in events if e["event"] == "batch"]
        assert {e["epoch"] for e in batches} == {1, 2, 3}
        assert all(e["batch"] <= e["total_batches"] for e in batches)
        # Each epoch tells its last batch, where validation begins (ADR-205).
        last = {e["epoch"] for e in batches if e["batch"] == e["total_batches"]}
        assert last == {1, 2, 3}
        assert all(e["total_epochs"] == 3 for e in batches)

    def test_trains_streams_and_writes_run_json(self, tmp_path: Path) -> None:
        _register_toy()
        events: list[dict[str, Any]] = []
        result = GenericTaskEngine(get_task("toyreg"), _config(tmp_path)).run(
            events.append
        )

        kinds = [e["event"] for e in events]
        assert kinds[0] == "start"
        assert kinds[-1] == "end"
        assert kinds.count("epoch_end") == 3
        assert all("val_mae" in e for e in events if e["event"] == "epoch_end")
        cfg_lr = _config(tmp_path).training.learning_rate
        assert all(
            e["lr"] == pytest.approx(cfg_lr)
            for e in events
            if e["event"] == "epoch_end"
        )

        assert result.total_epochs == 3
        assert result.best_epoch >= 1
        assert "mae" in result.metrics
        assert "test_mae" in result.metrics  # test loader was provided
        assert result.model_path is not None
        assert result.model_path.is_file()

        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["task"] == "custom:toyreg"
        assert run_json["status"] == "completed"
        assert run_json["metrics"]["mae"] == pytest.approx(result.metrics["mae"])
        assert len(run_json["history"]) == 3
        assert "cuda" in run_json["environment"]
        # the primary-metric curve is rendered next to the checkpoint
        assert (result.run_dir / "mae_curve.png").is_file()

    def test_early_stopping_respects_patience(self, tmp_path: Path) -> None:
        @register_task(
            key="stuck",
            label="Stuck",
            accent="#112233",
            metrics={"score": "higher"},
            primary_metric="score",
        )
        class StuckTask(TaskSpec):
            def build_model(self, cfg: Any) -> nn.Module:
                return nn.Linear(3, 1)

            def build_loaders(self, cfg: Any):
                return _make_batches(1), _make_batches(1), None

            def compute_loss(self, model: nn.Module, batch: Any, cfg: Any):
                inputs, targets = batch
                return nn.functional.mse_loss(model(inputs), targets)

            def compute_metrics(self, model: nn.Module, loader: Any, cfg: Any):
                return {"score": 0.5}  # never improves after epoch 1

        cfg = _config(tmp_path, epochs=50, early_stopping_patience=2)
        result = GenericTaskEngine(get_task("stuck"), cfg).run()
        assert result.total_epochs == 3  # 1 best + 2 patience
        assert result.best_epoch == 1

    def test_zero_patience_disables_early_stopping(self, tmp_path: Path) -> None:
        @register_task(
            key="stuck0",
            label="Stuck",
            accent="#112233",
            metrics={"score": "higher"},
            primary_metric="score",
        )
        class StuckTask(TaskSpec):
            def build_model(self, cfg: Any) -> nn.Module:
                return nn.Linear(3, 1)

            def build_loaders(self, cfg: Any):
                return _make_batches(1), _make_batches(1), None

            def compute_loss(self, model: nn.Module, batch: Any, cfg: Any):
                inputs, targets = batch
                return nn.functional.mse_loss(model(inputs), targets)

            def compute_metrics(self, model: nn.Module, loader: Any, cfg: Any):
                return {"score": 0.5}  # never improves after epoch 1

        # patience 0 is the default and means "off", as in the built-in trainers
        cfg = _config(tmp_path, epochs=5)
        assert cfg.training.early_stopping_patience == 0
        result = GenericTaskEngine(get_task("stuck0"), cfg).run()
        assert result.total_epochs == 5
        assert result.best_epoch == 1

    def test_missing_primary_metric_fails_loudly(self, tmp_path: Path) -> None:
        @register_task(
            key="badmetrics",
            label="Bad",
            accent="#112233",
            metrics={"declared": "higher"},
            primary_metric="declared",
        )
        class BadTask(TaskSpec):
            def build_model(self, cfg: Any) -> nn.Module:
                return nn.Linear(3, 1)

            def build_loaders(self, cfg: Any):
                return _make_batches(1), _make_batches(1), None

            def compute_loss(self, model: nn.Module, batch: Any, cfg: Any):
                inputs, targets = batch
                return nn.functional.mse_loss(model(inputs), targets)

            def compute_metrics(self, model: nn.Module, loader: Any, cfg: Any):
                return {"other": 1.0}

        engine = GenericTaskEngine(get_task("badmetrics"), _config(tmp_path))
        with pytest.raises(ValueError, match="primary metric"):
            engine.run()

    def test_lower_is_better_selects_min_checkpoint(self, tmp_path: Path) -> None:
        values = iter([3.0, 1.0, 2.0, 5.0])

        @register_task(
            key="valley",
            label="Valley",
            accent="#112233",
            metrics={"err": "lower"},
            primary_metric="err",
        )
        class ValleyTask(TaskSpec):
            def build_model(self, cfg: Any) -> nn.Module:
                return nn.Linear(3, 1)

            def build_loaders(self, cfg: Any):
                return _make_batches(1), _make_batches(1), None

            def compute_loss(self, model: nn.Module, batch: Any, cfg: Any):
                inputs, targets = batch
                return nn.functional.mse_loss(model(inputs), targets)

            def compute_metrics(self, model: nn.Module, loader: Any, cfg: Any):
                try:
                    return {"err": next(values)}
                except StopIteration:
                    return {"err": 9.0}  # final re-evaluation after reload

        cfg = _config(tmp_path, epochs=4, early_stopping_patience=10)
        result = GenericTaskEngine(get_task("valley"), cfg).run()
        assert result.best_epoch == 2  # err=1.0 was the minimum


class TestGenericTaskEngineEmptyEpoch:
    """An epoch without a batch trains nothing, so the run must not complete."""

    def test_drop_last_with_fewer_samples_than_a_batch_is_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = _register_toy()
        ds = torch.utils.data.TensorDataset(torch.randn(10, 3), torch.randn(10, 1))

        def loaders(_self: Any, cfg: Any) -> Any:
            train = torch.utils.data.DataLoader(
                ds, batch_size=cfg.training.batch_size, drop_last=True
            )
            return train, _make_batches(2), None

        monkeypatch.setattr(spec, "build_loaders", loaders)
        events: list[dict[str, Any]] = []
        engine = GenericTaskEngine(get_task("toyreg"), _config(tmp_path, batch_size=32))
        with pytest.raises(ValueError, match="no batch in epoch 1.*drop_last"):
            engine.run(events.append)
        assert not [e for e in events if e["event"] in ("epoch_end", "end")]

    def test_a_single_use_loader_is_an_error_in_the_second_epoch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = _register_toy()
        monkeypatch.setattr(
            spec,
            "build_loaders",
            lambda _self, _cfg: (iter(_make_batches()), _make_batches(2), None),
        )
        engine = GenericTaskEngine(get_task("toyreg"), _config(tmp_path))
        with pytest.raises(ValueError, match="no batch in epoch 2"):
            engine.run()


class TestGenericTaskEngineNonFinite:
    def test_nan_loss_stops_in_epoch_one_and_marks_the_run_failed(
        self, tmp_path: Path
    ) -> None:
        """A NaN primary metric never improved: every epoch ran, no best checkpoint."""
        task = _register_toy()
        task.compute_metrics = lambda self, model, loader, cfg: {"mae": float("nan")}
        engine = GenericTaskEngine(get_task("toyreg"), _config(tmp_path))
        with pytest.raises(training_loop.NonFiniteMetricError, match="non-finite") as c:
            engine.run()
        assert "mae" in str(c.value)
        assert c.value.epoch == 1

        run_dir = next((tmp_path / "models").iterdir())
        assert not (run_dir / "best_model.pth").exists()
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert data["status"] == "failed"
        assert "non-finite" in data["error"]
        assert [w["code"] for w in data["warnings"]] == ["non_finite_metric"]

    def test_nan_train_loss_is_caught_even_when_the_metric_is_finite(
        self, tmp_path: Path
    ) -> None:
        task = _register_toy()
        task.compute_loss = lambda self, model, batch, cfg: (
            nn.functional.mse_loss(model(batch[0]), batch[1]) * float("nan")
        )
        engine = GenericTaskEngine(get_task("toyreg"), _config(tmp_path))
        with pytest.raises(training_loop.NonFiniteMetricError, match="train_loss"):
            engine.run()


class TestGenericTaskEngineStop:
    """The engine owns a Level 1 loop, so it reads the stop like a trainer (ADR-111)."""

    def test_stops_at_the_next_epoch_boundary(self, tmp_path: Path) -> None:
        from visionforge.core.cancellation import CancellationToken

        _register_toy()
        token = CancellationToken()

        def press_stop(event: dict[str, Any]) -> None:
            if event["event"] == "epoch_end" and event["epoch"] == 1:
                token.cancel()

        result = GenericTaskEngine(
            get_task("toyreg"), _config(tmp_path, early_stopping_patience=99)
        ).run(press_stop, cancel_token=token)

        assert result.total_epochs == 1  # of 3 configured
        assert result.stopped is True
        assert result.model_path is not None
        assert result.model_path.is_file()
        assert "mae" in result.metrics

    def test_stopped_before_the_first_epoch_keeps_nothing(self, tmp_path: Path) -> None:
        from visionforge.core.cancellation import CancellationToken

        _register_toy()
        token = CancellationToken()
        token.cancel()
        events: list[dict[str, Any]] = []

        result = GenericTaskEngine(get_task("toyreg"), _config(tmp_path)).run(
            events.append, cancel_token=token
        )

        assert [e["event"] for e in events] == ["start", "end"]
        assert result.total_epochs == 0
        assert result.stopped is True
        assert result.metrics == {}
        # Untrained weights are not saved and scored as if they were a result.
        assert result.model_path is None
        assert not (result.run_dir / "best_model.pth").exists()
        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["metrics"]["total_epochs"] == 0
        assert run_json["artifacts"]["model"] is None


class TestGenericTaskEngineLevel2:
    def test_a_loop_the_task_owns_is_never_cut(self, tmp_path: Path) -> None:
        """Level 2 runs to its end whatever the token says (ADR-111)."""
        from visionforge.core.cancellation import CancellationToken

        token = CancellationToken()

        @register_task(
            key="ownloop",
            label="Own loop",
            accent="#445566",
            metrics={"score": "higher"},
            primary_metric="score",
        )
        class OwnLoop(TaskSpec):
            def build_model(self, cfg: Any) -> nn.Module:
                return nn.Linear(1, 1)

            def build_loaders(self, cfg: Any):
                return [], [], None

            def compute_loss(self, model: Any, batch: Any, cfg: Any):
                raise AssertionError("Level 1 hooks must not run")

            def compute_metrics(self, model: Any, loader: Any, cfg: Any):
                raise AssertionError("Level 1 hooks must not run")

            def run(self, cfg: Any, ctx: TaskRunContext) -> dict[str, float]:
                token.cancel()  # pressed while the task's own loop runs
                return {"score": 0.9}

        result = GenericTaskEngine(get_task("ownloop"), _config(tmp_path)).run(
            cancel_token=token
        )

        assert result.metrics == {"score": 0.9}
        assert result.stopped is False

    def test_custom_run_bypasses_the_loop(self, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        @register_task(
            key="freeform",
            label="Freeform",
            accent="#445566",
            metrics={"score": "higher"},
            primary_metric="score",
        )
        class Freeform(TaskSpec):
            def build_model(self, cfg: Any) -> nn.Module:
                return nn.Linear(1, 1)

            def build_loaders(self, cfg: Any):
                return [], [], None

            def compute_loss(self, model: Any, batch: Any, cfg: Any):
                raise AssertionError("Level 1 hooks must not run")

            def compute_metrics(self, model: Any, loader: Any, cfg: Any):
                raise AssertionError("Level 1 hooks must not run")

            def run(self, cfg: Any, ctx: TaskRunContext) -> dict[str, float]:
                seen["run_dir"] = ctx.run_dir
                ctx.save_checkpoint(nn.Linear(1, 1), "final.pth")
                return {"score": 0.9}

        result = GenericTaskEngine(get_task("freeform"), _config(tmp_path)).run()
        assert result.metrics == {"score": 0.9}
        assert (seen["run_dir"] / "final.pth").is_file()
        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["task"] == "custom:freeform"
        assert run_json["metrics"]["score"] == 0.9


class TestNumpyMetrics:
    """scikit-learn and numpy hand metrics back as ``np.float32`` (or a tensor)."""

    def test_level_1_records_them_as_plain_numbers(self, tmp_path: Path) -> None:
        toy = _register_toy()

        def compute_metrics(self: Any, model: Any, loader: Any, cfg: Any) -> Any:
            return {"mae": np.float32(0.5), "count": np.int64(3), "t": torch.ones(1)}

        toy.compute_metrics = compute_metrics
        events: list[dict[str, Any]] = []

        result = GenericTaskEngine(get_task("toyreg"), _config(tmp_path, epochs=2)).run(
            events.append
        )

        json.dumps(events)  # what the page's event stream does
        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["metrics"]["mae"] == 0.5
        assert [row["val_mae"] for row in run_json["history"]] == [0.5, 0.5]
        assert [row["val_count"] for row in run_json["history"]] == [3, 3]
        assert [row["val_t"] for row in run_json["history"]] == [1.0, 1.0]

    def test_level_2_records_them_and_leaves_the_rest_alone(
        self, tmp_path: Path
    ) -> None:
        toy = _register_toy()
        toy.run = lambda self, cfg, ctx: {
            "mae": np.float32(0.5),
            "missing": None,
            "epochs": 7,
            "per_class": [0.1, 0.2],
        }

        result = GenericTaskEngine(get_task("toyreg"), _config(tmp_path)).run()

        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        recorded = run_json["metrics"]
        assert recorded["mae"] == 0.5
        assert recorded["missing"] is None
        assert recorded["epochs"] == 7
        assert recorded["per_class"] == [0.1, 0.2]
