from __future__ import annotations

from typing import Any

import pytest

from visionforge.core.sweep import run_sweep, validate_sweep_space
from visionforge.core.task_runner import RunResult


class _FakeConfig:
    """Stand-in config type whose model_validate just echoes the dict."""

    @classmethod
    def model_validate(cls, d: dict[str, Any]) -> dict[str, Any]:
        return d


class _FakeRunner:
    """Runner whose score peaks at learning_rate == 0.05 (higher is better)."""

    config_type = _FakeConfig

    def __init__(self, fail_lr: float | None = None) -> None:
        self._fail_lr = fail_lr
        self.seen: list[float] = []
        self.names: list[str] = []

    def run(self, cfg: dict[str, Any]) -> RunResult:
        lr = cfg["training"]["learning_rate"]
        self.seen.append(lr)
        self.names.append(cfg["name"])
        if self._fail_lr is not None and lr == self._fail_lr:
            return RunResult(status="failed", error="boom")
        return RunResult(
            metrics={"score": 1.0 - abs(lr - 0.05)},
            # A sweep ranks on validation (ADR-131); the fake scores both alike.
            selection_metrics={"score": 1.0 - abs(lr - 0.05)},
            status="success",
            training_time_s=0.1,
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return "score"


def _base() -> dict[str, Any]:
    return {
        "name": "x",
        "model": {"name": "resnet18"},
        "training": {"learning_rate": 0.01},
    }


class TestGridSweep:
    def test_runs_all_points_and_ranks_best_first(self) -> None:
        trials = run_sweep(
            _FakeRunner(),
            _base(),
            {"training.learning_rate": [0.01, 0.05, 0.1]},
            mode="grid",
            metric="score",
        )
        assert len(trials) == 3
        assert all(t.status == "success" for t in trials)
        assert trials[0].overrides["training.learning_rate"] == 0.05

    def test_each_trial_is_named_after_the_value_it_varies(self) -> None:
        runner = _FakeRunner()
        run_sweep(
            runner,
            _base(),
            {"training.learning_rate": [0.001, 0.002]},
            mode="grid",
            metric="score",
        )
        assert runner.names == ["x_lr0.001", "x_lr0.002"]

    def test_cartesian_product_of_two_axes(self) -> None:
        trials = run_sweep(
            _FakeRunner(),
            _base(),
            {
                "training.learning_rate": [0.01, 0.1],
                "model.name": ["resnet18", "resnet50"],
            },
            mode="grid",
            metric="score",
        )
        assert len(trials) == 4

    def test_failed_trials_sort_last(self) -> None:
        trials = run_sweep(
            _FakeRunner(fail_lr=0.1),
            _base(),
            {"training.learning_rate": [0.05, 0.1]},
            mode="grid",
            metric="score",
        )
        assert trials[0].status == "success"
        assert trials[-1].status == "failed"
        assert trials[-1].error == "boom"

    def test_emits_trial_start_and_end_per_point(self) -> None:
        events: list[dict[str, Any]] = []
        run_sweep(
            _FakeRunner(fail_lr=0.1),
            _base(),
            {"training.learning_rate": [0.05, 0.1]},
            mode="grid",
            metric="score",
            progress_callback=events.append,
        )
        assert [e["event"] for e in events] == [
            "trial_start",
            "trial_end",
            "trial_start",
            "trial_end",
        ]
        assert events[0]["trial_index"] == 0
        assert events[0]["total_trials"] == 2
        assert events[0]["overrides"] == {"training.learning_rate": 0.05}
        # trial_end carries the outcome, including for failed trials.
        assert events[1]["status"] == "success"
        assert events[3]["status"] == "failed"


class TestRandomSweep:
    def test_deterministic_with_seed(self) -> None:
        space = {
            "training.learning_rate": {"type": "uniform", "low": 0.01, "high": 0.1}
        }
        a = run_sweep(
            _FakeRunner(),
            _base(),
            space,
            mode="random",
            metric="score",
            n_trials=5,
            seed=7,
        )
        b = run_sweep(
            _FakeRunner(),
            _base(),
            space,
            mode="random",
            metric="score",
            n_trials=5,
            seed=7,
        )
        lrs_a = sorted(t.overrides["training.learning_rate"] for t in a)
        lrs_b = sorted(t.overrides["training.learning_rate"] for t in b)
        assert lrs_a == lrs_b
        assert len(a) == 5

    def test_choice_and_log_uniform(self) -> None:
        space = {
            "training.learning_rate": {
                "type": "log_uniform",
                "low": 0.001,
                "high": 0.1,
            },
            "model.name": {"type": "choice", "options": ["resnet18", "resnet50"]},
        }
        trials = run_sweep(
            _FakeRunner(),
            _base(),
            space,
            mode="random",
            metric="score",
            n_trials=3,
            seed=0,
        )
        assert len(trials) == 3
        assert all(
            t.overrides["model.name"] in ("resnet18", "resnet50") for t in trials
        )


class TestOptunaSweep:
    def test_tpe_runs_n_trials_and_ranks_best_first(self) -> None:
        pytest.importorskip("optuna")
        space = {
            "training.learning_rate": {"type": "uniform", "low": 0.01, "high": 0.1}
        }
        trials = run_sweep(
            _FakeRunner(),
            _base(),
            space,
            mode="optuna",
            metric="score",
            n_trials=6,
            seed=0,
        )
        assert len(trials) == 6
        assert all(t.status == "success" for t in trials)
        # sampled values stay inside the declared range
        assert all(0.01 <= t.overrides["training.learning_rate"] <= 0.1 for t in trials)
        # the ranked-first trial holds the best score
        best = max(t.metrics["score"] for t in trials)
        assert trials[0].metrics["score"] == best

    def test_choice_param_suggested(self) -> None:
        pytest.importorskip("optuna")
        space = {
            "model.name": {"type": "choice", "options": ["resnet18", "resnet50"]},
            "training.learning_rate": {"type": "uniform", "low": 0.01, "high": 0.1},
        }
        trials = run_sweep(
            _FakeRunner(),
            _base(),
            space,
            mode="optuna",
            metric="score",
            n_trials=4,
            seed=1,
        )
        assert len(trials) == 4
        assert all(
            t.overrides["model.name"] in ("resnet18", "resnet50") for t in trials
        )


class TestGuards:
    def test_unknown_mode_raises(self) -> None:
        runner = _FakeRunner()
        base = _base()
        with pytest.raises(ValueError, match="mode"):
            run_sweep(
                runner,
                base,
                {"training.learning_rate": [0.1]},
                mode="bogus",
                metric="score",
            )

    @pytest.mark.parametrize("mode", ["random", "optuna"])
    @pytest.mark.parametrize(
        "spec",
        [
            0.1,
            {"type": "uniform", "low": 0.1},
            {"type": "uniform", "low": "a", "high": 1},
            {"type": "uniform", "low": 0.1, "high": float("inf")},
            {"type": "log_uniform", "low": 0, "high": 1},
        ],
    )
    def test_a_bad_param_is_refused_by_name_before_any_trial(
        self, mode: str, spec: Any
    ) -> None:
        runner = _FakeRunner()
        base = _base()
        with pytest.raises(ValueError, match="training.learning_rate"):
            run_sweep(
                runner,
                base,
                {"training.learning_rate": spec},
                mode=mode,
                metric="score",
            )
        assert runner.seen == []

    def test_a_grid_axis_must_be_a_list(self) -> None:
        # A text would be read as one value per character.
        runner = _FakeRunner()
        base = _base()
        with pytest.raises(ValueError, match="training.learning_rate"):
            run_sweep(
                runner,
                base,
                {"training.learning_rate": "1e-5"},
                mode="grid",
                metric="score",
            )
        assert runner.seen == []

    @pytest.mark.parametrize("mode", ["grid", "random", "optuna"])
    def test_a_model_name_axis_over_a_fixed_source_trains_nothing(
        self, mode: str
    ) -> None:
        runner = _FakeRunner()
        base = {**_base(), "model": {"name": "resnet18", "timm_model": "resnet10t"}}
        names = ["resnet18", "alexnet"]
        axis = names if mode == "grid" else {"type": "choice", "options": names}
        with pytest.raises(ValueError, match=r"model\.timm_model"):
            run_sweep(runner, base, {"model.name": axis}, mode=mode, metric="score")
        assert runner.seen == []

    def test_validate_sweep_space_rejects_unknown_path(self) -> None:
        base = _base()
        with pytest.raises(ValueError, match="Unknown sweep path"):
            validate_sweep_space(base, ["training.nope"])

    def test_validate_sweep_space_accepts_known_paths(self) -> None:
        validate_sweep_space(_base(), ["training.learning_rate", "model.name"])
