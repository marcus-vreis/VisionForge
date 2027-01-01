"""Reproducing a sweep: the winner, its config and seed, the delta with no verdict."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.reproduce import (
    MODELS_MODE,
    SWEEP,
    SWEEP_LIMIT,
    SWEEP_NO_VERDICT,
    SWEEP_QUESTION,
    ReproduceError,
    bundle_kind,
    exit_code,
    pick_seed,
    plan_reproduction,
    run_reproduction,
    sweep_trial_config,
    sweep_winner,
)
from visionforge.core.run_groups import write_run_group
from visionforge.core.sweep import SweepTrial
from visionforge.core.task_runner import RunResult
from visionforge.utils.regression_config import RegressionConfig

R2 = "r2"
MAE = "mae"
LR = "training.learning_rate"


def _config(tmp_path: Path) -> dict[str, Any]:
    (tmp_path / "data").mkdir(exist_ok=True)
    return {
        "name": "swp",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {"base_dir": str(tmp_path / "data"), "target_columns": ["target"]},
        "training": {"epochs": 1, "batch_size": 4, "seed": 5, "learning_rate": 0.01},
        "output": {"models_dir": str(tmp_path / "old" / "models")},
        "device": {"kind": "cpu"},
    }


def _trials() -> list[SweepTrial]:
    """Three trials in ranking order, as ``run_sweep`` returns them: best first."""
    return [
        SweepTrial(
            trial_index=2,
            overrides={LR: 0.003},
            status="success",
            metrics={R2: 0.81, MAE: 0.09},
            evaluation_metrics={R2: 0.77},
        ),
        SweepTrial(
            trial_index=0,
            overrides={LR: 0.1},
            status="success",
            metrics={R2: 0.70, MAE: 0.12},
        ),
        SweepTrial(trial_index=1, overrides={LR: 0.03}, error="boom"),
    ]


def _record(
    tmp_path: Path,
    trials: list[SweepTrial] | None = None,
    *,
    mode: str = "grid",
    best_index: int | None = 2,
) -> dict[str, Any]:
    """A real sweep group, written as ``record_sweep_group`` writes it."""
    rows = [asdict(t) for t in trials or _trials()]
    group_dir = write_run_group(
        kind="sweep",
        group_id="g-swp",
        name="swp",
        config=_config(tmp_path),
        report={
            "metric": R2,
            "metric_direction": "higher",
            "mode": mode,
            "n_planned": len(rows),
            "trials": rows,
            "best_index": best_index,
            "stopped": False,
            "report_dir": None,
        },
        report_json=None,
        models_dir=tmp_path / "models",
    )
    return dict(json.loads((group_dir / "run.json").read_text(encoding="utf-8")))


def _bundle(tmp_path: Path, record: dict[str, Any]) -> Path:
    run_dir = tmp_path / "bundled"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return export_experiment_bundle(run_dir, tmp_path / "swp.zip")


class Runner:
    """Trains nothing; answers with fixed final and validation metrics."""

    config_type = RegressionConfig

    def __init__(
        self,
        *,
        final: dict[str, float] | None = None,
        selection: dict[str, float] | None = None,
        status: str = "success",
    ) -> None:
        self._final = final or {}
        self._selection = selection or {}
        self._status = status
        self.configs: list[Any] = []

    def run(self, cfg: Any) -> RunResult:
        self.configs.append(cfg)
        return RunResult(
            metrics=dict(self._final),
            selection_metrics=dict(self._selection),
            status=self._status,
            error="" if self._status == "success" else "out of memory",
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


def _plan(tmp_path: Path, record: dict[str, Any], **kwargs: Any) -> Any:
    return plan_reproduction(
        _bundle(tmp_path, record), output=tmp_path / "out", **kwargs
    )


# ---------------------------------------------------------------- the winner


def test_a_sweep_group_is_recognised() -> None:
    assert bundle_kind({"block": "sweep", "group": {"kind": "sweep"}}) == SWEEP
    assert bundle_kind({"group": {"kind": "sweep"}}) == SWEEP


def test_the_winner_is_the_trial_best_index_names_not_the_first_child() -> None:
    group = {
        "best_index": 4,
        "children": [
            {"trial_index": 1, "status": "success"},
            {"trial_index": 4, "status": "success"},
        ],
    }
    assert sweep_winner(group)["trial_index"] == 4


def test_without_best_index_the_winner_is_the_first_finished_child() -> None:
    group = {
        "best_index": None,
        "children": [
            {"trial_index": 0, "status": "failed"},
            {"trial_index": 3, "status": "success"},
            {"trial_index": 1, "status": "success"},
        ],
    }
    assert sweep_winner(group)["trial_index"] == 3


def test_a_sweep_with_no_finished_trial_is_refused() -> None:
    group = {"best_index": None, "children": [{"trial_index": 0, "status": "failed"}]}
    with pytest.raises(ReproduceError, match="no finished trial"):
        sweep_winner(group)


@pytest.mark.parametrize("best", [7, 0])
def test_a_best_index_that_names_no_finished_trial_is_inconsistent(best: int) -> None:
    group = {
        "best_index": best,
        "children": [
            {"trial_index": 0, "status": "failed"},
            {"trial_index": 1, "status": "success"},
        ],
    }
    with pytest.raises(ReproduceError, match=f"inconsistent.*best_index {best}"):
        sweep_winner(group)


def test_the_trial_config_applies_the_winners_overrides() -> None:
    config: dict[str, Any] = {
        "training": {"learning_rate": 0.01, "seed": 5},
        "model": {"name": "a"},
    }
    trial = {"trial_index": 2, "overrides": {LR: 0.003, "model.name": "b"}}
    out = sweep_trial_config(config, trial)
    assert out["training"]["learning_rate"] == pytest.approx(0.003)
    assert out["model"]["name"] == "b"
    assert config["training"]["learning_rate"] == pytest.approx(0.01)


def test_an_override_path_the_config_lacks_is_refused_naming_the_trial() -> None:
    trial = {"trial_index": 2, "overrides": {"training.nope": 1}}
    with pytest.raises(ReproduceError, match=r"trial 2: Unknown override path"):
        sweep_trial_config({"training": {}}, trial)


def test_overrides_that_are_not_a_mapping_are_refused() -> None:
    with pytest.raises(ReproduceError, match="trial 2 records overrides"):
        sweep_trial_config({}, {"trial_index": 2, "overrides": [LR]})


# ---------------------------------------------------------------- the plan


def test_the_plan_trains_the_winner_under_its_trial_name(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    assert (plan.kind, plan.seed, plan.recorded_is_this_seed) == (SWEEP, 5, True)
    assert plan.child is not None
    assert plan.child["trial_index"] == 2
    assert plan.config["training"]["learning_rate"] == pytest.approx(0.003)
    assert plan.config["training"]["seed"] == 5
    # ``trial_name`` of the winner, the name the sweep gave its run, plus the suffix.
    assert plan.config["name"] == "swp_lr0.003_repro"
    assert plan.config["output"]["models_dir"] == str(tmp_path / "out" / "models")


def test_a_seed_the_winner_overrode_is_the_one_trained(tmp_path: Path) -> None:
    trials = [
        SweepTrial(
            trial_index=0,
            overrides={"training.seed": 11},
            status="success",
            metrics={R2: 0.8},
        )
    ]
    record = _record(tmp_path, trials, best_index=0)
    seed, winner = pick_seed(SWEEP, record, record["config"], None)
    assert winner is not None
    assert (seed, winner["trial_index"]) == (11, 0)
    plan = _plan(tmp_path, record)
    assert (plan.seed, plan.recorded_is_this_seed) == (11, True)


def test_another_seed_trains_with_no_recorded_value(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path), seed=9)
    assert (plan.seed, plan.recorded_is_this_seed) == (9, False)
    assert plan.config["training"]["seed"] == 9


def test_a_classification_trials_own_run_is_still_refused(tmp_path: Path) -> None:
    # A classification search is reproduced as its sweep group (ADR-273,
    # tests/core/test_reproduce_classification_sweep.py); one grid trial's own
    # run.json carries the search's block and no group.
    record = {
        "config": {**_config(tmp_path), "task": "multiclass", "block": "grid_search"}
    }
    with pytest.raises(ReproduceError, match="classification 'grid_search'"):
        _plan(tmp_path, record)


# ---------------------------------------------------------------- the report


def test_the_report_gives_the_validation_delta_and_no_verdict(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    runner = Runner(final={R2: 0.75}, selection={R2: 0.79, MAE: 0.10})
    report = run_reproduction(plan, lambda task: runner)

    assert runner.configs[0].name == "swp_lr0.003_repro"
    assert runner.configs[0].training.learning_rate == pytest.approx(0.003)
    assert set(report) == {
        "bundle",
        "kind",
        "seed",
        "run_dir",
        "environment_diff",
        "user_code",
        "dataset",
        "mode",
        "ranked_by",
        "metric_direction",
        "trial_index",
        "overrides",
        "split",
        "metrics",
        "evaluation_metrics",
        "question",
        "no_verdict",
        "not_guaranteed",
        "verdict",
    }
    assert (report["kind"], report["seed"], report["trial_index"]) == (SWEEP, 5, 2)
    assert (report["mode"], report["ranked_by"], report["split"]) == (
        "grid",
        R2,
        "validation",
    )
    assert report["overrides"] == {LR: 0.003}
    rows = {row["name"]: row for row in report["metrics"]}
    assert rows[R2]["recorded"] == pytest.approx(0.81)
    assert rows[R2]["reproduced"] == pytest.approx(0.79)
    assert rows[R2]["delta"] == pytest.approx(-0.02)
    assert rows[MAE]["delta"] == pytest.approx(0.01)
    for row in rows.values():
        assert (row["ci95"], row["pi95"], row["inside"]) == (None, None, None)
    # The test score has nothing recorded to compare with: reported as it is.
    assert report["evaluation_metrics"] == {R2: pytest.approx(0.75)}
    assert report["verdict"] == "no_interval"
    assert exit_code(report["verdict"]) == 0
    assert (report["question"], report["no_verdict"], report["not_guaranteed"]) == (
        SWEEP_QUESTION,
        SWEEP_NO_VERDICT,
        SWEEP_LIMIT,
    )
    assert report["no_verdict"].startswith("No verdict")


def test_a_large_delta_still_gives_no_verdict_and_exit_0(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    report = run_reproduction(plan, lambda task: Runner(selection={R2: -3.0, MAE: 9.0}))
    rows = {row["name"]: row for row in report["metrics"]}
    assert rows[R2]["delta"] == pytest.approx(-3.81)
    assert report["verdict"] == "no_interval"
    assert exit_code(report["verdict"]) == 0


def test_another_seed_reports_no_recorded_value_or_delta(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path), seed=9)
    report = run_reproduction(plan, lambda task: Runner(selection={R2: 0.79}))
    rows = {row["name"]: row for row in report["metrics"]}
    assert (rows[R2]["recorded"], rows[R2]["delta"]) == (None, None)
    assert rows[R2]["reproduced"] == pytest.approx(0.79)


def test_a_model_comparison_is_compared_on_its_test_metrics(tmp_path: Path) -> None:
    trials = [
        SweepTrial(
            trial_index=1,
            overrides={"model.name": "resnet34"},
            status="success",
            metrics={R2: 0.74},
        )
    ]
    record = _record(tmp_path, trials, mode=MODELS_MODE, best_index=1)
    plan = _plan(tmp_path, record)
    runner = Runner(final={R2: 0.72}, selection={R2: 0.99})
    report = run_reproduction(plan, lambda task: runner)
    assert runner.configs[0].model.name == "resnet34"
    assert runner.configs[0].name == "swp_resnet34_repro"
    assert report["split"] == "test"
    (row,) = report["metrics"]
    assert (row["recorded"], row["reproduced"]) == (
        pytest.approx(0.74),
        pytest.approx(0.72),
    )
    assert row["delta"] == pytest.approx(-0.02)
    assert report["verdict"] == "no_interval"


def test_a_model_comparison_without_a_test_split_is_refused(tmp_path: Path) -> None:
    trials = [
        SweepTrial(
            trial_index=0,
            overrides={"model.name": "resnet34"},
            status="success",
            metrics={R2: 0.74},
        )
    ]
    plan = _plan(tmp_path, _record(tmp_path, trials, mode=MODELS_MODE, best_index=0))
    with pytest.raises(ReproduceError, match="no test split"):
        run_reproduction(plan, lambda task: Runner(selection={R2: 0.7}))


def test_a_failed_training_raises(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    with pytest.raises(RuntimeError, match="out of memory"):
        run_reproduction(plan, lambda task: Runner(status="failed"))
