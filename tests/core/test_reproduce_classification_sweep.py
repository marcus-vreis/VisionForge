"""Reproducing a classification search: grid, random and model comparison (ADR-273)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from visionforge.blocks._search_utils import write_sweep_group
from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.reproduce import (
    CLASSIFICATION_SWEEP_BLOCKS,
    MODELS_MODE,
    SWEEP,
    SWEEP_NO_VERDICT,
    ReproduceError,
    check_classification_sweep,
    exit_code,
    plan_reproduction,
    run_reproduction,
    sweep_trial_config,
    sweep_trial_overrides,
    task_of,
)
from visionforge.core.task_runner import RunResult
from visionforge.utils.config import ExperimentConfig

LR = "training.learning_rate"
# What run_trial records for a grid or random trial, and what the model
# comparison records for an architecture.
SEARCH_METRICS = {"best_val_loss", "test_accuracy", "test_f1"}
SECTIONS: dict[str, dict[str, Any]] = {
    "grid_search": {"hyperparameters": {LR: [0.01, 0.001]}},
    "random_search": {
        "n_trials": 2,
        "seed": 7,
        "search_space": {LR: {"type": "log_uniform", "low": 1e-4, "high": 1e-2}},
    },
    "model_comparison": {"model_names": ["resnet18", "resnet34"], "metric": "f1"},
}


def _config(tmp_path: Path, block: str, **section: Any) -> ExperimentConfig:
    (tmp_path / "data").mkdir(exist_ok=True)
    return ExperimentConfig.model_validate(
        {
            "name": "cls",
            "task": "binary",
            "block": block,
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
            "training": {"epochs": 1, "batch_size": 2, "seed": 3},
            "data": {"base_dir": str(tmp_path / "data")},
            "output": {"models_dir": str(tmp_path / "old" / "models")},
            "device": {"kind": "cpu"},
            block: {**SECTIONS[block], **section},
        }
    )


def _search_trials() -> list[dict[str, Any]]:
    """Two grid or random trials in the order they ran; the second won."""
    return [
        {
            "trial_index": 0,
            "overrides": {LR: 0.01},
            "status": "success",
            "best_val_loss": 0.62,
            "test_accuracy": 0.70,
            "test_f1": 0.68,
        },
        {
            "trial_index": 1,
            "overrides": {LR: 0.001},
            "status": "success",
            "best_val_loss": 0.41,
            "test_accuracy": 0.85,
            "test_f1": 0.84,
        },
    ]


def _comparison_trials() -> list[dict[str, Any]]:
    """Two architectures best first, as the model comparison ranks them."""
    return [
        {
            "trial_index": 1,
            "overrides": {"model.name": "resnet34"},
            "status": "success",
            "accuracy": 0.9,
            "f1": 0.88,
            "auc_roc": 0.93,
        },
        {
            "trial_index": 0,
            "overrides": {"model.name": "resnet18"},
            "status": "success",
            "accuracy": 0.8,
            "f1": 0.79,
            "auc_roc": 0.85,
        },
    ]


def _record(
    tmp_path: Path,
    block: str = "grid_search",
    trials: list[dict[str, Any]] | None = None,
    *,
    best_index: int | None = 1,
    **section: Any,
) -> dict[str, Any]:
    """A group written by the blocks' own ``write_sweep_group``."""
    config = _config(tmp_path, block, **section)
    mode = CLASSIFICATION_SWEEP_BLOCKS[block]
    if trials is None:
        trials = _comparison_trials() if mode == MODELS_MODE else _search_trials()
    write_sweep_group(
        config,
        trials,
        mode=mode,
        overrides_of=lambda t: t["overrides"],
        metric="f1" if mode == MODELS_MODE else "best_val_loss",
        direction="higher" if mode == MODELS_MODE else "lower",
        best_index=best_index,
        planned=len(trials),
        stopped=False,
    )
    (path,) = (tmp_path / "old" / "models").rglob("run.json")
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _plan(tmp_path: Path, record: dict[str, Any], **kwargs: Any) -> Any:
    run_dir = tmp_path / "bundled"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    bundle = export_experiment_bundle(run_dir, tmp_path / "cls.zip")
    return plan_reproduction(bundle, output=tmp_path / "out", **kwargs)


class Runner:
    """Trains nothing; writes the run.json a classification run writes, in brief."""

    config_type = ExperimentConfig

    def __init__(
        self, tmp_path: Path, *, final: dict[str, float], best_val_loss: float
    ) -> None:
        self._dir = tmp_path / "new_run"
        self._final = final
        self._loss = best_val_loss
        self.configs: list[Any] = []

    def run(self, cfg: Any) -> RunResult:
        self.configs.append(cfg)
        self._dir.mkdir()
        record = {"metrics": {"best_val_loss": self._loss, "total_epochs": 1}}
        (self._dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        return RunResult(
            metrics=dict(self._final),
            selection_metrics={"accuracy": 0.5},
            status="success",
            error="",
            run_dir=self._dir,
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return "accuracy"


# ---------------------------------------------------------------- the record


@pytest.mark.parametrize("block", list(CLASSIFICATION_SWEEP_BLOCKS))
def test_a_search_block_is_reproduced_only_as_its_sweep_group(block: str) -> None:
    config = {"task": "binary", "block": block}
    assert task_of({"group": {"kind": SWEEP}}, config) == "binary"
    # A grid or random trial's own run.json carries the search's block.
    with pytest.raises(ReproduceError, match=f"classification '{block}'"):
        task_of({}, config)
    with pytest.raises(ReproduceError, match=f"classification '{block}'"):
        task_of({"group": {"kind": "replicates"}}, config)


def test_a_block_that_disagrees_with_the_mode_is_inconsistent(tmp_path: Path) -> None:
    record = _record(tmp_path)
    record["group"]["mode"] = "random"
    with pytest.raises(ReproduceError, match="inconsistent.*'grid'.*'random'"):
        _plan(tmp_path, record)


def test_a_config_without_the_blocks_section_is_inconsistent(tmp_path: Path) -> None:
    record = _record(tmp_path)
    record["config"]["grid_search"] = None
    with pytest.raises(ReproduceError, match="no 'grid_search' section"):
        _plan(tmp_path, record)


@pytest.mark.parametrize("block", ["grid_search", "random_search"])
def test_a_search_with_no_best_index_has_no_known_winner(
    tmp_path: Path, block: str
) -> None:
    record = _record(tmp_path, block, best_index=None)
    with pytest.raises(ReproduceError, match="order they ran.*no best_index"):
        _plan(tmp_path, record)


def test_a_model_comparison_with_no_best_index_takes_its_first_finished(
    tmp_path: Path,
) -> None:
    # Best first, as every other sweep (ADR-267).
    record = _record(tmp_path, "model_comparison", best_index=None)
    check_classification_sweep(record["config"], record["group"])
    plan = _plan(tmp_path, record)
    assert plan.child["trial_index"] == 1


def test_a_search_with_no_finished_trial_is_refused(tmp_path: Path) -> None:
    trials = [{**t, "status": "failed"} for t in _search_trials()]
    record = _record(tmp_path, trials=trials, best_index=None)
    with pytest.raises(ReproduceError, match="no finished trial"):
        _plan(tmp_path, record)


# ---------------------------------------------------------------- the plan


@pytest.mark.parametrize("block", ["grid_search", "random_search"])
def test_the_winner_is_best_index_not_the_first_trial(
    tmp_path: Path, block: str
) -> None:
    plan = _plan(tmp_path, _record(tmp_path, block))
    assert (plan.kind, plan.seed, plan.recorded_is_this_seed) == (SWEEP, 3, True)
    assert plan.child["trial_index"] == 1
    assert plan.config["training"]["learning_rate"] == pytest.approx(0.001)
    # The trial trained as a plain classification run.
    assert (plan.config["block"], plan.config[block]) == ("classification", None)
    assert plan.config["name"] == "cls_lr0.001_repro"
    assert plan.config["output"]["models_dir"] == str(tmp_path / "out" / "models")
    ExperimentConfig.model_validate(plan.config)


def test_a_grid_multiplier_is_dropped_and_its_rate_kept(tmp_path: Path) -> None:
    trials = [
        {
            "trial_index": 0,
            "overrides": {"model.name": "resnet34", LR: 0.0025, "lr_multiplier": 0.5},
            "status": "success",
            "best_val_loss": 0.4,
        }
    ]
    record = _record(
        tmp_path,
        trials=trials,
        best_index=0,
        hyperparameters={"model.name": ["resnet34"], LR: [0.5]},
        lr_mode="suggested_multiplier",
    )
    winner = record["group"]["children"][0]
    assert sweep_trial_overrides(record["config"], winner) == {
        "model.name": "resnet34",
        LR: 0.0025,
    }
    plan = _plan(tmp_path, record)
    assert plan.config["model"]["name"] == "resnet34"
    assert plan.config["training"]["learning_rate"] == pytest.approx(0.0025)
    assert "lr_multiplier" not in json.dumps(plan.config)
    # The name run_trial gave the trial: its overrides after the rate was resolved.
    assert plan.config["name"] == "cls_resnet34_lr0.0025_repro"


def test_a_grid_multiplier_trial_with_no_rate_is_inconsistent(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        "grid_search",
        hyperparameters={"model.name": ["resnet34"], LR: [0.5]},
        lr_mode="suggested_multiplier",
    ).model_dump(mode="json")
    trial = {
        "trial_index": 4,
        "overrides": {"model.name": "resnet34", "lr_multiplier": 0.5},
    }
    with pytest.raises(ReproduceError, match=f"trial 4 records no {LR}"):
        sweep_trial_config(config, trial)


def test_the_model_comparison_trains_the_winning_architecture(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path, "model_comparison"))
    assert plan.child["trial_index"] == 1
    assert plan.config["model"]["name"] == "resnet34"
    assert plan.config["training"]["learning_rate"] == pytest.approx(1e-3)
    assert (plan.config["block"], plan.config["model_comparison"]) == (
        "classification",
        None,
    )
    assert plan.config["name"] == "cls_resnet34_repro"


def test_a_suggested_rate_is_the_one_the_comparison_recorded(tmp_path: Path) -> None:
    trials = [
        {
            "trial_index": 0,
            "overrides": {"model.name": "resnet34", LR: 0.0042},
            "status": "success",
            "f1": 0.8,
        }
    ]
    record = _record(
        tmp_path, "model_comparison", trials, best_index=0, lr_policy="suggested"
    )
    plan = _plan(tmp_path, record)
    assert plan.config["training"]["learning_rate"] == pytest.approx(0.0042)


@pytest.mark.parametrize(
    ("overrides", "lr_policy", "message"),
    [
        ({LR: 0.01}, "fixed", "records no model.name"),
        ({"model.name": "resnet34"}, "suggested", f"records no {LR}"),
    ],
)
def test_a_comparison_trial_missing_what_set_it_apart_is_inconsistent(
    tmp_path: Path, overrides: dict[str, Any], lr_policy: str, message: str
) -> None:
    trials = [{"trial_index": 0, "overrides": overrides, "status": "success"}]
    record = _record(
        tmp_path, "model_comparison", trials, best_index=0, lr_policy=lr_policy
    )
    with pytest.raises(ReproduceError, match=f"inconsistent: trial 0.*{message}"):
        _plan(tmp_path, record)


def test_another_seed_trains_with_no_recorded_value(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path), seed=9)
    assert (plan.seed, plan.recorded_is_this_seed) == (9, False)


# ---------------------------------------------------------------- the report


@pytest.mark.parametrize("block", ["grid_search", "random_search"])
def test_a_search_compares_the_numbers_it_recorded_with_no_verdict(
    tmp_path: Path, block: str
) -> None:
    plan = _plan(tmp_path, _record(tmp_path, block))
    runner = Runner(
        tmp_path,
        final={"accuracy": 0.80, "f1": 0.81, "auc_roc": 0.9},
        best_val_loss=0.45,
    )
    report = run_reproduction(plan, lambda task: runner)

    assert runner.configs[0].block == "classification"
    assert runner.configs[0].name == "cls_lr0.001_repro"
    assert (report["mode"], report["ranked_by"], report["metric_direction"]) == (
        CLASSIFICATION_SWEEP_BLOCKS[block],
        "best_val_loss",
        "lower",
    )
    assert (report["trial_index"], report["split"]) == (1, "validation")
    rows = {row["name"]: row for row in report["metrics"]}
    assert set(rows) == SEARCH_METRICS
    assert rows["best_val_loss"]["recorded"] == pytest.approx(0.41)
    assert rows["best_val_loss"]["reproduced"] == pytest.approx(0.45)
    assert rows["best_val_loss"]["delta"] == pytest.approx(0.04)
    assert rows["test_accuracy"]["delta"] == pytest.approx(-0.05)
    assert rows["test_f1"]["delta"] == pytest.approx(-0.03)
    for row in rows.values():
        assert (row["ci95"], row["pi95"], row["inside"]) == (None, None, None)
    assert report["evaluation_metrics"] == {
        "accuracy": pytest.approx(0.80),
        "f1": pytest.approx(0.81),
        "auc_roc": pytest.approx(0.9),
    }
    assert (report["verdict"], report["no_verdict"]) == (
        "no_interval",
        SWEEP_NO_VERDICT,
    )
    assert exit_code(report["verdict"]) == 0


def test_a_search_run_without_a_test_split_reports_no_test_value(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    report = run_reproduction(
        plan, lambda task: Runner(tmp_path, final={}, best_val_loss=0.41)
    )
    rows = {row["name"]: row for row in report["metrics"]}
    assert rows["best_val_loss"]["delta"] == pytest.approx(0.0)
    assert (rows["test_accuracy"]["reproduced"], rows["test_accuracy"]["delta"]) == (
        None,
        None,
    )
    assert report["verdict"] == "no_interval"


def test_a_model_comparison_is_compared_on_its_test_metrics(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path, "model_comparison"))
    runner = Runner(
        tmp_path,
        final={"accuracy": 0.9, "f1": 0.86, "auc_roc": 0.93},
        best_val_loss=0.3,
    )
    report = run_reproduction(plan, lambda task: runner)
    assert runner.configs[0].model.name == "resnet34"
    assert (report["split"], report["ranked_by"]) == ("test", "f1")
    rows = {row["name"]: row for row in report["metrics"]}
    assert set(rows) == {"accuracy", "f1", "auc_roc"}
    assert rows["f1"]["delta"] == pytest.approx(-0.02)
    assert rows["accuracy"]["delta"] == pytest.approx(0.0)
    assert report["verdict"] == "no_interval"


def test_a_model_comparison_without_a_test_split_is_refused(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path, "model_comparison"))
    with pytest.raises(ReproduceError, match="no test split"):
        run_reproduction(
            plan, lambda task: Runner(tmp_path, final={}, best_val_loss=0.3)
        )


def test_another_seed_reports_no_recorded_value_or_delta(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path), seed=9)
    report = run_reproduction(
        plan, lambda task: Runner(tmp_path, final={"accuracy": 0.8}, best_val_loss=0.4)
    )
    for row in report["metrics"]:
        assert (row["recorded"], row["delta"]) == (None, None)
