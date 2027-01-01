"""Reproducing a paired comparison: seed, pairs, the paired prediction interval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from scipy import stats

from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.replicated_comparison import VariantResult, build_report
from visionforge.core.replicates import ReplicateTrial
from visionforge.core.reproduce import (
    PAIRED_LIMIT,
    PAIRED_QUESTION,
    ReproduceError,
    bundle_kind,
    check_recorded_differences,
    compare_pairs,
    exit_code,
    paired_differences,
    paired_prediction_interval,
    pick_seed,
    plan_reproduction,
    run_reproduction,
)
from visionforge.core.run_groups import write_run_group
from visionforge.core.task_runner import RunResult
from visionforge.utils.regression_config import RegressionConfig

R2 = "r2"
MAE = "mae"
SEEDS = [0, 1, 2, 3, 4]
# B's r2 per seed, and A = B + (0.02, 0.03, 0.01, 0.04, 0.05): the differences
# A - B have mean 0.03 and sample std sqrt(2.5e-4), so std·sqrt(1 + 1/5) is
# exactly sqrt(3e-4) = 0.0173205081.
B_R2 = [0.70, 0.71, 0.72, 0.73, 0.74]
A_R2 = [0.72, 0.74, 0.73, 0.77, 0.79]
SPREAD = math.sqrt(3e-4)
# Half-widths by hand: t(0.975; 4) = 2.7764451 (m = 1), t(1 - 0.025/3; 4) =
# 3.9607865 (m = 3), both from scipy.stats.t.ppf.
HALF_M1 = 2.7764451 * SPREAD  # 0.0480894
HALF_M3 = 3.9607865 * SPREAD  # 0.0686028


def _config(tmp_path: Path) -> dict[str, Any]:
    (tmp_path / "data").mkdir(exist_ok=True)
    return {
        "name": "cmp",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {"base_dir": str(tmp_path / "data"), "target_columns": ["target"]},
        "training": {"epochs": 1, "batch_size": 4, "seed": 0},
        "output": {"models_dir": str(tmp_path / "old" / "models")},
        "device": {"kind": "cpu"},
    }


def _variant(
    label: str,
    r2: list[float],
    *,
    overrides: dict[str, Any] | None = None,
    failed: tuple[int, ...] = (),
    mae: list[float] | None = None,
) -> VariantResult:
    trials = []
    for i, seed in enumerate(SEEDS):
        if seed in failed:
            trials.append(ReplicateTrial(seed=seed, error="boom"))
            continue
        metrics = {R2: r2[i], MAE: (mae or [0.1] * 5)[i]}
        trials.append(ReplicateTrial(seed=seed, status="success", metrics=metrics))
    return VariantResult(label=label, overrides=overrides or {}, trials=trials)


def _group_dir(tmp_path: Path, variants: list[VariantResult], metric: str = R2) -> Path:
    """A real comparison group: ``build_report`` then ``write_run_group``."""
    report = build_report(variants, SEEDS, metric)
    return write_run_group(
        kind="replicated_comparison",
        group_id="g-cmp",
        name="cmp",
        config=_config(tmp_path),
        report=report,
        report_json=None,
        models_dir=tmp_path / "models",
    )


def _record(
    tmp_path: Path, variants: list[VariantResult], metric: str = R2
) -> dict[str, Any]:
    group_dir = _group_dir(tmp_path, variants, metric)
    return dict(json.loads((group_dir / "run.json").read_text(encoding="utf-8")))


def _bundle(tmp_path: Path, record: dict[str, Any]) -> Path:
    run_dir = tmp_path / "bundled"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return export_experiment_bundle(run_dir, tmp_path / "cmp.zip")


def _two_variants() -> list[VariantResult]:
    return [_variant("A", A_R2), _variant("B", B_R2, overrides={"training.epochs": 2})]


class VariantRunner:
    """Trains nothing; answers each variant with its own metrics, by run name."""

    config_type = RegressionConfig

    def __init__(
        self,
        metrics: dict[str, dict[str, float]],
        *,
        status: str = "success",
        selection: dict[str, float] | None = None,
    ) -> None:
        self._metrics = metrics
        self._status = status
        self._selection = selection or {}
        self.names: list[str] = []

    def run(self, cfg: Any) -> RunResult:
        self.names.append(cfg.name)
        label = cfg.name.split("_")[1]  # cmp_<label>_s<seed>_repro
        return RunResult(
            metrics=dict(self._metrics.get(label, {})),
            selection_metrics=dict(self._selection),
            status=self._status,
            error="" if self._status == "success" else "out of memory",
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


def _reproduce(
    tmp_path: Path, variants: list[VariantResult], runner: VariantRunner, **kw: Any
) -> dict[str, Any]:
    bundle = _bundle(tmp_path, _record(tmp_path, variants))
    plan = plan_reproduction(bundle, output=tmp_path / "out", **kw)
    return run_reproduction(plan, lambda task: runner)


# ---------------------------------------------------------------- kind, seed


def test_a_paired_comparison_bundle_is_recognised() -> None:
    record = {
        "block": "replicated_comparison",
        "group": {"kind": "replicated_comparison"},
    }
    assert bundle_kind(record) == "replicated_comparison"


def test_the_default_seed_is_the_first_every_variant_finished(tmp_path: Path) -> None:
    record = _record(
        tmp_path, [_variant("A", A_R2), _variant("B", B_R2, failed=(0, 1))]
    )
    assert pick_seed("replicated_comparison", record, {}, None) == (2, None)


def test_a_requested_seed_a_variant_did_not_finish_is_refused(tmp_path: Path) -> None:
    record = _record(tmp_path, [_variant("A", A_R2), _variant("B", B_R2, failed=(1,))])
    with pytest.raises(ReproduceError, match=r"seed 1 was not finished.*0, 2, 3, 4"):
        pick_seed("replicated_comparison", record, {}, 1)


def test_a_requested_seed_outside_the_group_is_refused(tmp_path: Path) -> None:
    record = _record(tmp_path, _two_variants())
    with pytest.raises(ReproduceError, match=r"seed 9 is not one.*0, 1, 2, 3, 4"):
        pick_seed("replicated_comparison", record, {}, 9)


def test_a_requested_seed_every_variant_finished_is_taken(tmp_path: Path) -> None:
    record = _record(tmp_path, _two_variants())
    assert pick_seed("replicated_comparison", record, {}, 3) == (3, None)


def test_no_seed_finished_by_every_variant_is_refused(tmp_path: Path) -> None:
    record = _record(
        tmp_path,
        [
            _variant("A", A_R2, failed=(2, 3, 4)),
            _variant("B", B_R2, failed=(0, 1)),
        ],
    )
    with pytest.raises(ReproduceError, match="no seed was finished by every variant"):
        pick_seed("replicated_comparison", record, {}, None)


def test_a_comparison_of_fewer_than_two_variants_is_refused() -> None:
    group = {"kind": "replicated_comparison", "seeds": [0], "variants": {"A": {}}}
    with pytest.raises(ReproduceError, match="fewer than two variants"):
        pick_seed("replicated_comparison", {"group": group}, {}, None)


# ---------------------------------------------------------------- plan


def test_each_variant_trains_its_overrides_under_its_own_name(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, _record(tmp_path, _two_variants()))
    plan = plan_reproduction(bundle, output=tmp_path / "out")
    assert plan.kind == "replicated_comparison"
    assert plan.seed == 0
    by_label = {v.label: v for v in plan.variants}
    assert list(by_label) == ["A", "B"]
    assert by_label["A"].config["name"] == "cmp_A_s0_repro"
    assert by_label["B"].config["name"] == "cmp_B_s0_repro"
    assert by_label["A"].config["training"]["epochs"] == 1
    assert by_label["B"].config["training"]["epochs"] == 2
    assert {v.config["training"]["seed"] for v in plan.variants} == {0}
    assert by_label["B"].config["output"]["models_dir"] == str(
        tmp_path / "out" / "models"
    )
    assert by_label["B"].child["metrics"][R2] == pytest.approx(0.70)


def test_an_override_the_recorded_config_lacks_is_refused(tmp_path: Path) -> None:
    record = _record(
        tmp_path, [_variant("A", A_R2), _variant("B", B_R2, overrides={"x.y": 1})]
    )
    with pytest.raises(ReproduceError, match="variant 'B'.*x.y"):
        plan_reproduction(_bundle(tmp_path, record), output=tmp_path / "out")


def test_overrides_that_are_not_a_mapping_are_refused(tmp_path: Path) -> None:
    record = _record(tmp_path, _two_variants())
    record["group"]["variants"]["B"]["overrides"] = ["training.epochs"]
    with pytest.raises(ReproduceError, match="variant 'B' records overrides"):
        plan_reproduction(_bundle(tmp_path, record), output=tmp_path / "out")


@pytest.mark.parametrize("public", [False, True])
def test_one_data_cannot_stand_for_variants_of_two_datasets(
    tmp_path: Path, public: bool
) -> None:
    clean = tmp_path / "clean" / "data"  # the same final name as the base's
    clean.mkdir(parents=True)
    variants = [
        _variant("raw", A_R2),
        _variant("clean", B_R2, overrides={"data.base_dir": str(clean)}),
    ]
    run_dir = tmp_path / "bundled"
    run_dir.mkdir()
    record = _record(tmp_path, variants)
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    bundle = export_experiment_bundle(run_dir, tmp_path / "cmp.zip", public=public)
    with pytest.raises(ReproduceError, match="different datasets.*--data"):
        plan_reproduction(bundle, data=tmp_path / "data")


def test_variants_of_two_datasets_keep_the_recorded_ones(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    overrides = {"data.base_dir": str(clean)}
    record = _record(
        tmp_path, [_variant("A", A_R2), _variant("B", B_R2, overrides=overrides)]
    )
    plan = plan_reproduction(_bundle(tmp_path, record))
    assert [v.config["data"]["base_dir"] for v in plan.variants] == [
        str(tmp_path / "data"),
        str(clean),
    ]


def test_data_replaces_the_one_dataset_every_variant_shares(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    bundle = _bundle(tmp_path, _record(tmp_path, _two_variants()))
    plan = plan_reproduction(bundle, data=other)
    assert {v.config["data"]["base_dir"] for v in plan.variants} == {str(other)}


# ---------------------------------------------------------------- the interval


def test_paired_interval_n5_m1_matches_a_hand_computation() -> None:
    interval = paired_prediction_interval([0.02, 0.03, 0.01, 0.04, 0.05], 1)
    assert interval is not None
    assert interval.n == 5
    assert interval.mean == pytest.approx(0.03)
    assert interval.std == pytest.approx(math.sqrt(2.5e-4))
    assert interval.quantile_level == pytest.approx(0.975)
    assert interval.t_quantile == pytest.approx(2.7764451, rel=1e-7)
    assert (interval.low, interval.high) == pytest.approx(
        (0.03 - HALF_M1, 0.03 + HALF_M1), rel=1e-6
    )
    assert interval.high == pytest.approx(0.0780894, abs=1e-7)


def test_with_one_pair_the_quantile_is_adr_210s() -> None:
    from visionforge.core.replicates import _t_critical_95

    interval = paired_prediction_interval([0.1, 0.2, 0.4], 1)
    assert interval is not None
    assert interval.t_quantile == pytest.approx(_t_critical_95(2), rel=1e-12)


def test_paired_interval_v3_splits_alpha_over_three_pairs() -> None:
    interval = paired_prediction_interval([0.02, 0.03, 0.01, 0.04, 0.05], 3)
    assert interval is not None
    assert interval.family_size == 3
    assert interval.quantile_level == pytest.approx(1 - 0.025 / 3)
    assert interval.t_quantile == pytest.approx(stats.t.ppf(1 - 0.025 / 3, 4))
    assert interval.t_quantile == pytest.approx(3.961, abs=5e-4)
    assert (interval.low, interval.high) == pytest.approx(
        (0.03 - HALF_M3, 0.03 + HALF_M3), rel=1e-6
    )


@pytest.mark.parametrize(
    "differences", [[], [0.1], [0.1, math.inf], [1e308, -1e308, 1e308]]
)
def test_no_paired_interval_below_two_pairs_or_without_finite_moments(
    differences: list[float],
) -> None:
    assert paired_prediction_interval(differences, 1) is None


def test_equal_differences_give_a_point_interval() -> None:
    interval = paired_prediction_interval([0.1, 0.1, 0.1], 1)
    assert interval is not None
    assert interval.std == 0.0
    assert interval.low == interval.high == 0.1


def test_paired_differences_skip_unfinished_and_non_finite_seeds() -> None:
    a = [
        {"seed": 0, "status": "success", "metrics": {R2: 0.9}},
        {"seed": 1, "status": "success", "metrics": {R2: None}},
        {"seed": 2, "status": "failed", "metrics": {}},
        {"seed": 3, "status": "success", "metrics": {R2: 0.8}},
    ]
    b = [
        {"seed": 0, "status": "success", "metrics": {R2: 0.7}},
        {"seed": 1, "status": "success", "metrics": {R2: 0.7}},
        {"seed": 2, "status": "success", "metrics": {R2: 0.7}},
        {"seed": True, "status": "success", "metrics": {R2: 0.7}},
    ]
    assert paired_differences(a, b, R2) == pytest.approx({0: 0.2})


# ---------------------------------------------------------------- consistency


def test_a_real_comparisons_recorded_difference_matches_its_children(
    tmp_path: Path,
) -> None:
    group = _record(tmp_path, _two_variants())["group"]
    (entry,) = group["comparisons"]
    assert (entry["label_a"], entry["label_b"]) == ("A", "B")
    check_recorded_differences(group)  # does not raise


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("mean_difference", 0.04, "mean difference of 'r2' between 'A' and 'B'"),
        # The same size with the sign of B - A: the orientation is checked too.
        ("mean_difference", -0.03, "is -0.03"),
        ("n_pairs", 4, "over 4 pairs"),
        ("label_b", "C", "names a variant the group does not record"),
    ],
)
def test_a_recorded_difference_its_children_contradict_is_refused(
    tmp_path: Path, field: str, value: Any, match: str
) -> None:
    record = _record(tmp_path, _two_variants())
    record["group"]["comparisons"][0][field] = value
    bundle = _bundle(tmp_path, record)
    with pytest.raises(ReproduceError, match=match):
        plan_reproduction(bundle, output=tmp_path / "out")


def test_a_comparison_without_a_recorded_difference_is_not_checked(
    tmp_path: Path,
) -> None:
    group = _record(tmp_path, _two_variants())["group"]
    group["comparisons"] = [{"label_a": "A", "label_b": "Z"}, "junk"]
    check_recorded_differences(group)  # nothing recorded to contradict


# ---------------------------------------------------------------- the verdict


def _pair_row(report: dict[str, Any], name: str = R2) -> dict[str, Any]:
    row: dict[str, Any] = next(r for r in report["pairs"] if r["name"] == name)
    return row


def test_a_difference_just_inside_its_interval_passes(tmp_path: Path) -> None:
    # d' = 0.85 - 0.772 = 0.078, the interval's top is 0.0780894.
    runner = VariantRunner({"A": {R2: 0.85}, "B": {R2: 0.772}})
    report = _reproduce(tmp_path, _two_variants(), runner)
    row = _pair_row(report)
    assert (row["variant_a"], row["variant_b"]) == ("A", "B")
    assert row["n_pairs"] == 5
    assert row["mean_difference"] == pytest.approx(0.03)
    assert row["std_difference"] == pytest.approx(math.sqrt(2.5e-4))
    assert row["pi95"] == pytest.approx([0.03 - HALF_M1, 0.03 + HALF_M1], rel=1e-6)
    assert row["reproduced"] == pytest.approx(0.078)
    assert row["recorded"] == pytest.approx(0.02)  # seed 0: 0.72 - 0.70
    assert row["delta"] == pytest.approx(0.058)
    assert (row["family_size"], row["quantile_level"]) == (1, pytest.approx(0.975))
    assert row["t_quantile"] == pytest.approx(2.7764451, rel=1e-7)
    assert row["inside"] is True
    assert report["verdict"] == "inside_interval"
    assert exit_code(report["verdict"]) == 0


def test_a_difference_just_outside_its_interval_fails(tmp_path: Path) -> None:
    # d' = 0.85 - 0.7718 = 0.0782 > 0.0780894.
    runner = VariantRunner({"A": {R2: 0.85}, "B": {R2: 0.7718}})
    report = _reproduce(tmp_path, _two_variants(), runner)
    assert _pair_row(report)["inside"] is False
    assert report["verdict"] == "outside_interval"
    assert exit_code(report["verdict"]) == 1


def test_three_variants_judge_three_pairs_with_bonferroni(tmp_path: Path) -> None:
    variants = [
        _variant("A", A_R2),
        _variant("B", B_R2),
        _variant("C", [0.5, 0.5, 0.5, 0.5, 0.5]),
    ]
    # A - B = 0.095: outside m = 1's 0.0780894, inside m = 3's 0.0986028.
    runner = VariantRunner({"A": {R2: 0.795}, "B": {R2: 0.70}, "C": {R2: 0.5}})
    report = _reproduce(tmp_path, variants, runner)
    pairs = [
        (r["variant_a"], r["variant_b"]) for r in report["pairs"] if r["name"] == R2
    ]
    assert pairs == [("A", "B"), ("A", "C"), ("B", "C")]
    row = _pair_row(report)
    assert row["family_size"] == 3
    assert row["quantile_level"] == pytest.approx(1 - 0.025 / 3)
    assert row["t_quantile"] == pytest.approx(3.9607865, rel=1e-7)
    assert row["pi95"] == pytest.approx([0.03 - HALF_M3, 0.03 + HALF_M3], rel=1e-6)
    assert row["inside"] is True
    assert len(runner.names) == 3


def test_equal_recorded_differences_admit_only_that_difference(
    tmp_path: Path,
) -> None:
    variants = [
        _variant("A", [0.8] * 5),
        _variant("B", [0.7] * 5),
    ]
    (tmp_path / "same").mkdir()
    (tmp_path / "moved").mkdir()
    same = _reproduce(
        tmp_path / "same", variants, VariantRunner({"A": {R2: 0.8}, "B": {R2: 0.7}})
    )
    row = _pair_row(same)
    assert row["std_difference"] == 0.0
    assert row["pi95"][0] == row["pi95"][1] == 0.8 - 0.7
    assert row["inside"] is True
    moved = _reproduce(
        tmp_path / "moved", variants, VariantRunner({"A": {R2: 0.8}, "B": {R2: 0.69}})
    )
    assert _pair_row(moved)["inside"] is False


def test_a_pair_with_fewer_than_two_shared_seeds_has_no_interval(
    tmp_path: Path,
) -> None:
    variants = [
        _variant("A", A_R2, failed=(1, 2, 3, 4)),
        _variant("B", B_R2, failed=(2, 3, 4)),
    ]
    runner = VariantRunner({"A": {R2: 9.0}, "B": {R2: 0.7}})
    report = _reproduce(tmp_path, variants, runner)
    row = _pair_row(report)
    assert row["n_pairs"] == 1
    assert row["std_difference"] is None
    assert row["pi95"] is None
    assert row["inside"] is None
    assert report["verdict"] == "no_interval"
    assert exit_code(report["verdict"]) == 0


def test_a_lower_is_better_metric_keeps_the_a_minus_b_sign(tmp_path: Path) -> None:
    variants = [
        _variant("A", A_R2, mae=[0.30, 0.31, 0.29, 0.32, 0.33]),
        _variant("B", B_R2, mae=[0.20, 0.20, 0.20, 0.20, 0.20]),
    ]
    bundle = _bundle(tmp_path, _record(tmp_path, variants, metric=MAE))
    plan = plan_reproduction(bundle, output=tmp_path / "out")
    assert plan.record["group"]["metric_direction"] == "lower"
    runner = VariantRunner({"A": {R2: 0.73, MAE: 0.31}, "B": {R2: 0.70, MAE: 0.20}})
    report = run_reproduction(plan, lambda task: runner)
    row = _pair_row(report, MAE)
    assert row["direction"] == "lower"
    # A is worse (higher error): the recorded difference stays positive, A - B.
    assert row["mean_difference"] == pytest.approx(0.11)
    assert row["reproduced"] == pytest.approx(0.11)
    assert row["inside"] is True
    assert _pair_row(report, R2)["direction"] == "higher"


def test_a_nan_reproduced_metric_with_an_interval_is_outside(tmp_path: Path) -> None:
    runner = VariantRunner({"A": {R2: math.nan}, "B": {R2: 0.7}})
    report = _reproduce(tmp_path, _two_variants(), runner)
    row = _pair_row(report)
    assert row["reproduced"] is None
    assert row["inside"] is False
    assert report["verdict"] == "outside_interval"


def test_the_verdict_is_the_pairs_and_each_variant_is_only_reported(
    tmp_path: Path,
) -> None:
    # Both variants land far from their own seeds (outside their ADR-210
    # intervals) but their difference is the recorded one: the pairs decide.
    runner = VariantRunner({"A": {R2: 0.33, MAE: 0.1}, "B": {R2: 0.30, MAE: 0.1}})
    report = _reproduce(tmp_path, _two_variants(), runner)
    assert set(report) == {
        "bundle",
        "kind",
        "seed",
        "environment_diff",
        "user_code",
        "dataset",
        "question",
        "not_guaranteed",
        "pairs",
        "variants",
        "verdict",
    }
    assert report["question"] == PAIRED_QUESTION
    assert report["not_guaranteed"] == PAIRED_LIMIT
    assert report["verdict"] == "inside_interval"
    assert {v["verdict"] for v in report["variants"].values()} == {"outside_interval"}
    a_row = next(m for m in report["variants"]["A"]["metrics"] if m["name"] == R2)
    assert a_row["recorded"] == pytest.approx(0.72)
    assert a_row["pi95"] is not None
    assert a_row["inside"] is False


def test_a_variant_run_without_its_test_split_is_refused(tmp_path: Path) -> None:
    runner = VariantRunner({}, selection={R2: 0.8})
    with pytest.raises(ReproduceError, match="variant 'A' has no test split"):
        _reproduce(tmp_path, _two_variants(), runner)


def test_without_recorded_scores_validation_metrics_stand_in(tmp_path: Path) -> None:
    record = _record(tmp_path, _two_variants())
    for entry in record["group"]["variants"].values():
        entry["aggregates"] = {}
    bundle = _bundle(tmp_path, record)
    plan = plan_reproduction(bundle, output=tmp_path / "out")
    runner = VariantRunner({}, selection={"val_loss": 0.4})
    report = run_reproduction(plan, lambda task: runner)
    assert {r["name"] for r in report["pairs"]} == {"val_loss"}
    assert report["verdict"] == "no_interval"


def test_a_failed_variant_training_raises(tmp_path: Path) -> None:
    runner = VariantRunner({"A": {R2: 0.8}}, status="failed")
    with pytest.raises(RuntimeError, match="out of memory"):
        _reproduce(tmp_path, _two_variants(), runner)


def test_every_variant_config_validates_before_any_trains(tmp_path: Path) -> None:
    record = _record(
        tmp_path,
        [_variant("A", A_R2), _variant("B", B_R2, overrides={"training.epochs": -1})],
    )
    plan = plan_reproduction(_bundle(tmp_path, record), output=tmp_path / "out")
    runner = VariantRunner({"A": {R2: 0.8}, "B": {R2: 0.7}})
    with pytest.raises(ValueError, match="epochs"):
        run_reproduction(plan, lambda task: runner)
    assert runner.names == []


def test_compare_pairs_does_not_judge_a_metric_a_run_did_not_report() -> None:
    group = {
        "metric": R2,
        "variants": {
            "A": {
                "children": [
                    {"seed": s, "status": "success", "metrics": {R2: v}}
                    for s, v in zip(SEEDS, A_R2, strict=True)
                ]
            },
            "B": {
                "children": [
                    {"seed": s, "status": "success", "metrics": {R2: v}}
                    for s, v in zip(SEEDS, B_R2, strict=True)
                ]
            },
        },
    }
    (row,) = compare_pairs(group, 0, [R2], {"A": {R2: 0.8}, "B": {}})
    assert row["pi95"] is not None
    assert row["inside"] is None
    assert row["direction"] == "higher"  # inferred: the group names no direction
