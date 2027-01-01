"""Reproducing a K-fold: the recorded folds, the corrected interval of the mean."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from loguru import logger
from scipy import stats

from visionforge.blocks._cv_common import (
    CrossValidationReport,
    FoldResult,
    aggregate_folds,
)
from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.reproduce import (
    APPROXIMATED_RATIO,
    FOLD_SIZES_RATIO,
    KFOLD,
    KFOLD_FIELDS,
    KFOLD_LIMIT,
    KFOLD_PROVISIONAL,
    KFOLD_QUESTION,
    ReproduceError,
    bundle_kind,
    compare_kfold_means,
    exit_code,
    kfold_mean_interval,
    kfold_split,
    pick_seed,
    plan_reproduction,
    run_reproduction,
)
from visionforge.core.run_groups import finish_kfold

R2 = "r2"
MAE = "mae"
# The recorded K-fold: five folds, r2 mean 0.80 and sample std sqrt(2.5e-4).
R2_FOLDS = [0.78, 0.79, 0.80, 0.81, 0.82]
MAE_FOLDS = [0.10, 0.12, 0.11, 0.09, 0.13]
STD = math.sqrt(2.5e-4)  # 0.0158113883
# By hand: t(0.975; 4) = 2.7764451 (scipy.stats.t.ppf), n_te/n_tr = 1/(5-1),
# factor = t · sqrt(2 · (1/5 + 1/4)) = 2.7764451 · sqrt(0.9) = 2.6339671.
FACTOR_K5 = 2.7764451 * math.sqrt(0.9)
HALF = FACTOR_K5 * STD  # 0.0416467
R2_INTERVAL = (0.80 - HALF, 0.80 + HALF)  # (0.7583533, 0.8416467)


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    """What the code under test logs at WARNING or above."""
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(str(m)), level="WARNING")
    yield lines
    logger.remove(sink)


def _config(tmp_path: Path) -> dict[str, Any]:
    (tmp_path / "data").mkdir(exist_ok=True)
    return {
        "name": "kf",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {"base_dir": str(tmp_path / "data"), "target_columns": ["target"]},
        "training": {"epochs": 1, "batch_size": 4, "seed": 3},
        "output": {
            "models_dir": str(tmp_path / "old" / "models"),
            "reports_dir": str(tmp_path / "old" / "reports"),
        },
        "device": {"kind": "cpu"},
    }


def _folds(r2: list[float], mae: list[float]) -> list[FoldResult]:
    return [
        FoldResult(
            fold=i, status="success", train_size=8, val_size=2, metrics={R2: a, MAE: b}
        )
        for i, (a, b) in enumerate(zip(r2, mae, strict=True))
    ]


def _cv(
    r2: list[float] | None = None,
    mae: list[float] | None = None,
    *,
    shuffle: bool | None = True,
    fold_seed: int | None = 11,
) -> CrossValidationReport:
    folds = _folds(r2 or R2_FOLDS, mae or MAE_FOLDS)
    return CrossValidationReport(
        n_folds=len(folds),
        metric=R2,
        folds=folds,
        aggregate=aggregate_folds(folds, (R2, MAE)),
        select_on="best",
        shuffle=shuffle,
        fold_seed=fold_seed,
    )


def _record(tmp_path: Path, cv: CrossValidationReport | None = None) -> dict[str, Any]:
    """A real K-fold group, written by ``finish_kfold`` as ``visionforge run`` does."""
    config = _config(tmp_path)
    finish_kfold(
        cv or _cv(),
        n_folds=5,
        config=config,
        validated_config=config,
        run_id="kf_cv_1",
        token=None,
        models_dir=tmp_path / "models",
    )
    (group_json,) = (tmp_path / "old" / "models").rglob("run.json")
    return dict(json.loads(group_json.read_text(encoding="utf-8")))


def _bundle(tmp_path: Path, record: dict[str, Any]) -> Path:
    run_dir = tmp_path / "bundled"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return export_experiment_bundle(run_dir, tmp_path / "kf.zip")


def _plan(tmp_path: Path, record: dict[str, Any], **kwargs: Any) -> Any:
    return plan_reproduction(
        _bundle(tmp_path, record), output=tmp_path / "out", **kwargs
    )


class FakeKFold:
    """Re-runs nothing; answers with the report ``finish_kfold`` would build."""

    def __init__(self, cv: CrossValidationReport) -> None:
        self.cv = cv
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def __call__(self, task: str, config: dict[str, Any], split: Any) -> dict[str, Any]:
        self.calls.append((task, config, dict(split)))
        return {
            "n_folds": self.cv.n_folds,
            "select_on": self.cv.select_on,
            "fold_results": [asdict(f) for f in self.cv.folds],
            "aggregate": self.cv.aggregate,
            "report_dir": "reports/kf_repro",
        }


def _no_runner(task: str) -> Any:
    raise AssertionError("a K-fold trains through its K-fold runner")


# ---------------------------------------------------------------- the interval


def test_the_half_width_factors_are_the_decisions_by_hand() -> None:
    t4 = float(stats.t.ppf(0.975, 4))
    t9 = float(stats.t.ppf(0.975, 9))
    k5 = kfold_mean_interval("score", {"n": 5, "mean": 0.0, "std": 1.0}, 5)
    k10 = kfold_mean_interval("score", {"n": 10, "mean": 0.0, "std": 1.0}, 10)
    assert k5 is not None
    assert k10 is not None
    assert k5.half_width_factor == pytest.approx(t4 * math.sqrt(2 * (1 / 5 + 1 / 4)))
    assert k10.half_width_factor == pytest.approx(t9 * math.sqrt(2 * (0.1 + 1 / 9)))
    # D-012: 2.63 std with K = 5 and 1.47 std with K = 10.
    assert round(k5.half_width_factor, 2) == pytest.approx(2.63)
    assert round(k10.half_width_factor, 2) == pytest.approx(1.47)
    assert (k5.low, k5.high) == pytest.approx((-2.6339671, 2.6339671))
    assert k5.test_train_ratio == pytest.approx(0.25)


def test_the_interval_of_the_recorded_mean_by_hand() -> None:
    agg = aggregate_folds(_folds(R2_FOLDS, MAE_FOLDS), (R2,))[R2]
    interval = kfold_mean_interval(R2, agg, 5)
    assert interval is not None
    assert (interval.n, interval.mean, interval.std) == (
        5,
        pytest.approx(0.80),
        pytest.approx(STD),
    )
    assert interval.t_quantile == pytest.approx(2.7764451)
    assert (interval.low, interval.high) == pytest.approx(R2_INTERVAL)


def test_fewer_folds_than_the_partition_keep_its_train_test_ratio() -> None:
    # Four of five folds finished: df = 3 and 1/n = 1/4, n_te/n_tr still 1/4.
    interval = kfold_mean_interval("score", {"n": 4, "mean": 0.0, "std": 1.0}, 5)
    assert interval is not None
    t3 = float(stats.t.ppf(0.975, 3))
    assert interval.half_width_factor == pytest.approx(t3 * math.sqrt(2 * 0.5))


# Four folds of 20 samples cut unevenly, as folds by group can be (ADR-287).
# By hand, n_te/n_tr per fold: 2/18, 4/16, 4/16 and 10/10; their mean is
# (1/9 + 1/4 + 1/4 + 1) / 4 = 29/72 = 0.4027778, against 1/(4-1) = 0.3333333.
UNEVEN_SIZES = [(18, 2), (16, 4), (16, 4), (10, 10)]
UNEVEN_RATIO = 29 / 72
# t(0.975; 3) = 3.1824463; sqrt(2 · (1/4 + 29/72)) = sqrt(47/36) = 1.1426091.
UNEVEN_FACTOR = 3.6362921
# With 1/(K-1): sqrt(2 · (1/4 + 1/3)) = sqrt(7/6) = 1.0801234.
APPROXIMATE_FACTOR_K4 = 3.4374348


def _children(
    sizes: list[tuple[Any, Any]], values: list[float | None] | None = None
) -> list[dict[str, Any]]:
    """Fold children as a group records them, one ``score`` per fold."""
    scores = values if values is not None else [0.79, 0.80, 0.80, 0.81]
    return [
        {
            "fold": i,
            "status": "success",
            "metrics": {"score": value},
            "train_size": train,
            "val_size": val,
        }
        for i, ((train, val), value) in enumerate(zip(sizes, scores, strict=True))
    ]


def test_equal_folds_give_the_ratio_of_the_approximation() -> None:
    children = _children([(8, 2)] * 5, [0.1, 0.2, 0.3, 0.4, 0.5])
    agg = {"n": 5, "mean": 0.3, "std": 1.0}
    exact = kfold_mean_interval("score", agg, 5, children)
    approximated = kfold_mean_interval("score", agg, 5)
    assert exact is not None
    assert approximated is not None
    assert exact.ratio_source == FOLD_SIZES_RATIO
    assert approximated.ratio_source == APPROXIMATED_RATIO
    assert exact.test_train_ratio == pytest.approx(1 / (5 - 1), rel=1e-12)
    assert (exact.low, exact.high) == pytest.approx(
        (approximated.low, approximated.high), rel=1e-12
    )


def test_uneven_folds_widen_the_interval_by_hand() -> None:
    agg = {"n": 4, "mean": 0.80, "std": 0.01}
    exact = kfold_mean_interval("score", agg, 4, _children(UNEVEN_SIZES))
    approximated = kfold_mean_interval("score", agg, 4)
    assert exact is not None
    assert approximated is not None
    assert exact.test_train_ratio == pytest.approx(UNEVEN_RATIO)
    assert exact.half_width_factor == pytest.approx(UNEVEN_FACTOR)
    assert (exact.low, exact.high) == pytest.approx((0.763637079, 0.836362921))
    assert approximated.test_train_ratio == pytest.approx(1 / 3)
    assert approximated.half_width_factor == pytest.approx(APPROXIMATE_FACTOR_K4)
    assert approximated.high == pytest.approx(0.834374348)


def test_only_the_folds_in_the_mean_give_the_ratio() -> None:
    # The mean is over the folds that finished with a finite value: a failed
    # fold and one with no value (a NaN, recorded as null) leave the ratio too.
    failed = _children(UNEVEN_SIZES)
    failed[3].update(status="failed", metrics={})
    no_value = _children(UNEVEN_SIZES, [0.79, 0.80, 0.81, None])
    # A fold the stop cut can hold a score, and still is not in the mean.
    stopped = _children(UNEVEN_SIZES)
    stopped[3]["status"] = "stopped"
    for children in (failed, no_value, stopped):
        interval = kfold_mean_interval(
            "score", {"n": 3, "mean": 0.80, "std": 0.01}, 4, children
        )
        assert interval is not None
        assert interval.ratio_source == FOLD_SIZES_RATIO
        # (1/9 + 1/4 + 1/4) / 3 = 11/54.
        assert interval.test_train_ratio == pytest.approx(11 / 54)


@pytest.mark.parametrize(
    "bad", [(None, None), (18, None), (None, 2), (0, 2), (18, 0), (True, 2), (18.0, 2)]
)
def test_one_fold_without_usable_sizes_keeps_the_approximation(
    bad: tuple[Any, Any],
) -> None:
    children = _children([bad, *UNEVEN_SIZES[1:]])
    interval = kfold_mean_interval(
        "score", {"n": 4, "mean": 0.80, "std": 0.01}, 4, children
    )
    assert interval is not None
    assert interval.ratio_source == APPROXIMATED_RATIO
    assert interval.test_train_ratio == pytest.approx(1 / 3)


def test_children_that_are_not_the_folds_of_the_mean_keep_the_approximation() -> None:
    # The aggregate says four folds, the children show three with a value.
    children = _children(UNEVEN_SIZES)[:3]
    interval = kfold_mean_interval(
        "score", {"n": 4, "mean": 0.80, "std": 0.01}, 4, children
    )
    assert interval is not None
    assert interval.ratio_source == APPROXIMATED_RATIO


@pytest.mark.parametrize(
    "agg",
    [
        {"n": 1, "mean": 0.8, "std": None},
        {"n": 5, "mean": None, "std": 0.1},
        {"n": 5, "mean": 0.8, "std": float("nan")},
        {"n": True, "mean": 0.8, "std": 0.1},
    ],
)
def test_no_interval_without_two_folds_and_a_finite_mean_and_std(
    agg: dict[str, Any],
) -> None:
    assert kfold_mean_interval(R2, agg, 5) is None


def test_the_interval_is_clipped_to_the_metrics_domain() -> None:
    interval = kfold_mean_interval("accuracy", {"n": 5, "mean": 0.98, "std": 0.02}, 5)
    assert interval is not None
    assert interval.high == pytest.approx(1.0)
    assert interval.low == pytest.approx(0.98 - FACTOR_K5 * 0.02)


@pytest.mark.parametrize(
    ("new_mean", "inside"),
    [(0.8416, True), (0.8417, False), (0.7584, True), (0.7583, False)],
)
def test_a_new_mean_just_inside_and_just_outside(new_mean: float, inside: bool) -> None:
    recorded = {R2: {"n": 5, "mean": 0.80, "std": STD}}
    (row,) = compare_kfold_means(
        [R2], recorded, {R2: {"n": 5, "mean": new_mean, "std": 0.01}}, 5
    )
    assert row["inside"] is inside
    assert row["pi95"] == pytest.approx(list(R2_INTERVAL))
    assert row["delta"] == pytest.approx(new_mean - 0.80)


def test_a_metric_with_no_finite_new_fold_is_outside() -> None:
    recorded = {R2: {"n": 5, "mean": 0.80, "std": STD}}
    new = {R2: {"n": 0, "mean": None, "std": None, "n_non_finite": 5}}
    (row,) = compare_kfold_means([R2], recorded, new, 5)
    assert (row["reproduced"], row["inside"]) == (None, False)


def test_a_metric_the_new_k_fold_did_not_report_is_not_judged() -> None:
    recorded = {R2: {"n": 5, "mean": 0.80, "std": STD}}
    (row,) = compare_kfold_means([R2], recorded, {}, 5)
    assert row["inside"] is None


# ---------------------------------------------------------------- the record


def test_finish_kfold_records_how_the_folds_were_made(tmp_path: Path) -> None:
    group = _record(tmp_path)["group"]
    assert (group["select_on"], group["shuffle"], group["fold_seed"]) == (
        "best",
        True,
        11,
    )
    assert group["n_folds"] == 5


def test_finish_kfold_records_the_size_of_every_fold(tmp_path: Path) -> None:
    cv = _cv()
    sizes = [(18, 2), (16, 4), (16, 4), (12, 8), (18, 2)]
    for fold, (train, val) in zip(cv.folds, sizes, strict=True):
        fold.train_size, fold.val_size = train, val
    # A fold that failed was drawn all the same: its sizes are recorded.
    cv.folds[4].status = "failed"
    children = _record(tmp_path, cv)["group"]["children"]
    assert [(c["train_size"], c["val_size"]) for c in children] == sizes


def test_a_k_fold_group_is_recognised() -> None:
    assert bundle_kind({"block": "kfold", "group": {"kind": "kfold"}}) == KFOLD


def test_the_split_is_read_from_the_group() -> None:
    group = {"n_folds": 5, "select_on": "last", "shuffle": False, "fold_seed": 0}
    assert kfold_split(group) == group


@pytest.mark.parametrize("field", KFOLD_FIELDS)
def test_a_group_without_a_field_is_refused_naming_it(field: str) -> None:
    group = {"n_folds": 5, "select_on": "best", "shuffle": True, "fold_seed": 42}
    del group[field]
    with pytest.raises(ReproduceError, match=rf"\({field}\).*before ADR-268"):
        kfold_split(group)


def test_an_old_group_names_every_missing_field(tmp_path: Path) -> None:
    record = _record(tmp_path)
    for field in KFOLD_FIELDS:
        del record["group"][field]
    with pytest.raises(
        ReproduceError, match=r"\(select_on, shuffle, fold_seed\).*Run the K-fold again"
    ):
        _plan(tmp_path, record)


@pytest.mark.parametrize(
    "change",
    [
        {"shuffle": "yes"},
        {"select_on": "middle"},
        {"fold_seed": True},
        {"fold_seed": 4.0},
        {"n_folds": 1},
        {"n_folds": None},
    ],
)
def test_a_group_with_a_value_a_k_fold_cannot_take_is_inconsistent(
    change: dict[str, Any],
) -> None:
    group = {"n_folds": 5, "select_on": "best", "shuffle": True, "fold_seed": 42}
    group.update(change)
    with pytest.raises(ReproduceError, match="inconsistent"):
        kfold_split(group)


def test_an_old_group_is_refused_before_the_dataset_is_looked_for(
    tmp_path: Path,
) -> None:
    record = _record(tmp_path)
    del record["group"]["shuffle"]
    record["config"]["data"]["base_dir"] = "gone"
    with pytest.raises(ReproduceError, match="before ADR-268"):
        _plan(tmp_path, record)


def _classification(tmp_path: Path, **cv: Any) -> dict[str, Any]:
    """A K-fold group of the classification block, its config agreeing with it."""
    record = _record(tmp_path)
    record["config"] = {
        "name": "cls",
        "task": "binary",
        "block": "cross_validation",
        "data": {"base_dir": str(tmp_path / "data"), "train_dir": "train"},
        "training": {"epochs": 1, "seed": 3},
        "cross_validation": {
            "n_folds": 5,
            "stratified": True,
            "shuffle": True,
            "fold_seed": 11,
            "group_manifest": None,
            "select_on": "best",
            **cv,
        },
    }
    return record


def test_a_classification_k_fold_re_runs_through_the_k_fold_runner(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path, _classification(tmp_path))
    assert (plan.kind, plan.task, plan.seed) == (KFOLD, "binary", 3)
    assert plan.fold_split == {
        "n_folds": 5,
        "shuffle": True,
        "fold_seed": 11,
        "select_on": "best",
    }
    kfold = FakeKFold(_cv())
    report = run_reproduction(plan, _no_runner, kfold)

    ((task, config, split),) = kfold.calls
    assert (task, config["name"], split) == ("binary", "cls_repro", plan.fold_split)
    # The stratification reaches the runner in the recorded config.
    assert config["cross_validation"]["stratified"] is True
    assert (report["verdict"], report["provisional"]) == ("inside_interval", True)


def test_an_old_classification_k_fold_is_refused_naming_the_fields(
    tmp_path: Path,
) -> None:
    record = _classification(tmp_path)
    for field in KFOLD_FIELDS:
        del record["group"][field]
    with pytest.raises(
        ReproduceError, match=r"\(select_on, shuffle, fold_seed\).*before ADR-268"
    ):
        _plan(tmp_path, record)


@pytest.mark.parametrize("whole_section", [False, True])
def test_a_classification_k_fold_without_stratified_is_inconsistent(
    tmp_path: Path, whole_section: bool
) -> None:
    record = _classification(tmp_path)
    if whole_section:
        del record["config"]["cross_validation"]
    else:
        del record["config"]["cross_validation"]["stratified"]
    with pytest.raises(ReproduceError, match="inconsistent.*stratified"):
        _plan(tmp_path, record)


@pytest.mark.parametrize(
    "change",
    [{"shuffle": False}, {"fold_seed": 12}, {"select_on": "last"}, {"n_folds": 4}],
)
def test_a_classification_config_that_disagrees_with_its_group_is_inconsistent(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    ((key, value),) = change.items()
    with pytest.raises(
        ReproduceError, match=rf"inconsistent: {key}=.* in the group, {value!r}"
    ):
        _plan(tmp_path, _classification(tmp_path, **change))


def test_a_classification_k_fold_needs_its_group_manifest(tmp_path: Path) -> None:
    record = _classification(tmp_path, group_manifest="groups.csv")
    with pytest.raises(ReproduceError, match="group manifest 'groups.csv'"):
        _plan(tmp_path, record)
    # Resolved against the dataset the new K-fold reads, as the block does.
    (tmp_path / "data" / "groups.csv").write_text("path,group\n", encoding="utf-8")
    again = tmp_path / "again"
    again.mkdir()
    plan = _plan(again, record)
    assert plan.config["cross_validation"]["group_manifest"] == "groups.csv"


def test_one_folds_own_classification_run_is_still_refused(tmp_path: Path) -> None:
    # A fold's run.json carries the block too; trained as a plain run it would
    # not train that fold.
    record = _classification(tmp_path)
    del record["group"]
    record.pop("block", None)
    with pytest.raises(ReproduceError, match="classification 'cross_validation'"):
        _plan(tmp_path, record)


def _fold_record(tmp_path: Path, task: str) -> dict[str, Any]:
    """Fold 1's own run.json, tagged by the group ``finish_kfold`` writes."""
    config = {**_config(tmp_path), "task": task}
    if task == "detection":
        config["model"] = {"name": "yolov8n", "backend": "ultralytics"}
    models = tmp_path / "old" / "models"
    cv = _cv()
    for fold in cv.folds:
        run_dir = models / f"kf_fold{fold.fold}" / "20260101_000000"
        run_dir.mkdir(parents=True)
        own = {
            "experiment": f"kf_fold{fold.fold}",
            "config": {**config, "name": f"kf_fold{fold.fold}"},
            "metrics": {"total_epochs": 1},
        }
        (run_dir / "run.json").write_text(json.dumps(own), encoding="utf-8")
        fold.run_dir = str(run_dir)
    finish_kfold(
        cv,
        n_folds=5,
        config=config,
        validated_config=config,
        run_id="kf_cv_1",
        token=None,
        models_dir=models,
    )
    path = models / "kf_fold1" / "20260101_000000" / "run.json"
    return dict(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("task", ["regression", "segmentation", "detection"])
def test_one_folds_own_run_is_refused_naming_its_k_fold(
    tmp_path: Path, task: str
) -> None:
    # A plain training reads the whole train split, not this fold's part of it.
    record = _fold_record(tmp_path, task)
    with pytest.raises(ReproduceError, match="fold 1 of the K-fold 'kf_cv_1'"):
        _plan(tmp_path, record)


def test_a_fold_recorded_before_the_marker_is_reproduced_with_a_warning(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    # Only the group's id and the folder's name say it: a name refuses nothing.
    record = _fold_record(tmp_path, "regression")
    del record["fold"], record["group_kind"]
    plan = _plan(tmp_path, record)
    assert "kf_fold1" in (plan.possible_fold or "")
    assert any("kf_fold1" in line and "K-fold" in line for line in warnings_logged)


@pytest.mark.parametrize(
    "fields",
    [
        {"experiment": "kf_fold1"},  # a name somebody chose
        {"experiment": "kf_s1", "group_id": "g"},  # a replicate's own run
    ],
)
def test_a_run_that_is_not_a_fold_gets_no_warning(
    tmp_path: Path, fields: dict[str, str], warnings_logged: list[str]
) -> None:
    plan = _plan(tmp_path, {**fields, "config": _config(tmp_path), "metrics": {}})
    assert plan.possible_fold is None
    assert warnings_logged == []


# ---------------------------------------------------------------- the plan


def test_the_plan_re_runs_the_recorded_folds_on_the_recorded_seed(
    tmp_path: Path,
) -> None:
    record = _record(tmp_path)
    assert pick_seed(KFOLD, record, record["config"], None) == (3, None)
    plan = _plan(tmp_path, record)
    assert (plan.kind, plan.seed, plan.recorded_is_this_seed) == (KFOLD, 3, True)
    assert plan.fold_split == {
        "n_folds": 5,
        "shuffle": True,
        "fold_seed": 11,
        "select_on": "best",
    }
    assert plan.config["name"] == "kf_repro"
    assert plan.config["training"]["seed"] == 3
    assert plan.config["output"]["models_dir"] == str(tmp_path / "out" / "models")


def test_a_detection_k_fold_re_runs_through_the_k_fold_runner(tmp_path: Path) -> None:
    # Detection has a K-fold too (ADR-270); the same rule reproduces it.
    record = _record(tmp_path)
    record["config"].update(
        task="detection", model={"name": "yolov8n", "backend": "ultralytics"}
    )
    plan = _plan(tmp_path, record)
    kfold = FakeKFold(_cv())
    report = run_reproduction(plan, _no_runner, kfold)

    ((task, config, split),) = kfold.calls
    assert (task, config["name"], split) == ("detection", "kf_repro", plan.fold_split)
    assert config["data"]["base_dir"] == str(tmp_path / "data")
    assert report["verdict"] == "inside_interval"


def test_another_seed_is_planned_without_recorded_fold_values(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path), seed=9)
    assert (plan.seed, plan.recorded_is_this_seed) == (9, False)
    assert plan.config["training"]["seed"] == 9


# ---------------------------------------------------------------- the report


def test_a_new_mean_inside_the_interval_is_inside_and_provisional(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    # New r2 folds with mean 0.8416, just inside; new mae folds mean 0.11.
    kfold = FakeKFold(_cv([0.80, 0.81, 0.84, 0.86, 0.898], MAE_FOLDS))
    report = run_reproduction(plan, _no_runner, kfold)

    ((task, config, split),) = kfold.calls
    assert (task, config["name"], config["training"]["seed"]) == (
        "regression",
        "kf_repro",
        3,
    )
    assert split == plan.fold_split
    assert set(report) == {
        "bundle",
        "kind",
        "seed",
        "n_folds",
        "shuffle",
        "fold_seed",
        "select_on",
        "report_dir",
        "environment_diff",
        "user_code",
        "dataset",
        "metrics",
        "folds",
        "question",
        "not_guaranteed",
        "provisional",
        "provisional_reason",
        "verdict",
    }
    assert (report["kind"], report["seed"], report["n_folds"]) == (KFOLD, 3, 5)
    rows = {row["name"]: row for row in report["metrics"]}
    assert rows[R2]["recorded"] == pytest.approx(0.80)
    assert rows[R2]["reproduced"] == pytest.approx(0.8416)
    assert rows[R2]["pi95"] == pytest.approx(list(R2_INTERVAL))
    assert rows[R2]["half_width_factor"] == pytest.approx(FACTOR_K5)
    assert rows[R2]["test_train_ratio"] == pytest.approx(0.25)
    assert (rows[R2]["n"], rows[R2]["reproduced_n"]) == (5, 5)
    assert rows[R2]["inside"] is True
    assert rows[MAE]["delta"] == pytest.approx(0.0)
    assert report["verdict"] == "inside_interval"
    assert exit_code(report["verdict"]) == 0
    assert report["provisional"] is True
    assert report["provisional_reason"] == KFOLD_PROVISIONAL
    assert "inference" in report["provisional_reason"]
    assert "toy simulation" in report["provisional_reason"]
    assert (report["question"], report["not_guaranteed"]) == (
        KFOLD_QUESTION,
        KFOLD_LIMIT,
    )
    # Each fold against its recorded self, for information only.
    first = {m["name"]: m for m in report["folds"][0]["metrics"]}
    assert first[R2]["recorded"] == pytest.approx(0.78)
    assert first[R2]["delta"] == pytest.approx(0.02)
    assert first[R2]["inside"] is None


def test_a_new_mean_outside_the_interval_exits_1(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    # Mean 0.8417: 0.0001 past the upper end.
    kfold = FakeKFold(_cv([0.80, 0.81, 0.84, 0.86, 0.8985], MAE_FOLDS))
    report = run_reproduction(plan, _no_runner, kfold)
    rows = {row["name"]: row for row in report["metrics"]}
    assert rows[R2]["reproduced"] == pytest.approx(0.8417)
    assert rows[R2]["inside"] is False
    assert rows[MAE]["inside"] is True
    assert report["verdict"] == "outside_interval"
    assert exit_code(report["verdict"]) == 1


def _uneven_record(tmp_path: Path) -> dict[str, Any]:
    """Four folds of ``UNEVEN_SIZES`` with r2 mean 0.80 and sample std 0.01."""
    spread = 0.01 * math.sqrt(1.5)  # two folds off the mean by it: s^2 = 1e-4
    values = [0.80 - spread, 0.80, 0.80, 0.80 + spread]
    folds = [
        FoldResult(
            fold=i, status="success", train_size=train, val_size=val, metrics={R2: v}
        )
        for i, ((train, val), v) in enumerate(zip(UNEVEN_SIZES, values, strict=True))
    ]
    cv = CrossValidationReport(
        n_folds=4,
        metric=R2,
        folds=folds,
        aggregate=aggregate_folds(folds, (R2,)),
        select_on="best",
        shuffle=True,
        fold_seed=11,
    )
    return _record(tmp_path, cv)


def _rerun_with_mean(mean: float) -> FakeKFold:
    return FakeKFold(_cv([mean] * 4, [0.1] * 4))


def test_uneven_folds_are_judged_by_their_recorded_sizes(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _uneven_record(tmp_path))
    # 0.8350 is past the approximate end (0.8343743), inside the exact one
    # (0.8363629).
    report = run_reproduction(plan, _no_runner, _rerun_with_mean(0.8350))
    row = next(r for r in report["metrics"] if r["name"] == R2)
    assert row["test_train_ratio"] == pytest.approx(UNEVEN_RATIO)
    assert row["test_train_ratio_source"] == FOLD_SIZES_RATIO
    assert row["pi95"] == pytest.approx([0.763637079, 0.836362921])
    assert report["verdict"] == "inside_interval"


def test_a_record_without_fold_sizes_still_reproduces_by_the_approximation(
    tmp_path: Path,
) -> None:
    # As every K-fold group from ADR-268 to ADR-287 was written.
    record = _uneven_record(tmp_path)
    for child in record["group"]["children"]:
        del child["train_size"], child["val_size"]
    report = run_reproduction(
        _plan(tmp_path, record), _no_runner, _rerun_with_mean(0.8350)
    )
    row = next(r for r in report["metrics"] if r["name"] == R2)
    assert row["test_train_ratio"] == pytest.approx(1 / 3)
    assert row["test_train_ratio_source"] == APPROXIMATED_RATIO
    assert row["pi95"] == pytest.approx([0.765625652, 0.834374348])
    assert report["verdict"] == "outside_interval"


def test_a_metric_without_an_interval_names_no_ratio_source() -> None:
    (row,) = compare_kfold_means([R2], {R2: {"n": 1, "mean": 0.8, "std": None}}, {}, 5)
    assert (row["test_train_ratio"], row["test_train_ratio_source"]) == (None, None)


def test_each_fold_moving_inside_the_mean_is_not_judged(tmp_path: Path) -> None:
    """Folds move a lot, the mean barely: only the mean decides."""
    plan = _plan(tmp_path, _record(tmp_path))
    kfold = FakeKFold(_cv([0.82, 0.81, 0.80, 0.79, 0.78], MAE_FOLDS))
    report = run_reproduction(plan, _no_runner, kfold)
    assert report["verdict"] == "inside_interval"
    first = {m["name"]: m for m in report["folds"][0]["metrics"]}
    assert first[R2]["delta"] == pytest.approx(0.04)


def test_another_seed_judges_the_means_without_fold_values(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path), seed=9)
    report = run_reproduction(plan, _no_runner, FakeKFold(_cv()))
    rows = {row["name"]: row for row in report["metrics"]}
    assert rows[R2]["recorded"] == pytest.approx(0.80)
    assert rows[R2]["inside"] is True
    first = {m["name"]: m for m in report["folds"][0]["metrics"]}
    assert (first[R2]["recorded"], first[R2]["delta"]) == (None, None)


def test_a_record_of_one_finished_fold_has_no_interval(tmp_path: Path) -> None:
    folds = _folds([0.8], [0.1])
    folds += [
        FoldResult(fold=i, status="failed", train_size=8, val_size=2)
        for i in (1, 2, 3, 4)
    ]
    cv = CrossValidationReport(
        n_folds=5,
        metric=R2,
        folds=folds,
        aggregate=aggregate_folds(folds, (R2, MAE)),
        select_on="best",
        shuffle=True,
        fold_seed=11,
    )
    plan = _plan(tmp_path, _record(tmp_path, cv))
    report = run_reproduction(plan, _no_runner, FakeKFold(_cv()))
    assert all(row["pi95"] is None for row in report["metrics"])
    assert report["verdict"] == "no_interval"
    assert exit_code(report["verdict"]) == 0


def test_a_k_fold_needs_its_runner(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _record(tmp_path))
    with pytest.raises(ReproduceError, match="K-fold runner"):
        run_reproduction(plan, _no_runner)
