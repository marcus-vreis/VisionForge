"""The record's dataset fingerprint against the reproduction's (ADR-210)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

from visionforge.cli_strategies import reproduce_runner_for
from visionforge.core.dataset_fingerprint import fingerprint_dataset
from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.reproduce import (
    ReproductionPlan,
    exit_code,
    plan_reproduction,
    run_reproduction,
)
from visionforge.core.reproduce_dataset import compare_dataset
from visionforge.core.run_groups import GroupKind, write_run_group
from visionforge.core.task_runner import RunResult
from visionforge.utils.regression_config import RegressionConfig
from visionforge.utils.selftest_data import build_regression_dataset

R2 = "r2"
LR = "training.learning_rate"


@pytest.fixture
def logged() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(
        lambda m: lines.append(str(m)), level="INFO", format="{level}|{message}"
    )
    yield lines
    logger.remove(sink)


def _about_data(lines: list[str]) -> list[str]:
    return [line for line in lines if "dataset" in line]


def _dataset(root: Path, files: int) -> Path:
    root.mkdir(parents=True)
    for i in range(files):
        (root / f"{i}.png").write_bytes(b"x" * (i + 1))
    return root


def _run(
    root: Path | None,
    run_dir: str = "elsewhere/run",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A run.json with the fingerprint of ``root`` as the trainers write it."""
    record: dict[str, Any] = {"run_dir": run_dir, "config": config or {}}
    if root is not None:
        record["dataset_fingerprint"] = fingerprint_dataset(root).to_dict()
    return record


# --------------------------------------------------------------------- the rule


def test_a_copy_elsewhere_is_the_same_dataset(tmp_path: Path) -> None:
    here, there = _dataset(tmp_path / "a", 3), tmp_path / "other" / "b"
    shutil.copytree(here, there)
    report = compare_dataset(_run(here), [_run(there), _run(here)])
    assert (report["status"], report["reason"]) == ("same", None)
    assert report["recorded"]["n_files"] == 3
    assert [run["n_files"] for run in report["current"]] == [3, 3]


def test_one_run_on_other_data_is_enough_to_differ(tmp_path: Path) -> None:
    here, other = _dataset(tmp_path / "a", 3), _dataset(tmp_path / "b", 4)
    report = compare_dataset(_run(here), [_run(here), _run(other)])
    assert (report["status"], report["reason"]) == ("different", None)
    assert [run["n_files"] for run in report["current"]] == [3, 4]


@pytest.mark.parametrize("missing", ["recorded", "current", "no run"])
def test_a_missing_fingerprint_answers_nothing(tmp_path: Path, missing: str) -> None:
    run = _run(_dataset(tmp_path / "a", 3))
    unavailable = _run(tmp_path / "no_such_folder")
    record, current = {
        "recorded": (unavailable, [run]),
        "current": (run, [run, _run(None)]),
        "no run": (run, []),
    }[missing]
    report = compare_dataset(record, current)
    assert report["status"] == "unknown"
    assert "holds no fingerprint" in report["reason"]


def test_an_older_encoding_is_not_compared(tmp_path: Path) -> None:
    run = _run(_dataset(tmp_path / "a", 3))
    old = json.loads(json.dumps(run))
    del old["dataset_fingerprint"]["encoding_version"]
    assert compare_dataset(old, [run])["status"] == "unknown"


def test_a_dataset_that_holds_the_outputs_is_not_compared(tmp_path: Path) -> None:
    here, other = _dataset(tmp_path / "a", 3), _dataset(tmp_path / "b", 4)
    inside = _run(other, run_dir=str(other / "outputs" / "run"))
    for record, run in ((_run(here), inside), (inside, _run(here))):
        report = compare_dataset(record, [run])
        assert report["status"] == "unknown"
        assert "own output" in report["reason"]


def test_an_ultralytics_cache_may_be_the_whole_difference(tmp_path: Path) -> None:
    # Ultralytics writes labels/<split>.cache inside the dataset, and the size of
    # that file follows the length of the folder's path.
    here, copy = _dataset(tmp_path / "a", 3), _dataset(tmp_path / "b", 3)
    (here / "train.cache").write_bytes(b"x" * 1450)
    (copy / "train.cache").write_bytes(b"x" * 1546)
    yolo = {"task": "detection", "model": {"backend": "ultralytics"}}
    report = compare_dataset(_run(here, config=yolo), [_run(copy)])
    assert report["status"] == "unknown"
    assert "label cache" in report["reason"]
    # torchvision writes none, and three caches do not explain forty images.
    torchvision = {"task": "detection", "model": {"backend": "torchvision"}}
    assert compare_dataset(_run(here, config=torchvision), [_run(copy)])["status"] == (
        "different"
    )
    larger = _run(_dataset(tmp_path / "c", 43))
    assert compare_dataset(_run(here, config=yolo), [larger])["status"] == "different"


def test_a_record_with_a_fingerprint_of_another_shape_raises_nothing() -> None:
    odd = {
        "config": {"task": "detection", "model": "yolo"},
        "dataset_fingerprint": {"digest": "a", "n_files": "many", "root": 3},
    }
    other = {"dataset_fingerprint": {"digest": "b"}}
    assert compare_dataset(odd, [other])["status"] == "unknown"
    assert compare_dataset({"dataset_fingerprint": "x"}, [other])["status"] == "unknown"


# ------------------------------------------------------------------- the report


class Runner:
    """Trains nothing; writes the run.json a run on its config's dataset would."""

    config_type = RegressionConfig

    def __init__(self, out: Path) -> None:
        self._out = out
        self._runs = 0

    def run(self, cfg: Any) -> RunResult:
        self._runs += 1
        run_dir = self._out / f"run{self._runs}"
        run_dir.mkdir(parents=True)
        record = _run(cfg.data.base_dir, run_dir=str(run_dir))
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        metrics = {R2: 0.8}
        return RunResult(
            metrics=metrics,
            selection_metrics=metrics,
            status="success",
            run_dir=run_dir,
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


def _config(data: Path) -> dict[str, Any]:
    return {
        "name": "reg",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {"base_dir": str(data), "target_columns": ["target"]},
        "training": {
            "epochs": 1,
            "batch_size": 4,
            "seed": 7,
            "learning_rate": 0.01,
        },
        "device": {"kind": "cpu"},
    }


def _write(run_dir: Path, record: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def _group(tmp_path: Path, kind: GroupKind, data: Path, report: dict[str, Any]) -> Path:
    """A real group over one child that read ``data``."""
    models = tmp_path / "models"
    child = _write(models / "child" / "1", {**_run(data), "metrics": {}})
    row = {"status": "success", "run_dir": str(child), "metrics": {R2: 0.8}}
    for rows in (report, *report.get("variants", {}).values()):
        for key in ("trials", "fold_results"):
            rows[key] = [{**row, **own} for own in rows.get(key, [])]
    return write_run_group(
        kind=kind,
        group_id="g",
        name="reg",
        config=_config(data),
        report={"metric": R2, **report},
        report_json=None,
        models_dir=models,
    )


def _reproduce(
    tmp_path: Path, run_dir: Path, data: Path, edit: Callable[[Any], None] | None = None
) -> dict[str, Any]:
    if edit is not None:
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        edit(record)
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    bundle = export_experiment_bundle(run_dir, tmp_path / "b.zip")
    plan: ReproductionPlan = plan_reproduction(bundle, data=data, output=tmp_path / "o")
    runner = Runner(tmp_path / "new")

    def kfold(task: str, config: dict[str, Any], split: Any) -> dict[str, Any]:
        cfg = RegressionConfig.model_validate({**config, "task": "regression"})
        folds = [
            {"fold": i, "status": "success", "run_dir": str(runner.run(cfg).run_dir)}
            for i in range(2)
        ]
        return {"fold_results": folds, "aggregate": {R2: {"mean": 0.8, "n": 2}}}

    return run_reproduction(plan, lambda task: runner, kfold)


def _single(tmp_path: Path, data: Path) -> Path:
    record = {**_run(data), "config": _config(data), "metrics": {"test_r2": 0.8}}
    return _write(tmp_path / "run", record)


def _replicates(tmp_path: Path, data: Path) -> Path:
    return _group(tmp_path, "replicates", data, {"seeds": [7], "trials": [{"seed": 7}]})


def _sweep(tmp_path: Path, data: Path, overrides: dict[str, Any] | None = None) -> Path:
    trial = {"trial_index": 0, "overrides": overrides or {LR: 0.01}}
    return _group(
        tmp_path, "sweep", data, {"mode": "grid", "best_index": 0, "trials": [trial]}
    )


def _kfold(tmp_path: Path, data: Path) -> Path:
    return _group(
        tmp_path,
        "kfold",
        data,
        {
            "n_folds": 2,
            "select_on": "best",
            "shuffle": True,
            "fold_seed": 1,
            "fold_results": [{"fold": 0}, {"fold": 1}],
        },
    )


def _comparison(tmp_path: Path, data: Path) -> Path:
    variants = {
        name: {"overrides": {LR: lr}, "trials": [{"seed": 7}]}
        for name, lr in (("a", 0.01), ("b", 0.02))
    }
    return _group(
        tmp_path, "replicated_comparison", data, {"seeds": [7], "variants": variants}
    )


@pytest.mark.parametrize("bundled", [_single, _replicates, _sweep, _kfold])
def test_the_report_says_whether_the_data_is_the_records(
    tmp_path: Path, logged: list[str], bundled: Callable[[Path, Path], Path]
) -> None:
    data, other = _dataset(tmp_path / "data", 3), _dataset(tmp_path / "v2", 5)
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    same = _reproduce(tmp_path / "x", bundled(tmp_path / "x", data), data)
    assert same["dataset"]["status"] == "same"
    assert not [line for line in _about_data(logged) if line.startswith("WARNING")]

    changed = _reproduce(tmp_path / "y", bundled(tmp_path / "y", data), other)
    assert changed["dataset"]["status"] == "different"
    assert changed["dataset"]["recorded"]["n_files"] == 3
    assert {run["n_files"] for run in changed["dataset"]["current"]} == {5}
    (warning,) = [line for line in _about_data(logged) if line.startswith("WARNING")]
    assert "not the one the record was trained on" in warning
    assert "recorded 3 files" in warning
    # Information only: the same rows, verdict and exit code.
    assert changed["metrics"] == same["metrics"]
    assert exit_code(changed["verdict"]) == exit_code(same["verdict"]) == 0


def _as_detection(record: dict[str, Any]) -> None:
    record["config"]["task"] = "detection"


@pytest.mark.parametrize(
    ("bundled", "edit", "reason"),
    [
        (_comparison, None, "first run"),
        (_kfold, _as_detection, "tree of its own"),
        (
            lambda root, data: _sweep(root, data, {"data.base_dir": "elsewhere"}),
            None,
            "first trial",
        ),
    ],
)
def test_a_group_whose_fingerprint_is_one_childs_answers_nothing(
    tmp_path: Path,
    logged: list[str],
    bundled: Callable[[Path, Path], Path],
    edit: Callable[[Any], None] | None,
    reason: str,
) -> None:
    data, other = _dataset(tmp_path / "data", 3), _dataset(tmp_path / "v2", 5)
    report = _reproduce(tmp_path, bundled(tmp_path, data), other, edit)
    assert report["dataset"]["status"] == "unknown"
    assert reason in report["dataset"]["reason"]
    assert not [line for line in _about_data(logged) if line.startswith("WARNING")]


def test_a_real_run_reproduced_on_other_data_says_so(
    tmp_path: Path, logged: list[str]
) -> None:
    original = build_regression_dataset(tmp_path / "original")
    other = build_regression_dataset(tmp_path / "other", rows=16)
    runner = reproduce_runner_for("regression")
    config = {
        **_config(original),
        "data": {
            "base_dir": str(original),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        },
        "output": {
            f"{k}_dir": str(tmp_path / "out" / k)
            for k in ("models", "graphics", "logs", "reports")
        },
    }
    result = runner.run(runner.config_type.model_validate(config))
    assert result.run_dir is not None
    bundle = export_experiment_bundle(result.run_dir, tmp_path / "b.zip")
    for data, status in ((original, "same"), (other, "different")):
        plan = plan_reproduction(bundle, data=data, output=tmp_path / status)
        report = run_reproduction(plan, reproduce_runner_for)
        assert report["dataset"]["status"] == status
