"""``visionforge reproduce``: exit codes, one JSON on stdout, a real CPU training."""

from __future__ import annotations

import contextvars
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

import visionforge.__main__ as main_mod
import visionforge.cli_strategies as cli
from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.task_runner import RunResult
from visionforge.core.user_code import file_sha256
from visionforge.utils.regression_config import RegressionConfig

R2 = "r2"


class FakeRunner:
    config_type = RegressionConfig

    def __init__(self, value: float, status: str = "success") -> None:
        self.value = value
        self.status = status

    def run(self, cfg: Any) -> RunResult:
        return RunResult(
            metrics={R2: self.value}, status=self.status, error="disk full"
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


def _invoke(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["visionforge", *args])
    try:
        # A copy of the context keeps the language the command binds from leaking.
        contextvars.copy_context().run(main_mod.main)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _config(tmp_path: Path, name: str = "reg") -> dict[str, Any]:
    (tmp_path / "data").mkdir(exist_ok=True)
    return {
        "name": name,
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {"base_dir": str(tmp_path / "data"), "target_columns": ["target"]},
        "training": {"epochs": 1, "batch_size": 4, "seed": 3},
        "device": {"kind": "cpu"},
    }


def _record_bundle(tmp_path: Path, record: dict[str, Any]) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps({"artifacts": {}, **record}), encoding="utf-8"
    )
    return export_experiment_bundle(run_dir, tmp_path / "bundle.zip")


def _group_record(tmp_path: Path, kind: str = "replicates") -> dict[str, Any]:
    return {
        "config": _config(tmp_path),
        "metrics": {"test_r2": 0.8, "total_epochs": 2},
        "block": kind,
        "group": {
            "kind": kind,
            "seeds": [0, 1],
            "children": [
                {"seed": 0, "status": "success", "metrics": {R2: 0.79}},
                {"seed": 1, "status": "success", "metrics": {R2: 0.81}},
            ],
            # As aggregate_replicates writes it for the two children above;
            # pi95 = 0.8 ± 12.7062 * 0.014142 * sqrt(1.5) = (0.580, 1.0 clipped).
            "aggregates": {
                R2: {
                    "n": 2,
                    "mean": 0.8,
                    "std": 0.0141421356,
                    "std_ddof": 1,
                    "ci95_low": 0.6729,
                    "ci95_high": 0.9271,
                }
            },
        },
    }


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeRunner:
    runner = FakeRunner(0.8)
    monkeypatch.setattr(cli, "runner_for", lambda task: runner)
    return runner


def _out(tmp_path: Path) -> list[str]:
    return ["--output", str(tmp_path / "out")]


def test_a_single_run_prints_one_json_and_exits_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    bundle = _record_bundle(
        tmp_path, {"config": _config(tmp_path), "metrics": {"test_r2": 0.75}}
    )
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert set(report) == {
        "bundle",
        "kind",
        "seed",
        "run_dir",
        "environment_diff",
        "user_code",
        "dataset",
        "metrics",
        "verdict",
    }
    assert report["user_code"] == {"status": "none", "hash": "sha256-lf", "files": []}
    assert (report["kind"], report["seed"], report["verdict"]) == (
        "single",
        3,
        "no_interval",
    )
    assert report["metrics"][0]["delta"] == pytest.approx(0.05)


def test_a_replicate_seed_outside_the_interval_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    fake.value = 0.2
    bundle = _record_bundle(tmp_path, _group_record(tmp_path))
    args = ["reproduce", str(bundle), "--seed", "1", *_out(tmp_path)]
    code = _invoke(monkeypatch, args)
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["verdict"] == "outside_interval"
    assert report["metrics"][0]["recorded"] == pytest.approx(0.81)


def test_a_replicate_seed_inside_the_interval_exits_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    bundle = _record_bundle(tmp_path, _group_record(tmp_path))
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "inside_interval"


def _assert_exit_2(
    capsys: pytest.CaptureFixture[str], code: int, fragment: str
) -> None:
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert fragment in lines[0]


def test_an_invalid_bundle_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    path = tmp_path / "x.zip"
    path.write_bytes(b"not a zip")
    code = _invoke(monkeypatch, ["reproduce", str(path)])
    _assert_exit_2(capsys, code, "invalid experiment bundle")


def test_a_missing_bundle_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    code = _invoke(monkeypatch, ["reproduce", str(tmp_path / "none.zip")])
    _assert_exit_2(capsys, code, "none.zip")


@pytest.mark.parametrize("kind", ["ensemble"])
def test_an_unsupported_kind_exits_2_naming_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
    kind: str,
) -> None:
    bundle = _record_bundle(tmp_path, _group_record(tmp_path, kind))
    code = _invoke(monkeypatch, ["reproduce", str(bundle)])
    _assert_exit_2(capsys, code, f"'{kind}' bundle is not supported yet")


def _comparison_record(tmp_path: Path) -> dict[str, Any]:
    """Two variants over three seeds; A - B is 0.02, 0.03 and 0.04 (mean 0.03)."""

    def children(label: str, values: list[float]) -> list[dict[str, Any]]:
        return [
            {"seed": s, "variant": label, "status": "success", "metrics": {R2: v}}
            for s, v in enumerate(values)
        ]

    return {
        "config": _config(tmp_path),
        "metrics": {"total_epochs": 6},
        "block": "replicated_comparison",
        "group": {
            "kind": "replicated_comparison",
            "metric": R2,
            "metric_direction": "higher",
            "seeds": [0, 1, 2],
            "variants": {
                "A": {"overrides": {}, "children": children("A", [0.72, 0.74, 0.76])},
                "B": {"overrides": {}, "children": children("B", [0.70, 0.71, 0.72])},
            },
            "comparisons": [
                {
                    "label_a": "A",
                    "label_b": "B",
                    "metric": R2,
                    "n_pairs": 3,
                    "mean_difference": 0.03,
                }
            ],
        },
    }


class PerVariantRunner(FakeRunner):
    """A ``FakeRunner`` whose value depends on the variant in the run's name."""

    def __init__(self, values: dict[str, float]) -> None:
        super().__init__(0.0)
        self.values = values

    def run(self, cfg: Any) -> RunResult:
        value = self.values[cfg.name.split("_")[1]]  # reg_<variant>_s<seed>_repro
        return RunResult(metrics={R2: value}, status="success")


@pytest.mark.parametrize(
    ("values", "code", "verdict"),
    [
        # pi95 of one difference: 0.03 ± t(0.975; 2)·0.01·sqrt(4/3) = ±0.04968.
        ({"A": 0.80, "B": 0.76}, 0, "inside_interval"),
        ({"A": 0.90, "B": 0.70}, 1, "outside_interval"),
    ],
)
def test_a_paired_comparison_is_judged_by_its_difference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    values: dict[str, float],
    code: int,
    verdict: str,
) -> None:
    monkeypatch.setattr(cli, "runner_for", lambda task: PerVariantRunner(values))
    bundle = _record_bundle(tmp_path, _comparison_record(tmp_path))
    exit_ = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert exit_ == code
    assert (report["kind"], report["seed"], report["verdict"]) == (
        "replicated_comparison",
        0,
        verdict,
    )
    (row,) = report["pairs"]
    assert (row["variant_a"], row["variant_b"], row["n_pairs"]) == ("A", "B", 3)
    assert row["pi95"] == pytest.approx([-0.019682, 0.079682], abs=1e-6)
    assert set(report["variants"]) == {"A", "B"}
    assert "significance" in report["not_guaranteed"]


def test_a_comparison_whose_record_contradicts_its_seeds_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    record = _comparison_record(tmp_path)
    record["group"]["comparisons"][0]["mean_difference"] = -0.03  # B - A
    bundle = _record_bundle(tmp_path, record)
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "the bundle is inconsistent")
    assert not (tmp_path / "out" / "models").exists()


def test_a_comparison_seed_a_variant_did_not_finish_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    record = _comparison_record(tmp_path)
    record["group"]["variants"]["B"]["children"][1]["status"] = "failed"
    record["group"]["comparisons"] = []
    bundle = _record_bundle(tmp_path, record)
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--seed", "1"])
    _assert_exit_2(capsys, code, "seeds every variant finished: 0, 2")


def test_a_seed_outside_the_group_exits_2_listing_its_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    bundle = _record_bundle(tmp_path, _group_record(tmp_path))
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--seed", "9"])
    _assert_exit_2(capsys, code, "seeds: 0, 1")


def test_a_dataset_missing_here_exits_2_asking_for_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    config = _config(tmp_path)
    config["data"]["base_dir"] = "my_dataset"  # what a public bundle keeps
    bundle = _record_bundle(tmp_path, {"config": config, "metrics": {}})
    monkeypatch.chdir(tmp_path)
    code = _invoke(monkeypatch, ["reproduce", str(bundle)])
    _assert_exit_2(capsys, code, "--data DATASET_DIR")


def test_data_replaces_the_recorded_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    config = _config(tmp_path)
    config["data"]["base_dir"] = "my_dataset"
    bundle = _record_bundle(tmp_path, {"config": config, "metrics": {}})
    args = ["reproduce", str(bundle), "--data", str(tmp_path / "data")]
    code = _invoke(monkeypatch, [*args, *_out(tmp_path)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "no_interval"


def test_a_task_without_a_runner_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = {**_config(tmp_path), "task": "keypoints"}
    bundle = _record_bundle(tmp_path, {"config": config, "metrics": {}})
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "keypoints")


def test_a_failed_training_exits_1_without_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    fake.status = "failed"
    bundle = _record_bundle(tmp_path, {"config": _config(tmp_path), "metrics": {}})
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "disk full" in captured.err


def test_a_replicate_set_reproduces_on_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two seeds of a 1-epoch regression on 32 px images, bundled, one re-trained."""
    from visionforge.utils.selftest_data import build_regression_dataset

    base = build_regression_dataset(tmp_path / "dataset", rows=8)
    config = _config(tmp_path, name="e2e")
    config["data"].update(
        {
            "base_dir": str(base),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        }
    )
    config["output"] = {
        key: str(tmp_path / "original" / key.removesuffix("_dir"))
        for key in ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
    }
    envelope = tmp_path / "run.yaml"
    envelope.write_text(
        yaml.safe_dump(
            {"strategy": {"kind": "replicates", "seeds": [0, 1]}, "config": config}
        ),
        encoding="utf-8",
    )
    assert _invoke(monkeypatch, ["run", str(envelope)]) == 0
    (group_dir,) = (tmp_path / "original" / "models" / "e2e_replicates").iterdir()
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))
    originals = {
        Path(c["run_dir"]): (Path(c["run_dir"]) / "run.json").read_bytes()
        for c in group["group"]["children"]
    }
    bundle = export_experiment_bundle(group_dir, tmp_path / "e2e.zip")
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert report["kind"] == "replicates"
    assert report["seed"] == 0
    assert report["verdict"] == "inside_interval"
    run_dir = Path(report["run_dir"])
    assert run_dir.is_relative_to(out / "models" / "e2e_s0_repro")
    assert (run_dir / "run.json").is_file()
    rows = {m["name"]: m for m in report["metrics"]}
    assert set(rows) >= {"r2", "mae", "rmse"}
    assert all(row["ci95"] is not None for row in rows.values())
    assert all(row["pi95"] is not None for row in rows.values())
    assert report["environment_diff"]["torch"]["same"] is True
    assert report["environment_diff"]["device"]["same"] is True
    for path, raw in originals.items():
        assert (path / "run.json").read_bytes() == raw


def test_a_paired_comparison_reproduces_on_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two variants over two seeds of a 1-epoch regression, bundled, both re-trained."""
    from visionforge.utils.selftest_data import build_regression_dataset

    base = build_regression_dataset(tmp_path / "dataset", rows=8)
    config = _config(tmp_path, name="pair")
    config["data"].update(
        {
            "base_dir": str(base),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        }
    )
    config["output"] = {
        key: str(tmp_path / "original" / key.removesuffix("_dir"))
        for key in ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
    }
    strategy = {
        "kind": "replicated_comparison",
        "seeds": [0, 1],
        "variants": {"base": {}, "slow": {"training.learning_rate": 0.0001}},
    }
    envelope = tmp_path / "run.yaml"
    envelope.write_text(
        yaml.safe_dump({"strategy": strategy, "config": config}), encoding="utf-8"
    )
    assert _invoke(monkeypatch, ["run", str(envelope)]) == 0
    (group_dir,) = (tmp_path / "original" / "models" / "pair_comparison").iterdir()
    bundle = export_experiment_bundle(group_dir, tmp_path / "pair.zip")
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert (report["kind"], report["seed"]) == ("replicated_comparison", 0)
    assert report["verdict"] == "inside_interval"
    assert set(report["variants"]) == {"base", "slow"}
    for label, variant in report["variants"].items():
        run_dir = Path(variant["run_dir"])
        assert run_dir.is_relative_to(out / "models" / f"pair_{label}_s0_repro")
        assert (run_dir / "run.json").is_file()
    rows = {r["name"]: r for r in report["pairs"]}
    assert set(rows) >= {"r2", "mae", "rmse"}
    for row in rows.values():
        assert (row["variant_a"], row["variant_b"]) == ("base", "slow")
        assert (row["n_pairs"], row["family_size"]) == (2, 1)
        assert row["pi95"] is not None
        assert row["inside"] is True
        # Same code, seed and CPU: the retrained difference is the recorded one.
        assert row["delta"] == pytest.approx(0.0, abs=1e-6)
    assert report["environment_diff"]["torch"]["same"] is True


class ValidationRunner(FakeRunner):
    """A ``FakeRunner`` that also reports its value on the validation split."""

    def run(self, cfg: Any) -> RunResult:
        result = super().run(cfg)
        result.selection_metrics = {R2: self.value}
        return result


def _sweep_record(tmp_path: Path) -> dict[str, Any]:
    """Two grid trials, best first; the winner (trial 1) recorded r2 = 0.83."""
    config = _config(tmp_path)
    # A sweep records its validated config, where every swept path exists.
    config["training"]["learning_rate"] = 0.01
    return {
        "config": config,
        "metrics": {"total_epochs": 2},
        "block": "sweep",
        "group": {
            "kind": "sweep",
            "mode": "grid",
            "metric": R2,
            "metric_direction": "higher",
            "best_index": 1,
            "children": [
                {
                    "trial_index": 1,
                    "status": "success",
                    "overrides": {"training.learning_rate": 0.001},
                    "metrics": {R2: 0.83},
                },
                {
                    "trial_index": 0,
                    "status": "success",
                    "overrides": {"training.learning_rate": 0.01},
                    "metrics": {R2: 0.70},
                },
            ],
        },
    }


@pytest.mark.parametrize("value", [0.83, 0.10])
def test_a_sweep_reports_the_winners_delta_and_always_exits_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: float,
) -> None:
    runner = ValidationRunner(value)
    monkeypatch.setattr(cli, "runner_for", lambda task: runner)
    bundle = _record_bundle(tmp_path, _sweep_record(tmp_path))
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert (report["kind"], report["seed"], report["trial_index"]) == ("sweep", 3, 1)
    assert report["verdict"] == "no_interval"
    assert report["no_verdict"].startswith("No verdict")
    (row,) = report["metrics"]
    assert row["recorded"] == pytest.approx(0.83)
    assert row["delta"] == pytest.approx(value - 0.83)
    assert row["inside"] is None


def test_a_sweep_reproduces_its_winner_on_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A two-point grid of a 1-epoch regression, bundled, its winner re-trained."""
    from visionforge.utils.selftest_data import build_regression_dataset

    base = build_regression_dataset(tmp_path / "dataset", rows=8)
    config = _config(tmp_path, name="swp")
    config["data"].update(
        {
            "base_dir": str(base),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        }
    )
    config["output"] = {
        key: str(tmp_path / "original" / key.removesuffix("_dir"))
        for key in ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
    }
    strategy = {
        "kind": "sweep",
        "mode": "grid",
        "search_space": {"training.learning_rate": [0.01, 0.0001]},
    }
    envelope = tmp_path / "run.yaml"
    envelope.write_text(
        yaml.safe_dump({"strategy": strategy, "config": config}), encoding="utf-8"
    )
    assert _invoke(monkeypatch, ["run", str(envelope)]) == 0
    (group_dir,) = (tmp_path / "original" / "models" / "swp_sweep").iterdir()
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))["group"]
    winner = next(
        c for c in group["children"] if c["trial_index"] == group["best_index"]
    )
    originals = {
        Path(c["run_dir"]): (Path(c["run_dir"]) / "run.json").read_bytes()
        for c in group["children"]
    }
    bundle = export_experiment_bundle(group_dir, tmp_path / "swp.zip")
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert (report["kind"], report["seed"], report["split"]) == (
        "sweep",
        3,
        "validation",
    )
    assert report["verdict"] == "no_interval"
    assert report["trial_index"] == winner["trial_index"]
    assert report["overrides"] == winner["overrides"]
    lr = winner["overrides"]["training.learning_rate"]
    run_dir = Path(report["run_dir"])
    assert run_dir.is_relative_to(out / "models" / f"swp_lr{lr:g}_repro")
    assert (run_dir / "run.json").is_file()
    rows = {r["name"]: r for r in report["metrics"]}
    assert set(rows) == set(winner["metrics"])
    assert R2 in rows
    for row in rows.values():
        assert row["inside"] is None
        # Same code, seed and CPU: the winner's validation numbers come back.
        assert row["delta"] == pytest.approx(0.0, abs=1e-6)
    assert set(report["evaluation_metrics"]) >= {"r2", "mae", "rmse"}
    assert report["environment_diff"]["torch"]["same"] is True
    for path, raw in originals.items():
        assert (path / "run.json").read_bytes() == raw


# A two-trial search of each classification block (ADR-273).
_CLASSIFICATION_SEARCHES: dict[str, dict[str, Any]] = {
    "grid_search": {"hyperparameters": {"training.learning_rate": [0.01, 0.0001]}},
    "random_search": {
        "n_trials": 2,
        "seed": 1,
        "search_space": {
            "training.learning_rate": {"type": "log_uniform", "low": 1e-4, "high": 1e-2}
        },
    },
    "model_comparison": {"model_names": ["resnet18", "resnet34"], "metric": "f1"},
}


def _classification_search_config(tmp_path: Path, block: str) -> dict[str, Any]:
    from visionforge.utils.selftest_data import build_classification_dataset

    base = build_classification_dataset(tmp_path / "dataset", per_class=2)
    return {
        "name": "cls",
        "task": "binary",
        "block": block,
        "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
        "training": {"epochs": 1, "batch_size": 2, "seed": 3},
        "data": {
            "base_dir": str(base),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        },
        "output": {
            key: str(tmp_path / "original" / key.removesuffix("_dir"))
            for key in ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
        },
        block: _CLASSIFICATION_SEARCHES[block],
        "device": {"kind": "cpu"},
    }


@pytest.mark.parametrize("block", list(_CLASSIFICATION_SEARCHES))
def test_a_classification_search_reproduces_its_winner_on_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    block: str,
) -> None:
    """A two-trial, 1-epoch classification search, bundled, its winner re-trained."""
    from visionforge.core.trial_name import trial_name

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = tmp_path / "cls.yaml"
    path.write_text(
        yaml.safe_dump(_classification_search_config(tmp_path, block)),
        encoding="utf-8",
    )
    assert _invoke(monkeypatch, ["run", str(path)]) == 0
    (group_dir,) = (tmp_path / "original" / "models" / "cls_sweep").iterdir()
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))["group"]
    assert len(group["children"]) == 2
    winner = next(
        c for c in group["children"] if c["trial_index"] == group["best_index"]
    )
    originals = {
        Path(c["run_dir"]): (Path(c["run_dir"]) / "run.json").read_bytes()
        for c in group["children"]
    }
    bundle = export_experiment_bundle(group_dir, tmp_path / "cls.zip")
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    models = block == "model_comparison"
    assert (report["kind"], report["seed"], report["split"]) == (
        "sweep",
        3,
        "test" if models else "validation",
    )
    assert report["ranked_by"] == ("f1" if models else "best_val_loss")
    assert report["verdict"] == "no_interval"
    assert (report["trial_index"], report["overrides"]) == (
        winner["trial_index"],
        winner["overrides"],
    )
    run_dir = Path(report["run_dir"])
    name = trial_name("cls", winner["overrides"])
    assert run_dir.is_relative_to(out / "models" / f"{name}_repro")
    new = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert new["config"]["block"] == "classification"
    rows = {r["name"]: r for r in report["metrics"]}
    assert set(rows) == set(winner["metrics"])
    assert set(rows) >= (
        {"accuracy", "f1"} if models else {"best_val_loss", "test_accuracy", "test_f1"}
    )
    for row in rows.values():
        assert row["inside"] is None
        # Same code, seed and CPU: the winner's recorded numbers come back.
        assert row["recorded"] is not None
        assert row["delta"] == pytest.approx(0.0, abs=1e-6)
    assert set(report["evaluation_metrics"]) >= {"accuracy", "f1"}
    for run, raw in originals.items():
        assert (run / "run.json").read_bytes() == raw


def test_a_classification_search_that_contradicts_its_mode_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    record = _sweep_record(tmp_path)
    record["config"] = {
        **_classification_search_config(tmp_path, "random_search"),
        "data": {"base_dir": str(tmp_path / "data")},
    }
    bundle = _record_bundle(tmp_path, record)
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "inconsistent")


def test_a_classification_trials_own_run_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    config = _classification_search_config(tmp_path, "grid_search")
    bundle = _record_bundle(tmp_path, {"config": config, "metrics": {}})
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "classification 'grid_search' run")


def _kfold_record(tmp_path: Path) -> dict[str, Any]:
    """Five folds, r2 mean 0.80 and std sqrt(2.5e-4); interval 0.80 ± 0.0416467."""
    values = [0.78, 0.79, 0.80, 0.81, 0.82]
    return {
        "config": _config(tmp_path),
        "metrics": {"val_r2": 0.8, "total_epochs": 5},
        "block": "kfold",
        "group": {
            "kind": "kfold",
            "n_folds": 5,
            "select_on": "best",
            "shuffle": True,
            "fold_seed": 42,
            "children": [
                {"fold": i, "status": "success", "metrics": {R2: v}}
                for i, v in enumerate(values)
            ],
            "aggregates": {
                R2: {"mean": 0.8, "std": 0.0158113883, "n": 5, "std_ddof": 1}
            },
        },
    }


def _fake_kfold(mean: float) -> Any:
    def run(task: str, config: dict[str, Any], split: Any) -> dict[str, Any]:
        return {
            "fold_results": [
                {"fold": i, "status": "success", "metrics": {R2: mean}}
                for i in range(split["n_folds"])
            ],
            "aggregate": {R2: {"mean": mean, "std": 0.0, "n": split["n_folds"]}},
        }

    return run


@pytest.mark.parametrize(
    ("mean", "code", "verdict"),
    [(0.8416, 0, "inside_interval"), (0.8417, 1, "outside_interval")],
)
def test_a_k_fold_is_judged_by_its_mean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mean: float,
    code: int,
    verdict: str,
) -> None:
    monkeypatch.setattr(cli, "reproduce_kfold", _fake_kfold(mean))
    bundle = _record_bundle(tmp_path, _kfold_record(tmp_path))
    exit_ = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert exit_ == code
    assert (report["kind"], report["seed"], report["verdict"]) == ("kfold", 3, verdict)
    assert report["provisional"] is True
    (row,) = report["metrics"]
    assert row["pi95"] == pytest.approx([0.7583533, 0.8416467], abs=1e-6)
    # This record, as one from before ADR-287, does not say its folds' sizes.
    assert row["test_train_ratio_source"] == "approximation"


def test_a_k_fold_written_before_its_folds_were_recorded_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "reproduce_kfold", _fake_kfold(0.8))
    record = _kfold_record(tmp_path)
    for field in ("select_on", "shuffle", "fold_seed"):
        del record["group"][field]
    bundle = _record_bundle(tmp_path, record)
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "(select_on, shuffle, fold_seed)")
    assert not (tmp_path / "out" / "models").exists()


def test_a_k_fold_of_a_task_without_one_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    record = _kfold_record(tmp_path)
    record["config"]["task"] = "anomaly"
    bundle = _record_bundle(tmp_path, record)
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "anomaly")


def test_a_k_fold_reproduces_on_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 2-fold, 1-epoch regression K-fold, bundled, re-run on the same folds."""
    from visionforge.utils.selftest_data import build_regression_dataset

    base = build_regression_dataset(tmp_path / "dataset", rows=8)
    config = _config(tmp_path, name="kf")
    config["data"].update(
        {
            "base_dir": str(base),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        }
    )
    config["output"] = {
        key: str(tmp_path / "original" / key.removesuffix("_dir"))
        for key in ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
    }
    strategy = {"kind": "cv", "n_folds": 2, "fold_seed": 5}
    envelope = tmp_path / "run.yaml"
    envelope.write_text(
        yaml.safe_dump({"strategy": strategy, "config": config}), encoding="utf-8"
    )
    assert _invoke(monkeypatch, ["run", str(envelope)]) == 0
    (group_dir,) = (tmp_path / "original" / "models" / "kf_cv").iterdir()
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))["group"]
    assert (group["select_on"], group["shuffle"], group["fold_seed"]) == (
        "best",
        True,
        5,
    )
    originals = {
        Path(c["run_dir"]): (Path(c["run_dir"]) / "run.json").read_bytes()
        for c in group["children"]
    }
    bundle = export_experiment_bundle(group_dir, tmp_path / "kf.zip")
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert (report["kind"], report["seed"], report["n_folds"]) == ("kfold", 3, 2)
    assert (report["shuffle"], report["fold_seed"], report["select_on"]) == (
        True,
        5,
        "best",
    )
    assert report["verdict"] == "inside_interval"
    assert report["provisional"] is True
    rows = {r["name"]: r for r in report["metrics"]}
    assert set(rows) >= {"r2", "mae", "rmse"}
    for row in rows.values():
        # Two halves of eight samples: n_te/n_tr = 4/4, read from the record.
        assert row["test_train_ratio"] == pytest.approx(1.0)
        assert row["test_train_ratio_source"] == "fold_sizes"
        assert row["pi95"] is not None
        # Same folds, code, seed and CPU: the K-fold's means come back.
        assert row["delta"] == pytest.approx(0.0, abs=1e-6)
    assert [f["fold"] for f in report["folds"]] == [0, 1]
    for fold in report["folds"]:
        assert Path(fold["run_dir"]).is_relative_to(out / "models")
        for metric in fold["metrics"]:
            assert metric["delta"] == pytest.approx(0.0, abs=1e-6)
    assert Path(report["report_dir"]).is_relative_to(out / "reports")
    assert report["environment_diff"]["torch"]["same"] is True
    for path, raw in originals.items():
        assert (path / "run.json").read_bytes() == raw


def test_a_classification_k_fold_reproduces_on_cpu_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 2-fold, 1-epoch stratified classification K-fold, re-run on its folds."""
    from PIL import Image

    pool = tmp_path / "dataset" / "train"
    for cls, fill in (("class_a", 0), ("class_b", 200)):
        (pool / cls).mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (32, 32), (fill + i, fill, fill)).save(
                pool / cls / f"img{i}.png"
            )
    config = {
        "name": "clskf",
        "task": "binary",
        "block": "cross_validation",
        "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
        "training": {"epochs": 1, "batch_size": 2, "seed": 3},
        "data": {
            "base_dir": str(tmp_path / "dataset"),
            "train_dir": "train",
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        },
        "output": {
            key: str(tmp_path / "original" / key.removesuffix("_dir"))
            for key in ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
        },
        "cross_validation": {"n_folds": 2, "stratified": True, "fold_seed": 5},
        "device": {"kind": "cpu"},
    }
    path = tmp_path / "cls.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert _invoke(monkeypatch, ["run", str(path)]) == 0
    (group_dir,) = (tmp_path / "original" / "models" / "clskf_cv").iterdir()
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))["group"]
    assert (group["select_on"], group["shuffle"], group["fold_seed"]) == (
        "best",
        True,
        5,
    )
    originals = {
        Path(c["run_dir"]): (Path(c["run_dir"]) / "run.json").read_bytes()
        for c in group["children"]
    }
    bundle = export_experiment_bundle(group_dir, tmp_path / "clskf.zip")
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert (report["kind"], report["seed"], report["n_folds"]) == ("kfold", 3, 2)
    assert (report["shuffle"], report["fold_seed"], report["select_on"]) == (
        True,
        5,
        "best",
    )
    assert report["verdict"] == "inside_interval"
    assert report["provisional"] is True
    rows = {r["name"]: r for r in report["metrics"]}
    assert set(rows) == {"accuracy", "f1"}
    assert rows["accuracy"]["pi95"] is not None
    for row in rows.values():
        # Two halves of eight samples: n_te/n_tr = 4/4, read from the record.
        assert row["test_train_ratio"] == pytest.approx(1.0)
        assert row["test_train_ratio_source"] == "fold_sizes"
        # Same folds, code, seed and CPU: the K-fold's means come back.
        assert row["delta"] == pytest.approx(0.0, abs=1e-6)
    assert [f["fold"] for f in report["folds"]] == [0, 1]
    for fold in report["folds"]:
        assert Path(fold["run_dir"]).is_relative_to(out / "models")
        for metric in fold["metrics"]:
            assert metric["delta"] == pytest.approx(0.0, abs=1e-6)
    assert Path(report["report_dir"]).is_relative_to(out / "reports")
    for run_dir, raw in originals.items():
        assert (run_dir / "run.json").read_bytes() == raw


@pytest.fixture
def task_registry() -> Iterator[None]:
    from visionforge.tasks import clear_task_registry

    clear_task_registry()
    yield
    clear_task_registry()


def test_a_custom_task_missing_from_user_tasks_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    task_registry: None,
) -> None:
    config = {
        "name": "mine",
        "data": {"base_dir": str(tmp_path)},
        "training": {"epochs": 1, "seed": 3},
    }
    record = {"task": "custom:mine", "config": config, "metrics": {"mae": 0.5}}
    bundle = _record_bundle(tmp_path, record)
    monkeypatch.chdir(tmp_path)  # no user_tasks/ here
    code = _invoke(monkeypatch, ["reproduce", str(bundle), *_out(tmp_path)])
    _assert_exit_2(capsys, code, "'mine'")
    assert not (tmp_path / "out" / "models").exists()


def _custom_task_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """Two seeds of the scaffold's task, bundled: the bundle, the task file, the group."""
    from visionforge.core.replicates import run_replicates
    from visionforge.core.run_groups import replicates_report, write_run_group
    from visionforge.tasks import clear_task_registry, get_task
    from visionforge.tasks.runner import CustomTaskRunner
    from visionforge.tasks.scaffold import scaffold_task

    monkeypatch.chdir(tmp_path)
    task_file = scaffold_task("repro_task")  # ./user_tasks/repro_task.py
    runner = CustomTaskRunner(get_task("repro_task"))
    models = tmp_path / "original" / "models"
    config = runner.config_type.model_validate(
        {
            "name": "mine",
            "data": {"base_dir": str(tmp_path)},
            "training": {"epochs": 1, "batch_size": 16},
            "output": {"models_dir": str(models)},
            "device": {"kind": "cpu"},
            "n_samples": 32,
        }
    ).model_dump(mode="json")
    trials = run_replicates(runner, config, [0, 1], "mae")
    group_dir = write_run_group(
        kind="replicates",
        group_id="g-repro",
        name="mine",
        config=config,
        report=replicates_report(trials, [0, 1], "mae"),
        report_json=None,
        models_dir=models,
    )
    bundle = export_experiment_bundle(group_dir, tmp_path / "custom.zip")
    clear_task_registry()  # the reproduction finds the task on its own
    return bundle, task_file, group_dir


def test_a_custom_task_replicate_set_reproduces_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    task_registry: None,
) -> None:
    """The bundle's task is re-trained from the local user_tasks/ and hashed alike."""
    bundle, task_file, group_dir = _custom_task_bundle(tmp_path, monkeypatch)
    capsys.readouterr()

    out = tmp_path / "repro"
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])

    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert code == 0, report
    assert (report["kind"], report["seed"]) == ("replicates", 0)
    assert report["verdict"] == "inside_interval"
    # The custom engine names a run folder ``<name>_<timestamp>``.
    run_dir = Path(report["run_dir"])
    assert run_dir.parent == out / "models"
    assert run_dir.name.startswith("mine_s0_repro_")
    assert (run_dir / "run.json").is_file()
    row = next(m for m in report["metrics"] if m["name"] == "mae")
    assert row["pi95"] is not None
    assert row["inside"] is True
    # Same code, seed and CPU: the deterministic retraining gives the record back.
    assert row["delta"] == pytest.approx(0.0, abs=1e-6)
    assert task_file.name in captured.err
    assert "hash is compared" in captured.err
    # The retrained run hashes the same file the record was written from.
    entry = {
        "kind": "task",
        "name": "repro_task",
        "file": "user_tasks/repro_task.py",
        "sha256": file_sha256(task_file),
    }
    assert report["user_code"]["status"] == "same"
    (row,) = report["user_code"]["files"]
    assert row == {
        "kind": "task",
        "name": "repro_task",
        "file": "user_tasks/repro_task.py",
        "recorded": [entry["sha256"]],
        "current": [entry["sha256"]],
        "same": True,
    }
    for run_json in (group_dir / "run.json", run_dir / "run.json"):
        written = json.loads(run_json.read_text(encoding="utf-8"))
        assert written["user_code"] == {"hash": "sha256-lf", "files": [entry]}


def test_an_output_that_is_a_file_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake: FakeRunner,
) -> None:
    bundle = _record_bundle(
        tmp_path, {"config": _config(tmp_path), "metrics": {"test_r2": 0.75}}
    )
    out = tmp_path / "out.txt"
    out.write_text("x", encoding="utf-8")
    code = _invoke(monkeypatch, ["reproduce", str(bundle), "--output", str(out)])
    _assert_exit_2(capsys, code, "is a file, not a folder")


def test_a_custom_task_edited_since_training_is_reported_and_judged_as_before(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    task_registry: None,
) -> None:
    """A comment added to the task file shows as a hash difference, nothing else."""
    bundle, task_file, _ = _custom_task_bundle(tmp_path, monkeypatch)
    capsys.readouterr()
    base = _invoke(
        monkeypatch, ["reproduce", str(bundle), "--output", str(tmp_path / "a")]
    )
    same = json.loads(capsys.readouterr().out)

    task_file.write_text(
        task_file.read_text(encoding="utf-8") + "\n# edited after training\n",
        encoding="utf-8",
    )
    code = _invoke(
        monkeypatch, ["reproduce", str(bundle), "--output", str(tmp_path / "b")]
    )
    captured = capsys.readouterr()
    other = json.loads(captured.out)

    assert (base, code) == (0, 0)
    assert same["user_code"]["status"] == "same"
    assert other["user_code"]["status"] == "different"
    (row,) = other["user_code"]["files"]
    assert row["same"] is False
    assert row["recorded"] != row["current"]
    assert other["verdict"] == same["verdict"] == "inside_interval"
    assert "differs from the code that trained the record" in captured.err
