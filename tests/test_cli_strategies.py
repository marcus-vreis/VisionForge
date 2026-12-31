"""``visionforge run`` with a strategy envelope (ADR-184, issue #199).

The orchestrators run for real over a fake runner that trains nothing, so the
tests check the dispatch and what lands on disk without paying for training;
one test trains a tiny regression model on CPU end to end.
"""

from __future__ import annotations

import contextvars
import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from loguru import logger

import visionforge.__main__ as main_mod
import visionforge.cli_strategies as cli
from visionforge.core.task_runner import RunResult
from visionforge.utils.messages import message, using_lang
from visionforge.utils.regression_config import RegressionConfig

R2 = "r2"
LEARNING_RATE = "training.learning_rate"
OUTPUT_MODELS_DIR = "output.models_dir"


class FakeRunner:
    """Trains nothing; its metric depends on the seed and the learning rate."""

    config_type = RegressionConfig

    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def run(self, cfg: Any) -> RunResult:
        seed = int(cfg.training.seed)
        lr = float(cfg.training.learning_rate)
        self.calls.append((seed, lr))
        value = 0.5 + 0.01 * seed + lr
        return RunResult(
            metrics={R2: value},
            selection_metrics={R2: value},
            status="success",
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


def _task_config(tmp_path: Path, name: str = "reg") -> dict[str, Any]:
    (tmp_path / "data").mkdir(exist_ok=True)
    return {
        "name": name,
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {"base_dir": str(tmp_path / "data"), "target_columns": ["target"]},
        "training": {"epochs": 1, "batch_size": 4, "learning_rate": 0.001, "seed": 0},
        "output": {
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
            "graphics_dir": str(tmp_path / "graphics"),
            "logs_dir": str(tmp_path / "logs"),
        },
        "device": {"kind": "cpu"},
    }


MAP = "map50_95"


def _detection_config(tmp_path: Path, name: str = "det") -> dict[str, Any]:
    (tmp_path / "det_data").mkdir(exist_ok=True)
    return {
        "name": name,
        "task": "detection",
        "model": {"name": "yolo11n", "pretrained": False},
        "data": {"base_dir": str(tmp_path / "det_data")},
        "training": {"epochs": 1, "batch_size": 2},
        "output": {
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
            "graphics_dir": str(tmp_path / "graphics"),
            "logs_dir": str(tmp_path / "logs"),
        },
        "device": {"kind": "cpu"},
    }


def _write(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _run_main(monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["visionforge", "run", str(config_path)])
    # A copy of the context keeps the language the command binds from leaking.
    contextvars.copy_context().run(main_mod.main)


@pytest.fixture
def fake_runner(monkeypatch: pytest.MonkeyPatch) -> FakeRunner:
    runner = FakeRunner()
    monkeypatch.setattr(cli, "runner_for", lambda task: runner)
    return runner


def _group_json(models_dir: Path, folder: str) -> dict[str, Any]:
    paths = list((models_dir / folder).glob("*/run.json"))
    assert len(paths) == 1
    data: dict[str, Any] = json.loads(paths[0].read_text(encoding="utf-8"))
    return data


class TestReplicates:
    def test_seeds_run_through_run_replicates_and_the_group_is_written(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_runner: FakeRunner,
    ) -> None:
        import visionforge.core.replicates as replicates_mod

        real = replicates_mod.run_replicates
        seen: list[list[int]] = []

        def spy(runner: Any, config: dict[str, Any], seeds: list[int], *a: Any) -> Any:
            seen.append(list(seeds))
            return real(runner, config, seeds, *a)

        monkeypatch.setattr(replicates_mod, "run_replicates", spy)
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "replicates", "seeds": [0, 1]},
                "config": _task_config(tmp_path),
            },
        )

        _run_main(monkeypatch, path)

        assert seen == [[0, 1]]
        assert [seed for seed, _ in fake_runner.calls] == [0, 1]
        group = _group_json(tmp_path / "models", "reg_replicates")
        assert group["group"]["kind"] == "replicates"
        assert group["group"]["seeds"] == [0, 1]
        report_dir = Path(group["group"]["report_path"]).parent
        assert (report_dir / "replicates_table.tex").is_file()

    def test_the_report_carries_the_orchestrator_aggregate(
        self, tmp_path: Path, fake_runner: FakeRunner
    ) -> None:
        report = cli.run_strategy(
            {"kind": "replicates", "seeds": [3, 5], "metric": R2},
            _task_config(tmp_path),
        )
        assert report["seeds"] == [3, 5]
        assert report["headline"]["mean"] == pytest.approx(0.5 + 0.04 + 0.001)

    def test_seeds_default_to_consecutive_from_the_config_seed(
        self, tmp_path: Path, fake_runner: FakeRunner
    ) -> None:
        config = _task_config(tmp_path)
        config["training"]["seed"] = 7
        cli.run_strategy({"kind": "replicates", "n_replicates": 3}, config)
        assert [seed for seed, _ in fake_runner.calls] == [7, 8, 9]

    def test_duplicate_seeds_are_refused_before_training(
        self, tmp_path: Path, fake_runner: FakeRunner
    ) -> None:
        strategy = {"kind": "replicates", "seeds": [1, 1]}
        config = _task_config(tmp_path)
        with pytest.raises(ValueError, match="seeds"):
            cli.run_strategy(strategy, config)
        assert fake_runner.calls == []


class TestReplicatedComparison:
    def test_both_variants_train_on_the_same_seeds(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_runner: FakeRunner,
    ) -> None:
        path = _write(
            tmp_path,
            {
                "strategy": {
                    "kind": "replicated_comparison",
                    "seeds": [0, 1, 2],
                    "variants": {
                        "baseline": {},
                        "high_lr": {LEARNING_RATE: 0.01},
                    },
                },
                "config": _task_config(tmp_path),
            },
        )

        _run_main(monkeypatch, path)

        by_lr: dict[float, list[int]] = {}
        for seed, lr in fake_runner.calls:
            by_lr.setdefault(lr, []).append(seed)
        assert by_lr == {0.001: [0, 1, 2], 0.01: [0, 1, 2]}
        group = _group_json(tmp_path / "models", "reg_comparison")
        assert group["group"]["kind"] == "replicated_comparison"
        report_dir = Path(group["group"]["report_path"]).parent
        assert (report_dir / "comparison_table.tex").is_file()

    def test_an_unknown_override_path_fails_before_training(
        self, tmp_path: Path, fake_runner: FakeRunner
    ) -> None:
        strategy = {
            "kind": "replicated_comparison",
            "seeds": [0, 1],
            "variants": {"a": {}, "b": {"training.no_such_field": 1}},
        }
        config = _task_config(tmp_path)
        with pytest.raises(ValueError, match="no_such_field"):
            cli.run_strategy(strategy, config)
        assert fake_runner.calls == []

    def test_duplicate_seeds_are_refused(
        self, tmp_path: Path, fake_runner: FakeRunner
    ) -> None:
        strategy = {
            "kind": "replicated_comparison",
            "seeds": [2, 2],
            "variants": {"a": {}, "b": {LEARNING_RATE: 0.01}},
        }
        config = _task_config(tmp_path)
        with pytest.raises(ValueError, match="seeds"):
            cli.run_strategy(strategy, config)

    def test_a_variant_moving_the_output_folders_exits_with_status_2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_runner: FakeRunner,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = _write(
            tmp_path,
            {
                "strategy": {
                    "kind": "replicated_comparison",
                    "seeds": [0, 1],
                    "variants": {"a": {}, "b": {OUTPUT_MODELS_DIR: "elsewhere"}},
                },
                "config": _task_config(tmp_path),
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2
        err = capsys.readouterr().err
        assert OUTPUT_MODELS_DIR in err
        assert "comparison" in err or "comparação" in err
        assert fake_runner.calls == []


class TestSweep:
    def test_a_standalone_sweep_calls_run_sweep(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_runner: FakeRunner,
    ) -> None:
        import visionforge.core.sweep as sweep_mod

        real = sweep_mod.run_sweep
        spaces: list[dict[str, Any]] = []

        def spy(
            runner: Any, config: dict[str, Any], space: dict[str, Any], **kw: Any
        ) -> Any:
            spaces.append(space)
            return real(runner, config, space, **kw)

        monkeypatch.setattr(sweep_mod, "run_sweep", spy)
        space = {LEARNING_RATE: [0.001, 0.01]}
        report = cli.run_strategy(
            {"kind": "sweep", "search_space": space}, _task_config(tmp_path)
        )

        assert spaces == [space]
        assert report["best_trial"]["overrides"] == {LEARNING_RATE: 0.01}
        assert report["planned_trials"] == 2
        group = _group_json(tmp_path / "models", "reg_sweep")
        assert group["group"]["kind"] == "sweep"

    @pytest.mark.parametrize("mode", ["random", "optuna"])
    def test_a_yaml_bound_written_1e_5_is_a_number(
        self, tmp_path: Path, fake_runner: FakeRunner, mode: str
    ) -> None:
        # PyYAML reads an exponent as a number only after a decimal point.
        strategy = yaml.safe_load(
            f"{{kind: sweep, mode: {mode}, n_trials: 3, search_space: "
            f"{{{LEARNING_RATE}: {{type: log_uniform, low: 1e-5, high: 1e-2}}}}}}"
        )
        assert strategy["search_space"][LEARNING_RATE]["low"] == "1e-5"

        cli.run_strategy(strategy, _task_config(tmp_path))

        rates = [rate for _, rate in fake_runner.calls]
        assert len(rates) == 3
        assert all(1e-5 <= rate <= 1e-2 for rate in rates)

    def test_classification_points_to_the_search_blocks(self, tmp_path: Path) -> None:
        config = {"name": "c", "task": "multiclass"}
        strategy = {"kind": "sweep", "search_space": {LEARNING_RATE: [0.1]}}
        with pytest.raises(ValueError, match="grid_search"):
            cli.run_strategy(strategy, config)

    def test_an_unknown_sweep_path_fails_before_training(
        self, tmp_path: Path, fake_runner: FakeRunner
    ) -> None:
        strategy = {"kind": "sweep", "search_space": {"training.nope": [1, 2]}}
        config = _task_config(tmp_path)
        with pytest.raises(ValueError, match="nope"):
            cli.run_strategy(strategy, config)
        assert fake_runner.calls == []

    def test_a_sweep_space_moving_the_output_folders_exits_with_status_2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_runner: FakeRunner,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = _write(
            tmp_path,
            {
                "strategy": {
                    "kind": "sweep",
                    "search_space": {OUTPUT_MODELS_DIR: ["a", "b"]},
                },
                "config": _task_config(tmp_path),
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2
        err = capsys.readouterr().err
        assert OUTPUT_MODELS_DIR in err
        assert "sweep" in err or "varredura" in err
        assert fake_runner.calls == []


class TestCrossValidation:
    def test_anomaly_fails_saying_why(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Anomaly K-fold is out, not missing (ADR-269): the message says why."""
        monkeypatch.setenv("VISIONFORGE_LANG", "en")
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "cv", "n_folds": 3},
                "config": {"name": "a", "task": "anomaly"},
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2
        err = capsys.readouterr().err
        assert "does not apply to anomaly detection (ADR-269)" in err
        assert "kind: replicates" in err

    def test_detection_calls_the_task_kfold_and_writes_the_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import visionforge.blocks.detection_cv as detection_cv
        from visionforge.blocks._cv_common import CrossValidationReport, FoldResult
        from visionforge.utils.detection_config import DetectionConfig

        calls: list[tuple[str, dict[str, Any]]] = []

        def fake_cv(config: DetectionConfig, **kwargs: Any) -> CrossValidationReport:
            calls.append((type(config).__name__, kwargs))
            folds = [
                FoldResult(i, "success", 6, 3, {MAP: 0.3 + 0.1 * i})
                for i in range(kwargs["n_folds"])
            ]
            return CrossValidationReport(
                n_folds=kwargs["n_folds"],
                metric=MAP,
                folds=folds,
                aggregate={MAP: {"mean": 0.4, "std": 0.1, "n": 3}},
                select_on=kwargs["select_on"],
            )

        monkeypatch.setattr(detection_cv, "run_detection_cross_validation", fake_cv)
        report = cli.run_strategy(
            {"kind": "cv", "n_folds": 3, "fold_seed": 5}, _detection_config(tmp_path)
        )

        assert calls == [
            (
                "DetectionConfig",
                {"n_folds": 3, "shuffle": True, "seed": 5, "select_on": "best"},
            )
        ]
        assert report["metric"] == MAP
        assert report["successful_folds"] == 3
        assert (Path(report["report_dir"]) / "cv_summary.json").is_file()
        group = _group_json(tmp_path / "models", "det_cv")
        assert group["group"]["kind"] == "kfold"
        assert group["config"]["task"] == "detection"

    @pytest.mark.parametrize(
        ("change", "options", "needle"),
        [
            ("data_yaml", {}, "data.data_yaml"),
            ("", {"select_on": "last"}, "patience"),
        ],
    )
    def test_detection_refuses_what_its_folds_cannot_run(
        self,
        change: str,
        options: dict[str, Any],
        needle: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A data_yaml config, or `last` under early stopping (ADR-242, ADR-270)."""
        import visionforge.blocks.detection_cv as detection_cv

        def never(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("a refused K-fold must not reach the folds")

        monkeypatch.setattr(detection_cv, "run_detection_cross_validation", never)
        monkeypatch.setenv("VISIONFORGE_LANG", "en")
        config = _detection_config(tmp_path)
        if change == "data_yaml":
            data_yaml = tmp_path / "data.yaml"
            data_yaml.write_text("train: images/train\n", encoding="utf-8")
            config["data"]["data_yaml"] = str(data_yaml)
        path = _write(
            tmp_path,
            {"strategy": {"kind": "cv", "n_folds": 2, **options}, "config": config},
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2
        assert needle in capsys.readouterr().err

    def test_regression_calls_the_task_kfold_and_writes_the_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import visionforge.blocks.regression_cv as regression_cv
        from visionforge.blocks._cv_common import CrossValidationReport, FoldResult

        calls: list[dict[str, Any]] = []

        def fake_cv(config: RegressionConfig, **kwargs: Any) -> CrossValidationReport:
            calls.append(kwargs)
            folds = [
                FoldResult(
                    fold=i,
                    status="success",
                    train_size=8,
                    val_size=4,
                    metrics={R2: 0.5 + i},
                )
                for i in range(kwargs["n_folds"])
            ]
            aggregate: dict[str, dict[str, float | int | None]] = {
                R2: {"mean": 1.0, "std": 0.5, "n": 3}
            }
            return CrossValidationReport(
                n_folds=kwargs["n_folds"],
                metric=R2,
                folds=folds,
                aggregate=aggregate,
                select_on=kwargs["select_on"],
            )

        monkeypatch.setattr(regression_cv, "run_regression_cross_validation", fake_cv)
        report = cli.run_strategy(
            {"kind": "cv", "n_folds": 3, "fold_seed": 11}, _task_config(tmp_path)
        )

        assert calls == [
            {"n_folds": 3, "shuffle": True, "seed": 11, "select_on": "best"}
        ]
        assert report["successful_folds"] == 3
        assert report["select_on"] == "best"
        group = _group_json(tmp_path / "models", "reg_cv")
        assert group["group"]["kind"] == "kfold"

    def test_select_on_last_reaches_the_runner_and_the_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import visionforge.blocks.regression_cv as regression_cv
        from visionforge.blocks._cv_common import CrossValidationReport, FoldResult

        calls: list[dict[str, Any]] = []

        def fake_cv(config: RegressionConfig, **kwargs: Any) -> CrossValidationReport:
            calls.append(kwargs)
            folds = [
                FoldResult(
                    fold=i,
                    status="success",
                    train_size=8,
                    val_size=4,
                    metrics={R2: 0.5},
                    select_on=kwargs["select_on"],
                    selected_epoch=7,
                )
                for i in range(kwargs["n_folds"])
            ]
            return CrossValidationReport(
                n_folds=kwargs["n_folds"],
                metric=R2,
                folds=folds,
                aggregate={R2: {"mean": 0.5, "std": 0.0, "n": 2}},
                select_on=kwargs["select_on"],
            )

        monkeypatch.setattr(regression_cv, "run_regression_cross_validation", fake_cv)
        report = cli.run_strategy(
            {"kind": "cv", "n_folds": 2, "select_on": "last"}, _task_config(tmp_path)
        )

        assert calls[0]["select_on"] == "last"
        assert report["select_on"] == "last"
        assert [f["selected_epoch"] for f in report["fold_results"]] == [7, 7]
        assert {f["select_on"] for f in report["fold_results"]} == {"last"}

    def test_an_unknown_select_on_is_refused(self, tmp_path: Path) -> None:
        config = _task_config(tmp_path)
        with pytest.raises(ValueError, match="select_on"):
            cli.run_strategy(
                {"kind": "cv", "n_folds": 2, "select_on": "middle"}, config
            )


ARCHITECTURES = ["resnet18", "resnet34", "resnet50"]


class ArchRunner:
    """Trains nothing; each architecture has its own r2 and rmse."""

    config_type = RegressionConfig
    SCORES = {"resnet18": 0.6, "resnet34": 0.8, "resnet50": 0.7}

    def __init__(self) -> None:
        self.calls: list[str] = []

    def run(self, cfg: Any) -> RunResult:
        name = str(cfg.model.name)
        self.calls.append(name)
        r2 = self.SCORES[name]
        return RunResult(
            metrics={R2: r2, "rmse": 1.0 - r2},
            selection_metrics={R2: r2},
            status="success",
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


@pytest.fixture
def arch_runner(monkeypatch: pytest.MonkeyPatch) -> ArchRunner:
    runner = ArchRunner()
    monkeypatch.setattr(cli, "runner_for", lambda task: runner)
    return runner


class TestModelComparison:
    """The single-seed comparison of ADR-044, the GUI's `/api/<task>/compare`."""

    def test_each_architecture_trains_once_and_the_ranking_is_written(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        arch_runner: ArchRunner,
    ) -> None:
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "model_comparison", "model_names": ARCHITECTURES},
                "config": _task_config(tmp_path),
            },
        )

        _run_main(monkeypatch, path)

        assert arch_runner.calls == ARCHITECTURES
        group = _group_json(tmp_path / "models", "reg_sweep")
        assert group["group"]["kind"] == "sweep"
        assert group["group"]["mode"] == "models"
        report_dir = Path(group["group"]["report_path"]).parent
        assert (report_dir / "comparison_summary.json").is_file()
        with (report_dir / "comparison_ranking.csv").open(encoding="utf-8") as f:
            ranked = [row["model_arch"] for row in csv.DictReader(f)]
        assert ranked == ["resnet34", "resnet50", "resnet18"]
        tex = (report_dir / "comparison_table.tex").read_text(encoding="utf-8")
        assert r"\label{tab:model_comparison}" in tex
        assert "1 & resnet34 & 0.8000" in tex
        summary = json.loads(
            (report_dir / "comparison_summary.json").read_text(encoding="utf-8")
        )
        assert summary["planned_trials"] == len(ARCHITECTURES)

    def test_the_report_is_the_one_the_gui_route_writes(
        self, tmp_path: Path, arch_runner: ArchRunner
    ) -> None:
        import asyncio

        import visionforge.gui.api.execution as execution_mod
        import visionforge.gui.api.strategies as strategies_mod
        from tests.gui.conftest import job_run, release_queue, start_job
        from visionforge.core.cancellation import CancellationToken

        config = _task_config(tmp_path)
        cli_report = cli.run_strategy(
            {"kind": "model_comparison", "model_names": ARCHITECTURES}, config
        )
        start_job(execution_mod, "gui", cancel_token=CancellationToken())
        try:
            asyncio.run(
                strategies_mod._execute_comparison(
                    ArchRunner(),
                    config,
                    ARCHITECTURES,
                    R2,
                    "gui",
                    models_dir=tmp_path / "models",
                )
            )
            gui_report = dict(job_run(execution_mod, "gui")["report"])
        finally:
            release_queue(execution_mod)

        def without_path(report: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in report.items() if k != "report_dir"}

        assert json.loads(json.dumps(without_path(cli_report))) == json.loads(
            json.dumps(without_path(gui_report))
        )
        assert cli_report["stopped"] is False
        assert cli_report["metric_direction"] == "higher"

    def test_the_table_follows_the_language_of_the_run_like_the_gui(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        arch_runner: ArchRunner,
    ) -> None:
        """The `.tex` is worded by ``VISIONFORGE_LANG`` on the CLI and by the page's language in the GUI (ADR-116).

        With the same language bound, the two routes write the same file byte for
        byte; across languages only the words change, never the numbers, the
        columns or the order.
        """
        import asyncio

        import visionforge.gui.api.execution as execution_mod
        import visionforge.gui.api.strategies as strategies_mod
        from tests.gui.conftest import job_run, release_queue, start_job
        from visionforge.core.cancellation import CancellationToken
        from visionforge.utils.messages import using_lang

        def cli_tex(lang: str | None) -> str:
            def run() -> str:
                if lang is None:
                    monkeypatch.delenv("VISIONFORGE_LANG", raising=False)
                else:
                    monkeypatch.setenv("VISIONFORGE_LANG", lang)
                main_mod._bind_language_from_env()
                report = cli.run_strategy(
                    {"kind": "model_comparison", "model_names": ARCHITECTURES},
                    _task_config(tmp_path),
                )
                return (Path(report["report_dir"]) / "comparison_table.tex").read_text(
                    encoding="utf-8"
                )

            return contextvars.copy_context().run(run)

        def gui_tex(lang: str) -> str:
            start_job(execution_mod, "gui", cancel_token=CancellationToken())
            try:
                with using_lang(lang):  # type: ignore[arg-type]
                    asyncio.run(
                        strategies_mod._execute_comparison(
                            ArchRunner(),
                            _task_config(tmp_path),
                            ARCHITECTURES,
                            R2,
                            "gui",
                            models_dir=tmp_path / "models",
                        )
                    )
                report = dict(job_run(execution_mod, "gui")["report"])
            finally:
                release_queue(execution_mod)
            return (Path(report["report_dir"]) / "comparison_table.tex").read_text(
                encoding="utf-8"
            )

        def body(tex: str) -> list[str]:
            """The data rows: numbers and order, which no language touches."""
            return [
                line
                for line in tex.splitlines()
                if line.lstrip()[:2] in ("1 ", "2 ", "3 ")
            ]

        cli_pt, gui_pt = cli_tex("pt"), gui_tex("pt")
        cli_en, gui_en = cli_tex("en"), gui_tex("en")
        assert cli_pt == gui_pt
        assert cli_en == gui_en
        assert cli_pt != cli_en
        assert body(cli_pt) == body(cli_en)
        assert len(body(cli_pt)) == len(ARCHITECTURES)
        # Nobody chose a language: an artifact is English (ADR-116).
        assert cli_tex(None) == cli_en

    def test_a_lower_is_better_metric_ranks_ascending(
        self, tmp_path: Path, arch_runner: ArchRunner
    ) -> None:
        report = cli.run_strategy(
            {
                "kind": "model_comparison",
                "model_names": ARCHITECTURES,
                "metric": "rmse",
            },
            _task_config(tmp_path),
        )
        assert report["metric"] == "rmse"
        assert report["metric_direction"] == "lower"
        assert [t["model_arch"] for t in report["trials"]] == [
            "resnet34",
            "resnet50",
            "resnet18",
        ]

    def test_a_single_architecture_exits_with_status_2_before_training(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        arch_runner: ArchRunner,
    ) -> None:
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "model_comparison", "model_names": ["resnet18"]},
                "config": _task_config(tmp_path),
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2
        assert arch_runner.calls == []

    def test_an_invalid_base_config_fails_before_training(
        self, tmp_path: Path, arch_runner: ArchRunner
    ) -> None:
        config = _task_config(tmp_path)
        config["training"]["epochs"] = 0
        with pytest.raises(ValueError, match="epochs"):
            cli.run_strategy(
                {"kind": "model_comparison", "model_names": ARCHITECTURES}, config
            )
        assert arch_runner.calls == []

    def test_every_architecture_failing_exits_with_status_1(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        arch_runner: ArchRunner,
    ) -> None:
        def failing(cfg: Any) -> RunResult:
            return RunResult(status="failed", error="boom")

        monkeypatch.setattr(arch_runner, "run", failing)
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "model_comparison", "model_names": ARCHITECTURES},
                "config": _task_config(tmp_path),
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 1

    def test_classification_points_to_the_model_comparison_block(
        self, tmp_path: Path
    ) -> None:
        strategy = {"kind": "model_comparison", "model_names": ARCHITECTURES[:2]}
        with using_lang("en"), pytest.raises(ValueError) as exc_info:
            cli.run_strategy(strategy, {"name": "c", "task": "binary"})
        assert str(exc_info.value) == message(
            "en", "cli.model_comparison_classification"
        )


class TestEnvelope:
    def test_a_yaml_without_strategy_takes_the_current_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran: list[str] = []

        class Block:
            def run(self) -> None:
                ran.append("run")

            def report(self) -> dict[str, Any]:
                return {}

        class Config:
            name = "plain"
            task = "regression"

        def fake_build(path: Path) -> tuple[Any, Any]:
            ran.append("build")
            return Config(), Block()

        def no_strategy(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("a plain config must not reach run_strategy")

        monkeypatch.setattr(main_mod, "build_task_block", fake_build)
        monkeypatch.setattr(cli, "run_strategy", no_strategy)
        path = _write(tmp_path, _task_config(tmp_path))

        _run_main(monkeypatch, path)

        assert ran == ["build", "run"]
        assert cli.read_envelope(path) is None

    @pytest.mark.parametrize(
        "raw",
        [
            {"strategy": {"kind": "replicates"}},
            {"strategy": ["replicates"], "config": {}},
            {"strategy": {"kind": "replicates"}, "config": {}, "name": "x"},
        ],
    )
    def test_a_malformed_envelope_is_refused(
        self, tmp_path: Path, raw: dict[str, Any]
    ) -> None:
        path = _write(tmp_path, raw)
        with using_lang("en"), pytest.raises(ValueError) as exc_info:
            cli.read_envelope(path)
        assert str(exc_info.value) == message("en", "cli.strategy_shape")

    def test_an_unknown_kind_names_the_known_ones(self, tmp_path: Path) -> None:
        path = _write(tmp_path, {"strategy": {"kind": "bagging"}, "config": {}})
        with using_lang("en"), pytest.raises(ValueError) as exc_info:
            cli.read_envelope(path)
        text = str(exc_info.value)
        assert "'bagging'" in text
        assert "replicates, replicated_comparison, sweep, cv, model_comparison" in text

    def test_an_invalid_option_exits_with_status_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "replicates", "seeds": [0]},
                "config": _task_config(tmp_path),
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2

    def test_a_job_with_no_result_exits_with_status_1(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_runner: FakeRunner,
    ) -> None:
        def failing(cfg: Any) -> RunResult:
            return RunResult(status="failed", error="boom")

        monkeypatch.setattr(fake_runner, "run", failing)
        path = _write(
            tmp_path,
            {
                "strategy": {"kind": "replicates", "seeds": [0, 1]},
                "config": _task_config(tmp_path),
            },
        )
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 1


class TestRunnerFor:
    @pytest.mark.parametrize(
        ("task", "runner_name"),
        [
            ("binary", "ClassificationRunner"),
            ("multiclass", "ClassificationRunner"),
            ("detection", "DetectionRunner"),
            ("regression", "RegressionRunner"),
            ("segmentation", "SegmentationRunner"),
            ("anomaly", "AnomalyRunner"),
        ],
    )
    def test_each_task_gets_the_runner_the_gui_uses(
        self, task: str, runner_name: str
    ) -> None:
        assert type(cli.runner_for(task)).__name__ == runner_name

    def test_an_unknown_task_is_refused(self) -> None:
        with using_lang("en"), pytest.raises(ValueError, match="'pose'"):
            cli.runner_for("pose")


def test_help_documents_every_strategy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["visionforge", "run", "--help"])
    ctx = contextvars.copy_context()
    with pytest.raises(SystemExit):
        ctx.run(main_mod.main)
    out = capsys.readouterr().out
    for kind in cli.STRATEGY_KINDS:
        assert f"  {kind} " in out


def test_replicates_train_a_real_model_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two seeds of a 1-epoch regression on 32 px images, on CPU, nothing faked."""
    from visionforge.utils.selftest_data import build_regression_dataset

    base = build_regression_dataset(tmp_path / "data", rows=8)
    config = _task_config(tmp_path, name="e2e")
    config["data"].update(
        {
            "base_dir": str(base),
            "num_workers": 0,
            "pin_memory": False,
            "transforms": {"image_size": 32},
        }
    )
    path = _write(
        tmp_path,
        {"strategy": {"kind": "replicates", "seeds": [0, 1]}, "config": config},
    )

    _run_main(monkeypatch, path)

    group = _group_json(tmp_path / "models", "e2e_replicates")
    assert group["group"]["seeds_finished"] == [0, 1]
    children = sorted(c["run_id"] for c in group["group"]["children"])
    assert len(children) == 2
    report_dir = Path(group["group"]["report_path"]).parent
    summary = json.loads(
        (report_dir / "replicates_summary.json").read_text(encoding="utf-8")
    )
    assert summary["successful_replicates"] == 2
    assert summary["headline"]["n"] == 2
    assert (report_dir / "replicates_table.tex").is_file()


def _classification_config(tmp_path: Path) -> dict[str, Any]:
    """A two-class dataset of 32x32 images and a CPU config over it."""
    from PIL import Image

    base = tmp_path / "ds"
    for split in ("train", "val", "test"):
        for shade, name in enumerate(("a", "b")):
            folder = base / split / name
            folder.mkdir(parents=True)
            for i in range(4):
                color = (80 * shade + i, 90, 200 - 60 * shade)
                Image.new("RGB", (32, 32), color).save(folder / f"{i}.png")
    return {
        "name": "exp",
        "task": "multiclass",
        "model": {"name": "resnet18", "num_classes": 2, "pretrained": False},
        "training": {"epochs": 1, "batch_size": 4},
        "data": {
            "base_dir": str(base),
            "num_workers": 0,
            "transforms": {"image_size": 32},
        },
        "device": {"kind": "cpu"},
        "output": {
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
            "graphics_dir": str(tmp_path / "graphics"),
            "logs_dir": str(tmp_path / "logs"),
        },
    }


class TestTransferLearningUnderAStrategy:
    """The seeds of a classification job train the block their config names (ADR-056)."""

    def test_every_seed_of_a_paired_comparison_freezes_what_its_variant_says(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torch

        from visionforge.core.trainer import seed_before_building
        from visionforge.models.factory import ModelFactory
        from visionforge.utils.config import ExperimentConfig

        monkeypatch.chdir(tmp_path)
        config = {
            **_classification_config(tmp_path),
            "block": "transfer_learning",
            "transfer_learning": {"mode": "fine_tuning"},
        }
        variants = {
            "plain": {"block": "classification"},
            "tuned": {},
            "frozen": {"transfer_learning.mode": "feature_extraction"},
        }

        report = cli.run_strategy(
            {"kind": "replicated_comparison", "seeds": [0, 1], "variants": variants},
            config,
        )

        done = {label: v["successful"] for label, v in report["variants"].items()}
        assert done == {"plain": 2, "tuned": 2, "frozen": 2}
        records = {}
        for path in (tmp_path / "models").rglob("run.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if "group" not in record:
                records[record["config"]["name"]] = record
        for seed in (0, 1):
            trained = ExperimentConfig.model_validate(
                records[f"exp_frozen_s{seed}"]["config"]
            )
            seed_before_building(trained.training)
            initial = ModelFactory.create(trained.model).state_dict()["conv1.weight"]
            moved = {}
            for label in variants:
                record = records[f"exp_{label}_s{seed}"]
                weights = torch.load(record["artifacts"]["model"], weights_only=True)
                moved[label] = not torch.equal(weights["conv1.weight"], initial)
            assert moved == {"plain": True, "tuned": True, "frozen": False}
            frozen = records[f"exp_frozen_s{seed}"]
            assert frozen["config"]["block"] == "transfer_learning"
            assert frozen["transfer_learning"]["mode"] == "feature_extraction"
            plain = records[f"exp_plain_s{seed}"]
            assert plain["config"]["block"] == "classification"
            assert "transfer_learning" not in plain

    @pytest.mark.parametrize("kind", ["replicates", "replicated_comparison"])
    def test_a_block_the_seeds_would_not_run_is_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        kind: str,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        strategy: dict[str, Any] = {"kind": kind, "seeds": [0, 1]}
        if kind == "replicated_comparison":
            strategy["variants"] = {"a": {}, "b": {LEARNING_RATE: 0.01}}
        config = {
            **_classification_config(tmp_path),
            "block": "cross_validation",
            "cross_validation": {"n_folds": 2},
        }
        path = _write(tmp_path, {"strategy": strategy, "config": config})

        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)

        assert exit_info.value.code == 2
        expected = message("pt", "strategy.block_not_run", block="cross_validation")
        assert expected in capsys.readouterr().err
        assert not (tmp_path / "models").exists()

    def test_a_variant_of_a_section_its_block_does_not_read_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = {
            **_classification_config(tmp_path),
            "transfer_learning": {"mode": "fine_tuning"},
        }
        path = "transfer_learning.mode"
        strategy = {
            "kind": "replicated_comparison",
            "seeds": [0, 1],
            "variants": {"tuned": {}, "frozen": {path: "feature_extraction"}},
        }
        with pytest.raises(ValueError) as exc_info:
            cli.run_strategy(strategy, config)
        assert str(exc_info.value) == message(
            "pt",
            "strategy.section_not_read",
            label="frozen",
            path=path,
            block="classification",
        )
        assert not (tmp_path / "models").exists()


@pytest.mark.parametrize(
    ("strategy", "function"),
    [
        ({"kind": "replicates", "seeds": [0, 1]}, "core.replicates.run_replicates"),
        (
            {
                "kind": "replicated_comparison",
                "variants": {"a": {}, "b": {}},
                "seeds": [0, 1],
            },
            "core.replicated_comparison.run_replicated_comparison",
        ),
        (
            {"kind": "sweep", "search_space": {LEARNING_RATE: [0.1, 0.2]}},
            "core.sweep.run_sweep",
        ),
        (
            {"kind": "cv", "n_folds": 2},
            "blocks.regression_cv.run_regression_cross_validation",
        ),
        (
            {"kind": "model_comparison", "model_names": ["resnet18", "resnet34"]},
            "core.comparison.run_model_comparison",
        ),
    ],
    ids=cli.STRATEGY_KINDS,
)
def test_an_unknown_key_of_the_config_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_runner: FakeRunner,
    strategy: dict[str, Any],
    function: str,
) -> None:
    """A misspelled field is dropped by the schema: every unit gets the default."""

    class _TrainingReachedError(Exception):
        pass

    def reached(*args: Any, **kwargs: Any) -> None:
        raise _TrainingReachedError

    monkeypatch.setattr(f"visionforge.{function}", reached)
    config = _task_config(tmp_path)
    config["training"]["learing_rate"] = 0.5
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        with pytest.raises(_TrainingReachedError):
            cli.run_strategy(strategy, config, models_dir=tmp_path / "models")
    finally:
        logger.remove(sink)

    [message] = messages
    assert "'training.learing_rate'" in message
