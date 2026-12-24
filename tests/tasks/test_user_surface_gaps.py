"""A Level 2 ``run`` and a ``user_models/`` segmentation model, trained for real.

``docs/STABILITY.md`` lists both as not exercised. Here a researcher's task that
owns its loop (``TaskSpec.run``) and a researcher's segmentation network each train on
the CPU, on a synthetic dataset, and what they leave in ``run.json`` is read by the
History, the run page, the model card and the bundle. Nothing here changes behaviour.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

import visionforge.__main__ as cli
from visionforge.core import experiment_bundle
from visionforge.core.user_code import code_entry, file_sha256
from visionforge.gui.api import model_card, runs_routes, torch_onnx_export
from visionforge.gui.api.run_history import parse_run_summary
from visionforge.models import registry as model_registry
from visionforge.tasks import registry as task_registry
from visionforge.tasks.engine import GenericTaskEngine
from visionforge.tasks.registry import get_task, load_user_tasks
from visionforge.utils.selftest import _segmentation_payload
from visionforge.utils.selftest_data import build_segmentation_dataset

from ..core.run_json_spec import (
    ARTIFACTS_REQUIRED,
    ENVIRONMENT_REQUIRED,
    FIELDS,
    FINGERPRINT_REQUIRED,
    HISTORY_REQUIRED,
    METRICS_REQUIRED,
    USER_CODE_ENTRY,
)

LEVEL_2_TASK = '''\
"""A task that owns its training loop (Level 2)."""

from __future__ import annotations

import torch
from torch import nn

from visionforge.tasks import BaseTaskConfig, TaskSpec, register_task


class OwnLoopConfig(BaseTaskConfig):
    """Nothing beyond the shared blocks."""


@register_task(
    key="own_loop",
    label="Laco proprio",
    accent="#2dd4bf",
    metrics={"score": "higher", "loss": "lower"},
    primary_metric="score",
)
class OwnLoopTask(TaskSpec[OwnLoopConfig]):
    """Level 2: the four hooks are unused, ``run`` trains and returns the metrics."""

    Config = OwnLoopConfig

    def build_model(self, cfg: OwnLoopConfig) -> nn.Module:
        raise NotImplementedError

    def build_loaders(self, cfg: OwnLoopConfig):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def compute_loss(self, model, batch, cfg):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def compute_metrics(self, model, loader, cfg):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def run(self, cfg: OwnLoopConfig, ctx):  # type: ignore[no-untyped-def]
        torch.manual_seed(cfg.training.seed)
        model = nn.Linear(4, 1).to(ctx.device)
        x = torch.randn(16, 4, device=ctx.device)
        y = x.sum(dim=1, keepdim=True)
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        ctx.emit({"event": "epoch", "epoch": 1})
        ctx.save_checkpoint(model)
        return {"score": 0.75, "loss": float(loss.detach())}
'''

SEGMENTATION_MODEL = '''\
"""A researcher's segmentation network: per-pixel logits, one conv."""

from __future__ import annotations

import torch.nn as nn

from visionforge.models.registry import register_model


@register_model("tiny_dense_net")
def build(num_outputs: int) -> nn.Module:
    """Two convs that keep the resolution and emit ``num_outputs`` logit maps."""
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(8, num_outputs, kernel_size=1),
    )
'''


@pytest.fixture(autouse=True)
def _own_registries() -> Iterator[None]:
    """Each test starts with nothing registered and leaves the registries as found."""
    tasks = dict(task_registry._REGISTRY)
    models = dict(model_registry._REGISTRY)
    task_registry._REGISTRY.clear()
    model_registry._REGISTRY.clear()
    yield
    task_registry._REGISTRY.clear()
    task_registry._REGISTRY.update(tasks)
    model_registry._REGISTRY.clear()
    model_registry._REGISTRY.update(models)


def _record(run_dir: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((run_dir / "run.json").read_text("utf-8"))
    return loaded


def _assert_read_by_the_product(run_dir: Path, record: dict[str, Any]) -> None:
    """The History, the run page, the model card and the bundle accept the record."""
    assert set(record) <= set(FIELDS)
    summary = parse_run_summary(run_dir, record)
    assert summary.status == "completed"
    assert summary.epochs_completed == record["metrics"]["total_epochs"]
    detail = runs_routes._build_run_detail(run_dir, record, None)
    assert detail.tests == []
    assert model_card.render_run_markdown(run_dir, record)
    experiment_bundle.export_experiment_bundle(run_dir, run_dir.parent / "b.zip")


class TestLevelTwoRun:
    """``TaskSpec.run(cfg, ctx)``: the researcher owns the loop, the engine writes the record."""

    @pytest.fixture
    def trained(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[Path, dict[str, Any], Path]:
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "user_tasks" / "own_loop.py"
        source.parent.mkdir()
        source.write_text(LEVEL_2_TASK, encoding="utf-8")
        load_user_tasks()
        info = get_task("own_loop")
        assert info.spec_cls is not None and info.spec_cls().has_custom_run()
        config = info.spec_cls.Config.model_validate(
            {
                "name": "level2_run",
                "data": {"base_dir": str(tmp_path), "num_workers": 0},
                "training": {"epochs": 1, "batch_size": 8, "seed": 0},
                "output": {"models_dir": str(tmp_path / "models")},
                "device": {"kind": "cpu"},
            }
        )
        run_dir = GenericTaskEngine(info, config).run().run_dir
        return run_dir, _record(run_dir), source

    def test_it_is_recorded_as_a_finished_task_of_the_researcher(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, record, _source = trained
        assert record["status"] == "completed"
        assert record["stopped"] is False
        assert record["task"] == "custom:own_loop"
        assert record["task_label"] == "Laco proprio"
        assert record["device_used"] == "cpu"
        assert record["id"] == f"level2_run_{run_dir.name}"
        assert record["experiment"] == "level2_run"
        assert Path(record["run_dir"]).name == run_dir.name
        assert record["warnings"] == []
        assert record["tests"] == []

    def test_the_metrics_it_returns_sit_beside_the_ones_the_engine_adds(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        _run_dir, record, _source = trained
        metrics = record["metrics"]
        assert {"best_epoch", "total_epochs", "score", "loss"} <= set(metrics)
        assert metrics["score"] == 0.75
        assert isinstance(metrics["loss"], float)
        assert metrics["best_epoch"] == 1
        assert metrics["total_epochs"] == 1
        # The researcher's loop reports no per-epoch rows to the engine.
        assert record["history"] == []

    def test_environment_fingerprint_and_artifacts_keep_their_keys(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, record, _source = trained
        assert set(ENVIRONMENT_REQUIRED) <= set(record["environment"])
        assert set(FINGERPRINT_REQUIRED) <= set(record["dataset_fingerprint"])
        assert set(ARTIFACTS_REQUIRED) <= set(record["artifacts"])
        assert isinstance(record["artifacts"]["graphics"], list)
        assert record["artifacts"]["report"] is None
        # The checkpoint `ctx.save_checkpoint` wrote is the one the record names,
        # in the form Level 1 and the built-in tasks use (ADR-276).
        assert record["artifacts"]["model"] == str(run_dir / "best_model.pth")
        assert record["config"]["schema_version"] >= 1
        assert record["config"]["training"]["seed"] == 0
        assert "runtime" not in record

    def test_readers_of_the_recorded_checkpoint_load_it(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, record, _source = trained
        checkpoint = torch_onnx_export._checkpoint(record, run_dir.name)
        assert Path(checkpoint).is_file()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert set(state) == {"weight", "bias"}
        assert checkpoint in model_card.render_run_markdown(run_dir, record)

    def test_a_run_that_saved_no_checkpoint_records_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "user_tasks" / "no_ckpt.py"
        source.parent.mkdir()
        task = LEVEL_2_TASK.replace('key="own_loop"', 'key="no_ckpt"')
        task = task.replace("        ctx.save_checkpoint(model)\n", "")
        assert "save_checkpoint" not in task.split("def run", 1)[1]
        source.write_text(task, encoding="utf-8")
        load_user_tasks()
        info = get_task("no_ckpt")
        assert info.spec_cls is not None
        config = info.spec_cls.Config.model_validate(
            {
                "name": "level2_none",
                "data": {"base_dir": str(tmp_path), "num_workers": 0},
                "training": {"epochs": 1, "batch_size": 8, "seed": 0},
                "output": {"models_dir": str(tmp_path / "models")},
                "device": {"kind": "cpu"},
            }
        )
        run_dir = GenericTaskEngine(info, config).run().run_dir
        assert _record(run_dir)["artifacts"]["model"] is None

    def test_the_checkpoint_the_loop_saved_is_in_the_run_folder(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, _record_, _source = trained
        assert (run_dir / "best_model.pth").is_file()

    def test_it_names_the_file_of_the_task_that_trained_it(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        _run_dir, record, source = trained
        assert record["user_code"]["hash"] == "sha256-lf"
        (entry,) = record["user_code"]["files"]
        assert tuple(entry) == USER_CODE_ENTRY
        assert entry == code_entry("task", "own_loop", source)
        assert entry["sha256"] == file_sha256(source)
        assert entry["file"] == "user_tasks/own_loop.py"

    def test_the_product_reads_it_like_any_other_run(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, record, _source = trained
        _assert_read_by_the_product(run_dir, record)


class TestUserModelInSegmentation:
    """``model.custom_model`` in a segmentation config: a builder that returns dense logits."""

    @pytest.fixture
    def trained(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[Path, dict[str, Any], Path]:
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "user_models" / "tiny_dense_net.py"
        source.parent.mkdir()
        source.write_text(SEGMENTATION_MODEL, encoding="utf-8")
        base = build_segmentation_dataset(tmp_path / "data")
        work = tmp_path / "work"
        payload = _segmentation_payload(base, work)
        payload["task"] = "segmentation"
        payload["model"] = {**payload["model"], "custom_model": "tiny_dense_net"}
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(payload), encoding="utf-8")
        _config, block = cli.build_task_block(config)
        block.run()
        (found,) = sorted((work / "models" / "segmentation").rglob("run.json"))
        return found.parent, _record(found.parent), source

    def test_it_trains_one_epoch_and_is_recorded_as_a_segmentation_run(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        _run_dir, record, _source = trained
        assert record["status"] == "completed"
        assert "task" not in record  # only a researcher-defined task stamps it
        assert record["config"]["task"] == "segmentation"
        assert record["config"]["model"]["custom_model"] == "tiny_dense_net"
        assert record["config"]["model"]["num_classes"] == 3
        assert set(METRICS_REQUIRED["segmentation"]) <= set(record["metrics"])
        assert record["metrics"]["total_epochs"] == 1
        assert [row["epoch"] for row in record["history"]] == [1]
        assert set(HISTORY_REQUIRED["segmentation"]) <= set(record["history"][0])
        assert set(ARTIFACTS_REQUIRED) <= set(record["artifacts"])
        assert Path(record["artifacts"]["model"]).is_file()

    def test_it_is_recorded_under_the_name_the_researcher_gave_it(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, record, source = trained
        assert record["user_code"]["hash"] == "sha256-lf"
        (entry,) = record["user_code"]["files"]
        assert tuple(entry) == USER_CODE_ENTRY
        assert entry == code_entry("model", "tiny_dense_net", source)
        assert entry["file"] == "user_models/tiny_dense_net.py"
        assert parse_run_summary(run_dir, record).model_arch == "tiny_dense_net"

    def test_the_product_reads_it_like_any_other_run(
        self, trained: tuple[Path, dict[str, Any], Path]
    ) -> None:
        run_dir, record, _source = trained
        _assert_read_by_the_product(run_dir, record)
