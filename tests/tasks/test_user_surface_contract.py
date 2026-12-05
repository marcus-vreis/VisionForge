"""What a researcher's ``user_tasks/`` and ``user_models/`` files can count on.

Criterion 1 of ``1.0.0`` (``docs/ROADMAP.md``) asks for a stability guarantee for both
folders. ``test_task_api_contract.py`` pins the names and signatures the guides
list (ADR-190); this module pins what a researcher actually experiences with the files
a release gave them:

* the file ``visionforge new-task`` writes today, in both layouts, loads from the default
  folder and trains one epoch on the CPU, and what it leaves in ``run.json`` is read by
  the History;
* the same for the file that command wrote in ``0.1.0`` and in ``0.9.0`` (the two
  templates git holds), and for the example task and model shipped since ``0.1.0``;
* a model from ``user_models/`` trains classification and regression for one epoch and
  is recorded in ``run.json`` with the hash of its file.

Nothing here changes behaviour. The fixtures are real files of earlier releases
(``fixtures/user_code_releases/README.md``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from visionforge import __main__ as cli
from visionforge.core.user_code import code_entry, file_sha256
from visionforge.gui.api.run_history import parse_run_summary
from visionforge.models import registry as model_registry
from visionforge.tasks import registry as task_registry
from visionforge.tasks.engine import GenericTaskEngine
from visionforge.tasks.registry import get_task, load_user_tasks
from visionforge.utils.selftest import _classification_payload, _regression_payload
from visionforge.utils.selftest_data import (
    build_classification_dataset,
    build_regression_dataset,
)

FIXTURES = Path(__file__).parent / "fixtures" / "user_code_releases"
REPO = Path(__file__).resolve().parents[2]
CUSTOM_PREFIX = "custom:"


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


def _train_task(base: Path, key: str, **fields: Any) -> tuple[Path, dict[str, Any]]:
    """Load the task ``key`` from ``./user_tasks`` and train it one epoch on the CPU."""
    load_user_tasks()
    info = get_task(key)
    assert info.spec_cls is not None
    config = info.spec_cls.Config.model_validate(
        {
            "name": "contract_run",
            "data": {"base_dir": str(base), "num_workers": 0},
            "training": {"epochs": 1, "batch_size": 8, "seed": 0},
            "output": {"models_dir": str(base / "models")},
            "device": {"kind": "cpu"},
            **fields,
        }
    )
    run_dir = GenericTaskEngine(info, config).run().run_dir
    return run_dir, _record(run_dir)


def _assert_recorded_as_the_researchers_task(
    run_dir: Path, record: dict[str, Any], key: str, source: Path
) -> None:
    assert record["status"] == "completed"
    assert record["task"] == f"{CUSTOM_PREFIX}{key}"
    assert record["metrics"]["total_epochs"] == 1
    assert [row["epoch"] for row in record["history"]] == [1]
    assert record["config"]["schema_version"] >= 1
    # The hash of the file that trained it, with a path that names no local folder.
    (entry,) = record["user_code"]["files"]
    assert entry == code_entry("task", key, source)
    assert entry["sha256"] == file_sha256(source)
    assert not Path(entry["file"]).is_absolute()
    # The History lists it as a task of its own family.
    summary = parse_run_summary(run_dir, record)
    assert summary.task == f"{CUSTOM_PREFIX}{key}"
    assert summary.status == "completed"
    assert summary.epochs_completed == 1


class TestNewTaskCommand:
    """``visionforge new-task <key>``: the file it writes works untouched."""

    def test_the_command_takes_a_key_and_the_two_flags_the_guide_names(self) -> None:
        parser = cli._build_parser()
        flat = parser.parse_args(["new-task", "my_task"])
        assert (flat.key, flat.package, flat.force) == ("my_task", False, False)
        package = parser.parse_args(["new-task", "my_task", "--package", "--force"])
        assert (package.package, package.force) == (True, True)

    @pytest.mark.parametrize(
        ("package", "relative"),
        [(False, "user_tasks/fresh_task.py"), (True, "user_tasks/fresh_task/task.py")],
        ids=["flat", "package"],
    )
    def test_the_template_it_writes_trains_one_epoch_on_the_cpu(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        package: bool,
        relative: str,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        cli._run_new_task_command(
            argparse.Namespace(key="fresh_task", package=package, force=False)
        )
        source = tmp_path / relative
        assert source.is_file()

        run_dir, record = _train_task(tmp_path, "fresh_task", n_samples=32)

        _assert_recorded_as_the_researchers_task(run_dir, record, "fresh_task", source)
        assert record["user_code"]["files"][0]["file"] == relative
        assert record["task_label"] == "Fresh task"
        assert {"mae"} <= set(record["metrics"])
        assert {"epoch", "train_loss", "val_mae"} <= set(record["history"][0])
        assert (run_dir / "best_model.pth").is_file()

    def test_a_second_run_of_the_same_file_records_the_same_hash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What `visionforge reproduce` compares: the file, not the run."""
        monkeypatch.chdir(tmp_path)
        cli._run_new_task_command(
            argparse.Namespace(key="fresh_task", package=False, force=False)
        )
        _, first = _train_task(tmp_path, "fresh_task", n_samples=16)
        _, second = _train_task(tmp_path, "fresh_task", n_samples=16)
        assert first["user_code"] == second["user_code"]


class TestTemplatesOfEarlierReleases:
    """Files that earlier releases wrote or shipped still load and train."""

    @pytest.mark.parametrize("release", ["v0.1.0", "v0.9.0"])
    def test_the_file_new_task_wrote_then_still_trains(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release: str
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "user_tasks" / "fresh_task.py"
        target.parent.mkdir()
        shutil.copyfile(FIXTURES / f"{release}_new_task.py.txt", target)

        run_dir, record = _train_task(tmp_path, "fresh_task", n_samples=32)

        _assert_recorded_as_the_researchers_task(run_dir, record, "fresh_task", target)
        info = get_task("fresh_task")
        assert info.primary_metric == "mae"
        assert info.metrics == {"mae": "lower"}

    def test_the_example_task_shipped_since_v0_1_0_still_trains(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "user_tasks" / "example_counting" / "task.py"
        target.parent.mkdir(parents=True)
        shutil.copyfile(FIXTURES / "v0.1.0_example_counting_task.py.txt", target)

        run_dir, record = _train_task(
            tmp_path, "example_counting", n_samples=32, max_count=3
        )

        _assert_recorded_as_the_researchers_task(
            run_dir, record, "example_counting", target
        )
        assert {"mae", "rmse", "test_mae", "test_rmse"} <= set(record["metrics"])


def _model_run(
    tmp_path: Path, task: str, model_file: Path
) -> tuple[Path, dict[str, Any]]:
    """One CPU epoch of ``task`` with ``model.custom_model: example_tiny_cnn``."""
    (tmp_path / "user_models").mkdir()
    shutil.copyfile(model_file, tmp_path / "user_models" / "example_custom_model.py")
    work = tmp_path / "work"
    if task == "classification":
        base = build_classification_dataset(tmp_path / "data")
        payload = _classification_payload(base, work)
    else:
        base = build_regression_dataset(tmp_path / "data")
        payload = _regression_payload(base, work)
        payload["task"] = "regression"
    payload["model"] = {**payload["model"], "custom_model": "example_tiny_cnn"}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    _config, block = cli.build_task_block(config)
    block.run()
    (found,) = sorted((work / "models" / task).rglob("run.json"))
    return found.parent, _record(found.parent)


class TestUserModels:
    """``model.custom_model``: a builder in ``user_models/`` that takes the output size."""

    @pytest.mark.parametrize("task", ["classification", "regression"])
    @pytest.mark.parametrize(
        "source",
        [
            REPO / "user_models" / "example_custom_model.py",
            FIXTURES / "v0.1.0_example_custom_model.py.txt",
        ],
        ids=["shipped now", "shipped in v0.1.0"],
    )
    def test_the_example_model_trains_one_epoch_on_the_cpu(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        task: str,
        source: Path,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        run_dir, record = _model_run(tmp_path, task, source)

        assert record["status"] == "completed"
        assert record["metrics"]["total_epochs"] == 1
        assert record["config"]["model"]["custom_model"] == "example_tiny_cnn"
        # The run is recorded under the researcher's name for the architecture,
        # with the hash of the file that built it.
        (entry,) = record["user_code"]["files"]
        copied = tmp_path / "user_models" / "example_custom_model.py"
        assert entry == code_entry("model", "example_tiny_cnn", copied)
        assert entry["file"] == "user_models/example_custom_model.py"
        assert parse_run_summary(run_dir, record).model_arch == "example_tiny_cnn"

    def test_a_model_the_researcher_wrote_is_found_by_the_name_it_registered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        folder = tmp_path / "user_models"
        folder.mkdir()
        (folder / "my_net.py").write_text(
            "import torch.nn as nn\n"
            "from visionforge.models.registry import register_model\n\n\n"
            '@register_model("my_net")\n'
            "def build(num_outputs: int) -> nn.Module:\n"
            "    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),"
            " nn.Linear(3, num_outputs))\n",
            encoding="utf-8",
        )
        # No call to load_user_models: the first miss scans ./user_models.
        model = model_registry.build_custom_model("my_net", num_outputs=4)
        assert model_registry.registered_models() == ["my_net"]
        assert model_registry.custom_model_source("my_net") == folder / "my_net.py"
        assert tuple(model(__import__("torch").zeros(2, 3, 8, 8)).shape) == (2, 4)


class TestSurfaceInDomainDoc:
    """``docs/dev/DOMAIN.md`` names the public things this module trains."""

    @staticmethod
    def _block() -> str:
        text = (REPO / "docs" / "dev" / "DOMAIN.md").read_text(encoding="utf-8")
        start = text.index("<!-- user-surface:start -->")
        return text[start : text.index("<!-- user-surface:end -->")]

    def test_every_named_function_and_class_exists(self) -> None:
        from visionforge import tasks
        from visionforge.tasks import base, engine

        named = {
            "load_user_tasks": task_registry,
            "register_task": tasks,
            "get_task": task_registry,
            "TaskSpec": base,
            "BaseTaskConfig": base,
            "TaskRunContext": engine,
            "load_user_models": model_registry,
            "register_model": model_registry,
            "build_custom_model": model_registry,
            "registered_models": model_registry,
            "custom_model_source": model_registry,
        }
        block = self._block()
        for name, module in named.items():
            assert name in block, f"{name} is not in the doc"
            assert hasattr(module, name), f"{name} is gone from {module.__name__}"

    def test_the_builtin_keys_and_the_template_defaults_are_the_documented_ones(
        self,
    ) -> None:
        from visionforge.tasks.base import BaseTaskConfig
        from visionforge.tasks.scaffold import _TEMPLATE

        block = self._block()
        for key in sorted(task_registry.BUILTIN_TASK_KEYS):
            assert f"`{key}`" in block
        for field in BaseTaskConfig.model_fields:
            assert f"`{field}`" in block
        for fragment in (
            'accent="#2dd4bf"',
            'metrics={"mae": "lower"}',
            'primary_metric="mae"',
        ):
            assert fragment.replace(" ", "") in block.replace(" ", "")
            assert fragment.split("=")[0] in _TEMPLATE
