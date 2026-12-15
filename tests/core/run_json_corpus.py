"""Real ``run.json`` records for the contract tests: written by the real writers.

Every record here comes from a real training of one epoch on the CPU, on the
synthetic datasets ``visionforge selftest`` builds (no download, no GPU, no
mocks of the writers). ``build_corpus`` trains the five built-in tasks, a
researcher-defined task, a classification run of a model from ``user_models/``
and the four group records (replicates, K-fold, paired comparison, sweep), so a
test reads the files the product writes today, not a dict typed by hand.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures" / "run_json_releases"

# Built-in tasks: the dataset builder and the config the self-test trains.
BUILTIN_TASKS = ("classification", "regression", "segmentation", "anomaly", "detection")
GROUP_KINDS = ("replicates", "kfold", "replicated_comparison", "sweep")


@dataclass(frozen=True)
class Corpus:
    """Where the records were written."""

    root: Path
    runs: dict[str, Path]
    """Run folder per label: the five tasks, ``custom`` and ``custom_model``."""
    groups: dict[str, Path]
    """Run folder of each group record, by kind (``GROUP_KINDS``)."""

    def record(self, label: str) -> dict[str, Any]:
        import json

        path = (self.runs.get(label) or self.groups[label]) / "run.json"
        loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return loaded


def _payload(task: str, base: Path, work: Path) -> dict[str, Any]:
    import visionforge.utils.selftest as st

    make = {
        "classification": st._classification_payload,
        "regression": st._regression_payload,
        "segmentation": st._segmentation_payload,
        "anomaly": st._anomaly_payload,
        "detection": st._detection_payload,
    }[task]
    payload: dict[str, Any] = make(base, work)
    if task != "classification":
        payload["task"] = task
    return payload


def _dataset(task: str, base: Path) -> Path:
    import visionforge.utils.selftest_data as sd

    builders: dict[str, Callable[..., Path]] = {
        "classification": sd.build_classification_dataset,
        "regression": sd.build_regression_dataset,
        "segmentation": sd.build_segmentation_dataset,
        "anomaly": sd.build_anomaly_dataset,
        "detection": sd.build_detection_dataset,
    }
    return Path(builders[task](base))


def _only_run(models: Path) -> Path:
    found = sorted(models.rglob("run.json"))
    assert len(found) == 1, found
    return found[0].parent


def _train_builtin(task: str, root: Path, payload: dict[str, Any]) -> Path:
    from visionforge.__main__ import build_task_block

    cfg = root / f"{task}.yaml"
    cfg.write_text(yaml.safe_dump(payload), encoding="utf-8")
    _config, block = build_task_block(cfg)
    block.run()
    return _only_run(Path(payload["output"]["models_dir"]))


def _train_custom_task(root: Path) -> Path:
    from visionforge.tasks.engine import GenericTaskEngine
    from visionforge.tasks.registry import get_task

    tasks_dir = REPO_ROOT / "user_tasks"
    info = get_task("example_counting", user_tasks_dir=tasks_dir)
    assert info.spec_cls is not None
    cfg = info.spec_cls.Config.model_validate(
        {
            "name": "contract_custom",
            "data": {"base_dir": str(root), "num_workers": 0},
            "training": {"epochs": 1, "batch_size": 8, "seed": 0},
            "output": {"models_dir": str(root / "models" / "custom")},
            "device": {"kind": "cpu"},
            "n_samples": 32,
            "max_count": 3,
        }
    )
    run_dir: Path = GenericTaskEngine(info, cfg).run().run_dir
    return run_dir


def _train_custom_model(root: Path, payload: dict[str, Any]) -> Path:
    from visionforge.models.registry import load_user_models

    load_user_models(REPO_ROOT / "user_models")
    payload = dict(payload)
    payload["name"] = "contract_custom_model"
    payload["model"] = {**payload["model"], "custom_model": "example_tiny_cnn"}
    payload["output"] = {
        key: str(root / "work" / "custom_model" / key) for key in payload["output"]
    }
    return _train_builtin("classification_custom_model", root, payload)


def _group_dirs(models: Path) -> dict[str, Path]:
    suffix = {
        "replicates": "_replicates",
        "kfold": "_cv",
        "replicated_comparison": "_comparison",
        "sweep": "_sweep",
    }
    out: dict[str, Path] = {}
    for kind, tail in suffix.items():
        found = sorted(models.glob(f"*{tail}/*/run.json"))
        assert len(found) == 1, (kind, found)
        out[kind] = found[0].parent
    return out


def _train_groups(root: Path) -> dict[str, Path]:
    import visionforge.cli_strategies as cli

    base = _dataset("regression", root / "groups_data")
    work = root / "groups"
    payload = _payload("regression", base, work)
    strategies: list[dict[str, Any]] = [
        {"kind": "replicates", "seeds": [0, 1]},
        {"kind": "cv", "n_folds": 2, "shuffle": True, "fold_seed": 0},
        {
            "kind": "replicated_comparison",
            "seeds": [0, 1],
            "variants": {"base": {}, "lr_up": {"training.learning_rate": 0.002}},
        },
        {
            "kind": "sweep",
            "mode": "grid",
            "search_space": {"training.learning_rate": [0.001, 0.002]},
        },
    ]
    for strategy in strategies:
        cli.run_strategy(strategy, payload)
    return _group_dirs(work / "models" / "regression")


def build_corpus(root: Path) -> Corpus:
    """Train everything once under ``root`` and return where the records are."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from visionforge.models import registry as model_registry
    from visionforge.tasks import registry as task_registry

    saved_models = dict(model_registry._REGISTRY)
    saved_tasks = dict(task_registry._REGISTRY)
    runs: dict[str, Path] = {}
    try:
        for task in BUILTIN_TASKS:
            base = _dataset(task, root / "data" / task)
            runs[task] = _train_builtin(task, root, _payload(task, base, root / "work"))
        runs["custom"] = _train_custom_task(root)
        cls_base = root / "data" / "classification"
        runs["custom_model"] = _train_custom_model(
            root, _payload("classification", cls_base, root / "work")
        )
        groups = _train_groups(root)
    finally:
        model_registry._REGISTRY.clear()
        model_registry._REGISTRY.update(saved_models)
        task_registry._REGISTRY.clear()
        task_registry._REGISTRY.update(saved_tasks)
    return Corpus(root=root, runs=runs, groups=groups)
