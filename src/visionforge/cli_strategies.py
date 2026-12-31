"""``visionforge run`` with a strategy envelope (ADR-184).

A YAML whose top level is ``strategy:`` + ``config:`` runs the same multi-unit
jobs the GUI queues: replicates, a replicated (paired) comparison, a sweep, a
task's K-fold, or the single-seed model comparison (ADR-044, ADR-262).
``strategy`` carries the options the matching HTTP request takes (``seeds``,
``variants``, ``search_space``, ``n_folds``, ``model_names``...), validated by
that same request model, and ``config`` is the task's own config, unchanged.

This module only parses, picks the task's runner and calls the orchestrator in
``core``; every statistic comes from the orchestrator, and the report, its
``.tex`` table and the History group are written by the ``finish_*`` functions
the GUI routes call too (``core.run_groups``). Nothing here may compute a
number of its own: two code paths for the paper's mean ± CI would drift.

The orchestrators and runners import torch, so they are imported inside the
functions that use them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from visionforge.utils.config import warn_unknown_keys
from visionforge.utils.messages import tr

STRATEGY_KINDS = (
    "replicates",
    "replicated_comparison",
    "sweep",
    "cv",
    "model_comparison",
)

# Where the History group lands when the config names no output.models_dir —
# the GUI's own default, so both list the same runs.
DEFAULT_MODELS_DIR = Path("outputs/models")

_CLASSIFICATION_TASKS = ("binary", "multiclass")
_RUNNER_TASKS = (
    *_CLASSIFICATION_TASKS,
    "detection",
    "regression",
    "segmentation",
    "anomaly",
)
_CV_TASKS = ("regression", "segmentation", "detection")


def read_envelope(config_path: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(strategy, config)`` when the YAML is a strategy envelope, else None.

    A YAML without a top-level ``strategy`` is a plain task config and goes the
    way ``visionforge run`` always took it.

    Raises:
        ValueError: when ``strategy`` is present but the envelope is malformed
            (no ``kind`` among :data:`STRATEGY_KINDS`, no ``config`` mapping, or
            other top-level keys beside the two).
    """
    # The path is the one the user typed on their own command line, the same
    # file `visionforge run` has always opened: there is no other user to
    # traverse into (S8707 false positive).
    with config_path.open(encoding="utf-8") as f:  # NOSONAR
        raw: Any = yaml.safe_load(f)
    if not isinstance(raw, dict) or "strategy" not in raw:
        return None
    strategy = raw["strategy"]
    config = raw.get("config")
    extra = sorted(set(raw) - {"strategy", "config"})
    if not isinstance(strategy, dict) or not isinstance(config, dict) or extra:
        raise ValueError(tr("cli.strategy_shape"))
    kind = strategy.get("kind")
    if kind not in STRATEGY_KINDS:
        raise ValueError(
            tr("cli.strategy_kind", kind=kind, kinds=", ".join(STRATEGY_KINDS))
        )
    return strategy, config


def _task_of(config: dict[str, Any]) -> str:
    return str(config.get("task", "multiclass"))


def runner_for(task: str) -> Any:
    """The ``TaskRunner`` the GUI uses for ``task``.

    Raises:
        ValueError: for a task without a built-in runner.
    """
    if task in _CLASSIFICATION_TASKS:
        from visionforge.blocks.classification_runner import ClassificationRunner

        return ClassificationRunner()
    if task == "detection":
        from visionforge.blocks.detection_runner import DetectionRunner

        return DetectionRunner()
    if task == "regression":
        from visionforge.blocks.regression_runner import RegressionRunner

        return RegressionRunner()
    if task == "segmentation":
        from visionforge.blocks.segmentation_runner import SegmentationRunner

        return SegmentationRunner()
    if task == "anomaly":
        from visionforge.blocks.anomaly_runner import AnomalyRunner

        return AnomalyRunner()
    raise ValueError(tr("cli.strategy_task", task=task, tasks=", ".join(_RUNNER_TASKS)))


def reproduce_runner_for(task: str) -> Any:
    """``runner_for``, plus a researcher-defined task (``custom:<key>``) for ``reproduce``.

    The task's code is the one registered from ``user_tasks/`` in the working
    folder, the same discovery the GUI uses (ADR-058); a bundle carries no
    code, so the log names the file it came from (ADR-259).

    Raises:
        ValueError: for a task without a built-in runner, or a key that no
            file in ``user_tasks/`` registers.
    """
    from visionforge.core.reproduce import CUSTOM_PREFIX

    if not task.startswith(CUSTOM_PREFIX):
        return runner_for(task)
    import sys

    from loguru import logger

    from visionforge.tasks.registry import get_task
    from visionforge.tasks.runner import CustomTaskRunner

    try:
        info = get_task(task.removeprefix(CUSTOM_PREFIX))
    except KeyError as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from None
    module = sys.modules.get(getattr(info.spec_cls, "__module__", ""))
    logger.warning(
        "The code of '{}' is the one in {} on this machine. The bundle does not "
        "carry it; its hash is compared with the record's when the training ends.",
        task,
        getattr(module, "__file__", None) or "user_tasks/",
    )
    return CustomTaskRunner(info)


def reproduce_kfold(
    task: str, config: dict[str, Any], split: Mapping[str, Any]
) -> dict[str, Any]:
    """Re-run a K-fold for ``visionforge reproduce``: the ``cv`` strategy, on ``split``.

    ``split`` is the recorded ``n_folds``, ``shuffle``, ``fold_seed`` and
    ``select_on``; the report, its files and the History group are the ones
    ``visionforge run`` writes for that strategy (ADR-268). A classification
    K-fold runs its ``cross_validation`` block instead, as ``visionforge run``
    runs that config, and answers with the report its group was written from
    (ADR-271).

    Raises:
        ValueError: for a task without a K-fold here, or options the K-fold
            request refuses, before any training.
        RuntimeError: when every fold failed.
    """
    if task in _CLASSIFICATION_TASKS:
        return _reproduce_classification_kfold(config, split)
    if task not in _CV_TASKS:
        raise ValueError(
            tr("cli.cv_unavailable", task=task, tasks=", ".join(_CV_TASKS))
        )
    return _run_cv(dict(split), config, DEFAULT_MODELS_DIR)


def _reproduce_classification_kfold(
    config: dict[str, Any], split: Mapping[str, Any]
) -> dict[str, Any]:
    """Run the classification ``cross_validation`` block on ``split`` (ADR-271).

    Raises:
        ValueError: the config does not validate, or the folds cannot be
            drawn (a group manifest that does not cover the dataset).
        RuntimeError: when every fold failed.
    """
    from visionforge.blocks.cross_validation import CrossValidationBlock
    from visionforge.core.reproduce import KFOLD_FIELDS
    from visionforge.utils.config import ExperimentConfig

    section = dict(config.get("cross_validation") or {})
    section.update({key: split[key] for key in ("n_folds", *KFOLD_FIELDS)})
    validated = ExperimentConfig.model_validate({**config, "cross_validation": section})
    block = CrossValidationBlock()
    block.setup(validated)
    block.run()
    block.report()  # raises when every fold failed and no stop cut the K-fold
    return block.group_report()


def _run_id(name: str, infix: str = "") -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{name}_{infix}{timestamp}"


def _complete(runner: Any, config: dict[str, Any]) -> dict[str, Any]:
    """The task config validated by the runner's own class, defaults filled in.

    A key the class does not have is named in a warning, as in a plain config.
    """
    validated = runner.config_type.model_validate(config)
    warn_unknown_keys(validated, config)
    complete: dict[str, Any] = validated.model_dump(mode="json")
    return complete


def _run_replicates(
    options: dict[str, Any], config: dict[str, Any], models_dir: Path
) -> dict[str, Any]:
    from visionforge.core.replicates import run_replicates
    from visionforge.core.run_groups import (
        finish_replicates,
        refuse_unrun_block,
        resolve_seeds,
    )
    from visionforge.gui.api.schemas import ReplicatesRequest

    req = ReplicatesRequest.model_validate({**options, "config": config})
    runner = runner_for(_task_of(config))
    complete = _complete(runner, req.config)
    refuse_unrun_block(runner.config_type, complete)
    try:
        seeds = resolve_seeds(complete, req.seeds, req.n_replicates)
    except ValueError as exc:
        raise ValueError(tr("replicates.seeds_unique")) from exc
    metric = req.metric or runner.primary_metric()
    trials = run_replicates(runner, complete, seeds, metric)
    return finish_replicates(
        trials,
        seeds=seeds,
        metric=metric,
        config=complete,
        run_id=_run_id(str(config.get("name", "replicates"))),
        token=None,
        models_dir=models_dir,
    )


def _run_replicated_comparison(
    options: dict[str, Any], config: dict[str, Any], models_dir: Path
) -> dict[str, Any]:
    from visionforge.core.replicated_comparison import (
        run_replicated_comparison,
        validate_variants,
    )
    from visionforge.core.run_groups import (
        finish_replicated_comparison,
        refuse_output_paths,
        refuse_unrun_block,
        resolve_seeds,
    )
    from visionforge.gui.api.schemas import ReplicatedComparisonRequest

    req = ReplicatedComparisonRequest.model_validate({**options, "config": config})
    for overrides in req.variants.values():
        refuse_output_paths(overrides, "profile.where_comparison")
    runner = runner_for(_task_of(config))
    complete = _complete(runner, req.config)
    try:
        seeds = resolve_seeds(complete, req.seeds, req.n_replicates)
    except ValueError as exc:
        raise ValueError(tr("compare.seeds_unique")) from exc
    # A bad override path fails before len(variants) * len(seeds) trainings.
    validate_variants(complete, req.variants)
    refuse_unrun_block(runner.config_type, complete, req.variants)
    metric = req.metric or runner.primary_metric()
    report = run_replicated_comparison(
        runner, complete, req.variants, seeds, metric, alpha=req.alpha
    )
    return finish_replicated_comparison(
        report,
        n_planned=len(req.variants) * len(seeds),
        config=complete,
        run_id=_run_id(str(config.get("name", "comparison"))),
        token=None,
        models_dir=models_dir,
    )


def _run_sweep(
    options: dict[str, Any], config: dict[str, Any], models_dir: Path
) -> dict[str, Any]:
    from visionforge.core.comparison import validate_name_axis
    from visionforge.core.run_groups import finish_sweep, refuse_output_paths
    from visionforge.core.sweep import run_sweep, validate_sweep_space
    from visionforge.core.task_runner import require_validation_selection
    from visionforge.gui.api.schemas import SweepRequest

    task = _task_of(config)
    if task in _CLASSIFICATION_TASKS:
        # The GUI sweeps classification through these blocks too.
        raise ValueError(tr("cli.sweep_classification"))
    req = SweepRequest.model_validate({**options, "config": config})
    refuse_output_paths(req.search_space, "profile.where_sweep")
    runner = runner_for(task)
    # Ranking on test is never an option (ADR-131): refused before training.
    require_validation_selection(runner)
    complete = _complete(runner, req.config)
    validate_sweep_space(complete, list(req.search_space))
    validate_name_axis(complete, req.search_space)
    metric = req.metric or runner.primary_metric()
    trials = run_sweep(
        runner,
        complete,
        req.search_space,
        mode=req.mode,
        metric=metric,
        n_trials=req.n_trials,
        seed=req.seed,
    )
    return finish_sweep(
        trials,
        runner=runner,
        config=complete,
        search_space=req.search_space,
        mode=req.mode,
        n_trials=req.n_trials,
        metric=metric,
        run_id=_run_id(str(config.get("name", "sweep"))),
        token=None,
        models_dir=models_dir,
    )


def _cv_function(task: str) -> tuple[type[Any], Callable[..., Any]]:
    """The config class and K-fold runner of a task the GUI offers K-fold for."""
    if task == "regression":
        from visionforge.blocks.regression_cv import run_regression_cross_validation
        from visionforge.utils.regression_config import RegressionConfig

        return RegressionConfig, run_regression_cross_validation
    if task == "segmentation":
        from visionforge.blocks.segmentation_cv import (
            run_segmentation_cross_validation,
        )
        from visionforge.utils.segmentation_config import SegmentationConfig

        return SegmentationConfig, run_segmentation_cross_validation
    if task == "detection":
        from visionforge.blocks.detection_cv import run_detection_cross_validation
        from visionforge.utils.detection_config import DetectionConfig

        return DetectionConfig, run_detection_cross_validation
    if task == "anomaly":
        # Out on purpose, not missing: a fold of normal images measures nothing.
        raise ValueError(tr("cli.cv_anomaly"))
    raise ValueError(tr("cli.cv_unavailable", task=task, tasks=", ".join(_CV_TASKS)))


def _run_cv(
    options: dict[str, Any], config: dict[str, Any], models_dir: Path
) -> dict[str, Any]:
    from visionforge.core.run_groups import finish_kfold
    from visionforge.gui.api.schemas import TaskCvRequest

    task = _task_of(config)
    config_type, cv_fn = _cv_function(task)
    req = TaskCvRequest.model_validate({**options, "config": config})
    validated = config_type.model_validate(req.config)
    warn_unknown_keys(validated, req.config)
    if task == "detection":
        from visionforge.utils.detection_config import check_detection_kfold

        # The route's refusal, before any fold is built (ADR-270).
        check_detection_kfold(validated, req.select_on)
    cv = cv_fn(
        validated,
        n_folds=req.n_folds,
        shuffle=req.shuffle,
        seed=req.fold_seed,
        select_on=req.select_on,
    )
    return finish_kfold(
        cv,
        n_folds=req.n_folds,
        config=req.config,
        validated_config=validated.model_dump(mode="json"),
        run_id=_run_id(str(validated.name), "cv_"),
        token=None,
        models_dir=models_dir,
    )


def _run_model_comparison(
    options: dict[str, Any], config: dict[str, Any], models_dir: Path
) -> dict[str, Any]:
    from visionforge.core.comparison import run_model_comparison, validate_model_names
    from visionforge.core.run_groups import finish_model_comparison
    from visionforge.gui.api.schemas import ComparisonRequest

    task = _task_of(config)
    if task in _CLASSIFICATION_TASKS:
        # The GUI runs a classification comparison as this block too.
        raise ValueError(tr("cli.model_comparison_classification"))
    req = ComparisonRequest.model_validate({**options, "config": config})
    runner = runner_for(task)
    complete = _complete(runner, req.config)
    # A bad name fails here, before the first architecture trains.
    validate_model_names(runner.config_type, complete, req.model_names)
    metric = req.metric or runner.primary_metric()
    trials = run_model_comparison(runner, complete, req.model_names, metric)
    return finish_model_comparison(
        trials,
        runner=runner,
        config=complete,
        model_names=req.model_names,
        metric=metric,
        run_id=_run_id(str(config.get("name", "comparison"))),
        token=None,
        models_dir=models_dir,
    )


_DISPATCH: dict[
    str, Callable[[dict[str, Any], dict[str, Any], Path], dict[str, Any]]
] = {
    "replicates": _run_replicates,
    "replicated_comparison": _run_replicated_comparison,
    "sweep": _run_sweep,
    "cv": _run_cv,
    "model_comparison": _run_model_comparison,
}


def run_strategy(
    strategy: dict[str, Any],
    config: dict[str, Any],
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Run ``config`` under ``strategy`` and return the report the GUI would show.

    The report carries ``report_dir``, where its JSON, ranking CSV and ``.tex``
    table were written; the History group is written under the config's
    ``output.models_dir`` (``models_dir`` when it names none).

    Raises:
        ValueError: for an invalid strategy, task or config, before training.
        RuntimeError: when every unit failed, or none reported the metric.
    """
    options = {k: v for k, v in strategy.items() if k != "kind"}
    return _DISPATCH[str(strategy["kind"])](options, config, models_dir)


__all__ = [
    "DEFAULT_MODELS_DIR",
    "STRATEGY_KINDS",
    "read_envelope",
    "run_strategy",
    "runner_for",
]
