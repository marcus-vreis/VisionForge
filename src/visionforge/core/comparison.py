"""Task-agnostic model comparison over the `TaskRunner` handle (ADR-041, ADR-044).

Trains the same dataset under N architectures and ranks them by a chosen metric.
It knows nothing about a task's internals — only the uniform handle — so the same
function serves classification, regression, segmentation, and detection. Per-trial
config is built by overriding `model.name`, which every task config shares.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger
from pydantic import ValidationError

from visionforge.core.cancellation import STOPPED, STOPPED_NOTE, is_cancelled
from visionforge.core.task_runner import (
    ProgressCallback,
    RunResult,
    TaskRunner,
    UnitProgress,
    discard_cut_unit_resume,
    rank_by_metric,
    runner_cancel_token,
    runner_metric_direction,
)
from visionforge.utils.messages import tr

if TYPE_CHECKING:
    from visionforge.utils.config import ExperimentConfig


@dataclass
class ComparisonTrial:
    """One architecture's result inside a model comparison."""

    model_arch: str
    status: str = "failed"
    metrics: dict[str, float] = field(default_factory=dict)
    training_time_s: float | None = None
    error: str = ""
    # The architecture's own run folder (ADR-124).
    run_dir: str | None = None


def _trial_config(base_config_dict: dict[str, Any], arch: str) -> dict[str, Any]:
    """The config dict of the trial that trains ``arch``."""
    return {
        **base_config_dict,
        "model": {**base_config_dict.get("model", {}), "name": arch},
    }


def _reason(error: Any) -> str:
    """A pydantic error's message, without the "Value error, " a validator gets."""
    if error["type"] == "value_error":
        return str(error["ctx"]["error"])
    return str(error["msg"])


# Fields of ``model`` that build the model in place of ``model.name`` (ADR-048,
# ADR-051): with one set, every trial that only swaps the name builds the same model.
_MODEL_SOURCE_FIELDS = ("custom_model", "timm_model")


_NAME_AXIS = "model.name"


def fixed_model_source(base_config_dict: dict[str, Any]) -> str | None:
    """The dotted name of the field that fixes the model, or ``None``.

    A blank text counts as unset, as the task config reads it.
    """
    model = base_config_dict.get("model")
    if not isinstance(model, dict):
        return None
    for key in _MODEL_SOURCE_FIELDS:
        value = model.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        return f"model.{key}"
    return None


def validate_name_axis(
    base_config_dict: dict[str, Any], search_space: dict[str, Any]
) -> None:
    """Refuse a search over ``model.name`` whose trials would not read it.

    ``search_space`` maps a dot-path to a grid's list or to a parameter with
    ``options``. A trial builds ``model.custom_model`` or ``model.timm_model``
    when either is set, so the ranking would name architectures that never
    trained (ADR-265). The two fields are read as the trials have them: an axis
    that empties one frees ``model.name``, an axis that fills one does not.

    Raises:
        ValueError: naming the field that wins over ``model.name``.
    """
    if _NAME_AXIS not in search_space:
        return
    model = base_config_dict.get("model")
    models = [dict(model) if isinstance(model, dict) else {}]
    for key in _MODEL_SOURCE_FIELDS:
        axis = search_space.get(f"model.{key}")
        values = axis.get("options") if isinstance(axis, dict) else axis
        if isinstance(values, list | tuple):
            models = [{**m, key: value} for m in models for value in values]
    for trial_model in models:
        fixed = fixed_model_source({"model": trial_model})
        if fixed is not None:
            raise ValueError(tr("sweep.model_source_fixed", field=fixed))


def validate_search_block(config: ExperimentConfig) -> None:
    """:func:`validate_name_axis` for a classification ``grid_search`` or ``random_search``.

    Any other block has no axes to check.

    Raises:
        ValueError: naming the field that wins over ``model.name``.
    """
    if config.block == "grid_search" and config.grid_search is not None:
        axes = config.grid_search.hyperparameters
    elif config.block == "random_search" and config.random_search is not None:
        axes = config.random_search.search_space
    else:
        return
    validate_name_axis(config.model_dump(mode="json"), axes)


def validate_model_names(
    config_type: Any, base_config_dict: dict[str, Any], model_names: list[str]
) -> None:
    """Refuse a comparison that would not train the architectures it names.

    First, a base config whose ``model.custom_model`` or ``model.timm_model`` is
    set: the model factory builds that source and ignores ``model.name``, so each
    trial would train the same model under a different name (ADR-265).

    Then the architectures the task config rejects, before any of them trains.

    Each name is checked as its trial would check it: the base config with
    ``model.name`` overridden, validated by the task's own config class. Only
    errors under ``model`` count, so a problem elsewhere in the base config is
    not blamed on the names.

    Raises:
        ValueError: naming the field that fixes the model and what to do about
            it; or naming every rejected architecture, and the task config's
            reason for the first one.
    """
    fixed = fixed_model_source(base_config_dict)
    if fixed is not None:
        raise ValueError(tr("compare.model_source_fixed", field=fixed))
    reasons: dict[str, str] = {}
    for arch in dict.fromkeys(model_names):
        try:
            config_type.model_validate(_trial_config(base_config_dict, arch))
        except ValidationError as exc:
            model_errors = [e for e in exc.errors() if e["loc"][:1] == ("model",)]
            if model_errors:
                reasons[arch] = _reason(model_errors[0])
    if reasons:
        first = next(iter(reasons))
        raise ValueError(
            tr(
                "compare.model_names_invalid",
                names=", ".join(reasons),
                first=first,
                reason=reasons[first],
            )
        )


def run_model_comparison(
    runner: TaskRunner,
    base_config_dict: dict[str, Any],
    model_names: list[str],
    metric: str,
    direction: Literal["higher", "lower"] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[ComparisonTrial]:
    """Train each architecture via ``runner`` and return trials ranked by ``metric``.

    Successful trials come first, sorted by ``metric`` descending (higher is
    better — the convention for every task's primary metric: accuracy, r2, miou,
    map50); failed trials keep their order at the end. GPU memory is released
    between architectures so a long sweep doesn't accumulate VRAM.

    A stop carried by the runner (ADR-111) cuts the architecture in flight at
    its epoch boundary and starts no further architecture. Only an
    architecture the runner reports as cut is recorded as ``stopped``, outside
    the ranking; one that finished although the stop arrived during it counts.

    ``progress_callback`` receives the live stream: each architecture as one unit,
    announced, its epochs, and closed (``UnitProgress``), then a single ``end``.

    Raises:
        ValueError: when the task does not accept one of ``model_names`` (see
            :func:`validate_model_names`); nothing has trained then.
    """
    validate_model_names(runner.config_type, base_config_dict, model_names)
    token = runner_cancel_token(runner)
    trials: list[ComparisonTrial] = []
    progress = UnitProgress(progress_callback, len(model_names))

    for index, arch in enumerate(model_names):
        trial = ComparisonTrial(model_arch=arch)
        progress.start(runner, index, {"model.name": arch})
        try:
            cfg = runner.config_type.model_validate(
                _trial_config(base_config_dict, arch)
            )
            result: RunResult = runner.run(cfg)
            trial.status = result.status
            trial.metrics = runner.metrics(result)
            trial.training_time_s = result.training_time_s
            trial.error = result.error
            trial.run_dir = str(result.run_dir) if result.run_dir else None
            if result.stopped and result.status == "success":
                trial.status = STOPPED
                trial.error = STOPPED_NOTE
                discard_cut_unit_resume(result)
            elif result.status == "success":
                logger.info(
                    "Comparison: {} succeeded — {}={}",
                    arch,
                    metric,
                    trial.metrics.get(metric),
                )
            else:
                logger.warning("Comparison: {} failed — {}", arch, result.error)
        except Exception as exc:  # noqa: BLE001
            trial.error = str(exc)
            logger.warning("Comparison: {} failed — {}", arch, exc)
        finally:
            progress.finish(runner, index, trial.status)
            _release_trial_memory()
        trials.append(trial)
        if is_cancelled(token):
            logger.info(
                "Comparison stopped after {} of {} architectures.",
                len(trials),
                len(model_names),
            )
            break
    progress.end(len(trials))

    successful = [t for t in trials if t.status == "success"]
    failed = [t for t in trials if t.status != "success"]
    resolved = direction or runner_metric_direction(runner, metric)
    ranked = rank_by_metric(successful, lambda t: t.metrics.get(metric), resolved)
    return ranked + failed


def _release_trial_memory() -> None:
    """Release unused CPU and available CUDA memory between architectures."""
    gc.collect()
    # torch is imported here, not at module load, so the GUI starts without it (#202).
    try:  # torch is the heavy hardware extra; the cache flush is best-effort.
        import torch
    except ImportError:  # pragma: no cover - torch is always present in practice
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [
    "ComparisonTrial",
    "fixed_model_source",
    "run_model_comparison",
    "validate_model_names",
    "validate_name_axis",
    "validate_search_block",
]
