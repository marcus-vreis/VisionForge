"""What runs in the child process with a person's task files (ADR-255).

``describe_tasks``, ``run_user_task`` and ``run_user_strategy`` are the only
places a server's process tree imports code a person brought, and all three
are called through ``job_process.run_in_child``: behind the operator's sandbox
command, with the scrubbed environment and the working folder of any other
job. They return plain data, which the server checks before it uses it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visionforge.core.custom_code_tour import custom_code_parts
from visionforge.core.run_groups import HISTORY_ERROR_KEY
from visionforge.core.strict_json import json_safe
from visionforge.gui.api.user_task_store import trimmed_tour
from visionforge.tasks.base import TaskSpec
from visionforge.tasks.registry import (
    clear_task_registry,
    import_task_file,
    registered_tasks,
)

# What the server's report models accept of a unit's text and of its overrides;
# the child cuts to the first and the server refuses past the second up front.
MAX_TEXT_CHARS = 4000
MAX_OVERRIDE_KEYS = 64
# The free texts of a report: a unit's error and why the History entry was not
# written (ADR-278).
_TEXT_KEYS = frozenset({"error", HISTORY_ERROR_KEY})


def describe_tasks(directory: str) -> dict[str, Any]:
    """Import every ``<name>.py`` of ``directory`` and say what each registers.

    Returns ``{"tasks": [...], "errors": {file name: why it did not import}}``;
    a task carries its descriptor, the file it came from, the JSON Schema of
    its Config, whether it owns its training loop and what its code tour shows.
    """
    clear_task_registry()
    tasks: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.py")):
        known = {info.key: info.spec_cls for info in registered_tasks()}
        error = import_task_file(path)
        if error is not None:
            errors[path.name] = error
            continue
        try:
            tasks += [
                _described(info, path.name)
                for info in registered_tasks()
                if known.get(info.key) is not info.spec_cls
            ]
        except Exception as exc:  # noqa: BLE001 - a Config that has no schema names its file
            errors[path.name] = f"{type(exc).__name__}: {exc}"
    return {"tasks": tasks, "errors": errors}


def _described(info: Any, source: str) -> dict[str, Any]:
    spec_cls = info.spec_cls
    return {
        "key": info.key,
        "label": info.label,
        "accent": info.accent,
        "description": info.description,
        "metrics": dict(info.metrics),
        "primary_metric": info.primary_metric,
        "owns_loop": spec_cls.run is not TaskSpec.run,
        "source": source,
        "config_schema": spec_cls.Config.model_json_schema(),
        # Read here, where the class is: the server never imports it (ADR-255).
        "code_tour": trimmed_tour(custom_code_parts(spec_cls)),
    }


def run_user_task(
    directory: str,
    source: str,
    key: str,
    config: dict[str, Any],
    progress_callback: Any = None,
    cancel_token: Any = None,
) -> dict[str, Any]:
    """Import ``source``, validate ``config`` against task ``key`` and train it.

    Raises:
        RuntimeError: the file no longer imports or no longer registers ``key``.
        pydantic.ValidationError: the config is not one the task accepts.
    """
    from visionforge.tasks.engine import GenericTaskEngine

    info = _imported_task(directory, source, key)
    cfg = info.spec_cls.Config.model_validate(config)
    result = GenericTaskEngine(info, cfg).run(progress_callback, cancel_token)
    return {
        "metrics": json_safe(result.metrics),
        "best_epoch": result.best_epoch,
        "total_epochs": result.total_epochs,
        "device_used": result.device_used,
        "run_dir": str(result.run_dir),
        # True only when the stop cut the training (ADR-111).
        "stopped": result.stopped,
    }


def _imported_task(directory: str, source: str, key: str) -> Any:
    """The registered task ``key`` of ``source``, imported here and nowhere else.

    Raises:
        RuntimeError: the file no longer imports or no longer registers ``key``.
    """
    clear_task_registry()
    error = import_task_file(Path(directory) / source)
    if error is not None:
        raise RuntimeError(f"{source} could not be imported: {error}")
    info = next((task for task in registered_tasks() if task.key == key), None)
    if info is None or info.spec_cls is None:
        raise RuntimeError(f"{source} does not register the task '{key}'")
    return info


def run_user_strategy(
    directory: str,
    source: str,
    key: str,
    strategy: str,
    config: dict[str, Any],
    request: dict[str, Any],
    run_id: str,
    progress_callback: Any = None,
    cancel_token: Any = None,
) -> dict[str, Any]:
    """Run a sweep, replicate set or paired comparison of task ``key`` to its report.

    The whole job runs here: the config validated against the task's own
    Config, the orchestrator, and the summary files and History group, which
    land under the config's ``output`` folders.

    Raises:
        RuntimeError: the file no longer imports or no longer registers ``key``.
        ValueError: an unknown ``strategy``, or a request the task's config
            cannot take (a search path or override it lacks, repeated seeds).
        pydantic.ValidationError: the config is not one the task accepts.
    """
    from visionforge.core.task_runner import give_cancel_token
    from visionforge.tasks.runner import CustomTaskRunner

    run = _STRATEGIES.get(strategy)
    if run is None:
        raise ValueError(f"unknown strategy '{strategy}'")
    info = _imported_task(directory, source, key)
    runner = CustomTaskRunner(info)
    give_cancel_token(runner, cancel_token)
    complete = info.spec_cls.Config.model_validate(config).model_dump(mode="json")
    job = _Job(runner, complete, request, run_id, progress_callback, cancel_token)
    return bounded_report(run(job))


def bounded_report(report: dict[str, Any]) -> dict[str, Any]:
    """``report`` with error texts cut to the server's limit and no NaN or infinity.

    The texts are every unit's ``error`` and the job's ``history_error``
    (ADR-278).

    ``core`` stores ``str(exc)`` whole and a metric may come back non-finite
    (ADR-061); either would make the server refuse or fail to serve a report
    that is otherwise honest. The summary files keep the full text.
    """
    bounded: dict[str, Any] = _cut_errors(json_safe(report))
    return bounded


def _cut_errors(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _cut(item)
            if key in _TEXT_KEYS and isinstance(item, str)
            else _cut_errors(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_cut_errors(item) for item in value]
    return value


def _cut(text: str) -> str:
    if len(text) <= MAX_TEXT_CHARS:
        return text
    return text[: MAX_TEXT_CHARS - 1] + "…"


@dataclass(frozen=True)
class _Job:
    """One strategy job in the child: what every orchestrator and finisher needs."""

    runner: Any
    config: dict[str, Any]
    request: dict[str, Any]
    run_id: str
    progress: Any
    token: Any

    @property
    def models_dir(self) -> Path:
        """Where the group's History entry goes: the config's own models folder."""
        return Path(self.config["output"]["models_dir"])

    @property
    def metric(self) -> str:
        """The metric the server resolved, else the task's primary one."""
        return str(self.request.get("metric") or self.runner.primary_metric())

    def seeds(self) -> list[int]:
        """The request's seeds, else ``n_replicates`` from ``training.seed``."""
        from visionforge.core.run_groups import resolve_seeds

        return resolve_seeds(
            self.config, self.request.get("seeds"), self.request["n_replicates"]
        )


def _sweep(job: _Job) -> dict[str, Any]:
    from visionforge.core.run_groups import finish_sweep
    from visionforge.core.sweep import run_sweep, validate_sweep_space
    from visionforge.core.task_runner import require_validation_selection

    req = job.request
    require_validation_selection(job.runner)
    validate_sweep_space(job.config, list(req["search_space"]))
    trials = run_sweep(
        job.runner,
        job.config,
        req["search_space"],
        mode=req["mode"],
        metric=job.metric,
        n_trials=req["n_trials"],
        seed=req["seed"],
        progress_callback=job.progress,
    )
    return finish_sweep(
        trials,
        runner=job.runner,
        config=job.config,
        search_space=req["search_space"],
        mode=req["mode"],
        n_trials=req["n_trials"],
        metric=job.metric,
        run_id=job.run_id,
        token=job.token,
        models_dir=job.models_dir,
    )


def _replicates(job: _Job) -> dict[str, Any]:
    from visionforge.core.replicates import run_replicates
    from visionforge.core.run_groups import finish_replicates

    seeds = job.seeds()
    trials = run_replicates(
        job.runner, job.config, seeds, job.metric, progress_callback=job.progress
    )
    return finish_replicates(
        trials,
        seeds=seeds,
        metric=job.metric,
        config=job.config,
        run_id=job.run_id,
        token=job.token,
        models_dir=job.models_dir,
    )


def _replicated_comparison(job: _Job) -> dict[str, Any]:
    from visionforge.core.replicated_comparison import run_replicated_comparison
    from visionforge.core.run_groups import finish_replicated_comparison

    variants = job.request["variants"]
    seeds = job.seeds()
    raw = run_replicated_comparison(
        job.runner,
        job.config,
        variants,
        seeds,
        job.metric,
        alpha=job.request["alpha"],
        progress_callback=job.progress,
    )
    return finish_replicated_comparison(
        raw,
        n_planned=len(variants) * len(seeds),
        config=job.config,
        run_id=job.run_id,
        token=job.token,
        models_dir=job.models_dir,
    )


# The strategies ``user_task_strategies`` sends by name; any other is refused.
_STRATEGIES: dict[str, Callable[[_Job], dict[str, Any]]] = {
    "sweep": _sweep,
    "replicates": _replicates,
    "replicated-comparison": _replicated_comparison,
}


__all__ = [
    "MAX_OVERRIDE_KEYS",
    "MAX_TEXT_CHARS",
    "bounded_report",
    "describe_tasks",
    "run_user_strategy",
    "run_user_task",
]
