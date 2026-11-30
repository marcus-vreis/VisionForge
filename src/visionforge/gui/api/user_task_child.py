"""What runs in the child process with a person's task files (ADR-255).

``describe_tasks`` and ``run_user_task`` are the only places a server's process
tree imports code a person brought, and both are called through
``job_process.run_in_child``: behind the operator's sandbox command, with the
scrubbed environment and the working folder of any other job. They return
plain data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visionforge.tasks.base import TaskSpec
from visionforge.tasks.registry import (
    clear_task_registry,
    import_task_file,
    registered_tasks,
)


def describe_tasks(directory: str) -> dict[str, Any]:
    """Import every ``<name>.py`` of ``directory`` and say what each registers.

    Returns ``{"tasks": [...], "errors": {file name: why it did not import}}``;
    a task carries its descriptor, the file it came from, the JSON Schema of
    its Config and whether it owns its training loop.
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

    clear_task_registry()
    error = import_task_file(Path(directory) / source)
    if error is not None:
        raise RuntimeError(f"{source} could not be imported: {error}")
    info = next((task for task in registered_tasks() if task.key == key), None)
    if info is None or info.spec_cls is None:
        raise RuntimeError(f"{source} does not register the task '{key}'")
    cfg = info.spec_cls.Config.model_validate(config)
    result = GenericTaskEngine(info, cfg).run(progress_callback, cancel_token)
    return {
        "metrics": result.metrics,
        "best_epoch": result.best_epoch,
        "total_epochs": result.total_epochs,
        "device_used": result.device_used,
        "run_dir": str(result.run_dir),
        # True only when the stop cut the training (ADR-111).
        "stopped": result.stopped,
    }


__all__ = ["describe_tasks", "run_user_task"]
