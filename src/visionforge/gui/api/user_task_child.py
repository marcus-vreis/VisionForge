"""What runs in the child process to read a person's task files (ADR-255).

``describe_tasks`` is the only place a server's process tree imports code a
person brought, and it is called through ``job_process.run_in_child``: behind
the operator's sandbox command, with the scrubbed environment and the working
folder of any other job. It returns plain data.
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


__all__ = ["describe_tasks"]
