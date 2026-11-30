"""Server mode: a run of a person's own task, trained in a job's child (ADR-255).

``POST /api/custom/{key}/run`` on a server that allows a person's own code
comes here instead of to the registry of ``user_tasks/``. The task is one of
the signed-in person's index; its file is imported, its config validated and
the training run by ``user_task_child.run_user_task`` in the job's child,
behind the operator's sandbox. The server keeps the queue, the events and the
report, and checks the report as data.

A run of a person's own code writes apart from the runs of the built-in tasks
(``<profile>/models/own_code`` and ``<profile>/own_code``), and those are the
only folders its sandbox may write: the files of the other runs, which the
server's own actions load, stay out of its reach. No checkpoint action is
taken on a run from there (``is_own_code_run``).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from visionforge.core.run_trackers import TrackerFactory
from visionforge.gui.api import submission
from visionforge.gui.api.dataset_scope import DatasetScope, current_scope
from visionforge.gui.api.execution import _job_state
from visionforge.gui.api.job_call import ChildCallFailed, call_in_job
from visionforge.gui.api.job_wrapper import JobFolders
from visionforge.gui.api.profiles import OUTPUT_SUBDIRS, Profile
from visionforge.gui.api.schemas import RunResponse
from visionforge.gui.api.tracker_exports import exported
from visionforge.gui.api.user_task_child import run_user_task
from visionforge.gui.api.user_task_store import StoredTask, stored_task, tasks_dir
from visionforge.utils.messages import tr

# Where the runs of a person's own code live, under ``models`` (the History
# reads there) and, for the other outputs, beside it.
OWN_RUNS = "own_code"

_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


class TaskRunReport(BaseModel):
    """What a run of a person's task returns from the child, checked as data."""

    metrics: dict[str, float | None] = Field(max_length=256)
    best_epoch: int | None = None
    total_epochs: int = 0
    device_used: str = Field(default="", max_length=120)
    run_dir: str
    stopped: bool = False


def own_code_outputs(root: Path) -> dict[str, str]:
    """``output.*`` of a run of a person's own task, absolute, apart from the rest."""
    base = root.absolute()
    paths = {"models_dir": base / "models" / OWN_RUNS}
    paths.update(
        {
            f"{sub}_dir": base / OWN_RUNS / sub
            for sub in OUTPUT_SUBDIRS
            if sub != "models"
        }
    )
    return {name: path.as_posix() for name, path in paths.items()}


def own_code_folders(root: Path, scope: DatasetScope | None) -> JobFolders:
    """What the sandbox of such a job may write (its own outputs) and read."""
    readable = scope.readable if scope is not None else ()
    return JobFolders(
        write=tuple(Path(path) for path in own_code_outputs(root).values()),
        read=(*readable, tasks_dir(root).absolute()),
    )


def is_own_code_run(run_dir: Path, profile: Profile) -> bool:
    """True for a run folder written by a person's own code."""
    own = (profile.models_dir / OWN_RUNS).resolve()
    return run_dir.resolve().is_relative_to(own)


def own_code_config(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """``config`` with its ``output`` forced to the person's own-code folders.

    Raises:
        HTTPException: 422 for a relative ``data.base_dir``, which the child
            would resolve against its temporary working folder.
    """
    data = config.get("data")
    base_dir = data.get("base_dir") if isinstance(data, dict) else None
    if isinstance(base_dir, str) and base_dir and not Path(base_dir).is_absolute():
        raise HTTPException(422, tr("user_task.relative_base_dir"))
    given = config.get("output")
    return {
        **config,
        # Where a run writes is not the browser's to say (ADR-114).
        "output": {
            **(given if isinstance(given, dict) else {}),
            **own_code_outputs(root),
        },
    }


def own_task_or_404(root: Path, key: str) -> StoredTask:
    """The signed-in person's stored task ``key``.

    Raises:
        HTTPException: 404 for a task this person does not have.
    """
    task = stored_task(root, key)
    if task is None:
        raise HTTPException(404, tr("user_task.unknown", key=key))
    return task


def run_label(config: dict[str, Any], key: str) -> str:
    """The run's name: the config's, when it is a plain name; the task's key otherwise."""
    name = config.get("name")
    return name if isinstance(name, str) and _LABEL_RE.fullmatch(name) else key


def inside_folder(path: str, folder: Path) -> bool:
    """True when ``path``, a string a job's child reported, is inside ``folder``.

    The string is judged before the filesystem sees it: resolving a path the
    person's code chose would make the server open it, and on Windows a UNC
    path opens a connection to a host of their choosing.
    """
    named = Path(path)
    if not named.is_absolute() or ".." in named.parts:
        return False
    own = folder.resolve()
    if not (named.is_relative_to(folder.absolute()) or named.is_relative_to(own)):
        return False
    return named.resolve().is_relative_to(own)


def checked_report(raw: Any, root: Path) -> TaskRunReport:
    """The child's report, with a run folder that is one of this person's own.

    Raises:
        ValueError: for anything else.
    """
    try:
        report = TaskRunReport.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ValueError(f"{where}: {first['msg']}") from None
    if not inside_folder(report.run_dir, root / "models" / OWN_RUNS):
        raise ValueError("run_dir is outside the person's own runs")
    return report


async def execute_user_task(
    root: Path, task: StoredTask, config: dict[str, Any], run_id: str
) -> None:
    """Train ``task`` in the job's child and store what it reports."""
    state = _job_state(run_id)
    loop = asyncio.get_running_loop()
    queue = state.log

    def put_event(event: dict[str, Any]) -> None:
        if queue is not None:
            asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    try:
        if not state.isolated:
            # ``call_in_job`` would run the function in a thread of the server.
            raise RuntimeError("a person's own task only runs in a job's child process")
        logger.info("GUI: Starting own task '{}' run {} (child)", task.key, run_id)
        raw = await call_in_job(
            run_id,
            run_user_task,
            str(tasks_dir(root).absolute()),
            task.source,
            task.key,
            config,
            progress_callback=put_event,
            cancel_token=state.token,
        )
        report = checked_report(raw, root)
        state.run = {
            "run_id": run_id,
            "status": "completed",
            "error": None,
            "report": {"task": f"custom:{task.key}", **report.model_dump()},
            "run_dir": report.run_dir,
        }
        logger.success("GUI: Own task {} completed.", run_id)
    except Exception as exc:  # noqa: BLE001 - the run records it
        logger.warning("GUI: Own task {} failed: {}", run_id, exc)
        worded = isinstance(exc, ChildCallFailed)
        error = str(exc) if worded else f"{type(exc).__name__}: {exc}"
        state.run = {
            "run_id": run_id,
            "status": "failed",
            "error": error or tr("run.no_message"),
            "report": None,
            "run_dir": None,
        }
    finally:
        if queue is not None:
            await queue.put(None)


def submit_user_task(
    root: Path,
    key: str,
    config: dict[str, Any],
    profile: Profile,
    trackers: tuple[TrackerFactory, ...],
    execute: Callable[..., Any] = execute_user_task,
) -> RunResponse:
    """Queue a run of the signed-in person's task ``key``.

    The config is validated against the task's own Config in the child, where
    the class is: a config it refuses fails the run with Pydantic's message.

    Raises:
        HTTPException: 404 for a task this person does not have.
    """
    task = own_task_or_404(root, key)
    scoped = own_code_config(root, config)
    label = run_label(config, key)
    run_id = f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    return submission._submit_job(
        run_id,
        label,
        f"custom:{task.key}",
        "simple",
        lambda: exported(execute(root, task, scoped, run_id), run_id, trackers),
        stop_at=None if task.owns_loop else "epoch",
        profile=profile,
        folders=own_code_folders(root, current_scope()),
    )


__all__ = [
    "OWN_RUNS",
    "TaskRunReport",
    "checked_report",
    "execute_user_task",
    "inside_folder",
    "is_own_code_run",
    "own_code_config",
    "own_code_folders",
    "own_code_outputs",
    "own_task_or_404",
    "run_label",
    "submit_user_task",
]
