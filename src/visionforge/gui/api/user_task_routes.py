"""Server mode: a person's own task files (ADR-255).

- ``GET /api/custom-sources`` lists the task files this person keeps and the
  tasks they register.
- ``PUT /api/custom-sources/{name}`` keeps a file's text, has a child process
  import it (``inspect``) and records what it registers. A file that does not
  import, or registers no task, is not kept: the answer is 422 with the
  child's own error, and what was there before stays.
- ``DELETE /api/custom-sources/{name}`` removes one and its tasks.

``set_own_hidden`` hides or restores the tab of one of the person's tasks for
``POST /api/custom/{key}/hide`` and ``/unhide``, under the same lock, so a file
sent or deleted meanwhile cannot leave a key hidden that the index lost.

They answer only on a server started with ``--allow-user-code`` (the gate
closes them otherwise, class ``code``); on a local install nobody has a folder
of their own and each answers 404, as the upload routes do. The server's own
process imports none of this code.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from visionforge.core.cancellation import CancellationToken
from visionforge.gui.api import job_wire
from visionforge.gui.api.http_responses import (
    NOT_FOUND_TEXT,
    TAG_CUSTOM_TASKS,
    UNPROCESSABLE_TEXT,
)
from visionforge.gui.api.job_call import call_spec
from visionforge.gui.api.job_process import run_in_child
from visionforge.gui.api.job_wrapper import JobFolders, job_folders
from visionforge.gui.api.schemas import TaskDescriptor
from visionforge.gui.api.user_task_child import describe_tasks
from visionforge.gui.api.user_task_store import (
    MAX_INDEX_BYTES,
    MAX_SOURCE_BYTES,
    StoredTask,
    UserTaskError,
    prune_hidden,
    read_hidden,
    read_index,
    read_source,
    remove_source,
    set_hidden,
    source_path,
    sources,
    stored_task,
    stored_tasks,
    tasks_dir,
    write_index,
    write_source,
)
from visionforge.gui.server_mode import mode_of
from visionforge.utils.messages import tr

# How long importing a person's task files may take: torch loads, nothing trains.
INSPECT_TIMEOUT_S = 120.0
# The longest answer an inspection may send: an index's worth and its wrapping.
INSPECT_MAX_LINE = 2 * MAX_INDEX_BYTES

router = APIRouter()
# One change at a time per person: a second file sent while the first is being
# inspected would be judged by an inspection that did not read it.
_LOCKS: dict[Path, asyncio.Lock] = {}


class SourceBody(BaseModel):
    """The text of one task file."""

    source: str = Field(min_length=1, max_length=MAX_SOURCE_BYTES)


class OwnTaskDescriptor(TaskDescriptor):
    """A task of the person's index, its file (``<name>.py``) and whether it is hidden."""

    source: str
    hidden: bool = False


class UserTasksResponse(BaseModel):
    """The task files a person keeps on the server and the tasks they register."""

    sources: list[str]
    tasks: list[OwnTaskDescriptor]


def own_root(request: Request) -> Path | None:
    """The signed-in person's profile folder where their own code is allowed."""
    root = getattr(request.state, "vf_root", None)
    if root is None or not mode_of(request.app).user_code:
        return None
    return Path(root)


def _root_or_404(request: Request) -> Path:
    root = own_root(request)
    if root is None:
        raise HTTPException(404, tr("user_task.off"))
    return root


def descriptor(task: StoredTask) -> TaskDescriptor:
    """What the task bar shows for one stored task."""
    return TaskDescriptor(
        key=task.key,
        label=task.label,
        accent=task.accent,
        description=task.description,
        custom=True,
        metrics=dict(task.metrics),
        primary_metric=task.primary_metric,
    )


def _listing(root: Path) -> UserTasksResponse:
    hidden = read_hidden(root)
    return UserTasksResponse(
        sources=sources(root),
        tasks=[
            OwnTaskDescriptor(
                **descriptor(t).model_dump(), source=t.source, hidden=t.key in hidden
            )
            for t in read_index(root)
        ],
    )


def visible_tasks(root: Path) -> list[TaskDescriptor]:
    """The task bar's descriptors of the person's tasks whose tab is not hidden."""
    hidden = read_hidden(root)
    return [descriptor(t) for t in read_index(root) if t.key not in hidden]


async def set_own_hidden(root: Path, key: str, hidden: bool) -> bool:
    """Hide or restore the tab of the person's task ``key``; True when it changed.

    Raises:
        HTTPException: 404 when hiding a task this person does not have.
    """
    async with _LOCKS.setdefault(root, asyncio.Lock()):
        if hidden and stored_task(root, key) is None:
            raise HTTPException(404, tr("user_task.unknown", key=key))
        return set_hidden(root, key, hidden)


def _nothing(_event: dict[str, Any]) -> None:
    return None


async def inspect(root: Path) -> tuple[list[StoredTask], dict[str, str]]:
    """Have a child import the person's task files; the tasks and each file's error.

    Raises:
        UserTaskError: the child did not end, failed, or sent something that is
            not a list of tasks.
    """
    folder = tasks_dir(root).absolute()
    spec = call_spec(describe_tasks, (str(folder),), {}, None)
    # A sandbox in front of the child (ADR-254) is told this folder to read.
    with job_folders(JobFolders(read=(folder,))):
        try:
            outcome = await asyncio.wait_for(
                run_in_child(
                    spec, _nothing, CancellationToken(), max_line=INSPECT_MAX_LINE
                ),
                INSPECT_TIMEOUT_S,
            )
        except TimeoutError:
            raise UserTaskError(
                tr("user_task.inspect_timeout", seconds=int(INSPECT_TIMEOUT_S))
            ) from None
    if outcome.status != "completed":
        raise UserTaskError(tr("user_task.inspect_failed", error=outcome.error or ""))
    try:
        described = job_wire.load_value(outcome.result)
    except (ValueError, TypeError) as exc:
        # Not what describe_tasks sends: the file wrote an answer of its own.
        raise UserTaskError(tr("user_task.bad_answer", detail=str(exc))) from None
    if not isinstance(described, dict) or not isinstance(described.get("errors"), dict):
        raise UserTaskError(tr("user_task.inspect_failed", error="bad answer"))
    errors = {str(k): str(v) for k, v in described["errors"].items()}
    return stored_tasks(described.get("tasks")), errors


def _restore(root: Path, name: str, previous: str | None) -> None:
    if previous is None:
        remove_source(root, name)
    else:
        write_source(root, name, previous)


@router.get(
    "/custom-sources",
    responses={404: {"description": NOT_FOUND_TEXT}},
    tags=[TAG_CUSTOM_TASKS],
)
async def list_sources(request: Request) -> UserTasksResponse:
    """The signed-in person's task files and the tasks they register."""
    return _listing(_root_or_404(request))


@router.put(
    "/custom-sources/{name}",
    responses={
        404: {"description": NOT_FOUND_TEXT},
        422: {"description": UNPROCESSABLE_TEXT},
    },
    tags=[TAG_CUSTOM_TASKS],
)
async def put_source(
    name: str, body: SourceBody, request: Request
) -> UserTasksResponse:
    """Keep one task file and record the tasks it registers.

    Raises:
        HTTPException: 404 where a person's own code is not allowed; 422 for a
            bad name, a file too large, too many files, a file that does not
            import or one that registers no task.
    """
    root = _root_or_404(request)
    async with _LOCKS.setdefault(root, asyncio.Lock()):
        try:
            previous = read_source(root, name)
            write_source(root, name, body.source)
        except UserTaskError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            tasks, errors = await inspect(root)
            file = source_path(root, name).name
            if file in errors:
                raise UserTaskError(
                    tr("user_task.import_failed", file=file, error=errors[file])
                )
            if not any(task.source == file for task in tasks):
                raise UserTaskError(tr("user_task.no_task", file=file))
            # A file that imported before and did not this time (the network
            # it reads, another file it leans on) keeps the tasks it had.
            kept = [
                task
                for task in read_index(root)
                if task.source in errors and task.source != file
            ]
            write_index(root, [*kept, *tasks])
            prune_hidden(root)
        except UserTaskError as exc:
            _restore(root, name, previous)
            raise HTTPException(422, str(exc)) from exc
        except BaseException:
            _restore(root, name, previous)
            raise
        return _listing(root)


@router.delete(
    "/custom-sources/{name}",
    responses={
        404: {"description": NOT_FOUND_TEXT},
        422: {"description": UNPROCESSABLE_TEXT},
    },
    tags=[TAG_CUSTOM_TASKS],
)
async def delete_source(name: str, request: Request) -> UserTasksResponse:
    """Remove one task file and the tasks it registered.

    Raises:
        HTTPException: 404 for a file this person does not keep; 422 for a bad
            name.
    """
    root = _root_or_404(request)
    async with _LOCKS.setdefault(root, asyncio.Lock()):
        try:
            file = source_path(root, name).name
            removed = remove_source(root, name)
        except UserTaskError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not removed:
            raise HTTPException(404, tr("user_task.not_found", name=name))
        # No import is needed to forget a file's tasks; a key another file
        # also registers comes back the next time a file is sent.
        write_index(root, [t for t in read_index(root) if t.source != file])
        prune_hidden(root)
        return _listing(root)


__all__ = [
    "INSPECT_TIMEOUT_S",
    "OwnTaskDescriptor",
    "SourceBody",
    "UserTasksResponse",
    "descriptor",
    "inspect",
    "own_root",
    "router",
    "set_own_hidden",
    "visible_tasks",
]
