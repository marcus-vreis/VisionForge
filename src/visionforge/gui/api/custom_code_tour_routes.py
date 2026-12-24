"""The code of a researcher's own task, for the "Código" tab (ADR-173, ADR-058).

``GET /api/custom/{key}/code-tour`` sends the sections of a registered custom
task, read with ``inspect`` from its own class. ``custom_task_routes`` includes
this router. On a server that allows a person's own code (class ``code``) the
sections come from that person's index: the child that inspected the file read
them, and the server only words them (ADR-255).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from visionforge.core.custom_code_tour import custom_code_sections, custom_code_tour
from visionforge.gui.api.code_tour_routes import CodeSection
from visionforge.gui.api.http_responses import NOT_FOUND_TEXT, TAG_CUSTOM_TASKS
from visionforge.gui.api.user_task_routes import own_root
from visionforge.gui.api.user_task_store import stored_task
from visionforge.tasks.registry import get_task
from visionforge.utils.messages import tr

router = APIRouter()


@router.get(
    "/custom/{key}/code-tour",
    responses={404: {"description": NOT_FOUND_TEXT}},
    tags=[TAG_CUSTOM_TASKS],
)
def custom_task_code_tour(key: str, request: Request) -> list[CodeSection]:
    """The functions of a custom task, as they are in the researcher's file.

    A hook whose source cannot be read comes as a section with a note that says
    so, not as an error.
    """
    root = own_root(request)
    if root is not None:
        return _own_code_tour(root, key)
    try:
        info = get_task(key)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0] if exc.args else str(exc)) from exc
    if info.spec_cls is None:
        raise HTTPException(404, str(key))
    return [
        CodeSection.model_validate(item) for item in custom_code_tour(info.spec_cls)
    ]


def _own_code_tour(root: Path, key: str) -> list[CodeSection]:
    """The tour the inspecting child stored for the person's task ``key``."""
    stored = stored_task(root, key)
    if stored is None:
        raise HTTPException(404, tr("user_task.unknown", key=key))
    if not stored.code_tour:
        raise HTTPException(404, tr("user_task.no_tour"))
    parts = [section.model_dump() for section in stored.code_tour]
    return [CodeSection.model_validate(item) for item in custom_code_sections(parts)]
