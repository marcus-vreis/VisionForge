"""Run history endpoints (list, detail, delete), split out of ``routes.py`` (ADR-132).

No ``from __future__ import annotations``: ``ProfileDep`` is built inside the
builder, and FastAPI resolves string annotations against module globals only.
"""

import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from loguru import logger

from visionforge.core.dataset_fingerprint import dataset_identity
from visionforge.core.history_keys import upgrade_run_history
from visionforge.core.public_run_record import without_local_paths
from visionforge.core.run_record_version import load_run_record
from visionforge.gui.api.attachment import attachment_headers
from visionforge.gui.api.evidence_routes import EvidenceExports
from visionforge.gui.api.execution import _LANES, _run_state
from visionforge.gui.api.folder_opener import can_reveal
from visionforge.gui.api.group_evidence import (
    is_replicate_group,
    read_group_children,
    render_group_evidence_markdown,
)
from visionforge.gui.api.http_responses import (
    BAD_REQUEST,
    BAD_REQUEST_TEXT,
    CONFLICT_TEXT,
    NOT_FOUND,
    NOT_FOUND_TEXT,
    SERVER_ERROR_TEXT,
    TAG_RUNS,
)
from visionforge.gui.api.profiles import PROFILE_HEADER, Profile
from visionforge.gui.api.run_history import (
    RUN_BAD_JSON_KEY,
    RUN_FILENAME,
    RUN_NOT_FOUND_KEY,
    load_runs,
    metric_directions,
    resume_status,
    run_span,
    run_task,
)
from visionforge.gui.api.schemas import (
    CometStatus,
    DatasetCleanup,
    DatasetInfo,
    MlflowStatus,
    RunDetail,
    RunSummary,
    RunWarning,
    WandbStatus,
)
from visionforge.gui.server_mode import mode_of
from visionforge.utils.messages import LANG_HEADER, parse_lang, tr, using_lang

# The header of a Python traceback and its frames, which are indented.
_PYTHON_TRACEBACK = re.compile(
    r"^.*Traceback \(most recent call last\):.*\n(?:(?:[ \t].*)?\n)*", re.M
)
_NATIVE_STACK = re.compile(r"^.*\(most recent call first\):", re.M)


def build_runs_router(
    find_run_dir: Callable[[str, Profile], Path | None],
    resolve_profile: Callable[[str | None], Profile],
    client_host: Callable[[Request], str | None],
    exports: EvidenceExports,
) -> APIRouter:
    """Build the history endpoints; routes.py owns the lookups, read per request.

    A delete asks the queue (``execution.py``, ADR-185) and ``exports`` whether
    the folder is still in use, so it refuses a run being written or exported.
    """
    router = APIRouter(tags=[TAG_RUNS])

    def profile_dep(
        x_vf_profile: Annotated[str | None, Header(alias=PROFILE_HEADER)] = None,
    ) -> Profile:
        return resolve_profile(x_vf_profile)

    ProfileDep = Annotated[Profile, Depends(profile_dep)]

    @router.get("/runs", responses={**BAD_REQUEST, **NOT_FOUND})
    async def list_runs(profile: ProfileDep) -> list[RunSummary]:
        """Return the profile's historical runs sorted by started_at descending."""
        return load_runs(profile.models_dir.resolve())

    @router.get(
        "/runs/{run_id}",
        responses={
            400: {"description": BAD_REQUEST_TEXT},
            404: {"description": NOT_FOUND_TEXT},
            500: {"description": SERVER_ERROR_TEXT},
        },
    )
    async def get_run_detail(
        run_id: str, request: Request, profile: ProfileDep
    ) -> RunDetail:
        """Return the full run.json for a specific run_id."""
        run_dir = find_run_dir(run_id, profile)
        if run_dir is None:
            raise HTTPException(404, tr(RUN_NOT_FOUND_KEY, run_id=run_id))
        # In server mode the client is the login proxy, never the person's machine.
        host = None if mode_of(request.app).enabled else client_host(request)
        return _build_run_detail(run_dir, _read_run_json(run_dir), host)

    @router.get(
        "/runs/{run_id}/evidence_md",
        responses={
            400: {"description": BAD_REQUEST_TEXT},
            404: {"description": NOT_FOUND_TEXT},
            500: {"description": SERVER_ERROR_TEXT},
        },
    )
    async def export_group_evidence(
        run_id: str,
        profile: ProfileDep,
        x_vf_lang: Annotated[str | None, Header(alias=LANG_HEADER)] = None,
    ) -> Response:
        """Render a replicate group's evidence report (markdown), like the run card.

        English when the request names no language, as the card. Each seed's
        record is read only from inside the profile's models folder.
        """
        run_dir = find_run_dir(run_id, profile)
        if run_dir is None:
            raise HTTPException(404, tr(RUN_NOT_FOUND_KEY, run_id=run_id))
        data = _read_run_json(run_dir)
        if not is_replicate_group(data):
            raise HTTPException(400, tr("evidence.not_replicates", run_id=run_id))
        children = read_group_children(
            data, profile.models_dir, confine=not profile.is_default
        )
        with using_lang(parse_lang(x_vf_lang) or "en"):
            md = render_group_evidence_markdown(run_dir, data, children)
        filename = f"{data.get('experiment', run_dir.name)}_{run_dir.name}_evidence.md"
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers=attachment_headers(filename),
        )

    @router.delete(
        "/runs/{run_id}",
        responses={
            400: {"description": BAD_REQUEST_TEXT},
            404: {"description": NOT_FOUND_TEXT},
            409: {"description": CONFLICT_TEXT},
        },
    )
    async def delete_run(run_id: str, profile: ProfileDep) -> dict[str, str]:
        """Permanently remove a run directory and all its artifacts.

        Safety:
        - Must resolve to a directory under the profile's models folder (no path
          traversal), which is ``_MODELS_DIR`` for the default profile (ADR-114).
        - Refuses a run that is executing, queued (a resume writes into the old
          folder) or being exported, and holds exports off while it deletes.
        """
        run_dir = find_run_dir(run_id, profile)
        if run_dir is None:
            raise HTTPException(404, tr(RUN_NOT_FOUND_KEY, run_id=run_id))
        if not exports.reserve(run_dir):
            raise HTTPException(409, tr("run.delete_busy"))
        try:
            if _LANES.is_writing(run_id, run_dir, profile.slug):
                raise HTTPException(409, tr("run.delete_busy"))
            _delete_run_directory(run_id, run_dir, profile, _run_state(run_id))
        finally:
            exports.release(run_dir)
        return {"run_id": run_id, "status": "deleted"}

    return router


def _read_run_json(run_dir: Path) -> dict[str, Any]:
    """Read the run file and map parsing errors to the existing HTTP response."""
    try:
        # A newer contract version is refused here too, with its message (ADR-275).
        return load_run_record(run_dir / RUN_FILENAME)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, tr(RUN_BAD_JSON_KEY, error=exc)) from exc


def _run_dataset(data: dict[str, Any]) -> DatasetInfo | None:
    """Project the saved dataset identity and fingerprint into detail fields."""
    dataset_name, dataset_root = dataset_identity(data)
    if not dataset_name:
        return None
    fingerprint = data.get("dataset_fingerprint") or {}
    return DatasetInfo(
        name=dataset_name,
        root=dataset_root or "",
        n_files=fingerprint.get("n_files"),
        total_bytes=fingerprint.get("total_bytes"),
        method=fingerprint.get("method"),
        digest=fingerprint.get("digest") or None,
        note=fingerprint.get("note"),
    )


def _dataset_cleanup(data: dict[str, Any]) -> list[DatasetCleanup]:
    """The datasets deleted after the run (ADR-249); a damaged entry is skipped."""
    entries = data.get("dataset_cleanup")
    if not isinstance(entries, list):
        return []
    cleanup: list[DatasetCleanup] = []
    for entry in entries:
        try:
            cleanup.append(DatasetCleanup.model_validate(entry))
        except ValueError:
            continue
    return cleanup


def _run_warnings(data: dict[str, Any]) -> list[RunWarning]:
    """The warnings the run recorded (ADR-099); a damaged entry is skipped."""
    entries = data.get("warnings")
    if not isinstance(entries, list):
        return []
    warnings: list[RunWarning] = []
    for entry in entries:
        try:
            warnings.append(RunWarning.model_validate(entry))
        except ValueError:
            continue
    return warnings


def _run_error(data: dict[str, Any]) -> str | None:
    """Why the run failed (ADR-182), or None when the record does not say.

    The record keeps the message as it was raised. What is a traceback in it (a
    loader worker's, the native stack of a torch error) is left out, and a local
    path that ``without_local_paths`` recognizes is reduced to its final name.
    """
    error = data.get("error")
    if not isinstance(error, str):
        return None
    # A native stack ends the message; after a Python one comes its exception.
    message = _NATIVE_STACK.split(error, maxsplit=1)[0]
    message = _PYTHON_TRACEBACK.sub("", message).strip()
    return str(without_local_paths(message)) or None


def read_mlflow_status(run_dir: Path) -> MlflowStatus | None:
    """Read optional tracking diagnostics from a regular file inside the run."""
    sidecar = run_dir / "tracking.json"
    if sidecar.is_symlink():
        return None
    try:
        return MlflowStatus.model_validate_json(sidecar.read_bytes())
    except (OSError, ValueError):
        return None


def read_comet_status(run_dir: Path) -> CometStatus | None:
    """Read the optional Comet diagnostics from a regular file inside the run."""
    sidecar = run_dir / "comet.json"
    if sidecar.is_symlink():
        return None
    try:
        return CometStatus.model_validate_json(sidecar.read_bytes())
    except (OSError, ValueError):
        return None


def read_wandb_status(run_dir: Path) -> WandbStatus | None:
    """Read the optional W&B diagnostics from a regular file inside the run."""
    sidecar = run_dir / "wandb.json"
    if sidecar.is_symlink():
        return None
    try:
        return WandbStatus.model_validate_json(sidecar.read_bytes())
    except (OSError, ValueError):
        return None


def _build_run_detail(
    run_dir: Path, data: dict[str, Any], host: str | None
) -> RunDetail:
    """Build the full detail response from one saved run."""
    data = upgrade_run_history(data)
    status = data.get("status", "completed")
    started, finished = run_span(run_dir.name, data["timestamp"], status)
    resumable, configured_epochs = resume_status(run_dir, data)
    task = run_task(data)
    metrics: dict[str, Any] = data.get("metrics", {})
    history: list[dict[str, Any]] = data.get("history", [])
    return RunDetail(
        tracking=read_mlflow_status(run_dir),
        wandb=read_wandb_status(run_dir),
        comet=read_comet_status(run_dir),
        run_id=run_dir.name,
        experiment_name=data.get("experiment", run_dir.parent.name),
        status=status,
        started_at=started,
        finished_at=finished,
        device_used=data.get("device_used"),
        environment=data.get("environment", {}),
        run_dir=data.get("run_dir", str(run_dir.resolve())),
        config=data.get("config", {}),
        metrics=metrics,
        metric_cis=data.get("metric_cis", {}),
        history=history,
        artifacts=data.get("artifacts", {}),
        tests=data.get("tests", []),
        dataset=_run_dataset(data),
        resumable=resumable,
        configured_epochs=configured_epochs,
        stopped=bool(data.get("stopped")),
        group_id=data.get("group_id"),
        group=data.get("group") if isinstance(data.get("group"), dict) else None,
        dataset_cleanup=_dataset_cleanup(data),
        warnings=_run_warnings(data),
        error=_run_error(data),
        task=task,
        can_reveal=can_reveal(host),
        metric_directions=metric_directions(task, metrics, history),
    )


def _delete_run_directory(
    run_id: str, run_dir: Path, profile: Profile, run: dict[str, Any] | None
) -> None:
    """Reject active or unconfined runs before deleting their directory."""
    if (
        run is not None
        and run.get("status") == "running"
        and run.get("run_id") == run_id
    ):
        raise HTTPException(409, tr("run.cannot_delete_active"))

    resolved = run_dir.resolve()
    models_dir = profile.models_dir.resolve()
    try:
        resolved.relative_to(models_dir)
    except ValueError as exc:
        raise HTTPException(
            400, tr("run.delete_outside", models_dir=models_dir, path=resolved)
        ) from exc

    if not resolved.is_dir():
        raise HTTPException(404, tr("run.dir_missing", path=resolved))

    try:
        shutil.rmtree(resolved)
    except OSError as exc:
        # A file still open elsewhere (Windows) must not become a 500.
        raise HTTPException(
            409, tr("run.delete_failed", error=exc.strerror or exc)
        ) from exc
    logger.info("GUI: deleted run {} at {}", run_id, resolved)
