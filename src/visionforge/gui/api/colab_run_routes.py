"""Training a classification run on a Colab VM (#204, ADR-163, ADR-164, ADR-196).

``POST /api/colab/experiment/run`` queues the job on the lane of the Google
account the profile is logged into; ``POST /api/colab/drive/continue`` answers
the Drive consent prompt of a job waiting for it. ``GET /api/colab/drive/folders``
and ``POST /api/colab/drive/open`` let the panel pick the dataset folder inside
this computer's "My Drive"; like the other routes that touch the local disk, they
serve only this machine and its own page. ``_execute_colab`` runs the job
off the event loop, imports the run it brings back and writes only its own job's
state (ADR-185).

This module owns the Colab objects that live as long as the server: the CLI,
the logins waiting for a code, the jobs and the Drive consents. ``routes.py``
passes the first three to ``build_colab_router`` and includes this router where
these routes used to be defined, so the OpenAPI document and the route order do
not change. A test that replaces one of them, ``_execute_colab``,
``_drive_source`` or ``_colab_lane_of`` patches this module.

No ``from __future__ import annotations``: ``ProfileDep`` is built inside the
builder, and FastAPI resolves string annotations against module globals only.
"""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from loguru import logger
from pydantic import ValidationError

from visionforge import __version__ as _VF_VERSION
from visionforge.core.cancellation import is_cancelled
from visionforge.core.experiment_bundle import import_experiment_bundle
from visionforge.gui.api import submission
from visionforge.gui.api.colab_connection import PINNED_VERSION as _COLAB_PIN
from visionforge.gui.api.colab_connection import ColabCli, LoginFlows
from visionforge.gui.api.colab_drive import (
    DriveConsent,
    DriveFolderError,
    DriveFolders,
    count_files,
    find_my_drive_root,
    list_drive_folders,
    my_drive_roots,
    remote_path,
)
from visionforge.gui.api.colab_jobs import ColabJobs
from visionforge.gui.api.execution import _job_state
from visionforge.gui.api.folder_opener import (
    FolderOpenError,
    is_loopback_host,
    is_loopback_origin,
    open_folder,
    opener_available,
)
from visionforge.gui.api.http_responses import (
    BAD_REQUEST_TEXT,
    NOT_FOUND_TEXT,
    TAG_COLAB,
    UNPROCESSABLE_TEXT,
    VALIDATION_ERROR_CONTENT,
)
from visionforge.gui.api.profiles import Profile
from visionforge.gui.api.run_queue import colab_lane
from visionforge.gui.api.schemas import (
    ColabDriveContinueRequest,
    ColabDriveFolders,
    ColabDriveOpenRequest,
    ColabDriveSource,
    ColabRunRequest,
    RunResponse,
)
from visionforge.gui.api.submission import (
    _GPU_UNAVAILABLE_TEXT,
    ProfileResolver,
    profile_dependency,
)
from visionforge.gui.api.training_routes import check_search_axes
from visionforge.utils.config import ExperimentConfig
from visionforge.utils.messages import tr

# The Colab CLI and the logins waiting for a code live as long as the server (ADR-163).
_COLAB_CLI = ColabCli()
_COLAB_LOGINS = LoginFlows()
_COLAB_JOBS = ColabJobs()
# The Colab jobs waiting for (or able to wait for) the Drive consent, by run_id.
_DRIVE_CONSENTS: dict[str, DriveConsent] = {}
# How long the Colab job thread waits for the loop to take one event.
_COLAB_EVENT_TIMEOUT_S = 10.0
# Why a folder of the Drive browser is refused: the HTTP status and the message.
# The keys are spelled out so the catalog check finds each one in use.
_FOLDER_REFUSAL = {
    "outside": (400, "colab.drive_folder_outside"),
    "missing": (404, "colab.drive_folder_missing"),
    "unreadable": (409, "colab.drive_folder_unreadable"),
}
_OUTSIDE_TEXT = 'The folder is outside "My Drive"'
_LOCAL_ONLY_TEXT = "Another machine, or a page of another site"
_MISSING_TEXT = 'No "My Drive" here, or the folder does not exist'
_UNREADABLE_TEXT = "The folder could not be read"


def build_colab_run_router(resolve_profile: ProfileResolver) -> APIRouter:
    """Mount the Colab run and the Drive consent answer; ``routes.py`` owns the lookup."""
    router = APIRouter()
    ProfileDep = Annotated[Profile, Depends(profile_dependency(resolve_profile))]

    @router.post(
        "/colab/experiment/run",
        responses={
            400: {"description": BAD_REQUEST_TEXT},
            404: {"description": NOT_FOUND_TEXT},
            409: {
                "description": "The Colab CLI is not installed or the profile is not logged in"
            },
            422: {
                "description": UNPROCESSABLE_TEXT,
                "content": VALIDATION_ERROR_CONTENT,
            },
            503: {"description": _GPU_UNAVAILABLE_TEXT},
        },
        tags=[TAG_COLAB],
    )
    async def run_colab_experiment(
        req: ColabRunRequest, profile: ProfileDep
    ) -> RunResponse:
        """Train a classification experiment on a Colab VM (ADR-163, phase 2).

        It goes through the same queue and the same /experiment/{status,events,result}
        endpoints as a local run. The dataset comes from ``req.source`` on the VM; the
        local ``data.base_dir`` is not read.
        """
        if _COLAB_CLI.installed_version() != _COLAB_PIN:
            raise HTTPException(409, tr("colab.not_installed"))
        if not _COLAB_CLI.logged_in(profile.slug):
            raise HTTPException(409, tr("colab.not_logged_in"))
        picked = req.source.path if isinstance(req.source, ColabDriveSource) else None
        config = _validate_colab_config(req.config, picked)
        check_search_axes(config)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_id = f"{config.name}_colab_{timestamp}"
        payload = {
            "version": _VF_VERSION,
            # The validated form, so the VM gets the defaults this version fills in;
            # the runner points data and outputs at the VM.
            "config": _config_for_the_vm(config),
            "source": req.source.model_dump(mode="json"),
            "drive_export": req.drive_export,
        }
        if isinstance(req.source, ColabDriveSource):
            payload["source"] = await asyncio.to_thread(
                _drive_source, req.config, req.source.my_drive_root, req.source.path
            )
        return submission._submit_job(
            run_id,
            f"{config.name} · Colab {req.accelerator}",
            "classification",
            "colab",
            lambda: _execute_colab(
                run_id, profile.slug, req.accelerator, payload, profile.models_dir
            ),
            stop_at="vm",
            profile=profile,
            lane=await asyncio.to_thread(_colab_lane_of, profile.slug),
        )

    @router.post(
        "/colab/drive/continue",
        responses={404: {"description": "No job is waiting for the Drive consent"}},
        tags=[TAG_COLAB],
    )
    async def continue_drive_consent(req: ColabDriveContinueRequest) -> dict[str, bool]:
        """Answer the Drive consent prompt of a Colab job (ADR-164).

        The GUI calls it when the person comes back from the consent page, or
        presses "I already allowed". The server then sends the Enter the CLI waits
        for; nobody touches a terminal.
        """
        consent = _DRIVE_CONSENTS.get(req.run_id)
        if consent is None or not consent.grant():
            raise HTTPException(404, tr("colab.drive_not_waiting"))
        return {"sent": True}

    @router.get(
        "/colab/drive/folders",
        responses={
            400: {"description": _OUTSIDE_TEXT},
            403: {"description": _LOCAL_ONLY_TEXT},
            404: {"description": _MISSING_TEXT},
            409: {"description": _UNREADABLE_TEXT},
        },
        tags=[TAG_COLAB],
        dependencies=[Depends(_local_only)],
    )
    def colab_drive_folders(
        rel: Annotated[str, Query(max_length=1024)] = "",
        my_drive_root: Annotated[str | None, Query(max_length=1024)] = None,
    ) -> ColabDriveFolders:
        """The sub-folders of one folder in this computer's "My Drive" (ADR-164).

        ``rel`` is the folder under the root, ``/``-separated; empty is the root.
        With no "My Drive" found, ``root`` is None and nothing is listed.
        """
        root = find_my_drive_root(my_drive_root)
        if root is None:
            return ColabDriveFolders()
        listing = _list_folder(root, rel)
        return ColabDriveFolders(
            root=str(root),
            rel="/".join(listing.parts),
            path=str(listing.path),
            remote=listing.remote.as_posix(),
            folders=listing.folders,
            truncated=listing.truncated,
            can_open=opener_available(),
        )

    @router.post(
        "/colab/drive/open",
        responses={
            400: {"description": _OUTSIDE_TEXT},
            403: {"description": _LOCAL_ONLY_TEXT},
            404: {"description": _MISSING_TEXT},
            409: {"description": _UNREADABLE_TEXT},
            500: {"description": "The file manager could not be started"},
        },
        tags=[TAG_COLAB],
        dependencies=[Depends(_local_only)],
    )
    def open_drive_folder(req: ColabDriveOpenRequest) -> dict[str, str]:
        """Show a folder of "My Drive" in the file manager of this machine."""
        root = find_my_drive_root(req.my_drive_root)
        if root is None:
            raise HTTPException(404, tr("colab.drive_no_root"))
        listing = _list_folder(root, req.rel)
        try:
            open_folder(listing.path)
        except FolderOpenError as exc:
            raise HTTPException(500, tr("colab.drive_open_failed", error=exc)) from exc
        return {"path": str(listing.path)}

    return router


def _local_only(request: Request) -> None:
    """Refuse another machine and a page of another site, as the reveal route does.

    The Drive browser reads folder names from this computer's disk and opens its
    file manager, so it serves only a browser on the same machine and the app's
    own page (a foreign ``Origin`` is a page of another site, CSRF).
    """
    origin = request.headers.get("origin")
    if origin is not None and not is_loopback_origin(origin):
        raise HTTPException(403, tr("colab.drive_foreign_origin"))
    host = request.client.host if request.client else None
    if not is_loopback_host(host):
        raise HTTPException(403, tr("colab.drive_remote_client"))


def _list_folder(root: Path, rel: str) -> DriveFolders:
    """List one folder; a refused one is the HTTP error its reason calls for."""
    try:
        return list_drive_folders(root, rel)
    except DriveFolderError as exc:
        status, key = _FOLDER_REFUSAL[exc.reason]
        raise HTTPException(status, tr(key, rel=rel)) from None


def _dataset_folder(config: dict[str, Any], picked: str | None) -> Path | None:
    """The dataset on this computer: the folder picked in the panel, or the form's."""
    data = config.get("data")
    base_dir = data.get("base_dir") if isinstance(data, dict) else None
    folder = picked.strip() if picked and picked.strip() else base_dir
    return Path(str(folder)) if folder else None


def _drive_source(
    config: dict[str, Any], my_drive_root: str | None, picked: str | None = None
) -> dict[str, Any]:
    """The dataset folder as a path on the VM's mounted Drive (ADR-164).

    ``picked`` is the folder chosen in the panel's Drive browser; without one,
    the form's ``data.base_dir`` is used. The local file count goes along: the
    VM compares it after copying, which catches a folder Drive for desktop has
    not finished uploading.
    """
    folder = _dataset_folder(config, picked)
    local = folder or Path()
    remote = remote_path(local, my_drive_roots(my_drive_root)) if folder else None
    if remote is None:
        raise HTTPException(400, tr("colab.drive_not_in_drive", path=str(local)))
    files = count_files(local)
    if files == 0:
        raise HTTPException(400, tr("colab.drive_empty", path=str(local)))
    return {"kind": "drive", "path": remote.as_posix(), "files": files}


def _colab_lane_of(slug: str) -> str:
    """The queue of the Google account the profile is logged into (ADR-163, phase 4).

    The session quota and the compute units are the account's, so two profiles
    on the same account share one queue. A login whose e-mail ``colab whoami``
    did not report gets a queue of its own rather than one shared by guess.
    """
    account = _COLAB_CLI.account(slug)
    return colab_lane(account.lower() if account else f"profile:{slug}")


def _config_for_the_vm(config: ExperimentConfig) -> dict[str, Any]:
    """The config as JSON, with the one path the VM reads written the Linux way."""
    payload = config.model_dump(mode="json")
    folds = config.cross_validation
    if folds is not None and folds.group_manifest is not None:
        manifest = folds.group_manifest.as_posix()
        payload["cross_validation"]["group_manifest"] = manifest
    return payload


def _within_dataset(manifest: Path, dataset: Path | None) -> Path | None:
    """``manifest`` relative to the dataset, or None when it is outside of it."""
    if dataset is None:
        return None if manifest.is_absolute() else manifest
    root = dataset.expanduser().resolve()
    found = (root / manifest.expanduser()).resolve()
    return found.relative_to(root) if found.is_relative_to(root) else None


def _validate_colab_config(
    raw: dict[str, Any], picked: str | None = None
) -> ExperimentConfig:
    """Validate a config whose dataset is not on this machine.

    ``base_dir`` is swapped for a folder that exists only for the check; the VM
    sets the real one. Any other mistake is still a 422 here, before a runtime
    is paid for. So is a model read from this machine (a local checkpoint, or
    the code of ``user_models/``): the payload carries only the config. The
    group manifest of a cross-validation goes with the dataset, so its path
    becomes relative to it; ``picked`` is the folder chosen in the Drive browser.
    """
    data = raw.get("data")
    probe = {
        **raw,
        "data": {**(data if isinstance(data, dict) else {}), "base_dir": "."},
    }
    try:
        config = ExperimentConfig.model_validate(probe)
    except ValidationError as exc:
        raise RequestValidationError(
            [{**err, "loc": ("body", "config", *err["loc"])} for err in exc.errors()]
        ) from None
    model = config.model
    classification = config.classification
    # Training ignores the field: a value left in the form does not stop it.
    evaluated = (
        classification.checkpoint_path if classification.mode == "evaluate" else None
    )
    outside = None
    folds = config.cross_validation if config.block == "cross_validation" else None
    if folds is not None and folds.group_manifest is not None:
        manifest = _within_dataset(folds.group_manifest, _dataset_folder(raw, picked))
        if manifest is None:
            outside = folds.group_manifest
        else:
            folds = folds.model_copy(update={"group_manifest": manifest})
            config = config.model_copy(update={"cross_validation": folds})
    local = (
        (("model", "weights_path"), model.weights_path, "colab.local_weights_path"),
        (("model", "custom_model"), model.custom_model, "colab.local_custom_model"),
        (
            ("classification", "checkpoint_path"),
            evaluated,
            "colab.local_checkpoint_path",
        ),
        (
            ("cross_validation", "group_manifest"),
            outside,
            "colab.local_group_manifest",
        ),
    )
    errors = [
        {
            "type": "value_error",
            "loc": ("body", "config", *field),
            "msg": tr(key, value=value),
            "input": str(value),
        }
        for field, value, key in local
        if value is not None
    ]
    if errors:
        raise RequestValidationError(errors)
    return config


def _import_colab_run(
    bundle: Path, models_dir: Path, accelerator: str
) -> tuple[str | None, str | None]:
    """Import the run a Colab job brought back; (run_dir, None) or (None, error).

    The downloaded zip is removed either way: the imported run is the copy kept.
    """
    origin = {
        "kind": "colab",
        "accelerator": accelerator,
        "imported_at": datetime.now().isoformat(),
    }
    try:
        run_dir = import_experiment_bundle(bundle, models_dir, origin=origin)
    except (ValueError, OSError) as exc:
        logger.warning("GUI: Colab run in {} not imported: {}", bundle, exc)
        return None, tr("colab.import_failed", detail=f"{type(exc).__name__}: {exc}")
    finally:
        bundle.unlink(missing_ok=True)
    logger.info("GUI: Colab run imported into {}", run_dir)
    return str(run_dir), None


async def _execute_colab(
    run_id: str,
    slug: str,
    accelerator: str,
    payload: dict[str, Any],
    models_dir: Path,
) -> None:
    """Run one job on Colab off the event loop, import its run and record how it ended."""
    state = _job_state(run_id)

    loop = asyncio.get_running_loop()
    queue = state.log
    token = state.token

    def _put_event(event: dict[str, Any]) -> None:
        # The job thread waits until the event is in the log, so by the time
        # run_job returns every event is there and the `None` below cannot
        # overtake one. Callbacks merely scheduled from the thread did lose the
        # race on the Linux py3.13 CI: the stream closed with the event missing.
        if queue is None:
            return
        delivered = asyncio.run_coroutine_threadsafe(queue.put(event), loop)
        try:
            delivered.result(timeout=_COLAB_EVENT_TIMEOUT_S)
        except TimeoutError:
            # A stalled loop must not stall the VM; the job keeps going.
            delivered.cancel()
            logger.warning(
                "GUI: Colab job {} dropped an event after {}s: {}",
                run_id,
                _COLAB_EVENT_TIMEOUT_S,
                event.get("event"),
            )

    try:
        logger.info("GUI: Starting Colab job {} ({})", run_id, accelerator)
        consent = _DRIVE_CONSENTS.setdefault(run_id, DriveConsent())
        result = await asyncio.to_thread(
            _COLAB_JOBS.run_job,
            slug,
            accelerator,
            payload,
            _put_event,
            lambda: is_cancelled(token),
            consent=consent,
        )
        run_dir, error = None, result.error
        if result.bundle is not None:
            run_dir, error = await asyncio.to_thread(
                _import_colab_run, result.bundle, models_dir, accelerator
            )
        state.run = {
            "run_id": run_id,
            "status": "completed"
            if result.outcome == "completed" and error is None
            else "failed",
            "error": error,
            "report": result.report,
            "run_dir": run_dir,
        }
    except Exception as e:
        logger.exception("GUI: Colab job {} failed", run_id)
        state.run = {
            "run_id": run_id,
            "status": "failed",
            "error": f"{type(e).__name__}: {e}",
            "report": None,
            "run_dir": None,
        }
    finally:
        _DRIVE_CONSENTS.pop(run_id, None)
        # The thread has returned, and each event it sent is already in the log.
        if queue is not None:
            await queue.put(None)
