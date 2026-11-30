"""FastAPI server for VisionForge GUI."""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from loguru import logger

from visionforge import __version__
from visionforge.gui.api.config_scope import closed_blocks
from visionforge.gui.api.dataset_scope import current_scope
from visionforge.gui.api.error_messages import validation_error_handler
from visionforge.gui.api.github_oauth import oauth_app
from visionforge.gui.api.http_responses import (
    NOT_FOUND_TEXT,
    OPENAPI_TAGS,
    TAG_SPA,
    TAG_SYSTEM,
)
from visionforge.gui.api.job_wrapper import WRAPPER_ENV, wrapper_command
from visionforge.gui.api.profiles import PROFILE_HEADER
from visionforge.gui.api.routes import router as api_router
from visionforge.gui.api.token_cipher import KEY_ENV, token_cipher, tokens_encrypted
from visionforge.gui.security import (
    HostOriginGuard,
    HostPolicy,
    SecurityHeaders,
    SpaContentSecurityPolicy,
    is_wildcard,
)
from visionforge.gui.server_mode import (
    USAGE,
    ServerMode,
    ServerModeGate,
    closed_routes,
    mode_of,
)
from visionforge.utils.third_party_privacy import apply_env_opt_outs

# The trainers are imported only when a run starts (GUI-11, #202), and importing
# them used to set these switches as a side effect. Set them here, before any
# handler imports an SDK that reads them on import (ADR-180).
apply_env_opt_outs()

INDEX_FILENAME = "index.html"
NOT_FOUND_DETAIL = "Not Found"


STATIC_DIR = Path(__file__).parent / "static"


def _read_spa_bundle() -> str:
    """Name of the SPA bundle `index.html` referenced when this process started.

    Static files are read from disk per request, so a rebuild reaches the browser
    immediately. Python modules are not: they are loaded once, at import. A
    server left running across a rebuild therefore serves *new* JavaScript from
    *old* Python — the SPA asks for fields the stale routes never send, and the
    feature silently does nothing. Capturing the bundle name here, at import,
    gives the SPA something to compare itself against and name the cause.
    """
    index = STATIC_DIR / INDEX_FILENAME
    if not index.is_file():
        return ""
    match = re.search(
        r"assets/(index-[A-Za-z0-9_-]+\.js)", index.read_text(encoding="utf-8")
    )
    return match.group(1) if match else ""


_BOOT_SPA_BUNDLE = _read_spa_bundle()


def _docs_enabled() -> bool:
    """Whether ``VISIONFORGE_DOCS`` asks for the Swagger UI and ReDoc pages.

    Off by default (SEC-2): their pages load code from cdn.jsdelivr.net, which
    the SPA's policy forbids, and a researcher never needs them.
    ``/openapi.json`` stays: it is the API's contract, served from here.
    """
    value = os.environ.get("VISIONFORGE_DOCS", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


_DOCS_URL = "/docs"
_REDOC_URL = "/redoc"
_DOCS_PATHS = frozenset({_DOCS_URL, f"{_DOCS_URL}/oauth2-redirect", _REDOC_URL})
DOCS_ENABLED = _docs_enabled()


def _sweep_filtered_datasets() -> None:
    """Remove filtered dataset copies a killed process left behind (ADR-084, ADR-130).

    The context manager cleans up after itself, including on exception, but
    nothing in a process that was killed outright ever runs again. A copy whose
    operating-system lease is still held belongs to another live process (a
    second GUI on the same workspace) and is left alone.
    """
    from visionforge.core.materialized_dataset import sweep_orphans

    sweep_orphans(Path("outputs/models/_filtered"))
    # A named profile keeps its filtered copies under its own models folder (ADR-114).
    for cache in sorted(Path("outputs/profiles").glob("*/models/_filtered")):
        sweep_orphans(cache)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Startup work before the first request; nothing to undo at shutdown."""
    _sweep_filtered_datasets()
    yield


app = FastAPI(
    title="VisionForge",
    openapi_tags=OPENAPI_TAGS,
    version=__version__,
    docs_url=_DOCS_URL if DOCS_ENABLED else None,
    redoc_url=_REDOC_URL if DOCS_ENABLED else None,
    lifespan=_lifespan,
)

# A 422 speaks the page's language like every other message (#208, ADR-191).
app.add_exception_handler(RequestValidationError, validation_error_handler)


@app.get("/api/health", tags=[TAG_SYSTEM])
async def health() -> dict[str, str]:
    """Version and the SPA build this process booted against.

    `spa_bundle` is what lets the running page detect that the server predates
    it and needs restarting, rather than leaving the researcher to conclude the
    feature is broken.
    """
    return {"version": __version__, "spa_bundle": _BOOT_SPA_BUNDLE}


@app.get("/api/session", tags=[TAG_SYSTEM])
async def session(request: Request) -> dict[str, Any]:
    """Whether this is a server for several people, and who the proxy says is asking.

    ``user`` and ``profile`` are null on a local install, where the browser
    still picks the profile (ADR-114).
    """
    mode = mode_of(request.app)
    user = getattr(request.state, "vf_user", None) if mode.enabled else None
    profile = request.headers.get(PROFILE_HEADER) if user is not None else None
    scope = current_scope() if user is not None else None
    root = getattr(request.state, "vf_root", None) if user is not None else None
    quota = None
    if mode.quota_bytes is not None and root is not None:
        used = await asyncio.to_thread(USAGE.of, root)
        quota = {"used_bytes": used, "limit_bytes": mode.quota_bytes}
    return {
        "server_mode": mode.enabled,
        "user": user,
        "profile": profile,
        # Where this person's datasets may live: their own folder first, then
        # the ones the operator shares (ADR-214). Empty on a local install.
        "dataset_dirs": [str(p) for p in scope.readable] if scope else [],
        # The routes that answer 404 here, as "METHOD /template": what the
        # screen hides (ADR-216). Empty on a local install, where all answer.
        "closed": closed_routes(mode.user_code) if mode.enabled else [],
        # Whether a person may keep task files of their own here
        # (``--allow-user-code``, ADR-255); null on a local install.
        "user_code": mode.user_code if mode.enabled else None,
        # Classification sends its strategies inside the run, as ``block``:
        # the values this server refuses (ADR-216).
        "closed_blocks": closed_blocks() if mode.enabled else [],
        # What this person's folder holds against the server's ceiling
        # (``--quota-gb``, ADR-225); null when the operator set none.
        "quota": quota,
        # How many jobs each person may have waiting or running
        # (``--max-queued``, ADR-245); null on a local install.
        "max_queued": mode.max_queued if mode.enabled else None,
        # Whether "Conectar com GitHub" works here: the operator gave the
        # server a GitHub OAuth App in the environment (ADR-250).
        "github_oauth": oauth_app() is not None,
        # Whether a saved token is encrypted on this server's disk (ADR-253);
        # null on a local install, where the question is not asked.
        "tokens_encrypted": tokens_encrypted() if mode.enabled else None,
    }


def _profiles_dir() -> Path:
    """Where profiles live, read per request as the routes do (ADR-114)."""
    from visionforge.gui.api import routes

    return routes._PROFILES_DIR


# CORS sits inside HostOriginGuard on purpose (Sonar S8414 wants it outermost):
# a foreign Host or Origin is refused before any CORS header is added (ADR-178).
app.add_middleware(  # NOSONAR python:S8414
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173"
    ],  # NOSONAR python:S5332 - local dev frontend only
    allow_methods=["*"],
    allow_headers=["*"],
)
# Inside the Host and Origin guard: in server mode only the login proxy is
# answered, the user it names becomes the profile, and a route that is not
# ready for several people is 404 (ADR-213). Off, it passes everything through.
app.add_middleware(ServerModeGate, profiles_dir=_profiles_dir)
# Added last so it runs first: a request for another name, or a state change
# from another site's page, never reaches CORS or a route (DNS rebinding, CSRF).
app.add_middleware(HostOriginGuard)
# Outermost: every response, the guard's refusals included, carries the CSP
# and the fixed security headers (SEC-2).
app.add_middleware(
    SecurityHeaders,
    spa_policy=SpaContentSecurityPolicy(STATIC_DIR / INDEX_FILENAME),
    docs_paths=_DOCS_PATHS if DOCS_ENABLED else (),
)

app.include_router(api_router)


# Vite fingerprints every asset filename, so a bundle can be cached forever —
# a new build produces a new name. index.html is the opposite: its name never
# changes and its whole job is to point at the current bundle. Letting a browser
# cache it serves yesterday's app from today's server, which has twice been
# mistaken for a broken build.
_INDEX_HEADERS = {"Cache-Control": "no-cache, must-revalidate"}


@app.get(
    "/{path:path}", responses={404: {"description": NOT_FOUND_TEXT}}, tags=[TAG_SPA]
)
async def spa_fallback(path: str) -> FileResponse:
    """Serve the React SPA — static files or index.html fallback."""
    # An unknown /api/... is a client error, not a deep link: answering 200 with
    # index.html made typos and stale clients fail as JSON parse errors.
    if path == "api" or path.startswith("api/"):
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)
    # With the docs off their URLs are not SPA deep links either: a 200 with
    # index.html would read as "the docs are broken" rather than "off".
    if f"/{path}" in _DOCS_PATHS:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)
    root = STATIC_DIR.resolve()
    # Treat Windows separators consistently even when the server runs on Linux.
    try:
        file_path = (root / path.replace("\\", "/")).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL) from exc
    if not file_path.is_relative_to(root):
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)
    if file_path.is_file() and file_path.name != INDEX_FILENAME:
        return FileResponse(file_path)  # NOSONAR python:S2083
    return FileResponse(  # NOSONAR python:S2083
        root / INDEX_FILENAME, headers=_INDEX_HEADERS
    )


# The running server, when this process started it through ``start_server``, so
# an update can stop it cleanly (ADR-120). None under ``uvicorn ...:app`` or tests.
_SERVER: Any = None


def _log_job_sandbox(user_code: bool) -> None:
    """Say which command jobs start through, and that people's code runs behind it."""
    wrapper = wrapper_command()
    if wrapper:
        logger.info(
            "Server mode: each job's process starts through {} ({})",
            wrapper[0],
            WRAPPER_ENV,
        )
    if user_code:
        logger.warning(
            "Server mode: people may bring task files of their own "
            "(--allow-user-code). Their code is imported and run only in "
            "a job's process, behind {}; what it can reach is what that "
            "command lets it reach.",
            wrapper[0] if wrapper else WRAPPER_ENV,
        )


def start_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    allowed_hosts: Sequence[str] = (),
    server_mode: ServerMode | None = None,
) -> None:
    """Start the VisionForge GUI server.

    ``open_browser`` is False when the updater restarts the server: the page the
    researcher had open reloads itself, and a second tab would only confuse.
    ``allowed_hosts`` are the extra names the server answers to (``--allowed-host``):
    a lab server's DNS alias, or a reverse proxy's public name. ``server_mode``
    are the options of ``--server`` (ADR-213); ``None`` is the local tool.
    """
    import webbrowser

    import uvicorn

    global _SERVER
    app.state.bind_host = host
    policy = HostPolicy.for_bind(host, allowed_hosts)
    app.state.host_policy = policy
    app.state.server_mode = server_mode or ServerMode()
    if app.state.server_mode.enabled:
        logger.info(
            "Server mode: answering only the login proxy at {}; user from {}",
            ", ".join(str(n) for n in app.state.server_mode.trusted),
            app.state.server_mode.user_header,
        )
        logger.info(
            "Server mode: at most {} heavy actions at once outside the queue",
            app.state.server_mode.max_actions,
        )
        logger.info(
            "Server mode: a dataset upload may be at most {} bytes",
            app.state.server_mode.max_upload_bytes,
        )
        logger.info(
            "Server mode: at most {} jobs per person waiting or running; the "
            "queue takes turns between people",
            app.state.server_mode.max_queued,
        )
        if app.state.server_mode.quota_bytes is not None:
            logger.info(
                "Server mode: each person's folder may hold {} bytes",
                app.state.server_mode.quota_bytes,
            )
        if token_cipher() is None:
            logger.warning(
                "Server mode: the tokens people save are plain text in the "
                "config folder; set {} to encrypt them",
                KEY_ENV,
            )
        _log_job_sandbox(app.state.server_mode.user_code)
        open_browser = False
    if token_cipher() is not None:
        logger.info("Saved tokens are encrypted with the key in {}", KEY_ENV)
    logger.info(
        "Starting VisionForge GUI at http://{}:{}", host, port
    )  # NOSONAR python:S5332 - local server URL
    if policy.extra:
        logger.info(
            "Accepting requests for localhost and: {}", ", ".join(sorted(policy.extra))
        )
    if open_browser:
        # A wildcard is where the server listens, not a page a browser can open
        # (nor a Host the guard accepts); this machine is reached via loopback.
        page_host = "127.0.0.1" if is_wildcard(host) else host
        page_url = (
            f"http://{page_host}:{port}"  # NOSONAR python:S5332 - local server URL
        )
        webbrowser.open(page_url)
    # uvicorn would replace the client address with ``X-Forwarded-For`` when the
    # peer is 127.0.0.1. The server-mode gate knows the login proxy by the peer
    # that connected, so a forwarded address must never stand in for it: a
    # proxy on this machine would be refused, and any local process could
    # claim to be a remote proxy (ADR-213, amended 2026-11-25).
    _SERVER = uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="warning",
            proxy_headers=not app.state.server_mode.enabled,
        )
    )
    _SERVER.run()


def request_shutdown(grace_seconds: float = 1.0, hard_after: float = 15.0) -> None:
    """Stop this server soon, after the current response has gone out.

    A server started by ``start_server`` is asked to exit the way Ctrl+C does;
    any other (``uvicorn ...:app``) gets SIGINT. If it is still alive
    ``hard_after`` seconds later, the process exits outright: the updater is
    waiting for the port, and an update that never starts is worse than an abrupt
    stop with nothing running (the route refuses while a job is active).
    """
    import os
    import signal
    import threading

    def _stop() -> None:
        if _SERVER is not None:
            _SERVER.should_exit = True
        else:
            signal.raise_signal(signal.SIGINT)

    threading.Timer(grace_seconds, _stop).start()
    hard = threading.Timer(hard_after, lambda: os._exit(0))
    hard.daemon = True
    hard.start()


__all__ = ["app", "request_shutdown", "start_server"]
