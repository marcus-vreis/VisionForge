"""Server mode: a person's own task files, imported only in a child (ADR-255).

Each test runs the real app behind the trusted proxy; a file that is sent is
imported by a real child Python (``python -m visionforge.gui.api.job_worker``).
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import visionforge
from visionforge.gui.api import routes
from visionforge.gui.api.job_wrapper import WRAPPER_ENV
from visionforge.gui.api.user_task_store import (
    INDEX_NAME,
    MAX_SOURCES,
    UserTaskError,
    read_index,
    stored_tasks,
    write_source,
)
from visionforge.gui.server_mode import (
    CODE_READY,
    ROUTE_CLASSES,
    USAGE,
    ServerMode,
    ServerModeError,
    answers,
    closed_routes,
    user_slug,
)
from visionforge.tasks.registry import registered_tasks

SRC = Path(visionforge.__file__).resolve().parents[1]
PROXY = "10.0.0.5"
ANA = {"X-Forwarded-User": "ana@lab.org"}
BIA = {"X-Forwarded-User": "bia@lab.org"}


def _task(key: str = "leaf", extra: str = "depth: int = 3") -> str:
    return textwrap.dedent(
        f"""
        from visionforge.tasks import BaseTaskConfig, TaskSpec, register_task


        class {key.title()}Config(BaseTaskConfig):
            {extra}


        @register_task(
            key="{key}",
            label="{key.title()} health",
            accent="#3a9e5f",
            description="Grades a {key}.",
            metrics={{"acc": "higher", "loss": "lower"}},
            primary_metric="acc",
        )
        class {key.title()}(TaskSpec[{key.title()}Config]):
            Config = {key.title()}Config
        """
    )


def _serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> Iterator[TestClient]:
    from visionforge.gui.server import app

    monkeypatch.setattr(routes, "_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(routes, "_MODELS_DIR", tmp_path / "models")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")])
    )
    monkeypatch.delenv(WRAPPER_ENV, raising=False)
    had = hasattr(app.state, "server_mode")
    saved = getattr(app.state, "server_mode", None)
    app.state.server_mode = ServerMode.from_options(
        enabled=True, trusted_proxies=[PROXY], **options
    )
    yield TestClient(app, base_url="http://localhost", client=(PROXY, 50000))
    if had:
        app.state.server_mode = saved
    else:
        del app.state.server_mode


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A server whose operator allowed people's own code."""
    yield from _serve(tmp_path, monkeypatch, user_code=True)


@pytest.fixture
def plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    yield from _serve(tmp_path, monkeypatch)


def _tasks_dir(tmp_path: Path, headers: dict[str, str]) -> Path:
    return tmp_path / "profiles" / user_slug(headers["X-Forwarded-User"]) / "tasks"


def _put(client: TestClient, name: str, source: str, who: dict[str, str] = ANA) -> Any:
    return client.put(
        f"/api/custom-sources/{name}", json={"source": source}, headers=who
    )


def _custom(client: TestClient, who: dict[str, str]) -> list[dict[str, Any]]:
    tasks = client.get("/api/tasks", headers=who).json()["tasks"]
    return [task for task in tasks if task["custom"]]


# ── the switch ───────────────────────────────────────────────────────────────


def test_code_routes_answer_only_where_the_operator_allowed_it() -> None:
    assert {ROUTE_CLASSES[key] for key in CODE_READY} == {"code"}
    for key in CODE_READY:
        assert not answers(key)
        assert answers(key, user_code=True)
    assert set(CODE_READY) <= set(closed_routes())
    assert not set(CODE_READY) & set(closed_routes(user_code=True))
    # Its strategies, hiding and its tour answer with the switch.
    for key in (
        *(f"POST /api/custom/{{key}}/{s}" for s in ("sweep", "replicates")),
        "POST /api/custom/{key}/replicated-comparison",
        "POST /api/custom/{key}/hide",
        "POST /api/custom/{key}/unhide",
        "GET /api/custom/{key}/code-tour",
    ):
        assert ROUTE_CLASSES[key] == "code", key
        assert answers(key, user_code=True)
        assert not answers(key)
    # Deleting by key stays closed: a person deletes the file.
    assert ROUTE_CLASSES["DELETE /api/custom/{key}"] == "off"
    assert not answers("DELETE /api/custom/{key}", user_code=True)


def test_the_switch_needs_server_mode() -> None:
    with pytest.raises(ServerModeError, match="--allow-user-code needs --server"):
        ServerMode.from_options(enabled=False, user_code=True)


def test_a_server_without_the_switch_takes_no_code(plain: TestClient) -> None:
    session = plain.get("/api/session", headers=ANA).json()
    assert session["user_code"] is False
    assert "PUT /api/custom-sources/{name}" in session["closed"]
    assert _put(plain, "leaf", _task()).status_code == 404
    assert plain.get("/api/custom-sources", headers=ANA).status_code == 404
    assert plain.get("/api/custom/leaf/schema", headers=ANA).status_code == 404
    for strategy in ("sweep", "replicates", "replicated-comparison"):
        assert f"POST /api/custom/{{key}}/{strategy}" in session["closed"]
        answer = plain.post(f"/api/custom/leaf/{strategy}", json={}, headers=ANA)
        assert answer.status_code == 404, strategy


def test_a_local_install_has_no_task_files_of_a_person() -> None:
    from visionforge.gui.server import app

    local = TestClient(app, base_url="http://localhost")
    assert local.get("/api/session").json()["user_code"] is None
    assert local.get("/api/custom-sources").status_code == 404
    assert (
        local.put("/api/custom-sources/leaf", json={"source": "x = 1"}).status_code
        == 404
    )


def _main(monkeypatch: pytest.MonkeyPatch, *extra: str) -> list[dict[str, Any]]:
    from visionforge.__main__ import main

    started: list[dict[str, Any]] = []
    argv = ["visionforge", "gui", "--server", "--trusted-proxy", PROXY, *extra]
    with (
        patch.object(sys, "argv", argv),
        patch("visionforge.gui.server.start_server", lambda **kw: started.append(kw)),
    ):
        main()
    return started


def test_the_cli_refuses_the_switch_without_a_sandbox_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(WRAPPER_ENV, raising=False)
    with pytest.raises(SystemExit) as stop:
        _main(monkeypatch, "--allow-user-code")
    assert stop.value.code == 2
    assert WRAPPER_ENV in capsys.readouterr().err


def test_the_cli_starts_a_server_that_allows_code_behind_a_sandbox_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(WRAPPER_ENV, f'"{sys.executable}" -c pass')
    (started,) = _main(monkeypatch, "--allow-user-code")
    assert started["server_mode"].user_code is True
    monkeypatch.delenv(WRAPPER_ENV)
    (started,) = _main(monkeypatch)
    assert started["server_mode"].user_code is False


# ── a file sent, inspected in a child ────────────────────────────────────────


def test_a_file_sent_becomes_a_task_without_the_server_importing_it(
    client: TestClient, tmp_path: Path
) -> None:
    before = set(sys.modules)

    answer = _put(client, "leaf", _task())

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["sources"] == ["leaf"]
    assert [task["key"] for task in body["tasks"]] == ["leaf"]
    assert (_tasks_dir(tmp_path, ANA) / "leaf.py").read_text(encoding="utf-8") == (
        _task()
    )
    (shown,) = _custom(client, ANA)
    assert shown["label"] == "Leaf health"
    assert shown["metrics"] == {"acc": "higher", "loss": "lower"}
    assert shown["primary_metric"] == "acc"
    schema = client.get("/api/custom/leaf/schema", headers=ANA).json()
    assert schema["properties"]["depth"]["default"] == 3
    assert "training" in schema["properties"]
    # The code ran in the child only.
    assert not [name for name in set(sys.modules) - before if "vf_user_tasks" in name]
    assert "leaf" not in {info.key for info in registered_tasks()}
    # Its code tour was read by the child too.
    tour = client.get("/api/custom/leaf/code-tour", headers=ANA)
    assert tour.status_code == 200, tour.text
    assert [section["id"] for section in tour.json()] == [
        "data",
        "model",
        "loss",
        "validate",
    ]


def test_each_task_names_the_file_that_registers_it(client: TestClient) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    answer = _put(client, "pine", _task("pine"))

    assert answer.status_code == 200, answer.text
    expected = {"leaf": "leaf.py", "pine": "pine.py"}
    for body in (answer.json(), client.get("/api/custom-sources", headers=ANA).json()):
        assert {task["key"]: task["source"] for task in body["tasks"]} == expected
    # The task bar's list is unchanged: the file is only in this response.
    assert all("source" not in task for task in _custom(client, ANA))


def test_a_persons_tasks_are_theirs_alone(client: TestClient, tmp_path: Path) -> None:
    assert _put(client, "leaf", _task()).status_code == 200

    assert _custom(client, BIA) == []
    assert client.get("/api/custom-sources", headers=BIA).json() == {
        "sources": [],
        "tasks": [],
    }
    assert client.get("/api/custom/leaf/schema", headers=BIA).status_code == 404
    assert not _tasks_dir(tmp_path, BIA).exists()


def test_a_file_that_does_not_import_is_refused_with_its_own_error(
    client: TestClient, tmp_path: Path
) -> None:
    answer = _put(client, "broken", "value = 1 / 0\n")

    assert answer.status_code == 422
    assert "broken.py" in answer.json()["detail"]
    assert "ZeroDivisionError" in answer.json()["detail"]
    assert not (_tasks_dir(tmp_path, ANA) / "broken.py").exists()
    assert _custom(client, ANA) == []


def test_a_file_that_registers_nothing_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    answer = _put(client, "empty", "value = 1\n")

    assert answer.status_code == 422
    assert "@register_task" in answer.json()["detail"]
    assert not (_tasks_dir(tmp_path, ANA) / "empty.py").exists()


def test_a_bad_new_version_leaves_the_one_that_worked(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200

    assert _put(client, "leaf", "raise RuntimeError('no')\n").status_code == 422

    assert (_tasks_dir(tmp_path, ANA) / "leaf.py").read_text(encoding="utf-8") == (
        _task()
    )
    assert [task["key"] for task in _custom(client, ANA)] == ["leaf"]


def test_a_new_version_replaces_the_tasks_form(client: TestClient) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    assert _put(client, "leaf", _task(extra="width: float = 0.5")).status_code == 200

    schema = client.get("/api/custom/leaf/schema", headers=ANA).json()
    assert "depth" not in schema["properties"]
    assert schema["properties"]["width"]["default"] == 0.5


def test_the_inspecting_child_has_no_secret_of_the_server(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "not-for-a-job")
    source = (
        "import os\nraise RuntimeError(sorted(k for k in os.environ if 'KEY' in k))\n"
    )

    answer = _put(client, "peek", source)

    assert answer.status_code == 422
    assert "RuntimeError: []" in answer.json()["detail"]


@pytest.mark.parametrize(
    "name", ["Leaf", "1leaf", "a" * 41, "le-af", "con", "nul", "com1"]
)
def test_a_name_that_is_not_a_plain_identifier_is_refused(
    client: TestClient, name: str
) -> None:
    assert _put(client, name, _task()).status_code == 422


def test_a_built_in_tasks_name_cannot_be_taken(client: TestClient) -> None:
    answer = _put(client, "mine", _task().replace('key="leaf"', 'key="detection"'))

    assert answer.status_code == 422
    assert "built-in" in answer.json()["detail"]


def test_deleting_a_file_takes_its_tasks_with_it(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200

    answer = client.delete("/api/custom-sources/leaf", headers=ANA)

    assert answer.json() == {"sources": [], "tasks": []}
    assert not (_tasks_dir(tmp_path, ANA) / "leaf.py").exists()
    assert _custom(client, ANA) == []
    assert client.delete("/api/custom-sources/leaf", headers=ANA).status_code == 404
    assert client.delete("/api/custom-sources/Le..af", headers=ANA).status_code == 422


# ── the index is data ────────────────────────────────────────────────────────

_GOOD = {
    "key": "leaf",
    "label": "Leaf",
    "accent": "#3a9e5f",
    "metrics": {"acc": "higher"},
    "primary_metric": "acc",
    "source": "leaf.py",
    "config_schema": {"type": "object"},
}


@pytest.mark.parametrize(
    "change",
    [
        {"key": "classification"},
        {"key": "../x"},
        {"accent": "red"},
        {"metrics": {"acc": "sideways"}},
        {"primary_metric": "f1"},
        {"source": "../../etc/passwd"},
        {"label": "x" * 81},
        {"config_schema": "not a schema"},
    ],
)
def test_what_a_child_reports_is_checked_field_by_field(change: dict[str, Any]) -> None:
    assert [task.key for task in stored_tasks([_GOOD])] == ["leaf"]
    with pytest.raises(UserTaskError):
        stored_tasks([{**_GOOD, **change}])


def test_an_answer_that_is_not_a_list_of_tasks_is_refused() -> None:
    with pytest.raises(UserTaskError):
        stored_tasks({"tasks": []})


def test_an_index_somebody_edited_reads_as_no_tasks(tmp_path: Path) -> None:
    folder = tmp_path / "tasks"
    folder.mkdir()
    (folder / INDEX_NAME).write_text(
        json.dumps([{**_GOOD, "key": "anomaly"}]), encoding="utf-8"
    )
    assert read_index(tmp_path) == []
    (folder / INDEX_NAME).write_text("{not json", encoding="utf-8")
    assert read_index(tmp_path) == []


def test_a_person_keeps_a_limited_number_of_files(tmp_path: Path) -> None:
    for i in range(MAX_SOURCES):
        write_source(tmp_path, f"task_{i}", "x = 1\n")
    with pytest.raises(UserTaskError):
        write_source(tmp_path, "one_more", "x = 1\n")
    # Replacing one that is there is not one more.
    write_source(tmp_path, "task_0", "x = 2\n")


def test_a_server_that_allows_code_says_so_when_it_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loguru import logger

    import visionforge.gui.server as server_mod

    monkeypatch.setenv(WRAPPER_ENV, f'"{sys.executable}" -c pass')
    app = server_mod.app
    names = ("host_policy", "bind_host", "server_mode")
    saved = {n: getattr(app.state, n) for n in names if hasattr(app.state, n)}
    seen: list[str] = []
    sink = logger.add(lambda message: seen.append(str(message)), level="WARNING")
    try:
        for user_code in (False, True):
            mode = ServerMode.from_options(
                enabled=True, trusted_proxies=[PROXY], user_code=user_code
            )
            with patch("uvicorn.Server"), patch("webbrowser.open"):
                server_mod.start_server(host="127.0.0.1", port=8123, server_mode=mode)
            said = any("--allow-user-code" in line for line in seen)
            assert said is user_code
    finally:
        logger.remove(sink)
        for name in names:
            if name in saved:
                setattr(app.state, name, saved[name])
            elif hasattr(app.state, name):
                delattr(app.state, name)


# ── what a hostile file can make the child send ──────────────────────────────


def test_a_reader_stops_at_a_line_longer_than_the_ceiling() -> None:
    import io

    from visionforge.gui.api.job_process import _Relay

    events: list[dict[str, Any]] = []
    relay = _Relay(events.append, max_line=64)
    stream = io.BytesIO(
        b'{"type": "event", "event": {"n": 1}}\n'
        + b"x" * 500
        + b'\n{"type": "event", "event": {"n": 2}}\n'
    )

    relay.read(stream)

    assert relay.overflow is True
    assert events == [{"n": 1}]
    assert relay.drained.is_set()
    # What came after the long line was never read into memory.
    assert stream.tell() < 200


def test_a_child_that_writes_too_long_a_line_is_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from visionforge.core.cancellation import CancellationToken
    from visionforge.gui.api.job_call import call_spec
    from visionforge.gui.api.job_process import ChildJob

    monkeypatch.setenv("PYTHONPATH", str(SRC))
    monkeypatch.delenv(WRAPPER_ENV, raising=False)
    spec = call_spec(textwrap.indent, ("x\n" * 50_000, "padding "), {}, None)

    ok = ChildJob(spec, lambda _e: None, CancellationToken()).supervise()
    cut = ChildJob(
        spec, lambda _e: None, CancellationToken(), max_line=4096
    ).supervise()

    assert ok.status == "completed"
    assert len(ok.result) == 50_000 * len("padding x\n")
    assert (cut.status, cut.killed, cut.result) == ("failed", True, None)
    assert "MiB" in (cut.error or "")


def _answer(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    """The next inspection's child answers ``result``, as a forged ``job_end`` would."""
    from visionforge.gui.api import user_task_routes
    from visionforge.gui.api.job_process import ChildOutcome

    async def forged(*_: Any, **__: Any) -> ChildOutcome:
        return ChildOutcome("completed", result=result)

    monkeypatch.setattr(user_task_routes, "run_in_child", forged)


@pytest.mark.parametrize(
    "result",
    [
        {"$unknown": 1},
        "not an object",
        {"tasks": [], "errors": []},
        {
            "tasks": [{**_GOOD, "config_schema": {"default": {"$path": "x"}}}],
            "errors": {},
        },
        {"tasks": [{**_GOOD, "key": "anomaly"}], "errors": {}},
    ],
)
def test_an_answer_the_child_forged_is_refused_and_the_file_is_not_kept(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: Any
) -> None:
    _answer(monkeypatch, result)

    answer = _put(client, "leaf", _task())

    assert answer.status_code == 422, answer.text
    assert not (_tasks_dir(tmp_path, ANA) / "leaf.py").exists()
    assert _custom(client, ANA) == []


def test_a_file_that_stopped_importing_keeps_the_tasks_it_had(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    stem = {**_GOOD, "key": "stem", "label": "Stem", "source": "stem.py"}
    _answer(monkeypatch, {"tasks": [stem], "errors": {"leaf.py": "OSError: offline"}})

    answer = _put(client, "stem", _task("stem"))

    assert answer.status_code == 200, answer.text
    assert sorted(task["key"] for task in _custom(client, ANA)) == ["leaf", "stem"]
    assert answer.json()["sources"] == ["leaf", "stem"]


def test_a_full_folder_takes_no_task_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from visionforge.gui.disk_quota import grows

    assert grows("PUT /api/custom-sources/{name}")
    assert not grows("DELETE /api/custom-sources/{name}")
    for tight in _serve(tmp_path, monkeypatch, user_code=True, quota_gb=1 / 1024**2):
        tight.get("/api/profiles", headers=ANA)  # makes the profile's folder
        root = _tasks_dir(tmp_path, ANA).parent
        (root / "models").mkdir(exist_ok=True)
        (root / "models" / "weights.bin").write_bytes(b"x" * 4096)
        USAGE.forget(root.resolve())
        assert _put(tight, "leaf", _task()).status_code == 507
        assert not (_tasks_dir(tmp_path, ANA) / "leaf.py").exists()


@pytest.mark.parametrize("defs", [[], {"TaskTrainingConfig": "text"}, None])
def test_a_stored_form_shaped_like_anything_is_still_served(
    client: TestClient, tmp_path: Path, defs: Any
) -> None:
    client.get("/api/profiles", headers=ANA)
    folder = _tasks_dir(tmp_path, ANA)
    folder.mkdir(parents=True, exist_ok=True)
    schema = {"type": "object", "$defs": defs}
    (folder / INDEX_NAME).write_text(
        json.dumps([{**_GOOD, "config_schema": schema}]), encoding="utf-8"
    )

    answer = client.get("/api/custom/leaf/schema", headers=ANA)

    assert answer.status_code == 200
    assert answer.json() == schema
