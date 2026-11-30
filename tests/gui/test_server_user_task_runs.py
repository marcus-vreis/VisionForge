"""Server mode: a run of a person's own task, trained in a real child (ADR-255).

The real app behind the trusted proxy, with ``--allow-user-code``. The task is
the scaffold's (``visionforge new-task``): a small network on synthetic data,
so a run here is a real training of a few seconds on the CPU.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import visionforge
from tests.gui.conftest import start_job
from visionforge.gui.api import execution, routes, submission, user_task_runs
from visionforge.gui.api.dataset_scope import DatasetScope
from visionforge.gui.api.job_wrapper import WRAPPER_ENV
from visionforge.gui.api.profiles import Profile
from visionforge.gui.api.user_task_runs import (
    OWN_RUNS,
    checked_report,
    inside_folder,
    is_own_code_run,
    own_code_config,
    own_code_folders,
    own_code_outputs,
    run_label,
)
from visionforge.gui.api.user_task_store import StoredTask
from visionforge.gui.server_mode import ServerMode, user_slug
from visionforge.tasks.registry import registered_tasks
from visionforge.tasks.scaffold import scaffold_task
from visionforge.utils.messages import tr

SRC = Path(visionforge.__file__).resolve().parents[1]
PROXY = "10.0.0.5"
ANA = {"X-Forwarded-User": "ana@lab.org"}
BIA = {"X-Forwarded-User": "bia@lab.org"}
KEY = "leafdemo"
WAIT_S = 240.0


@contextlib.contextmanager
def _server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The real app in server mode with people's code allowed and an empty queue."""
    from visionforge.gui.server import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(routes, "_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(routes, "_MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(execution, "_JOB_STATES", {})
    monkeypatch.setattr(execution, "_latest_run_id", None)
    monkeypatch.setattr(submission, "cuda_context_broken", lambda: False)
    monkeypatch.setattr(submission, "_TRAINING_STACK", ())
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.delenv(WRAPPER_ENV, raising=False)
    execution._LANES.reset()
    had = hasattr(app.state, "server_mode")
    saved = getattr(app.state, "server_mode", None)
    app.state.server_mode = ServerMode.from_options(
        enabled=True, trusted_proxies=[PROXY], user_code=True
    )
    test_client = TestClient(app, base_url="http://localhost", client=(PROXY, 50000))
    try:
        with test_client:
            yield test_client
    finally:
        execution._LANES.reset()
        if had:
            app.state.server_mode = saved
        else:
            del app.state.server_mode


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    with _server(tmp_path, monkeypatch) as test_client:
        yield test_client


@pytest.fixture
def source(tmp_path: Path) -> str:
    """The task file ``visionforge new-task`` writes."""
    path: Path = scaffold_task(KEY, directory=tmp_path / "scaffold")
    return path.read_text(encoding="utf-8")


def _root(tmp_path: Path, who: dict[str, str]) -> Path:
    slug: str = user_slug(who["X-Forwarded-User"])
    return tmp_path / "profiles" / slug


def _config(tmp_path: Path, who: dict[str, str], **extra: Any) -> dict[str, Any]:
    return {
        "name": "demo",
        "data": {"base_dir": str(_root(tmp_path, who) / "datasets"), "num_workers": 0},
        "training": {"epochs": 2, "batch_size": 16},
        "device": {"kind": "cpu"},
        "n_samples": 32,
        **extra,
    }


def _send(client: TestClient, source: str, who: dict[str, str] = ANA) -> None:
    answer = client.put(
        f"/api/custom-sources/{KEY}", json={"source": source}, headers=who
    )
    assert answer.status_code == 200, answer.text


def _train(client: TestClient, config: dict[str, Any], who: dict[str, str]) -> str:
    answer = client.post(f"/api/custom/{KEY}/run", json=config, headers=who)
    assert answer.status_code == 200, answer.text
    run_id = str(answer.json()["run_id"])
    deadline = time.monotonic() + WAIT_S
    while any(job.run_id == run_id for job in execution._LANES.jobs()):
        assert time.monotonic() < deadline, f"{run_id} never ended"
        time.sleep(0.05)
    return run_id


def _status(client: TestClient, run_id: str, who: dict[str, str]) -> dict[str, Any]:
    answer = client.get(f"/api/experiment/status?run_id={run_id}", headers=who)
    return dict(answer.json())


def test_a_persons_task_trains_in_a_child_and_lands_among_their_own_code_runs(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    elsewhere = tmp_path / "elsewhere"

    run_id = _train(
        client,
        _config(tmp_path, ANA, output={"models_dir": str(elsewhere)}),
        ANA,
    )

    status = _status(client, run_id, ANA)
    assert status["status"] == "completed", status["error"]
    own = _root(tmp_path, ANA) / "models" / OWN_RUNS
    result = client.get(f"/api/experiment/result/{run_id}", headers=ANA).json()
    run_dir = Path(result["report"]["run_dir"])
    assert run_dir.is_relative_to(own)
    # Where a run writes is not the browser's to say.
    assert not elsewhere.exists()
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed"
    assert result["report"]["task"] == f"custom:{KEY}"
    assert result["report"]["total_epochs"] == 2
    assert set(result["report"]["metrics"]) == {"mae"}
    # The server trained nothing and imported nothing of it.
    assert KEY not in {info.key for info in registered_tasks()}
    # The History is the person's own: nobody else sees or reaches the run.
    mine = client.get("/api/runs", headers=ANA).json()
    theirs = client.get("/api/runs", headers=BIA).json()
    assert run_dir.name in json.dumps(mine)
    assert run_dir.name not in json.dumps(theirs)
    assert client.get(f"/api/runs/{run_dir.name}", headers=BIA).status_code == 404


def test_no_checkpoint_action_is_taken_on_a_run_a_persons_code_wrote(
    client: TestClient, tmp_path: Path
) -> None:
    """Whatever its run.json says of itself: here it claims to be a classification."""
    client.get("/api/profiles", headers=ANA)
    run_dir = _root(tmp_path, ANA) / "models" / OWN_RUNS / "forged_20261130_1"
    run_dir.mkdir(parents=True)
    (run_dir / "best_model.pth").write_bytes(b"not a checkpoint")
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "id": "forged_20261130_1",
                "status": "completed",
                "config": {"task": "multiclass", "model": {"name": "resnet18"}},
                "artifacts": {"model": str(run_dir / "best_model.pth")},
            }
        ),
        encoding="utf-8",
    )

    for action in ("export_onnx", "gradcam", "test", "batch_predict", "label_suspects"):
        answer = client.post(
            f"/api/runs/forged_20261130_1/{action}", json={}, headers=ANA
        )
        assert answer.status_code in (400, 422), (action, answer.text)
        if answer.status_code == 400:
            assert answer.json()["detail"] == tr("user_task.no_run_action")
    # Continuing would load the folder's checkpoint in a job that may write
    # the whole profile.
    resume = client.post("/api/runs/forged_20261130_1/resume", headers=ANA)
    assert resume.status_code == 400
    assert resume.json()["detail"] == tr("user_task.no_run_action")
    # At least the actions that take no body reach the refusal itself.
    onnx = client.post("/api/runs/forged_20261130_1/export_onnx", json={}, headers=ANA)
    assert onnx.status_code == 400
    assert onnx.json()["detail"] == tr("user_task.no_run_action")


def test_a_config_the_task_refuses_fails_the_run_with_the_fields_name(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)

    run_id = _train(client, _config(tmp_path, ANA, n_samples=1), ANA)

    status = _status(client, run_id, ANA)
    assert status["status"] == "failed"
    assert "n_samples" in status["error"]


def test_a_relative_dataset_folder_is_refused_before_anything_is_queued(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    config = _config(tmp_path, ANA)

    for relative in ("datasets", "./datasets", "~/datasets"):
        config["data"]["base_dir"] = relative
        answer = client.post(f"/api/custom/{KEY}/run", json=config, headers=ANA)
        assert answer.status_code == 422
        assert answer.json()["detail"] == tr("user_task.relative_base_dir")
    assert not list(execution._LANES.jobs())


def test_a_config_without_a_dataset_folder_is_not_refused_for_it(
    tmp_path: Path,
) -> None:
    configs: list[dict[str, Any]] = [
        {},
        {"data": {}},
        {"data": {"base_dir": ""}},
        {"data": "x"},
    ]
    for config in configs:
        assert own_code_config(tmp_path, config)["output"]["models_dir"]


def test_a_non_finite_metric_of_a_simple_run_reaches_the_result_route(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    hook = '        return {"mae": sum(errors) / max(len(errors), 1)}\n'
    nan = '        return {"mae": 0.5, "aux": float("nan")}\n'
    _send(client, source.replace(hook, nan))

    run_id = _train(client, _config(tmp_path, ANA), ANA)

    answer = client.get(f"/api/experiment/result/{run_id}", headers=ANA)
    assert answer.status_code == 200, answer.text
    assert answer.json()["report"]["metrics"]["aux"] is None


def test_a_task_somebody_else_has_is_not_found(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)

    answer = client.post(
        f"/api/custom/{KEY}/run", json=_config(tmp_path, BIA), headers=BIA
    )

    assert answer.status_code == 404
    assert answer.json()["detail"] == tr("user_task.unknown", key=KEY)


# ── the pieces ───────────────────────────────────────────────────────────────

_TASK = StoredTask(
    key="leaf",
    label="Leaf",
    accent="#3a9e5f",
    metrics={"acc": "higher"},
    primary_metric="acc",
    source="leaf.py",
    config_schema={"type": "object"},
)


def test_a_job_that_is_not_a_childs_never_runs_a_persons_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution, "_JOB_STATES", {})

    async def never(*_: Any, **__: Any) -> None:
        raise AssertionError("the task would have run in a thread of the server")

    monkeypatch.setattr(user_task_runs, "call_in_job", never)
    state = start_job(execution, "thread_1")
    assert state.isolated is False

    asyncio.run(user_task_runs.execute_user_task(tmp_path, _TASK, {}, "thread_1"))

    assert state.run["status"] == "failed"
    assert "child process" in state.run["error"]


def test_the_sandbox_of_such_a_job_writes_only_its_own_outputs(tmp_path: Path) -> None:
    root = tmp_path / "profiles" / "ana"
    shared = tmp_path / "shared"
    scope = DatasetScope(readable=(root / "datasets", shared), owner="ana", own=root)

    folders = own_code_folders(root, scope)

    assert folders.write == (
        root / "models" / OWN_RUNS,
        root / OWN_RUNS / "graphics",
        root / OWN_RUNS / "logs",
        root / OWN_RUNS / "reports",
    )
    # Not the models of the built-in tasks, which the server's actions load.
    assert root / "models" not in folders.write
    assert folders.read == (root / "datasets", shared, root / "tasks")
    assert own_code_outputs(root)["models_dir"] == (
        (root / "models" / OWN_RUNS).as_posix()
    )


def test_a_report_is_checked_before_it_is_stored(tmp_path: Path) -> None:
    root = tmp_path / "ana"
    inside = root / "models" / OWN_RUNS / "demo_1"
    good = {"metrics": {"acc": 0.9}, "total_epochs": 2, "run_dir": str(inside)}

    assert checked_report(good, root).run_dir == str(inside)
    for bad in (
        {**good, "run_dir": str(root / "models" / "classification" / "x")},
        {**good, "run_dir": str(inside / ".." / ".." / ".." / "tokens")},
        {**good, "metrics": {"acc": "high"}},
        {**good, "device_used": "x" * 500},
        "not a report",
    ):
        with pytest.raises(ValueError):
            checked_report(bad, root)


def test_a_run_folder_is_told_by_where_it_is(tmp_path: Path) -> None:
    ana = Profile(slug="ana", name="Ana", models_dir=tmp_path / "models", root=tmp_path)

    assert is_own_code_run(tmp_path / "models" / OWN_RUNS / "demo_1", ana)
    assert not is_own_code_run(tmp_path / "models" / "classification" / "x", ana)
    assert not is_own_code_run(tmp_path / "models" / f"{OWN_RUNS}_x" / "y", ana)


@pytest.mark.parametrize(
    ("config", "label"),
    [
        ({"name": "demo-1"}, "demo-1"),
        ({"name": "../x"}, "leaf"),
        ({"name": 3}, "leaf"),
        ({"name": "a" * 80}, "leaf"),
        ({}, "leaf"),
    ],
)
def test_a_runs_name_is_the_configs_only_when_it_is_a_plain_name(
    config: dict[str, Any], label: str
) -> None:
    assert run_label(config, "leaf") == label


def test_the_child_needs_the_source_tree_on_its_path() -> None:
    # A guard for this file's own fixture: the child imports visionforge by path.
    assert (SRC / "visionforge" / "__init__.py").is_file()
    assert os.pathsep not in str(SRC)


def test_a_reported_path_is_judged_before_the_filesystem_sees_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UNC or relative path is refused without being resolved (ADR-255)."""
    folder = tmp_path / "models" / "own_code"
    folder.mkdir(parents=True)
    assert inside_folder(str(folder / "run"), folder)

    resolved: list[str] = []
    real = Path.resolve

    def spy(self: Path, strict: bool = False) -> Path:
        resolved.append(str(self))
        return real(self, strict)

    monkeypatch.setattr(Path, "resolve", spy)
    refused = [
        "//attacker.example/share/x",
        "models/own_code/run",
        str(folder / ".." / "classification" / "x"),
        str(tmp_path / "models" / "classification" / "x"),
        "",
    ]
    for path in refused:
        assert not inside_folder(path, folder), path
    # Only the server's own folder was resolved, never the reported string.
    assert set(resolved) <= {str(folder)}
