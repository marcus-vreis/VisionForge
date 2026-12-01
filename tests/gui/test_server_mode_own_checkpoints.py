"""Server mode: the checkpoints a person may name are listed (ADR-258).

A listed file must be one ``confine_config`` accepts for that task, and a file it
refuses must not be listed: both read the same rule (ADR-256).
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from visionforge.gui.api import own_checkpoints, routes
from visionforge.gui.api.config_scope import confine_config
from visionforge.gui.api.dataset_scope import DatasetScope, dataset_scope
from visionforge.gui.api.profiles import ensure_profile
from visionforge.gui.server_mode import (
    READY,
    ROUTE_CLASSES,
    ServerMode,
    answers,
    user_slug,
)
from visionforge.utils.config import ExperimentConfig
from visionforge.utils.detection_config import DetectionConfig

PROXY = "10.0.0.5"
ANA = {"X-Forwarded-User": "ana@lab.org"}
BIA = {"X-Forwarded-User": "bia@lab.org"}
CAI = {"X-Forwarded-User": "cai@lab.org"}
ROUTE = "/api/checkpoints/own"
NONE: dict[str, Any] = {"checkpoints": [], "truncated": False}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from visionforge.gui.server import app

    monkeypatch.setattr(routes, "_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(routes, "_MODELS_DIR", tmp_path / "models")
    (tmp_path / "shared" / "beans" / "train").mkdir(parents=True)
    (tmp_path / "shared" / "pests").mkdir()
    had = hasattr(app.state, "server_mode")
    saved = getattr(app.state, "server_mode", None)
    app.state.server_mode = ServerMode.from_options(
        enabled=True, trusted_proxies=[PROXY], datasets_dirs=[tmp_path / "shared"]
    )
    yield TestClient(app, base_url="http://localhost", client=(PROXY, 50000))
    if had:
        app.state.server_mode = saved
    else:
        del app.state.server_mode


def _root(client: TestClient, tmp_path: Path, headers: dict[str, str]) -> Path:
    client.get("/api/profiles", headers=headers)  # makes the profile and its folder
    return (tmp_path / "profiles" / user_slug(headers["X-Forwarded-User"])).resolve()


def _file(path: Path, age: int = 0) -> Path:
    """A small file modified ``age`` seconds before a fixed instant."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * 10)
    stamp = 2_000_000_000 - age
    os.utime(path, (stamp, stamp))
    return path


def _tree(root: Path) -> None:
    """What one person's folder holds: runs, a stray file, a dataset they sent."""
    _file(root / "models" / "pets_1" / "best_model.pth", 1)
    _file(root / "models" / "pets_1" / "resume.pt", 2)
    _file(root / "models" / "pets_1" / "model.safetensors", 3)
    _file(root / "models" / "pets_1" / "run.json", 4)
    _file(root / "models" / "det_1" / "weights" / "best.pt", 5)
    _file(root / "models" / "stray.pth", 6)
    _file(root / "models" / "_filtered" / "pets" / "filtered.pth", 7)
    _file(root / "models" / "own_code" / "r" / "weights" / "best.pt", 8)
    _file(root / "datasets" / "pets" / "ckpt" / "mine.pth", 9)
    _file(root / "datasets" / "pets" / "W.PT", 10)
    _file(root / "datasets" / "pets" / "m.safetensors", 11)
    _file(root / "datasets" / "pets" / "img.png", 12)


def _list(client: TestClient, task: str, headers: dict[str, str] = ANA) -> Any:
    got = client.get(ROUTE, params={"task": task}, headers=headers)
    assert got.status_code == 200, got.text
    return got.json()


def _labels(body: Any) -> list[str]:
    return [c["label"] for c in body["checkpoints"]]


def test_the_route_is_the_persons_own_and_answered() -> None:
    key = f"GET {ROUTE}"
    assert ROUTE_CLASSES[key] == "owner"
    assert key in READY
    assert answers(key)


def test_a_torch_task_lists_its_runs_and_the_datasets_they_sent(
    client: TestClient, tmp_path: Path
) -> None:
    root = _root(client, tmp_path, ANA)
    _tree(root)
    body = _list(client, "classification")
    assert _labels(body) == [
        "models/pets_1/best_model.pth",
        "models/det_1/weights/best.pt",
        "datasets/pets/ckpt/mine.pth",
        "datasets/pets/W.PT",
    ]
    first = body["checkpoints"][0]
    assert first["path"] == str(root / "models" / "pets_1" / "best_model.pth")
    assert [c["source"] for c in body["checkpoints"]] == [
        "run",
        "run",
        "dataset",
        "dataset",
    ]
    assert first["size_bytes"] == 10
    assert first["modified_at"] == pytest.approx(2_000_000_000 - 1)
    assert body["truncated"] is False
    assert _labels(_list(client, "regression")) == _labels(body)
    assert _labels(_list(client, "segmentation")) == _labels(body)


def test_detection_lists_only_the_checkpoints_of_runs_of_the_server(
    client: TestClient, tmp_path: Path
) -> None:
    _tree(_root(client, tmp_path, ANA))
    body = _list(client, "detection")
    assert _labels(body) == ["models/det_1/weights/best.pt"]
    assert body["checkpoints"][0]["source"] == "run"


def test_anomaly_has_no_checkpoint_to_name(client: TestClient, tmp_path: Path) -> None:
    _tree(_root(client, tmp_path, ANA))
    assert _list(client, "anomaly") == NONE


def test_an_unknown_task_is_refused(client: TestClient, tmp_path: Path) -> None:
    _root(client, tmp_path, ANA)
    got = client.get(ROUTE, params={"task": "poetry"}, headers=ANA)
    assert got.status_code == 422


def test_a_person_never_sees_the_files_of_another(
    client: TestClient, tmp_path: Path
) -> None:
    _tree(_root(client, tmp_path, ANA))
    bia = _root(client, tmp_path, BIA)
    _file(bia / "models" / "bia_run" / "best_model.pth")
    _root(client, tmp_path, CAI)
    for task in ("classification", "detection"):
        assert all("bia_run" not in label for label in _labels(_list(client, task)))
    assert _labels(_list(client, "classification", BIA)) == [
        "models/bia_run/best_model.pth"
    ]
    assert _list(client, "detection", CAI) == NONE


def _link_dir(link: Path, target: Path) -> None:
    """A directory link, or a junction on a Windows account without the privilege."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            check=False,
        )
        if made.returncode == 0:
            return
    pytest.skip("this account cannot create directory links")


def test_a_link_out_of_the_folder_is_not_followed(
    client: TestClient, tmp_path: Path
) -> None:
    root = _root(client, tmp_path, ANA)
    outside = tmp_path / "outside"
    _file(outside / "secret.pth")
    _file(outside / "secret.pt")
    _link_dir(root / "datasets" / "pets", outside)
    _link_dir(root / "models" / "linked_run", outside)
    for task in ("classification", "detection"):
        assert _list(client, task) == NONE


def test_a_file_link_is_not_listed(client: TestClient, tmp_path: Path) -> None:
    root = _root(client, tmp_path, ANA)
    outside = _file(tmp_path / "outside" / "secret.pth")
    (root / "datasets" / "pets").mkdir()
    try:
        (root / "datasets" / "pets" / "link.pth").symlink_to(outside)
    except OSError:
        pytest.skip("this account cannot create symbolic links")
    assert _list(client, "classification") == NONE


def test_the_list_is_newest_first_and_cut_at_the_limit(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(client, tmp_path, ANA)
    for n in range(5):
        _file(root / "models" / f"r{n}" / "best_model.pth", age=n * 10)
    monkeypatch.setattr(own_checkpoints, "MAX_ENTRIES", 3)
    body = _list(client, "classification")
    assert _labels(body) == [f"models/r{n}/best_model.pth" for n in range(3)]
    assert body["truncated"] is True


def test_the_walk_stops_at_the_depth(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(client, tmp_path, ANA)
    _file(root / "models" / "run" / "a" / "b" / "c" / "deep.pth")
    _file(root / "models" / "run" / "shallow.pth")
    monkeypatch.setattr(own_checkpoints, "MAX_DEPTH", 2)
    assert _labels(_list(client, "classification")) == ["models/run/shallow.pth"]


def test_the_walk_stops_at_the_files_scanned(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(client, tmp_path, ANA)
    for n in range(4):
        _file(root / "datasets" / "big" / f"f{n}.png")
    _file(root / "datasets" / "big" / "z.pth")
    monkeypatch.setattr(own_checkpoints, "MAX_SCANNED", 3)
    body = _list(client, "classification")
    assert body["truncated"] is True
    assert body["checkpoints"] == []


def test_on_a_local_install_nothing_is_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from visionforge.gui.server import app

    monkeypatch.setattr(routes, "_PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(routes, "_MODELS_DIR", tmp_path / "models")
    _file(tmp_path / "models" / "run" / "best_model.pth")
    got = TestClient(app).get(ROUTE, params={"task": "classification"})
    assert got.status_code == 200
    assert got.json() == NONE


def _classification(shared: Path, weights: str) -> BaseModel:
    return ExperimentConfig.model_validate(
        {
            "name": "beans",
            "model": {"name": "resnet18", "num_classes": 2, "weights_path": weights},
            "data": {"base_dir": str(shared / "beans")},
        }
    )


def _detection(shared: Path, weights: str) -> BaseModel:
    return DetectionConfig.model_validate(
        {
            "name": "pests",
            "model": {"num_classes": 2, "weights_path": weights},
            "data": {"base_dir": str(shared / "pests")},
        }
    )


def _accepted(config: BaseModel, tmp_path: Path, root: Path) -> bool:
    profile = ensure_profile(user_slug("ana@lab.org"), "ana", tmp_path / "profiles")
    shared = (tmp_path / "shared").resolve()
    scope = DatasetScope(
        readable=(root / "datasets", shared), owner=profile.slug, own=root / "datasets"
    )
    scoped = profile.scope_model(config)
    with dataset_scope(scope):
        try:
            confine_config(scoped, profile)
        except HTTPException:
            return False
    return True


@pytest.mark.parametrize("task", ["classification", "detection"])
def test_every_listed_file_is_one_the_config_rule_accepts(
    client: TestClient, tmp_path: Path, task: str
) -> None:
    root = _root(client, tmp_path, ANA)
    _tree(root)
    build = _classification if task == "classification" else _detection
    listed = [c["path"] for c in _list(client, task)["checkpoints"]]
    assert listed
    for path in listed:
        assert _accepted(build(tmp_path / "shared", path), tmp_path, root), path


def test_a_file_the_rule_refuses_is_not_listed(
    client: TestClient, tmp_path: Path
) -> None:
    """Each file of the tree that detection's rule refuses is absent from its list."""
    root = _root(client, tmp_path, ANA)
    _tree(root)
    listed = {c["path"] for c in _list(client, "detection")["checkpoints"]}
    refused = [
        file
        for file in root.rglob("*.pt*")
        if not _accepted(_detection(tmp_path / "shared", str(file)), tmp_path, root)
    ]
    assert len(refused) >= 3  # the dataset, _filtered and own_code files
    assert listed.isdisjoint(str(file) for file in refused)
