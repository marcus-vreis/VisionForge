"""Server mode: hiding a person's own task and its code tour (ADR-255).

The real app behind the trusted proxy; a file sent is imported by a real child
Python, which also reads the hooks the tour shows. The server never imports it.
"""

from __future__ import annotations

import json
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.gui.test_server_user_tasks import (
    _GOOD,
    ANA,
    BIA,
    _answer,
    _custom,
    _put,
    _serve,
    _task,
    _tasks_dir,
)
from visionforge.gui.api.user_task_store import (
    HIDDEN_NAME,
    INDEX_NAME,
    MAX_HIDDEN,
    MAX_HIDDEN_BYTES,
    TOUR_MAX_LINE_CHARS,
    TOUR_MAX_LINES,
    UserTaskError,
    read_hidden,
    stored_tasks,
    trimmed_tour,
)
from visionforge.tasks.registry import registered_tasks
from visionforge.utils.messages import tr

_HOOKS = """
    def build_model(self, cfg):
        import torch.nn as nn
        return nn.Linear(3, 1)

    def build_loaders(self, cfg):
        return [], [], None
"""

_SECTION = {
    "id": "model",
    "name": "Leaf.build_model",
    "file": "tasks/leaf.py",
    "first_line": 10,
    "lines": ["def build_model(self, cfg):", "    return None"],
    "first": 0,
    "last": 0,
    "readable": True,
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A server whose operator allowed people's own code."""
    yield from _serve(tmp_path, monkeypatch, user_code=True)


@pytest.fixture
def plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    yield from _serve(tmp_path, monkeypatch)


def _hide(client: TestClient, key: str, who: dict[str, str] = ANA) -> Any:
    return client.post(f"/api/custom/{key}/hide", headers=who)


def _unhide(client: TestClient, key: str, who: dict[str, str] = ANA) -> Any:
    return client.post(f"/api/custom/{key}/unhide", headers=who)


def _hidden_flags(client: TestClient, who: dict[str, str] = ANA) -> dict[str, bool]:
    body = client.get("/api/custom-sources", headers=who).json()
    return {task["key"]: task["hidden"] for task in body["tasks"]}


def _with_hooks(key: str = "leaf") -> str:
    return _task(key) + textwrap.indent(textwrap.dedent(_HOOKS), "    ")


def _write_index(tmp_path: Path, client: TestClient, tasks: list[Any]) -> Path:
    client.get("/api/profiles", headers=ANA)  # makes the profile's folder
    folder = _tasks_dir(tmp_path, ANA)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / INDEX_NAME).write_text(json.dumps(tasks), encoding="utf-8")
    return folder


# ── hide and restore ─────────────────────────────────────────────────────────


def test_a_hidden_task_leaves_the_task_bar_and_comes_back(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    assert _put(client, "pine", _task("pine")).status_code == 200

    first = _hide(client, "leaf")
    again = _hide(client, "leaf")

    assert first.status_code == 200, first.text
    assert first.json()["action"] == "hidden"
    assert first.json()["detail"] == tr("user_task.hidden")
    assert again.json()["detail"] == tr("custom.already_hidden")
    assert [task["key"] for task in _custom(client, ANA)] == ["pine"]
    assert _hidden_flags(client) == {"leaf": True, "pine": False}
    hidden_file = _tasks_dir(tmp_path, ANA) / HIDDEN_NAME
    assert json.loads(hidden_file.read_text(encoding="utf-8")) == ["leaf"]
    # Still the person's task: its form loads.
    assert client.get("/api/custom/leaf/schema", headers=ANA).status_code == 200

    restored = _unhide(client, "leaf")

    assert restored.status_code == 200
    assert restored.json()["action"] == "unhidden"
    assert sorted(task["key"] for task in _custom(client, ANA)) == ["leaf", "pine"]
    assert _hidden_flags(client) == {"leaf": False, "pine": False}
    # Nothing hidden leaves no file behind.
    assert not hidden_file.exists()


def test_hiding_is_per_person(client: TestClient, tmp_path: Path) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    assert _put(client, "leaf", _task(), who=BIA).status_code == 200
    assert _hide(client, "leaf").status_code == 200

    # Bia still sees her own task of that key, and cannot restore Ana's.
    assert [task["key"] for task in _custom(client, BIA)] == ["leaf"]
    assert _unhide(client, "leaf", who=BIA).status_code == 200
    assert _custom(client, ANA) == []
    assert _hidden_flags(client) == {"leaf": True}
    assert not (_tasks_dir(tmp_path, BIA) / HIDDEN_NAME).exists()


def test_a_task_the_person_does_not_have_cannot_be_hidden(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200

    answer = _hide(client, "leaf", who=BIA)

    assert answer.status_code == 404
    assert "leaf" in answer.json()["detail"]
    assert not (_tasks_dir(tmp_path, BIA) / HIDDEN_NAME).exists()
    assert [task["key"] for task in _custom(client, ANA)] == ["leaf"]


def test_a_task_the_person_does_not_have_cannot_be_restored(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    assert _hide(client, "leaf").status_code == 200

    answer = _unhide(client, "ghost")

    assert answer.status_code == 404
    assert "ghost" in answer.json()["detail"]
    assert _unhide(client, "leaf", who=BIA).status_code == 404
    assert _hidden_flags(client) == {"leaf": True}


def test_without_the_switch_hiding_and_the_tour_stay_closed(plain: TestClient) -> None:
    closed = plain.get("/api/session", headers=ANA).json()["closed"]
    for key in (
        "POST /api/custom/{key}/hide",
        "POST /api/custom/{key}/unhide",
        "GET /api/custom/{key}/code-tour",
        "DELETE /api/custom/{key}",
    ):
        assert key in closed
    assert _hide(plain, "leaf").status_code == 404
    assert _unhide(plain, "leaf").status_code == 404
    assert plain.get("/api/custom/leaf/code-tour", headers=ANA).status_code == 404


def test_deleting_by_key_stays_closed_with_the_switch(client: TestClient) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    closed = client.get("/api/session", headers=ANA).json()["closed"]

    answer = client.delete("/api/custom/leaf?confirm=leaf", headers=ANA)

    assert "DELETE /api/custom/{key}" in closed
    assert answer.status_code == 404
    assert [task["key"] for task in _custom(client, ANA)] == ["leaf"]


def test_deleting_the_file_forgets_its_hidden_key(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    assert _hide(client, "leaf").status_code == 200

    assert client.delete("/api/custom-sources/leaf", headers=ANA).status_code == 200

    assert read_hidden(_tasks_dir(tmp_path, ANA).parent) == set()
    # The same key sent again is not born hidden.
    assert _put(client, "leaf", _task()).status_code == 200
    assert [task["key"] for task in _custom(client, ANA)] == ["leaf"]


def test_re_sending_keeps_a_hidden_task_hidden_and_forgets_one_that_is_gone(
    client: TestClient, tmp_path: Path
) -> None:
    assert _put(client, "leaf", _task()).status_code == 200
    assert _hide(client, "leaf").status_code == 200

    assert _put(client, "leaf", _task(extra="width: int = 2")).status_code == 200
    assert _hidden_flags(client) == {"leaf": True}

    renamed = _task().replace('key="leaf"', 'key="oak"')
    assert _put(client, "leaf", renamed).status_code == 200
    assert _hidden_flags(client) == {"oak": False}
    assert read_hidden(_tasks_dir(tmp_path, ANA).parent) == set()


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"leaf": True}),
        json.dumps(["../x"]),
        json.dumps([1]),
        json.dumps([f"k{i}" for i in range(MAX_HIDDEN + 1)]),
        json.dumps(["leaf"]) + " " * MAX_HIDDEN_BYTES,
    ],
    ids=["not-json", "not-a-list", "path", "number", "too-many", "too-large"],
)
def test_a_hidden_list_somebody_edited_hides_nothing(
    client: TestClient, tmp_path: Path, content: str
) -> None:
    folder = _write_index(tmp_path, client, [_GOOD])
    (folder / HIDDEN_NAME).write_text(content, encoding="utf-8")

    assert read_hidden(folder.parent) == set()
    assert [task["key"] for task in _custom(client, ANA)] == ["leaf"]
    assert _hidden_flags(client) == {"leaf": False}


def test_a_well_formed_hidden_list_hides_only_the_index_keys(
    client: TestClient, tmp_path: Path
) -> None:
    folder = _write_index(tmp_path, client, [_GOOD])
    (folder / HIDDEN_NAME).write_text(json.dumps(["leaf", "ghost"]), encoding="utf-8")

    assert _custom(client, ANA) == []
    assert _hidden_flags(client) == {"leaf": True}
    assert _unhide(client, "leaf").status_code == 200
    # Rewriting it dropped the key the index does not have.
    assert not (folder / HIDDEN_NAME).exists()


# ── the code tour ────────────────────────────────────────────────────────────


def test_the_tour_shows_the_persons_hooks_read_in_the_child(
    client: TestClient,
) -> None:
    before = set(sys.modules)
    assert _put(client, "leaf", _with_hooks()).status_code == 200

    pt = client.get("/api/custom/leaf/code-tour", headers={**ANA, "X-VF-Lang": "pt"})
    en = client.get("/api/custom/leaf/code-tour", headers={**ANA, "X-VF-Lang": "en"})

    assert pt.status_code == 200, pt.text
    sections = {section["id"]: section for section in pt.json()}
    assert set(sections) == {"data", "model", "loss", "validate"}
    model = sections["model"]
    assert model["name"] == "Leaf.build_model"
    assert model["file"] == "tasks/leaf.py"
    assert model["lines"][0] == "def build_model(self, cfg):"
    assert "return nn.Linear(3, 1)" in model["lines"][2]
    assert model["notes"][0]["first"] == 0
    assert pt.json()[0]["notes"][0]["text"] != en.json()[0]["notes"][0]["text"]
    assert not [name for name in set(sys.modules) - before if "vf_user_tasks" in name]
    assert "leaf" not in {info.key for info in registered_tasks()}


def test_a_task_with_its_own_loop_shows_its_run(client: TestClient) -> None:
    own_loop = _task() + "\n    def run(self, cfg, emit=None, cancel_token=None):\n"
    own_loop += "        return {'acc': 1.0}\n"
    assert _put(client, "leaf", own_loop).status_code == 200

    tour = client.get("/api/custom/leaf/code-tour", headers=ANA).json()

    assert [section["id"] for section in tour][-1] == "train"
    assert tour[-1]["lines"][0].startswith("def run(")


def test_another_persons_tour_is_not_served(client: TestClient) -> None:
    assert _put(client, "leaf", _with_hooks()).status_code == 200

    answer = client.get("/api/custom/leaf/code-tour", headers=BIA)

    assert answer.status_code == 404
    assert answer.json()["detail"] == tr("user_task.unknown", key="leaf")


def test_an_index_written_before_the_tour_asks_for_the_file_again(
    client: TestClient, tmp_path: Path
) -> None:
    _write_index(tmp_path, client, [_GOOD])

    answer = client.get("/api/custom/leaf/code-tour", headers=ANA)

    assert answer.status_code == 404
    assert answer.json()["detail"] == tr("user_task.no_tour")
    assert [task["key"] for task in _custom(client, ANA)] == ["leaf"]


def test_a_stored_section_without_source_says_so(
    client: TestClient, tmp_path: Path
) -> None:
    unread = {**_SECTION, "lines": ["# build_model"], "readable": False}
    _write_index(tmp_path, client, [{**_GOOD, "code_tour": [unread]}])

    (section,) = client.get("/api/custom/leaf/code-tour", headers=ANA).json()

    assert section["step"] == "model"
    assert section["notes"][0]["text"] == tr(
        "code.custom.no_source", name="Leaf.build_model"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"id": "exfiltrate"},
        {"lines": []},
        {"lines": ["x" * (TOUR_MAX_LINE_CHARS + 1)]},
        {"lines": ["x"] * (TOUR_MAX_LINES + 1)},
        {"first": 1, "last": 5},
        {"first": 1, "last": 0},
        {"first_line": 0},
        {"name": "x" * 301},
        {"readable": "yes please"},
        {"lines": None},
    ],
)
def test_a_forged_stored_tour_is_refused(change: dict[str, Any]) -> None:
    assert stored_tasks([{**_GOOD, "code_tour": [_SECTION]}])
    with pytest.raises(UserTaskError):
        stored_tasks([{**_GOOD, "code_tour": [{**_SECTION, **change}]}])


def test_more_sections_than_a_task_has_are_refused() -> None:
    with pytest.raises(UserTaskError):
        stored_tasks([{**_GOOD, "code_tour": [_SECTION] * 6}])


def test_a_forged_index_tour_reads_as_no_tasks(
    client: TestClient, tmp_path: Path
) -> None:
    forged = {**_SECTION, "lines": ["x" * (TOUR_MAX_LINE_CHARS + 1)]}
    _write_index(tmp_path, client, [{**_GOOD, "code_tour": [forged]}])

    assert _custom(client, ANA) == []
    assert client.get("/api/custom/leaf/code-tour", headers=ANA).status_code == 404


def test_a_child_answer_with_a_forged_tour_keeps_no_file(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = {**_SECTION, "first": 0, "last": 9}
    _answer(monkeypatch, {"tasks": [{**_GOOD, "code_tour": [forged]}], "errors": {}})

    answer = _put(client, "leaf", _task())

    assert answer.status_code == 422, answer.text
    assert not (_tasks_dir(tmp_path, ANA) / "leaf.py").exists()


def test_a_long_hook_is_trimmed_to_what_the_index_keeps() -> None:
    long_hook = {
        **_SECTION,
        "lines": ["y" * (TOUR_MAX_LINE_CHARS * 2)] * (TOUR_MAX_LINES + 10),
        "first": TOUR_MAX_LINES + 2,
        "last": TOUR_MAX_LINES + 5,
    }

    (trimmed,) = trimmed_tour([long_hook])

    assert len(trimmed["lines"]) == TOUR_MAX_LINES
    assert {len(line) for line in trimmed["lines"]} == {TOUR_MAX_LINE_CHARS}
    assert trimmed["first"] == trimmed["last"] == TOUR_MAX_LINES - 1
    (task,) = stored_tasks([{**_GOOD, "code_tour": [trimmed]}])
    assert len(task.code_tour[0].lines) == TOUR_MAX_LINES
