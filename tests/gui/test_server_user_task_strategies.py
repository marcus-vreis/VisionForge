"""Server mode: a sweep, replicates and a paired comparison of a person's own task.

The real app behind the trusted proxy, with ``--allow-user-code``, and the
scaffold's task (``visionforge new-task``) trained for real in a real child,
as ``test_server_user_task_runs.py`` does for a single run (ADR-255).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.gui.conftest import start_job
from tests.gui.test_server_user_task_runs import (
    ANA,
    BIA,
    KEY,
    WAIT_S,
    _config,
    _root,
    _send,
    _server,
)
from visionforge.gui.api import execution, user_task_strategies
from visionforge.gui.api.schemas import (
    ReplicatedComparisonRequest,
    ReplicatesRequest,
    SweepRequest,
)
from visionforge.gui.api.user_task_child import (
    MAX_OVERRIDE_KEYS,
    MAX_TEXT_CHARS,
    bounded_report,
    run_user_strategy,
)
from visionforge.gui.api.user_task_runs import OWN_RUNS
from visionforge.gui.api.user_task_store import StoredTask
from visionforge.gui.api.user_task_strategies import (
    MAX_OWN_STRATEGY_UNITS,
    MAX_REPORT_BYTES,
    SweepReport,
    checked_strategy_report,
    execute_user_strategy,
)
from visionforge.tasks.registry import registered_tasks
from visionforge.tasks.scaffold import scaffold_task
from visionforge.utils.messages import tr


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    with _server(tmp_path, monkeypatch) as test_client:
        yield test_client


@pytest.fixture
def source(tmp_path: Path) -> str:
    """The task file ``visionforge new-task`` writes."""
    path: Path = scaffold_task(KEY, directory=tmp_path / "scaffold")
    return path.read_text(encoding="utf-8")


def _base(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return _config(tmp_path, ANA, training={"epochs": 1, "batch_size": 16}, **extra)


def _submit(client: TestClient, strategy: str, body: dict[str, Any]) -> str:
    answer = client.post(f"/api/custom/{KEY}/{strategy}", json=body, headers=ANA)
    assert answer.status_code == 200, answer.text
    run_id = str(answer.json()["run_id"])
    deadline = time.monotonic() + WAIT_S
    while any(job.run_id == run_id for job in execution._LANES.jobs()):
        assert time.monotonic() < deadline, f"{run_id} never ended"
        time.sleep(0.05)
    return run_id


def _result(client: TestClient, run_id: str) -> dict[str, Any]:
    status = client.get(f"/api/experiment/status?run_id={run_id}", headers=ANA).json()
    assert status["status"] == "completed", status["error"]
    answer = client.get(f"/api/experiment/result/{run_id}", headers=ANA)
    return dict(answer.json()["report"])


def _assert_own(tmp_path: Path, report: dict[str, Any], run_dirs: list[str]) -> None:
    """Every folder the job wrote is among the person's own-code outputs."""
    root = _root(tmp_path, ANA)
    reports = Path(report["report_dir"])
    assert reports.is_relative_to(root / OWN_RUNS / "reports")
    assert any(reports.glob("*_summary.json"))
    for run_dir in run_dirs:
        assert Path(run_dir).is_relative_to(root / "models" / OWN_RUNS)
        assert (Path(run_dir) / "run.json").is_file()
    # The History group, written in the child, sits among the own-code runs.
    groups = [
        path
        for path in (root / "models" / OWN_RUNS).rglob("run.json")
        if "group" in json.loads(path.read_text(encoding="utf-8"))
    ]
    assert len(groups) == 1
    # The server imported nothing of the person's code.
    assert KEY not in {info.key for info in registered_tasks()}


def test_a_persons_sweep_runs_whole_in_a_child(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    elsewhere = tmp_path / "elsewhere"
    body = {
        "config": _base(tmp_path, output={"reports_dir": str(elsewhere)}),
        "search_space": {"training.learning_rate": [0.01, 0.001]},
    }

    report = _result(client, _submit(client, "sweep", body))

    assert report["total_trials"] == report["planned_trials"] == 2
    assert report["metric"] == "mae"
    assert report["best_trial"] is not None
    _assert_own(tmp_path, report, [t["run_dir"] for t in report["trials"]])
    assert not elsewhere.exists()
    # Nobody else finds the job's runs.
    theirs = json.dumps(client.get("/api/runs", headers=BIA).json())
    assert Path(report["trials"][0]["run_dir"]).name not in theirs


def test_a_persons_replicates_run_whole_in_a_child(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)

    run_id = _submit(
        client, "replicates", {"config": _base(tmp_path), "n_replicates": 2}
    )

    report = _result(client, run_id)
    assert report["successful_replicates"] == 2
    assert report["headline"]["n"] == 2
    _assert_own(tmp_path, report, [t["run_dir"] for t in report["trials"]])


def test_a_persons_paired_comparison_runs_whole_in_a_child(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    body = {
        "config": _base(tmp_path),
        "variants": {"base": {}, "slow": {"training.learning_rate": 0.0001}},
        "seeds": [1, 2],
    }

    report = _result(client, _submit(client, "replicated-comparison", body))

    assert set(report["variants"]) == {"base", "slow"}
    assert len(report["comparisons"]) == 1
    rows = [t for v in report["variants"].values() for t in v["trials"]]
    assert len(rows) == 4
    _assert_own(tmp_path, report, [t["run_dir"] for t in rows])


def test_a_search_path_the_task_lacks_fails_the_run_in_the_child(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    body = {"config": _base(tmp_path), "search_space": {"training.nope": [1, 2]}}

    run_id = _submit(client, "sweep", body)

    status = client.get(f"/api/experiment/status?run_id={run_id}", headers=ANA).json()
    assert status["status"] == "failed"
    assert "training.nope" in status["error"]


def test_a_config_the_task_refuses_fails_the_run_naming_the_field(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)

    run_id = _submit(
        client, "replicates", {"config": _base(tmp_path, n_samples=1), "seeds": [1, 2]}
    )

    status = client.get(f"/api/experiment/status?run_id={run_id}", headers=ANA).json()
    assert status["status"] == "failed"
    assert "n_samples" in status["error"]


def _failing_on_seed_2(source: str, raising: str) -> str:
    """The scaffold's task with ``raising`` run first in the model of seed 2."""
    hook = "        # TODO: your architecture here.\n"
    assert hook in source
    guard = f"        if cfg.training.seed == 2:\n            {raising}\n"
    return source.replace(hook, hook + guard)


def test_a_unit_failing_with_a_long_message_keeps_the_report_honest(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, _failing_on_seed_2(source, 'raise ValueError("x" * 6000)'))

    report = _result(
        client,
        _submit(client, "replicates", {"config": _base(tmp_path), "seeds": [1, 2]}),
    )

    failed = next(t for t in report["trials"] if t["status"] != "success")
    assert failed["seed"] == 2
    assert len(failed["error"]) == MAX_TEXT_CHARS
    assert failed["error"].endswith("…")
    assert "x" * 100 in failed["error"]


def test_a_sweeps_long_error_is_cut_too(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, _failing_on_seed_2(source, 'raise ValueError("y" * 6000)'))
    body = {
        "config": _base(tmp_path),
        "search_space": {"training.seed": [1, 2]},
    }

    report = _result(client, _submit(client, "sweep", body))

    errors = [t["error"] for t in report["trials"] if t["error"]]
    assert [len(e) for e in errors] == [MAX_TEXT_CHARS]


def test_a_non_finite_metric_is_reported_as_null_through_the_result_route(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    hook = '        return {"mae": sum(errors) / max(len(errors), 1)}\n'
    assert hook in source
    # Not the primary metric, which the engine refuses as non-finite (ADR-061).
    aux = '        return {"mae": sum(errors) / max(len(errors), 1), "aux": float("nan")}\n'
    _send(client, source.replace(hook, aux))

    report = _result(
        client,
        _submit(client, "replicates", {"config": _base(tmp_path), "seeds": [1, 2]}),
    )

    assert [t["metrics"]["aux"] for t in report["trials"]] == [None, None]
    assert all(t["metrics"]["mae"] is not None for t in report["trials"])


def test_the_child_cuts_every_error_and_blanks_every_non_finite_number() -> None:
    cut = bounded_report(
        {
            "trials": [{"error": "e" * 9000, "metrics": {"m": math.nan}}],
            "variants": {"a": {"trials": [{"error": "ok", "t": math.inf}]}},
            "alpha": 0.05,
        }
    )

    assert len(cut["trials"][0]["error"]) == MAX_TEXT_CHARS
    assert cut["trials"][0]["metrics"] == {"m": None}
    assert cut["variants"]["a"]["trials"][0] == {"error": "ok", "t": None}
    assert cut["alpha"] == 0.05


def test_a_history_entry_the_child_could_not_write_reaches_the_result(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    """The job still completes; its report says the History entry is missing.

    A file where the group's folder goes fails the write as a Windows path past
    260 characters does (ADR-278).
    """
    _send(client, source)
    blocker = _root(tmp_path, ANA) / "models" / OWN_RUNS / "demo_replicates"
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("not a folder", encoding="utf-8")

    report = _result(
        client,
        _submit(client, "replicates", {"config": _base(tmp_path), "seeds": [1, 2]}),
    )

    assert report["successful_replicates"] == 2
    reason = report["history_error"]
    assert reason.split(":", 1)[0] in {"FileExistsError", "NotADirectoryError"}
    assert blocker.is_file()


def test_the_child_cuts_a_long_history_error_and_the_server_takes_it(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ana"
    cut = bounded_report({**_sweep_report(root), "history_error": "h" * 9000})

    assert len(cut["history_error"]) == MAX_TEXT_CHARS
    checked = checked_strategy_report(cut, "sweep", root)
    assert checked.history_error == cut["history_error"]
    assert (
        checked_strategy_report(_sweep_report(root), "sweep", root).history_error
        is None
    )


# ── refused before any child starts ──────────────────────────────────────────


def _refused(client: TestClient, strategy: str, body: dict[str, Any]) -> str:
    answer = client.post(f"/api/custom/{KEY}/{strategy}", json=body, headers=ANA)
    assert answer.status_code == 422, answer.text
    return str(answer.json()["detail"])


def test_what_the_server_can_tell_without_the_code_is_refused_up_front(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    config = _base(tmp_path)
    too_many = tr("user_task.too_many_units", units=110, limit=MAX_OWN_STRATEGY_UNITS)

    grid = {"a.b": list(range(11)), "c.d": list(range(10))}
    assert _refused(client, "sweep", {"config": config, "search_space": grid}) == (
        too_many
    )
    random = {
        "config": config,
        "mode": "random",
        "n_trials": 101,
        "search_space": {"training.learning_rate": {"type": "uniform"}},
    }
    assert "101" in _refused(client, "sweep", random)
    not_lists = {"config": config, "search_space": {"training.epochs": 3}}
    assert _refused(client, "sweep", not_lists) == tr("user_task.grid_not_lists")
    moved = {"config": config, "search_space": {"output.models_dir": ["/x"]}}
    assert "output.models_dir" in _refused(client, "sweep", moved)
    twice = {"config": config, "seeds": [1, 1]}
    assert _refused(client, "replicates", twice) == tr("replicates.seeds_unique")
    many = {"config": config, "seeds": list(range(101))}
    assert "101" in _refused(client, "replicates", many)
    variants: dict[str, dict[str, object]] = {f"v{i}": {} for i in range(6)}
    wide = {"config": config, "variants": variants, "n_replicates": 20}
    assert "120" in _refused(client, "replicated-comparison", wide)
    paired = {"config": config, "variants": {"a": {}, "b": {}}, "seeds": [2, 2]}
    assert _refused(client, "replicated-comparison", paired) == tr(
        "compare.seeds_unique"
    )
    out = {"config": config, "variants": {"a": {}, "b": {"output.reports_dir": "/x"}}}
    assert "output.reports_dir" in _refused(client, "replicated-comparison", out)
    # Nothing was queued for any of them.
    assert not list(execution._LANES.jobs())


def test_a_sweep_over_more_axes_than_a_row_can_name_is_refused_up_front(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    axes = {f"a.b{i}": [1] for i in range(MAX_OVERRIDE_KEYS + 1)}
    wide = tr("user_task.too_many_axes", axes=len(axes), limit=MAX_OVERRIDE_KEYS)

    assert (
        _refused(client, "sweep", {"config": _base(tmp_path), "search_space": axes})
        == wide
    )
    random = {"config": _base(tmp_path), "mode": "random", "search_space": axes}
    assert _refused(client, "sweep", random) == wide
    assert not list(execution._LANES.jobs())


def test_a_variant_with_more_overrides_than_a_row_can_name_is_refused_up_front(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    wide = {f"a.b{i}": 1 for i in range(MAX_OVERRIDE_KEYS + 1)}
    body = {"config": _base(tmp_path), "variants": {"a": {}, "wide": wide}}

    assert _refused(client, "replicated-comparison", body) == tr(
        "user_task.too_many_overrides",
        variant="wide",
        overrides=len(wide),
        limit=MAX_OVERRIDE_KEYS,
    )
    assert not list(execution._LANES.jobs())


def test_a_relative_dataset_folder_is_refused_for_every_strategy(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    config = _base(tmp_path)
    config["data"]["base_dir"] = "datasets"
    bodies: dict[str, dict[str, Any]] = {
        "sweep": {"search_space": {"training.learning_rate": [0.1]}},
        "replicates": {"seeds": [1, 2]},
        "replicated-comparison": {"variants": {"a": {}, "b": {}}, "seeds": [1, 2]},
    }

    for strategy, body in bodies.items():
        detail = _refused(client, strategy, {"config": config, **body})
        assert detail == tr("user_task.relative_base_dir")
    assert not list(execution._LANES.jobs())


def test_a_task_somebody_else_has_is_not_found_for_any_strategy(
    client: TestClient, tmp_path: Path, source: str
) -> None:
    _send(client, source)
    bodies: dict[str, dict[str, Any]] = {
        "sweep": {"config": {}, "search_space": {"a": [1]}},
        "replicates": {"config": {}},
        "replicated-comparison": {"config": {}, "variants": {"a": {}, "b": {}}},
    }

    for strategy, body in bodies.items():
        answer = client.post(f"/api/custom/{KEY}/{strategy}", json=body, headers=BIA)
        assert answer.status_code == 404, strategy
        assert answer.json()["detail"] == tr("user_task.unknown", key=KEY)


_TASK = StoredTask(
    key="leaf",
    label="Leaf",
    accent="#3a9e5f",
    metrics={"acc": "higher"},
    primary_metric="acc",
    source="leaf.py",
    config_schema={"type": "object"},
)


def test_a_task_that_owns_its_loop_has_no_sweep() -> None:
    from fastapi import HTTPException

    req = SweepRequest(config={}, search_space={"a": [1, 2]})
    task = _TASK.model_copy(update={"owns_loop": True})

    with pytest.raises(HTTPException) as caught:
        user_task_strategies._check_sweep(req, task)

    assert caught.value.status_code == 422
    assert caught.value.detail == tr("sweep.level2_selection_unavailable", task="leaf")
    user_task_strategies._check_sweep(req, _TASK)
    user_task_strategies._check_replicates(ReplicatesRequest(config={}), _TASK)
    comparison = ReplicatedComparisonRequest(config={}, variants={"a": {}, "b": {}})
    user_task_strategies._check_comparison(comparison, _TASK)


# ── what comes back from the child ───────────────────────────────────────────


def _sweep_report(root: Path) -> dict[str, Any]:
    run = root / "models" / OWN_RUNS / "demo_1"
    trial = {
        "trial_index": 0,
        "overrides": {"training.learning_rate": 0.01},
        "status": "success",
        "metrics": {"mae": 0.5},
        "evaluation_metrics": {"mae": 0.6},
        "selection_split": "validation",
        "training_time_s": 1.0,
        "error": "",
        "run_dir": str(run),
    }
    return {
        "mode": "grid",
        "metric": "mae",
        "metric_direction": "lower",
        "selection_split": "validation",
        "trials": [trial],
        "best_trial": trial,
        "total_trials": 1,
        "successful_trials": 1,
        "failed_count": 0,
        "stopped_count": 0,
        "stopped": False,
        "planned_trials": 1,
        "report_dir": str(root / OWN_RUNS / "reports" / "demo" / "1"),
    }


def test_a_report_is_trusted_only_with_the_persons_own_folders(tmp_path: Path) -> None:
    root = tmp_path / "ana"
    good = _sweep_report(root)
    checked = checked_strategy_report(good, "sweep", root)
    assert isinstance(checked, SweepReport)
    assert checked.total_trials == 1

    outside = str(root / "models" / "classification" / "x")
    escaped = str(root / "models" / OWN_RUNS / ".." / ".." / "tokens")
    forged = [
        {**good, "report_dir": str(root / "reports")},
        {**good, "report_dir": str(tmp_path / "bia" / OWN_RUNS / "reports")},
        {**good, "trials": [{**good["trials"][0], "run_dir": outside}]},
        {**good, "best_trial": {**good["trials"][0], "run_dir": escaped}},
        {**good, "trials": [{**good["trials"][0], "metrics": {"mae": "low"}}]},
        {**good, "trials": [good["trials"][0]] * (MAX_OWN_STRATEGY_UNITS + 1)},
        {**good, "trials": [{**good["trials"][0], "error": "x" * 5000}]},
        {**good, "extra": "a field nobody declared"},
        {**good, "padding": "x" * (MAX_REPORT_BYTES + 1)},
        {key: value for key, value in good.items() if key != "report_dir"},
        "not a report",
    ]
    for bad in forged:
        with pytest.raises(ValueError):
            checked_strategy_report(bad, "sweep", root)
    # A sweep's report is not a replicate set's.
    with pytest.raises(ValueError):
        checked_strategy_report(good, "replicates", root)


def test_a_comparisons_report_checks_the_folders_of_every_variant(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ana"
    seed = {
        "seed": 1,
        "status": "success",
        "metrics": {"mae": 0.5},
        "training_time_s": 1.0,
        "error": "",
        "run_dir": str(root / "models" / OWN_RUNS / "demo_a_s1"),
    }
    variant = {
        "overrides": {},
        "aggregates": {"mae": {"n": 1, "mean": 0.5, "std": None}},
        "trials": [seed],
        "successful": 1,
        "per_seed": {1: 0.5},
    }
    report = {
        "kind": "replicated_comparison",
        "metric": "mae",
        "metric_direction": "lower",
        "seeds": [1],
        "alpha": 0.05,
        "variants": {"a": variant},
        "comparisons": [],
        "best_by_mean": "a",
        "ranked_by_mean": ["a"],
        "ranking_seeds": [1],
        "significant_pairs": 0,
        "skipped_variants": [],
        "underpowered": False,
        "power_note": None,
        "non_finite_seeds": {},
        "not_run": [],
        "stopped": False,
        "report_dir": str(root / OWN_RUNS / "reports" / "demo" / "1"),
    }
    checked = checked_strategy_report(report, "replicated-comparison", root)
    assert checked.rows()[0].run_dir == seed["run_dir"]

    stray = {**seed, "run_dir": str(tmp_path / "elsewhere")}
    forged = {**report, "variants": {"a": {**variant, "trials": [stray]}}}
    with pytest.raises(ValueError, match="run_dir"):
        checked_strategy_report(forged, "replicated-comparison", root)


def test_a_forged_answer_fails_the_run_and_stores_nothing_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a child whose sandbox was escaped could send back."""
    monkeypatch.setattr(execution, "_JOB_STATES", {})
    root = tmp_path / "ana"
    forged = {**_sweep_report(root), "report_dir": str(tmp_path / "tokens")}

    async def answer(*_: Any, **__: Any) -> dict[str, Any]:
        return forged

    monkeypatch.setattr(user_task_strategies, "call_in_job", answer)
    state = start_job(execution, "forged_1")
    state.isolated = True

    asyncio.run(execute_user_strategy(root, _TASK, "sweep", {}, {}, "forged_1"))

    assert state.run["status"] == "failed"
    assert "report_dir" in state.run["error"]
    assert state.run["report"] is None
    assert state.run["run_dir"] is None


def test_a_job_that_is_not_a_childs_never_runs_a_persons_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution, "_JOB_STATES", {})

    async def never(*_: Any, **__: Any) -> None:
        raise AssertionError("the strategy would have run in a thread of the server")

    monkeypatch.setattr(user_task_strategies, "call_in_job", never)
    state = start_job(execution, "thread_1")
    assert state.isolated is False

    asyncio.run(execute_user_strategy(tmp_path, _TASK, "sweep", {}, {}, "thread_1"))

    assert state.run["status"] == "failed"
    assert "child process" in state.run["error"]


def test_the_child_runs_only_the_strategies_it_knows(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown strategy"):
        run_user_strategy(str(tmp_path), "leaf.py", "leaf", "comparison", {}, {}, "x")
