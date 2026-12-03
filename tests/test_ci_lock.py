"""CI installs uv.lock, and the lock stays in step with pyproject.toml (ADR-261)."""

import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
LOCKED_INSTALL = "uv sync --locked --extra dev --extra cpu --python "

# The jobs of ci.yml that test the checkout. `licenses` installs the newest
# releases on purpose and `distribution` installs the built wheel with pip.
LOCKED_JOBS = ("main", "tests", "detection", "selftest", "sandbox", "e2e")


def _workflow(name: str) -> dict[Any, Any]:
    loaded: dict[Any, Any] = yaml.safe_load(
        (WORKFLOWS / name).read_text(encoding="utf-8")
    )
    return loaded


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # YAML 1.1 reads the bare key `on` as the boolean True.
    key = "on" if "on" in workflow else True
    triggers: dict[str, Any] = workflow[key]
    return triggers


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_lock_records_the_version_of_pyproject() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    own = [p for p in lock["package"] if p["name"] == "visionforge-studio"]
    assert len(own) == 1
    assert own[0]["version"] == _pyproject()["project"]["version"]


def test_the_lock_holds_every_extra_of_pyproject() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    own = next(p for p in lock["package"] if p["name"] == "visionforge-studio")
    extras = set(_pyproject()["project"]["optional-dependencies"])
    assert set(own["metadata"]["provides-extras"]) == extras


def test_the_version_bump_rewrites_the_lock() -> None:
    config = _pyproject()["tool"]["bumpversion"]
    entry = next(f for f in config["files"] if f["filename"] == "uv.lock")
    search = entry["search"].format(current_version=config["current_version"])
    assert (ROOT / "uv.lock").read_text(encoding="utf-8").count(search) == 1
    assert entry["replace"] == entry["search"].replace(
        "{current_version}", "{new_version}"
    )


def test_every_job_that_tests_the_checkout_installs_the_lock() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    for name in LOCKED_JOBS:
        runs = [step.get("run", "") for step in jobs[name]["steps"]]
        installs = [run for run in runs if run.startswith(LOCKED_INSTALL)]
        assert len(installs) == 1, name
        assert not any("uv pip install" in run for run in runs), name


def test_the_newest_releases_run_only_on_a_schedule_or_by_hand() -> None:
    workflow = _workflow("newest-deps.yml")
    assert set(_triggers(workflow)) == {"schedule", "workflow_dispatch"}
    runs = [step.get("run", "") for step in workflow["jobs"]["tests"]["steps"]]
    assert not any("uv sync" in run for run in runs)
    assert any('uv pip install -e ".[dev]"' in run for run in runs)
