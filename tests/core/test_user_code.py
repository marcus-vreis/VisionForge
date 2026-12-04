"""The hash of the researcher's own code in run.json, and what reproduce does with it (ADR-266)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from visionforge.core.experiment_bundle import export_experiment_bundle
from visionforge.core.replicates import ReplicateTrial
from visionforge.core.reproduce import (
    exit_code,
    plan_reproduction,
    run_reproduction,
)
from visionforge.core.run_groups import replicates_report, write_run_group
from visionforge.core.task_runner import RunResult
from visionforge.core.training_loop import run_json_header
from visionforge.core.user_code import (
    HASH_RULE,
    code_entry,
    compare_user_code,
    config_user_code,
    file_sha256,
    merge_user_code,
    model_entries,
    user_code_block,
)
from visionforge.models.registry import (
    clear_registry,
    custom_model_source,
    load_user_models,
)
from visionforge.utils.regression_config import RegressionConfig

R2 = "r2"

MODEL_SOURCE = """\
import torch.nn as nn

from visionforge.models.registry import register_model


@register_model("net")
def build(num_outputs: int) -> nn.Module:
    return nn.Linear(4, num_outputs)
"""


def _entry(name: str = "t", sha: str = "a" * 64, kind: str = "task") -> dict[str, str]:
    return {"kind": kind, "name": name, "file": f"user_tasks/{name}.py", "sha256": sha}


def _block(*entries: dict[str, str]) -> dict[str, Any]:
    return {"hash": HASH_RULE, "files": list(entries)}


@pytest.fixture
def model_registry() -> Iterator[None]:
    clear_registry()
    yield
    clear_registry()


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO", format="{level}|{message}")
    yield messages
    logger.remove(sink)


# ------------------------------------------------------------------ hashing


def test_the_hash_is_the_same_for_crlf_and_lf(tmp_path: Path) -> None:
    lf = tmp_path / "lf.py"
    crlf = tmp_path / "crlf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert file_sha256(lf) == file_sha256(crlf)


def test_the_hash_changes_with_one_character(tmp_path: Path) -> None:
    one = tmp_path / "one.py"
    other = tmp_path / "other.py"
    one.write_text("a = 1\n", encoding="utf-8")
    other.write_text("a = 2\n", encoding="utf-8")
    assert file_sha256(one) != file_sha256(other)
    assert len(file_sha256(one)) == 64


def test_an_entry_inside_the_working_folder_shows_a_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    task = tmp_path / "user_tasks" / "t.py"
    task.parent.mkdir()
    task.write_text("x = 1\n", encoding="utf-8")
    entry = code_entry("task", "t", task)
    assert entry == {
        "kind": "task",
        "name": "t",
        "file": "user_tasks/t.py",
        "sha256": file_sha256(task),
    }


def test_an_entry_outside_the_working_folder_shows_only_the_file_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    elsewhere = tmp_path / "elsewhere" / "t.py"
    elsewhere.parent.mkdir()
    elsewhere.write_text("x = 1\n", encoding="utf-8")
    entry = code_entry("task", "t", elsewhere)
    assert entry is not None
    assert entry["file"] == "t.py"


def test_no_entry_for_an_unknown_or_missing_file(tmp_path: Path) -> None:
    assert code_entry("task", "t", None) is None
    assert code_entry("task", "t", tmp_path / "gone.py") is None


def test_a_block_is_none_without_files_and_sorted_with_them() -> None:
    assert user_code_block([None, None]) is None
    block = user_code_block([_entry("b"), None, _entry("a")])
    assert block is not None
    assert block["hash"] == HASH_RULE
    assert [e["name"] for e in block["files"]] == ["a", "b"]


def test_merging_keeps_each_distinct_version_of_a_file_once() -> None:
    merged = merge_user_code(
        [
            _block(_entry("t", "1" * 64)),
            None,
            _block(_entry("t", "1" * 64), _entry("t", "2" * 64)),
            {"hash": "md5", "files": [_entry("t", "3" * 64)]},
            {"hash": HASH_RULE, "files": [{"kind": "task"}, "junk"]},
        ]
    )
    assert merged is not None
    assert [e["sha256"] for e in merged["files"]] == ["1" * 64, "2" * 64]
    assert merge_user_code([None, {}]) is None


# ------------------------------------------------------------- comparison


def test_the_same_hash_on_both_sides_is_same() -> None:
    report = compare_user_code(_block(_entry()), [_block(_entry())])
    assert report["status"] == "same"
    (row,) = report["files"]
    assert row["same"] is True
    assert row["recorded"] == row["current"] == ["a" * 64]


def test_another_hash_is_different() -> None:
    report = compare_user_code(_block(_entry()), [_block(_entry(sha="b" * 64))])
    assert report["status"] == "different"
    assert report["files"][0]["same"] is False


def test_one_changed_file_among_unchanged_ones_is_different() -> None:
    recorded = _block(_entry("a"), _entry("b", kind="model"))
    current = _block(_entry("a"), _entry("b", sha="c" * 64, kind="model"))
    report = compare_user_code(recorded, [current])
    assert report["status"] == "different"
    assert [(r["kind"], r["same"]) for r in report["files"]] == [
        ("model", False),
        ("task", True),
    ]


def test_a_record_without_the_field_is_no_record() -> None:
    report = compare_user_code(None, [_block(_entry())])
    assert report["status"] == "no_record"
    assert report["files"][0]["recorded"] == []
    assert report["files"][0]["same"] is None


def test_no_code_on_either_side_is_none() -> None:
    assert compare_user_code(None, [None]) == {
        "status": "none",
        "hash": HASH_RULE,
        "files": [],
    }
    assert compare_user_code(None, [])["status"] == "none"


def test_a_recorded_file_the_new_run_did_not_hash_is_unknown() -> None:
    report = compare_user_code(_block(_entry()), [None])
    assert report["status"] == "unknown"
    assert report["files"][0]["current"] == []


def test_a_hash_made_by_another_rule_is_not_compared() -> None:
    recorded = {"hash": "md5-raw", "files": [_entry(sha="b" * 64)]}
    report = compare_user_code(recorded, [_block(_entry())])
    assert report["status"] == "unknown"
    assert report["files"][0]["same"] is None


def test_a_group_that_ran_two_versions_accepts_either() -> None:
    recorded = _block(_entry(sha="1" * 64), _entry(sha="2" * 64))
    assert compare_user_code(recorded, [_block(_entry(sha="2" * 64))])["status"] == (
        "same"
    )
    assert compare_user_code(recorded, [_block(_entry(sha="3" * 64))])["status"] == (
        "different"
    )


def test_several_new_runs_are_merged_before_comparing() -> None:
    recorded = _block(_entry("a"), _entry("b"))
    report = compare_user_code(recorded, [_block(_entry("a")), _block(_entry("b"))])
    assert report["status"] == "same"


# --------------------------------------------------- what a run writes


def test_a_registered_model_is_hashed_from_its_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_registry: None
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "user_models" / "net.py"
    source.parent.mkdir()
    source.write_text(MODEL_SOURCE, encoding="utf-8")
    load_user_models(source.parent)
    assert custom_model_source("net") == source
    config = SimpleNamespace(model=SimpleNamespace(custom_model="net"))
    assert model_entries(config) == [
        {
            "kind": "model",
            "name": "net",
            "file": "user_models/net.py",
            "sha256": file_sha256(source),
        }
    ]
    assert config_user_code(config)["user_code"]["hash"] == HASH_RULE


def test_no_custom_model_writes_no_field(model_registry: None) -> None:
    assert (
        config_user_code(SimpleNamespace(model=SimpleNamespace(custom_model=None)))
        == {}
    )
    assert (
        config_user_code(SimpleNamespace(model=SimpleNamespace(name="resnet18"))) == {}
    )
    assert config_user_code(SimpleNamespace()) == {}
    assert custom_model_source("net") is None
    # A name nothing registers has no file to hash.
    named = SimpleNamespace(model=SimpleNamespace(custom_model="net"))
    assert config_user_code(named) == {}


def _regression_config(tmp_path: Path, **model: Any) -> RegressionConfig:
    (tmp_path / "data").mkdir(exist_ok=True)
    return RegressionConfig.model_validate(
        {
            "name": "reg",
            "model": {"num_targets": 1, "pretrained": False, **model},
            "data": {"base_dir": str(tmp_path / "data"), "target_columns": ["t"]},
            "training": {"epochs": 1, "batch_size": 4},
            "device": {"kind": "cpu"},
        }
    )


def test_the_run_json_header_carries_the_custom_models_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_registry: None
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "user_models" / "net.py"
    source.parent.mkdir()
    source.write_text(MODEL_SOURCE, encoding="utf-8")
    load_user_models(source.parent)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    header = run_json_header(
        _regression_config(tmp_path, custom_model="net"), run_dir, False, "cpu", {}
    )
    (entry,) = header["user_code"]["files"]
    assert (entry["kind"], entry["name"], entry["file"]) == (
        "model",
        "net",
        "user_models/net.py",
    )
    assert entry["sha256"] == file_sha256(source)


def test_the_run_json_header_of_a_built_in_model_has_no_field(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    header = run_json_header(_regression_config(tmp_path), run_dir, False, "cpu", {})
    assert "user_code" not in header
    assert "dataset_fingerprint" in header


def test_a_group_records_every_childs_files(tmp_path: Path) -> None:
    models = tmp_path / "models"
    trials: list[ReplicateTrial] = []
    for seed, sha in ((0, "1" * 64), (1, "2" * 64)):
        run_dir = models / f"reg_s{seed}" / "20260101_000000"
        run_dir.mkdir(parents=True)
        record = {
            "experiment": f"reg_s{seed}",
            "metrics": {"test_r2": 0.8, "total_epochs": 1},
            "user_code": _block(_entry(sha=sha)),
        }
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        trials.append(
            ReplicateTrial(
                seed=seed, status="success", metrics={R2: 0.8}, run_dir=str(run_dir)
            )
        )
    group_dir = write_run_group(
        kind="replicates",
        group_id="g1",
        name="reg",
        config={"name": "reg"},
        report=replicates_report(trials, [0, 1], R2),
        report_json=None,
        models_dir=models,
    )
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))
    assert [e["sha256"] for e in group["user_code"]["files"]] == ["1" * 64, "2" * 64]


def test_a_group_of_runs_without_code_writes_no_field(tmp_path: Path) -> None:
    models = tmp_path / "models"
    run_dir = models / "reg_s0" / "20260101_000000"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"experiment": "reg_s0", "metrics": {"total_epochs": 1}}),
        encoding="utf-8",
    )
    trial = ReplicateTrial(
        seed=0, status="success", metrics={R2: 0.8}, run_dir=str(run_dir)
    )
    group_dir = write_run_group(
        kind="replicates",
        group_id="g1",
        name="reg",
        config={"name": "reg"},
        report=replicates_report([trial], [0], R2),
        report_json=None,
        models_dir=models,
    )
    group = json.loads((group_dir / "run.json").read_text(encoding="utf-8"))
    assert "user_code" not in group


# ------------------------------------------------------------- reproduce


class CodeRunner:
    """Trains nothing; writes the run.json a run with this ``user_code`` would."""

    config_type = RegressionConfig

    def __init__(self, tmp_path: Path, user_code: dict[str, Any] | None) -> None:
        self._tmp = tmp_path
        self._user_code = user_code

    def run(self, cfg: Any) -> RunResult:
        run_dir = self._tmp / "new_run"
        run_dir.mkdir(exist_ok=True)
        record: dict[str, Any] = {
            "environment": {"torch": "2.9.0"},
            "device_used": "cpu",
            "artifacts": {},
        }
        if self._user_code is not None:
            record["user_code"] = self._user_code
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        return RunResult(metrics={R2: 0.8}, status="success", run_dir=run_dir)

    def metrics(self, result: RunResult) -> dict[str, float]:
        return dict(result.metrics)

    def primary_metric(self) -> str:
        return R2


def _bundle_of(tmp_path: Path, user_code: dict[str, Any] | None) -> Path:
    (tmp_path / "data").mkdir(exist_ok=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record: dict[str, Any] = {
        "experiment": "reg",
        "status": "completed",
        "environment": {"torch": "2.9.0"},
        "device_used": "cpu",
        "config": {
            "name": "reg",
            "task": "regression",
            "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
            "data": {
                "base_dir": str(tmp_path / "data"),
                "target_columns": ["target"],
            },
            "training": {"epochs": 1, "batch_size": 4, "seed": 7},
            "device": {"kind": "cpu"},
        },
        "metrics": {"test_r2": 0.8, "total_epochs": 1},
        "artifacts": {},
    }
    if user_code is not None:
        record["user_code"] = user_code
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    bundle: Path = export_experiment_bundle(run_dir, tmp_path / "bundle.zip")
    return bundle


def _reproduce(
    tmp_path: Path, recorded: dict[str, Any] | None, current: dict[str, Any] | None
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    plan = plan_reproduction(_bundle_of(tmp_path, recorded))
    report: dict[str, Any] = run_reproduction(
        plan, lambda task: CodeRunner(tmp_path, current)
    )
    return report


def test_reproduce_with_the_same_code_says_so(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    block = _block(_entry())
    report = _reproduce(tmp_path, block, block)
    assert report["user_code"]["status"] == "same"
    assert any("is the one that trained the record" in m for m in warnings_logged)
    assert not [m for m in warnings_logged if m.startswith("WARNING")]


def test_reproduce_with_other_code_informs_and_keeps_the_verdict(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    same = _reproduce(tmp_path / "a", _block(_entry()), _block(_entry()))
    other = _reproduce(tmp_path / "b", _block(_entry()), _block(_entry(sha="b" * 64)))
    assert other["user_code"]["status"] == "different"
    assert other["user_code"]["files"][0]["recorded"] == ["a" * 64]
    assert other["user_code"]["files"][0]["current"] == ["b" * 64]
    # The verdict, the metrics and the exit code are the ones of the same code.
    assert other["verdict"] == same["verdict"]
    assert other["metrics"] == same["metrics"]
    assert exit_code(other["verdict"]) == exit_code(same["verdict"]) == 0
    (warning,) = [m for m in warnings_logged if m.startswith("WARNING")]
    assert "differs from the code that trained the record" in warning
    assert "user_tasks/t.py" in warning
    assert "aaaaaaaaaaaa" in warning
    assert "bbbbbbbbbbbb" in warning


def test_reproduce_of_a_record_without_the_hash_runs_as_before(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    old = _reproduce(tmp_path / "a", None, _block(_entry()))
    same = _reproduce(tmp_path / "b", _block(_entry()), _block(_entry()))
    assert old["user_code"]["status"] == "no_record"
    assert old["verdict"] == same["verdict"]
    assert old["metrics"] == same["metrics"]
    assert any("record has no hash" in m for m in warnings_logged)
    assert not [m for m in warnings_logged if m.startswith("WARNING")]


def test_reproduce_without_researcher_code_says_nothing_about_it(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    report = _reproduce(tmp_path, None, None)
    assert report["user_code"]["status"] == "none"
    assert not [m for m in warnings_logged if "code" in m.lower()]


def test_reproduce_when_the_new_run_wrote_no_hash_is_unknown(tmp_path: Path) -> None:
    report = _reproduce(tmp_path, _block(_entry()), None)
    assert report["user_code"]["status"] == "unknown"
