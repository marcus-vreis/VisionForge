"""The version of the ``run.json`` contract (ADR-275), read with tolerance.

A record without ``record_version`` predates the field and is version 1, the
contract of every earlier release; a record of a version newer than this build
is refused with a message that names the version, by every reader that opens a
run.json, instead of being read as if it were this one. The writers are held in
``test_run_json_contract.py`` (every task, a researcher's task and model, the
four group kinds).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from loguru import logger

from visionforge.core import (
    experiment_bundle,
    exporter_plugins,
    hub_export,
    reproduce,
    run_groups,
    run_record_version,
    run_trackers,
)
from visionforge.core.resume_provenance import validate_resume_dataset
from visionforge.core.run_record_version import (
    CURRENT_RECORD_VERSION,
    RECORD_VERSION_KEY,
    UnsupportedRecordVersionError,
    checked_record,
    load_run_record,
    record_version,
    version_header,
)
from visionforge.gui.api import (
    evaluation_routes,
    label_suspects_run,
    run_history,
    runs_routes,
    tracker_exports,
    upload_cleanup,
)
from visionforge.gui.api.label_suspects_run import LabelSuspectsRequest
from visionforge.gui.api.schemas import RunTestRequest
from visionforge.utils.messages import using_lang

from .run_json_corpus import FIXTURES

FUTURE = CURRENT_RECORD_VERSION + 1
# A real record of an earlier release (no `record_version`), see the README there.
OLD_RECORD = FIXTURES / "v0.18.2_classification.json"


def _run(models: Path, record: dict[str, Any], folder: str) -> Path:
    run_dir: Path = models / str(record["experiment"]) / folder
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


@pytest.fixture
def old_record() -> dict[str, Any]:
    record: dict[str, Any] = json.loads(OLD_RECORD.read_text(encoding="utf-8"))
    assert RECORD_VERSION_KEY not in record
    return record


@pytest.fixture
def future_run(tmp_path: Path, old_record: dict[str, Any]) -> Path:
    """The old record as a newer release would write it: same fields, version up."""
    return _run(
        tmp_path / "models",
        {RECORD_VERSION_KEY: FUTURE, **old_record},
        "20261205_000000_000000",
    )


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        yield messages
    finally:
        logger.remove(sink)


def _unchanged(path: Path, before: bytes) -> None:
    assert path.read_bytes() == before, "a newer record was rewritten"


class TestTheVersionOfARecord:
    def test_a_record_without_the_field_is_version_one(self) -> None:
        assert record_version({"experiment": "x"}) == 1

    def test_the_current_version_is_read(self) -> None:
        assert record_version(version_header()) == CURRENT_RECORD_VERSION
        assert version_header() == {"record_version": 1}

    def test_a_newer_version_is_refused_with_both_versions_named(self) -> None:
        with using_lang("en"), pytest.raises(UnsupportedRecordVersionError) as raised:
            record_version({RECORD_VERSION_KEY: FUTURE})
        message = str(raised.value)
        assert f"record_version {FUTURE}" in message
        assert f"up to {CURRENT_RECORD_VERSION}" in message
        assert "Upgrade VisionForge" in message

    def test_the_refusal_speaks_portuguese_too(self) -> None:
        with using_lang("pt"), pytest.raises(UnsupportedRecordVersionError) as raised:
            record_version({RECORD_VERSION_KEY: FUTURE})
        assert "Atualize o VisionForge" in str(raised.value)

    @pytest.mark.parametrize("value", [0, -1, True, False, "1", 1.0, None, [1]])
    def test_a_value_that_is_not_a_positive_integer_is_refused(
        self, value: object
    ) -> None:
        with pytest.raises(UnsupportedRecordVersionError, match="record_version"):
            record_version({RECORD_VERSION_KEY: value})

    def test_the_error_is_a_value_error_for_callers_that_catch_those(self) -> None:
        assert issubclass(UnsupportedRecordVersionError, ValueError)

    def test_load_reads_a_record_and_refuses_what_is_not_one(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "run.json"
        path.write_text('{"experiment": "x"}', encoding="utf-8")
        assert load_run_record(path) == {"experiment": "x"}
        path.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON"):
            load_run_record(path)
        with pytest.raises(ValueError):
            checked_record("text")

    def test_the_config_schema_version_is_another_number(self) -> None:
        """A config of schema 3 inside a record without the field is still record 1."""
        assert record_version({"config": {"schema_version": 3}}) == 1


class TestEveryReaderRefusesANewerRecord:
    """One record of a newer contract, given to each reader that opens a run.json."""

    def test_the_history_leaves_it_out_and_says_why(
        self,
        tmp_path: Path,
        future_run: Path,
        old_record: dict[str, Any],
        warnings_logged: list[str],
    ) -> None:
        _run(tmp_path / "models", old_record, "20261001_120000_000000")
        listed = run_history.load_runs(tmp_path / "models")
        assert len(listed) == 1
        assert future_run.name not in listed[0].run_id
        assert any(f"record_version {FUTURE}" in m for m in warnings_logged)

    def test_the_run_page_answers_with_the_reason(self, future_run: Path) -> None:
        with using_lang("en"), pytest.raises(HTTPException) as raised:
            runs_routes._read_run_json(future_run)
        assert f"record_version {FUTURE}" in str(raised.value.detail)

    def test_a_bundle_is_not_made_from_it(
        self, future_run: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(UnsupportedRecordVersionError):
            experiment_bundle.export_experiment_bundle(future_run, tmp_path / "b.zip")
        assert not (tmp_path / "b.zip").exists()
        with pytest.raises(UnsupportedRecordVersionError):
            experiment_bundle.read_run_record(future_run)

    def test_reproduce_and_import_refuse_a_bundle_that_holds_one(
        self,
        tmp_path: Path,
        old_record: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # A bundle a newer release made: its build reads its own version.
        run_dir = _run(
            tmp_path / "src", {RECORD_VERSION_KEY: FUTURE, **old_record}, "20261205"
        )
        bundle = tmp_path / "future.zip"
        with monkeypatch.context() as newer:
            newer.setattr(run_record_version, "CURRENT_RECORD_VERSION", FUTURE)
            experiment_bundle.export_experiment_bundle(run_dir, bundle)
        with pytest.raises(reproduce.ReproduceError, match="record_version"):
            reproduce.read_bundle_record(bundle)
        with pytest.raises(UnsupportedRecordVersionError):
            experiment_bundle.import_experiment_bundle(bundle, tmp_path / "models")
        assert not (tmp_path / "models").exists() or not any(
            (tmp_path / "models").rglob("run.json")
        )

    def test_the_hub_package_is_not_made_from_it(self, future_run: Path) -> None:
        with pytest.raises(UnsupportedRecordVersionError):
            hub_export.preview_run(future_run)

    def test_the_trackers_get_nothing(
        self, future_run: Path, warnings_logged: list[str]
    ) -> None:
        built: list[Path] = []
        run_trackers.export_run_record([built.append], future_run)  # type: ignore[list-item]
        assert built == []
        assert any("record_version" in m for m in warnings_logged)

    def test_a_tracker_retry_is_refused(self, future_run: Path) -> None:
        sidecar: Any = type("Sidecar", (), {"status": "FINISHED"})()
        with pytest.raises(HTTPException) as raised:
            tracker_exports.retry_record(future_run, sidecar, "mlflow.unavailable")
        assert raised.value.status_code == 500
        assert "record_version" in str(raised.value.detail)

    def test_an_exporter_plugin_is_not_called(self, future_run: Path) -> None:
        called: list[Path] = []

        class Plugin:
            name = "probe"
            description = "records the call"

            def export(self, run_dir: Path, options: Any) -> Any:
                called.append(run_dir)

        with pytest.raises(UnsupportedRecordVersionError):
            exporter_plugins.run_exporter(Plugin(), future_run, {})
        assert called == []

    def test_an_exporter_plugin_still_gets_an_old_record(
        self, tmp_path: Path, old_record: dict[str, Any]
    ) -> None:
        run_dir = _run(tmp_path / "models", old_record, "20261001_120000_000000")
        result = exporter_plugins.ExportResult(destination="there")

        class Plugin:
            name = "probe"
            description = "returns a result"

            def export(self, run_dir: Path, options: Any) -> Any:
                return result

        assert exporter_plugins.run_exporter(Plugin(), run_dir, {}) is result

    def test_a_run_of_it_is_not_continued(self, future_run: Path) -> None:
        with pytest.raises(UnsupportedRecordVersionError):
            validate_resume_dataset(future_run, None)

    def test_no_test_is_appended_to_it(self, future_run: Path) -> None:
        path = future_run / "run.json"
        before = path.read_bytes()
        with pytest.raises(UnsupportedRecordVersionError):
            evaluation_routes._execute_run_test(
                future_run, RunTestRequest.model_construct()
            )
        _unchanged(path, before)

    def test_label_suspects_refuse_it(self, future_run: Path) -> None:
        with pytest.raises(UnsupportedRecordVersionError):
            label_suspects_run.execute_label_suspects(
                future_run, LabelSuspectsRequest()
            )

    def test_a_dataset_deletion_is_not_written_into_it(
        self, future_run: Path, warnings_logged: list[str]
    ) -> None:
        path = future_run / "run.json"
        before = path.read_bytes()
        upload_cleanup._record(path, [{"dataset": "gone"}])
        _unchanged(path, before)
        assert any("record_version" in m for m in warnings_logged)

    def test_a_group_does_not_tag_a_child_of_a_newer_contract(
        self, future_run: Path, warnings_logged: list[str]
    ) -> None:
        path = future_run / "run.json"
        before = path.read_bytes()
        total, donor, _code = run_groups._tag_group_children([path], "group_1")
        assert (total, donor) == (0, None)
        _unchanged(path, before)
        assert any("record_version" in m for m in warnings_logged)


class TestTheReadersStillReadARecordWithoutTheField:
    """The same readers, on a record of an earlier release (the field is absent)."""

    def test_history_page_bundle_reproduce_and_import(
        self, tmp_path: Path, old_record: dict[str, Any]
    ) -> None:
        run_dir = _run(tmp_path / "models", old_record, "20261001_120000_000000")
        (listed,) = run_history.load_runs(tmp_path / "models")
        assert listed.experiment_name == old_record["experiment"]
        assert runs_routes._read_run_json(run_dir) == old_record
        bundle = tmp_path / "old.zip"
        experiment_bundle.export_experiment_bundle(run_dir, bundle)
        assert reproduce.read_bundle_record(bundle).record == old_record
        imported = experiment_bundle.import_experiment_bundle(
            bundle, tmp_path / "imported"
        )
        # Imported as it was: no version is invented for it.
        assert RECORD_VERSION_KEY not in load_run_record(imported / "run.json")

    def test_a_group_tags_a_child_without_the_field(
        self, tmp_path: Path, old_record: dict[str, Any]
    ) -> None:
        run_dir = _run(tmp_path / "models", old_record, "20261001_120000_000000")
        total, donor, _code = run_groups._tag_group_children(
            [run_dir / "run.json"], "group_1"
        )
        assert donor is not None
        assert total == old_record["metrics"]["total_epochs"]
        assert load_run_record(run_dir / "run.json")["group_id"] == "group_1"

    def test_a_copy_keeps_the_version_it_was_written_with(
        self, tmp_path: Path, old_record: dict[str, Any]
    ) -> None:
        current = {**version_header(), **old_record}
        run_dir = _run(tmp_path / "models", current, "20261001_120000_000000")
        bundle = tmp_path / "current.zip"
        experiment_bundle.export_experiment_bundle(run_dir, bundle)
        imported = experiment_bundle.import_experiment_bundle(
            bundle, tmp_path / "imported"
        )
        record = load_run_record(imported / "run.json")
        assert record[RECORD_VERSION_KEY] == CURRENT_RECORD_VERSION
