"""The ``run.json`` contract: what the writers produce and what the readers rely on.

Criterion 1 of ``1.0.0`` (``docs/ROADMAP.md``) asks for a stable ``run.json``.
This module holds the code to the inventory in ``run_json_spec.py`` (repeated in
``docs/dev/DOMAIN.md``) from three sides, with no change to any behaviour:

* **Writers.** Every task, a researcher-defined task, a run of a ``user_models/``
  model and the four group records are trained for one epoch on the CPU, and the
  record each writes is checked field by field: name, type, and the metric,
  history and environment names the readers look up.
* **Readers.** A spy records which fields each consumer (history, model card,
  reports, exporters, trackers, bundle, ``reproduce``) reads. A consumer that
  starts reading a field, or a writer that stops writing one a consumer reads,
  fails here until the inventory is updated on purpose.
* **Old records.** Real ``run.json`` files written by earlier releases, kept
  verbatim under ``fixtures/run_json_releases/``, still go through every reader.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from visionforge.core import (
    dvc_export,
    experiment_bundle,
    github_export,
    hub_export,
    reproduce,
    run_report,
    run_trackers,
    zenodo_export,
)
from visionforge.core.run_record_version import (
    CURRENT_RECORD_VERSION,
    RECORD_VERSION_KEY,
    record_version,
)
from visionforge.core.training_loop import (
    NonFiniteMetricError,
    record_fit_failure,
)
from visionforge.gui.api import model_card, run_history, runs_routes
from visionforge.utils.config import CURRENT_SCHEMA_VERSION

from .run_json_corpus import FIXTURES, Corpus
from .run_json_spec import (
    ARTIFACTS_REQUIRED,
    BUILTIN,
    CHILD_COMMON,
    CHILD_EXTRA,
    ENVIRONMENT_REQUIRED,
    FIELDS,
    FINGERPRINT_REQUIRED,
    GROUP_KINDS,
    GROUP_SECTION,
    HISTORY_REQUIRED,
    KFOLD_ADR_268,
    KFOLD_FOLD_SIZES,
    METRICS_REQUIRED,
    READS,
    RUN_LABELS,
    USER_CODE_ENTRY,
)
from .run_json_spy import reading_json, top_level, watch

Record = dict[str, Any]

# The task whose metric and history names a corpus label is held to.
_TASK_OF = {
    **{task: task for task in BUILTIN},
    "custom": "custom",
    "custom_model": "classification",
}
# The release that wrote each real record kept as a fixture, and what it was.
OLD_RECORDS = {
    "v0.17.0_classification.json": ("classification", "v0.17.0"),
    "v0.17.0_classification_stopped.json": ("classification", "v0.17.0"),
    "v0.18.2_classification.json": ("classification", "v0.18.2"),
    "v0.18.2_segmentation.json": ("segmentation", "v0.18.2"),
    "v0.18.2_detection.json": ("detection", "v0.18.2"),
    "v0.23.0_classification.json": ("classification", "v0.23.0"),
    # Kept with the config-migration fixtures (tests/utils/fixtures/config_releases),
    # and named there after the tag that published it.
    "../../../utils/fixtures/config_releases/v0.22.0_seed_variance_run.json": (
        "classification",
        "v0.14.0",
    ),
}
# The records whose own file says "unknown": the release comes from another file of the
# same tag (see the README of the fixtures).
DATED_ELSEWHERE = {
    "../../../utils/fixtures/config_releases/v0.22.0_seed_variance_run.json"
}


def _json_type(value: object) -> str:
    return type(value).__name__


def _read(path: Path) -> Record:
    loaded: Record = json.loads(path.read_text(encoding="utf-8"))
    return loaded


# --------------------------------------------------------------------------- writers


class TestSingleRunRecord:
    """The record of one training, per task, as the writer leaves it today."""

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_it_carries_every_field_the_inventory_requires(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        record = run_json_corpus.record(label)
        for name, spec in FIELDS.items():
            if label in spec.in_runs:
                assert name in record, f"{label}: {name} is gone from run.json"
                assert isinstance(record[name], spec.types), (
                    f"{label}: {name} is {_json_type(record[name])}, "
                    f"the contract says {[t.__name__ for t in spec.types]}"
                )

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_it_carries_no_field_the_inventory_does_not_declare(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        extra = set(run_json_corpus.record(label)) - set(FIELDS)
        assert not extra, (
            f"{label}: undeclared fields {sorted(extra)}; add them to the inventory"
        )

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_an_optional_field_has_its_declared_type_when_present(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        record = run_json_corpus.record(label)
        for name, value in record.items():
            assert isinstance(value, FIELDS[name].types), f"{label}: {name}"

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_a_finished_run_says_so(self, run_json_corpus: Corpus, label: str) -> None:
        record = run_json_corpus.record(label)
        assert record["status"] == "completed"
        assert record["stopped"] is False
        assert record["device_used"] == "cpu"
        assert Path(record["run_dir"]).name == Path(run_json_corpus.runs[label]).name
        assert record["id"] == f"{record['experiment']}_{Path(record['run_dir']).name}"

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_it_says_which_version_of_the_contract_it_follows(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        """ADR-275: every writer stamps the version, and it is not the config's."""
        record = run_json_corpus.record(label)
        assert record[RECORD_VERSION_KEY] == CURRENT_RECORD_VERSION
        assert next(iter(record)) == RECORD_VERSION_KEY
        assert record_version(record) == CURRENT_RECORD_VERSION

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_the_config_is_the_one_that_trained_it(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        config = run_json_corpus.record(label)["config"]
        assert config["schema_version"] == CURRENT_SCHEMA_VERSION
        assert isinstance(config["training"]["seed"], int)
        assert config["training"]["epochs"] == 1
        assert config["name"] == run_json_corpus.record(label)["experiment"]

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_the_metrics_the_readers_look_up_are_written(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        metrics = run_json_corpus.record(label)["metrics"]
        missing = set(METRICS_REQUIRED[_TASK_OF[label]]) - set(metrics)
        assert not missing, f"{label}: metrics lost {sorted(missing)}"
        assert metrics["total_epochs"] == 1

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_every_epoch_row_carries_the_names_the_readers_look_up(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        history = run_json_corpus.record(label)["history"]
        assert [row["epoch"] for row in history] == [1]
        missing = set(HISTORY_REQUIRED[_TASK_OF[label]]) - set(history[0])
        assert not missing, f"{label}: history rows lost {sorted(missing)}"

    @pytest.mark.parametrize("label", RUN_LABELS)
    def test_environment_fingerprint_and_artifacts_keep_their_keys(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        record = run_json_corpus.record(label)
        assert set(ENVIRONMENT_REQUIRED) <= set(record["environment"])
        assert set(FINGERPRINT_REQUIRED) <= set(record["dataset_fingerprint"])
        assert record["dataset_fingerprint"]["method"] in {"manifest", "content"}
        assert set(ARTIFACTS_REQUIRED) <= set(record["artifacts"])
        assert isinstance(record["artifacts"]["graphics"], list)

    def test_classification_names_its_classes_in_training_order(
        self, run_json_corpus: Corpus
    ) -> None:
        assert run_json_corpus.record("classification")["class_names"] == [
            "class_a",
            "class_b",
        ]

    def test_a_researcher_defined_task_is_stamped_custom_and_has_no_runtime(
        self, run_json_corpus: Corpus
    ) -> None:
        record = run_json_corpus.record("custom")
        assert record["task"] == "custom:example_counting"
        assert (
            record["task_label"] == "Contagem (exemplo)"
        )  # the label the task registers
        # Its writer is `tasks/engine`, which does not write `runtime`: a reader must
        # not require it of a custom run.
        assert "runtime" not in record
        assert "task" not in record["config"]

    @pytest.mark.parametrize("label", ["custom", "custom_model"])
    def test_user_code_hashes_the_file_of_the_researcher(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        block = run_json_corpus.record(label)["user_code"]
        assert block["hash"] == "sha256-lf"
        (entry,) = block["files"]
        assert tuple(entry) == USER_CODE_ENTRY
        assert entry["kind"] == {"custom": "task", "custom_model": "model"}[label]
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        # A shown path never leaks the folder of the machine.
        assert not Path(entry["file"]).is_absolute()

    @pytest.mark.parametrize("label", BUILTIN)
    def test_a_run_that_used_no_file_of_the_researcher_has_no_user_code(
        self, run_json_corpus: Corpus, label: str
    ) -> None:
        assert "user_code" not in run_json_corpus.record(label)

    def test_a_run_stopped_on_a_non_finite_metric_is_rewritten_as_failed(
        self, run_json_corpus: Corpus, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "exp" / "20261204_000000_000000"
        shutil.copytree(run_json_corpus.runs["regression"], run_dir)
        record_fit_failure(run_dir, NonFiniteMetricError("val_loss", 1, float("nan")))
        failed = _read(run_dir / "run.json")
        assert failed["status"] == "failed"
        assert isinstance(failed["error"], str)
        assert set(failed) - set(FIELDS) == set()
        # The History still lists it: a failed run is a run.
        summary = run_history.parse_run_summary(run_dir, failed)
        assert summary.status == "failed"


class TestGroupRecord:
    """A replicate set, K-fold, paired comparison or sweep: one record over many runs."""

    @pytest.mark.parametrize("kind", GROUP_KINDS)
    def test_the_group_record_carries_its_declared_fields(
        self, run_json_corpus: Corpus, kind: str
    ) -> None:
        record = _read(run_json_corpus.groups[kind] / "run.json")
        assert set(record) <= set(FIELDS)
        for name, spec in FIELDS.items():
            if spec.in_groups:
                assert name in record, f"{kind}: {name} is gone from the group record"
                assert isinstance(record[name], spec.types), f"{kind}: {name}"
        assert record["block"] == kind
        assert record["group"]["kind"] == kind
        assert record[RECORD_VERSION_KEY] == CURRENT_RECORD_VERSION

    @pytest.mark.parametrize("kind", GROUP_KINDS)
    def test_the_group_section_has_exactly_the_declared_fields(
        self, run_json_corpus: Corpus, kind: str
    ) -> None:
        section = _read(run_json_corpus.groups[kind] / "run.json")["group"]
        assert set(section) == set(GROUP_SECTION[kind])

    @pytest.mark.parametrize("kind", ["replicates", "kfold", "sweep"])
    def test_every_child_is_described_by_the_same_keys(
        self, run_json_corpus: Corpus, kind: str
    ) -> None:
        children = _read(run_json_corpus.groups[kind] / "run.json")["group"]["children"]
        assert len(children) == 2
        for child in children:
            assert set(child) == {*CHILD_COMMON, *CHILD_EXTRA[kind]}
            assert child["status"] == "success"
            assert (Path(child["run_dir"]) / "run.json").is_file()

    def test_a_comparison_keeps_its_children_under_each_variant(
        self, run_json_corpus: Corpus
    ) -> None:
        section = _read(run_json_corpus.groups["replicated_comparison"] / "run.json")[
            "group"
        ]
        assert set(section["variants"]) == {"base", "lr_up"}
        for variant in section["variants"].values():
            assert {
                "overrides",
                "aggregates",
                "successful",
                "seeds_finished",
                "children",
            } <= set(variant)
            assert {c["variant"] for c in variant["children"]} <= {"base", "lr_up"}
        pair = section["comparisons"][0]
        assert {"label_a", "label_b", "metric", "n_pairs", "mean_difference"} <= set(
            pair
        )

    @pytest.mark.parametrize("kind", ["replicates", "kfold", "sweep"])
    def test_a_child_run_names_the_group_it_belongs_to(
        self, run_json_corpus: Corpus, kind: str
    ) -> None:
        group = _read(run_json_corpus.groups[kind] / "run.json")
        for child in group["group"]["children"]:
            record = _read(Path(child["run_dir"]) / "run.json")
            assert record["group_id"] == group["id"]
            assert set(record) <= set(FIELDS)

    def test_a_folds_own_run_says_it_is_one_and_is_not_reproduced_alone(
        self, run_json_corpus: Corpus
    ) -> None:
        group = _read(run_json_corpus.groups["kfold"] / "run.json")
        for child in group["group"]["children"]:
            record = _read(Path(child["run_dir"]) / "run.json")
            assert type(record["fold"]) is int
            assert (record["group_kind"], record["fold"]) == ("kfold", child["fold"])
            with pytest.raises(reproduce.ReproduceError, match=group["id"]):
                _bundle_round_trip(Path(child["run_dir"]))

    def test_the_kfold_group_records_how_its_folds_were_made(
        self, run_json_corpus: Corpus
    ) -> None:
        """ADR-268: without these three, `visionforge reproduce` exits 2."""
        section = _read(run_json_corpus.groups["kfold"] / "run.json")["group"]
        assert set(KFOLD_ADR_268) <= set(section)
        assert section["select_on"] == "best"
        assert section["shuffle"] is True
        assert section["fold_seed"] == 0
        assert section["n_folds"] == 2

    def test_every_kfold_child_records_the_size_of_its_fold(
        self, run_json_corpus: Corpus
    ) -> None:
        """ADR-287: the parts of each fold, which together are the whole pool."""
        section = _read(run_json_corpus.groups["kfold"] / "run.json")["group"]
        for child in section["children"]:
            for name in KFOLD_FOLD_SIZES:
                assert type(child[name]) is int, name
                assert child[name] > 0, name
        pools = {c["train_size"] + c["val_size"] for c in section["children"]}
        assert pools == {sum(c["val_size"] for c in section["children"])}

    def test_a_kfold_without_them_is_refused_by_reproduce(
        self, run_json_corpus: Corpus
    ) -> None:
        section = _read(run_json_corpus.groups["kfold"] / "run.json")["group"]
        assert reproduce.kfold_split(section)["fold_seed"] == 0
        for missing in KFOLD_ADR_268:
            older = {k: v for k, v in section.items() if k != missing}
            with pytest.raises(reproduce.ReproduceError):
                reproduce.kfold_split(older)

    def test_a_group_lists_the_metric_names_of_its_children(
        self, run_json_corpus: Corpus
    ) -> None:
        group = _read(run_json_corpus.groups["replicates"] / "run.json")
        assert set(group["group"]["metric_keys"].values()) <= set(
            group["group"]["aggregates"]
        )
        for name in group["group"]["metric_keys"]:
            assert name in group["metrics"]


# --------------------------------------------------------------------------- readers


def _bundle_round_trip(run_dir: Path) -> None:
    """Export, verify and plan the reproduction of a run, as `visionforge reproduce`."""
    with tempfile.TemporaryDirectory() as folder:
        bundle = Path(folder) / "bundle.zip"
        experiment_bundle.export_experiment_bundle(run_dir, bundle)
        experiment_bundle.verify_experiment_bundle(bundle)
        reproduce.plan_reproduction(bundle)


class _Recorder:
    """A tracker that keeps what the exporter sends it."""

    def __init__(self, sink: list[tuple[str, Any]]) -> None:
        self.sink = sink

    def start(self, config: dict[str, Any]) -> None:
        self.sink.append(("start", config))

    def epoch(self, epoch: int, metrics: dict[str, Any]) -> None:
        self.sink.append(("epoch", epoch))

    def finish(self, status: str) -> None:
        self.sink.append(("finish", status))


def _trackers(run_dir: Path) -> None:
    sent: list[tuple[str, Any]] = []
    run_trackers.export_run_record([lambda _dir: _Recorder(sent)], run_dir)  # type: ignore[list-item,return-value]
    assert sent, "nothing reached the tracker"


# What each consumer does with a record, by the name READS gives it. The first group
# is handed the parsed dict; the second opens the file itself.
_HANDED: dict[str, Callable[[Path, Record], object]] = {
    "history list": run_history.parse_run_summary,
    "history detail": lambda run_dir, data: runs_routes._build_run_detail(
        run_dir, data, None
    ),
    "model card": model_card.render_run_markdown,
    "report": lambda run_dir, data: run_report.report_files(run_dir, data),
}
_OPENED: dict[str, Callable[[Path], object]] = {
    "github": github_export.preview_run,
    "hub": hub_export.preview_run,
    "zenodo": zenodo_export.preview_run,
    "trackers": _trackers,
    "bundle and reproduce": _bundle_round_trip,
}


def _reads(corpus: Corpus, name: str) -> set[str]:
    sink: set[str] = set()
    folders = [*corpus.runs.values(), *corpus.groups.values()]
    for run_dir in folders:
        try:
            if name in _HANDED:
                _HANDED[name](run_dir, watch(_read(run_dir / "run.json"), sink))
            else:
                with reading_json(sink):
                    _OPENED[name](run_dir)
        except ValueError as error:
            # The Hub package needs a checkpoint, which a group does not have.
            assert name == "hub" and "checkpoint" in str(error), (name, run_dir, error)
    return top_level(sink)


class TestConsumers:
    """What each reader depends on, observed rather than listed by hand."""

    @pytest.mark.parametrize("name", [*_HANDED, *_OPENED])
    def test_the_fields_a_consumer_reads_are_the_ones_the_inventory_lists(
        self, run_json_corpus: Corpus, name: str
    ) -> None:
        assert _reads(run_json_corpus, name) == set(READS[name])

    def test_every_field_a_consumer_reads_is_declared_and_has_a_writer(self) -> None:
        for name, fields in READS.items():
            for field in fields - {"*"}:
                assert field in FIELDS, f"{name} reads {field}, which nothing declares"
                spec = FIELDS[field]
                assert spec.in_runs or spec.in_groups or spec.writer, (name, field)

    def test_a_field_with_no_writer_in_the_corpus_is_one_the_writer_makes_conditionally(
        self, run_json_corpus: Corpus
    ) -> None:
        written: set[str] = set()
        for label in RUN_LABELS:
            written |= set(run_json_corpus.record(label))
        for kind in GROUP_KINDS:
            written |= set(_read(run_json_corpus.groups[kind] / "run.json"))
        for kind in ("replicates", "kfold"):
            group = _read(run_json_corpus.groups[kind] / "run.json")["group"]
            for child in group["children"]:
                written |= set(_read(Path(child["run_dir"]) / "run.json"))
        read = set().union(*READS.values()) - {"*"}
        # Each is optional by declaration: an import, a server job, a small test split,
        # a run that failed.
        assert read - written == {"dataset_cleanup", "error", "metric_cis", "origin"}
        assert all(not FIELDS[name].in_runs for name in read - written)

    def test_an_imported_bundle_is_listed_with_its_origin(
        self, run_json_corpus: Corpus, tmp_path: Path
    ) -> None:
        bundle = tmp_path / "bundle.zip"
        experiment_bundle.export_experiment_bundle(
            run_json_corpus.runs["regression"], bundle
        )
        origin = {"kind": "colab", "job": "contract"}
        run_dir = experiment_bundle.import_experiment_bundle(
            bundle, tmp_path / "models", origin
        )
        record = _read(run_dir / "run.json")
        assert record["origin"] == origin
        assert run_history.parse_run_summary(run_dir, record).origin == "colab"
        assert set(record) <= set(FIELDS)

    def test_the_summary_projection_follows_the_metrics_each_task_writes(
        self, run_json_corpus: Corpus
    ) -> None:
        for label in BUILTIN:
            record = run_json_corpus.record(label)
            summary = run_history.parse_run_summary(run_json_corpus.runs[label], record)
            assert summary.final_metrics, f"{label}: the History shows no metric"
            assert summary.epochs_completed == 1
            assert summary.status == "completed"
        custom = run_history.parse_run_summary(
            run_json_corpus.runs["custom"], run_json_corpus.record("custom")
        )
        assert custom.task == "custom:example_counting"
        assert set(custom.final_metrics) >= {"mae", "rmse"}

    def test_reproduce_reads_the_environment_it_compares(
        self, run_json_corpus: Corpus
    ) -> None:
        record = run_json_corpus.record("regression")
        diff = reproduce.environment_diff(record, record)
        assert set(diff) == {*reproduce.ENVIRONMENT_KEYS, "device"}
        assert all(row["same"] is True for row in diff.values())

    def test_reproduce_plans_every_kind_of_record_the_corpus_has(
        self, run_json_corpus: Corpus, tmp_path: Path
    ) -> None:
        kinds: dict[str, str] = {}
        for label, run_dir in {
            **run_json_corpus.runs,
            **run_json_corpus.groups,
        }.items():
            bundle = tmp_path / f"{label}.zip"
            experiment_bundle.export_experiment_bundle(run_dir, bundle)
            kinds[label] = reproduce.plan_reproduction(bundle).kind
        assert set(kinds.values()) == {
            "single",
            "replicates",
            "kfold",
            "replicated_comparison",
            "sweep",
        }
        assert kinds["kfold"] == "kfold"

    def test_the_dvc_package_reads_the_record_through_the_same_projection(
        self, run_json_corpus: Corpus
    ) -> None:
        for label in BUILTIN:
            files = dvc_export._dvc_files(run_json_corpus.record(label))
            assert {"params.yaml", "metrics.json", "history.csv", "dvc.yaml"} <= set(
                files
            )


# ----------------------------------------------------------------------- old records


def _old(name: str) -> Path:
    return (FIXTURES / name).resolve()


@pytest.fixture(params=sorted(OLD_RECORDS))
def old_run(
    request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[Path, Record, str, str]:
    """A real record of an earlier release, in a run folder of its own."""
    task, release = OLD_RECORDS[request.param]
    record = _read(_old(request.param))
    run_dir = tmp_path / "models" / record["experiment"] / "20261001_120000_000000"
    run_dir.mkdir(parents=True)
    shutil.copyfile(_old(request.param), run_dir / "run.json")
    return run_dir, record, task, release


class TestRecordsOfEarlierReleases:
    """``run.json`` files that real releases wrote still go through every reader."""

    @pytest.mark.parametrize("name", sorted(OLD_RECORDS))
    def test_the_release_is_the_one_the_record_says(self, name: str) -> None:
        _task, release = OLD_RECORDS[name]
        recorded = _read(_old(name))["environment"]["visionforge"]
        expected = "unknown" if name in DATED_ELSEWHERE else release.removeprefix("v")
        assert recorded == expected

    def test_no_field_of_an_old_record_is_missing_from_the_inventory(
        self, old_run: tuple[Path, Record, str, str]
    ) -> None:
        _, record, _, _ = old_run
        assert set(record) <= set(FIELDS)
        for name, value in record.items():
            assert isinstance(value, FIELDS[name].types), name

    def test_the_history_lists_it(self, old_run: tuple[Path, Record, str, str]) -> None:
        run_dir, record, task, _ = old_run
        summary = run_history.parse_run_summary(run_dir, record)
        # The row names the problem type for classification, the family for the rest.
        assert summary.task == record["config"]["task"]
        assert run_history.run_task(record) == task
        assert summary.status == "completed"
        assert summary.epochs_completed == record["metrics"]["total_epochs"]
        assert summary.final_metrics
        # An `unavailable` fingerprint has an empty digest, which identifies nothing.
        assert summary.dataset_digest == (
            record["dataset_fingerprint"]["digest"] or None
        )

    def test_the_run_page_and_the_model_card_render_it(
        self, old_run: tuple[Path, Record, str, str]
    ) -> None:
        run_dir, record, _, _ = old_run
        detail = runs_routes._build_run_detail(run_dir, record, None)
        assert detail.experiment_name == record["experiment"]
        assert len(detail.history) == len(record["history"])
        card = model_card.render_run_markdown(run_dir, record)
        assert record["experiment"] in card

    def test_the_exporters_package_it(
        self, old_run: tuple[Path, Record, str, str]
    ) -> None:
        run_dir, record, _, _ = old_run
        files = run_report.report_files(run_dir, record)
        public = json.loads(files["run.json"])
        assert public["experiment"] == record["experiment"]
        assert public["run_dir"] == "."
        assert "README.md" in files
        assert github_export.preview_run(run_dir)["files"]
        assert dvc_export._dvc_files(record)["metrics.json"]

    def test_the_trackers_get_one_epoch_per_history_row(
        self, old_run: tuple[Path, Record, str, str]
    ) -> None:
        run_dir, record, _, _ = old_run
        sent: list[tuple[str, Any]] = []
        run_trackers.export_run_record([lambda _dir: _Recorder(sent)], run_dir)  # type: ignore[list-item,return-value]
        assert [kind for kind, _ in sent].count("epoch") == len(record["history"])
        status = "KILLED" if record["stopped"] else "FINISHED"
        assert sent[-1] == ("finish", status)

    def test_it_goes_into_a_bundle_and_back_out(
        self, old_run: tuple[Path, Record, str, str], tmp_path: Path
    ) -> None:
        run_dir, record, _, _ = old_run
        bundle = tmp_path / "old.zip"
        experiment_bundle.export_experiment_bundle(run_dir, bundle)
        read = reproduce.read_bundle_record(bundle)
        assert read.record["experiment"] == record["experiment"]
        assert reproduce.bundle_kind(read.record) == "single"
        imported = experiment_bundle.import_experiment_bundle(
            bundle, tmp_path / "imported"
        )
        assert _read(imported / "run.json")["experiment"] == record["experiment"]

    def test_reproduce_reads_the_recorded_numbers_and_the_environment(
        self, old_run: tuple[Path, Record, str, str], tmp_path: Path
    ) -> None:
        run_dir, record, _, _ = old_run
        bundle = tmp_path / "old.zip"
        experiment_bundle.export_experiment_bundle(run_dir, bundle)
        read = reproduce.read_bundle_record(bundle)
        # Classification is known by its problem type: "binary" or "multiclass".
        assert reproduce.task_of(read.record, read.config) == record["config"]["task"]
        diff = reproduce.environment_diff(record, record)
        assert diff["torch"]["recorded"] == record["environment"].get("torch")
        # A record that predates a field is read as "not recorded", never as a crash.
        bare = {
            k: v for k, v in record.items() if k not in {"environment", "device_used"}
        }
        assert reproduce.environment_diff(bare, bare)["torch"]["same"] is None

    def test_it_has_none_of_the_fields_added_after_it(
        self, old_run: tuple[Path, Record, str, str]
    ) -> None:
        """The readers meet these as absent, so each must tolerate that."""
        _, record, _, _ = old_run
        assert "user_code" not in record
        assert "origin" not in record
        assert "group" not in record
        # ADR-275: a record from before the version field is version 1.
        assert RECORD_VERSION_KEY not in record
        assert record_version(record) == 1

    def test_the_readers_that_check_the_version_accept_it_without_one(
        self, old_run: tuple[Path, Record, str, str]
    ) -> None:
        run_dir, record, _, _ = old_run
        (listed,) = run_history.load_runs(run_dir.parents[1])
        assert listed.experiment_name == record["experiment"]
        assert runs_routes._read_run_json(run_dir)["experiment"] == record["experiment"]
        assert experiment_bundle.read_run_record(run_dir)[1] == record


# ------------------------------------------------------------------------- the doc

_DOMAIN = Path(__file__).resolve().parents[2] / "docs" / "dev" / "DOMAIN.md"
_BLOCK = re.compile(
    r"<!-- run-json-contract:start -->\n(?P<table>.*?)\n<!-- run-json-contract:end -->",
    re.DOTALL,
)


def _rows() -> dict[str, list[str]]:
    match = _BLOCK.search(_DOMAIN.read_text(encoding="utf-8"))
    assert match, "docs/dev/DOMAIN.md lost the run-json-contract markers"
    rows: dict[str, list[str]] = {}
    for line in match["table"].splitlines()[2:]:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows[cells[0].strip("`")] = cells
    return rows


class TestInventoryInDomainDoc:
    """``docs/dev/DOMAIN.md`` says what the spec says, field by field."""

    def test_the_table_lists_exactly_the_declared_fields(self) -> None:
        assert set(_rows()) == set(FIELDS)

    def test_each_row_gives_the_release_the_spec_gives(self) -> None:
        for name, cells in _rows().items():
            assert cells[-1] == FIELDS[name].since, name

    def test_each_row_names_the_consumers_the_tests_saw_reading_it(self) -> None:
        for name, cells in _rows().items():
            for consumer, fields in READS.items():
                if name in fields:
                    assert consumer in cells[4], f"{name}: {consumer} is not in the doc"

    def test_each_row_gives_the_json_type(self) -> None:
        names = {
            int: "integer",
            str: "string",
            bool: "boolean",
            dict: "object",
            list: "array",
        }
        for name, cells in _rows().items():
            assert cells[1] == "/".join(names[t] for t in FIELDS[name].types), name

    def test_the_group_table_lists_the_declared_fields_of_each_kind(self) -> None:
        text = _DOMAIN.read_text(encoding="utf-8")
        for kind, fields in GROUP_SECTION.items():
            row = next(
                line for line in text.splitlines() if line.startswith(f"| `{kind}` |")
            )
            assert set(re.findall(r"`(\w+)`", row.split("|")[2])) == set(fields), kind
