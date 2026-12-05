"""``metric_cis`` outside classification and the ``tests[]`` entries, written for real.

``docs/STABILITY.md`` listed both as not exercised. The contract corpus cannot make
either: its test splits are too small for an interval (``core/metric_ci`` asks for 20
images) and ``tests[]`` is appended later, by ``POST /api/runs/<id>/test``. So here:

* regression, segmentation and anomaly each train one epoch on the CPU with a
  20-image test split, and the interval block their writer leaves is checked;
* a run of every task (the corpus's) is evaluated on a folder through the handler
  of the route, and the entry it appends to ``tests[]`` is checked, as is what the
  History, the run page, the model card and the bundle make of it.

Synthetic data, CPU, no download, no mocks of what is under test.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from visionforge.core import experiment_bundle
from visionforge.gui.api import evaluation_routes, model_card, run_history, runs_routes
from visionforge.gui.api.schemas import RunTestRequest
from visionforge.utils import selftest_data

from .run_json_corpus import Corpus, _payload, _train_builtin
from .run_json_spec import FIELDS

Record = dict[str, Any]

CI_KEYS = {
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "confidence",
    "n_resamples",
    "n_samples",
}
# The metrics each task's writer puts an interval on (``core/metric_ci``).
CI_METRICS = {
    "regression": {"mse", "rmse", "mae", "r2"},
    "segmentation": {"miou", "dice", "pixel_acc"},
    "anomaly": {"auroc", "image_f1"},
}
# What an entry of ``tests[]`` holds, and the metrics each task evaluates a folder on.
TEST_ENTRY = {
    "test_id": str,
    "label": str,
    "base_dir": str,
    "timestamp": str,
    "metrics": dict,
    "artifacts": dict,
}
TEST_METRICS = {
    "classification": {"accuracy", "f1", "precision", "recall", "auc_roc"},
    "regression": {"mse", "rmse", "mae", "r2"},
    "segmentation": {"miou", "dice", "pixel_acc"},
    "anomaly": {"auroc", "threshold", "image_f1"},
    "detection": {"map50"},
}
TEST_ARTIFACTS = {
    "confusion_matrix",
    "confusion_matrix_normalized",
    "roc_curve",
    "precision_recall_curve",
}
TEST_ID = re.compile(r"test_\d{8}_\d{6}_\d{6}")
N_TEST = 20


def _read(path: Path) -> Record:
    loaded: Record = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _grow_regression_test_split(base: Path) -> None:
    """Rewrite ``test.csv`` with ``N_TEST`` rows, like the builder's own."""
    rng = np.random.default_rng(1)
    rows: list[tuple[str, float]] = []
    for i in range(N_TEST):
        level = int(rng.integers(30, 240))
        pixels = np.full((32, 32, 3), 40, dtype=np.uint8)
        pixels[..., 0] = level
        name = f"test_{i}.png"
        Image.fromarray(pixels, "RGB").save(base / "images" / name)
        rows.append((name, level / 255.0))
    with (base / "test.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "target"])
        writer.writerows(rows)


def _grow_segmentation_test_split(base: Path) -> None:
    """Add pairs to ``test/`` up to ``N_TEST``, as the builder makes them."""
    rng = np.random.default_rng(1)
    for i in range(2, N_TEST):
        cls = i % 2
        pixels = rng.integers(0, 60, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        pixels[16:48, 16:48, cls] = 220
        mask[16:48, 16:48] = cls + 1
        Image.fromarray(pixels, "RGB").save(base / "test" / "images" / f"img{i}.png")
        Image.fromarray(mask, "L").save(base / "test" / "masks" / f"img{i}.png")


def _grow_anomaly_test_split(base: Path) -> None:
    """Add normal and defective images to ``test/`` up to ``N_TEST`` in all."""
    rng = np.random.default_rng(1)
    for i in range(4, N_TEST // 2):
        normal = rng.integers(90, 130, (64, 64, 3), dtype=np.uint8)
        defect = rng.integers(90, 130, (64, 64, 3), dtype=np.uint8)
        defect[21:42, 21:42] = 255
        Image.fromarray(normal, "RGB").save(base / "test" / "good" / f"n{i}.png")
        Image.fromarray(defect, "RGB").save(base / "test" / "defect" / f"d{i}.png")


_GROW = {
    "regression": _grow_regression_test_split,
    "segmentation": _grow_segmentation_test_split,
    "anomaly": _grow_anomaly_test_split,
}


@pytest.fixture(scope="module")
def runs_with_intervals(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """One epoch of each task that is not classification, with ``N_TEST`` test images."""
    root = tmp_path_factory.mktemp("metric_cis_tasks")
    runs: dict[str, Path] = {}
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "-1")
        for task, grow in _GROW.items():
            builder = getattr(selftest_data, f"build_{task}_dataset")
            base = builder(root / task / "data")
            grow(base)
            runs[task] = _train_builtin(
                task, root / task, _payload(task, base, root / task / "work")
            )
    return runs


@pytest.mark.parametrize("task", sorted(CI_METRICS))
class TestMetricIntervalsOutsideClassification:
    """Regression, segmentation and anomaly write ``metric_cis`` like classification."""

    def test_the_block_is_a_dict_of_one_entry_per_metric(
        self, runs_with_intervals: dict[str, Path], task: str
    ) -> None:
        record = _read(runs_with_intervals[task] / "run.json")
        assert FIELDS["metric_cis"].types == (dict,)
        cis = record["metric_cis"]
        assert isinstance(cis, dict)
        assert set(record) <= set(FIELDS)
        assert set(cis) == CI_METRICS[task]
        for name, entry in cis.items():
            assert set(entry) == CI_KEYS, name
            assert entry["metric"] == name
            assert isinstance(entry["metric"], str)

    def test_each_entry_has_the_declared_types_and_a_sound_interval(
        self, runs_with_intervals: dict[str, Path], task: str
    ) -> None:
        cis = _read(runs_with_intervals[task] / "run.json")["metric_cis"]
        for name, entry in cis.items():
            for key in ("value", "ci_low", "ci_high", "confidence"):
                assert type(entry[key]) is float, (name, key)
            for key in ("n_resamples", "n_samples"):
                assert type(entry[key]) is int, (name, key)
            assert entry["ci_low"] <= entry["value"] <= entry["ci_high"], name
            assert 0.0 < entry["confidence"] < 1.0, name
            assert entry["n_samples"] == N_TEST, name
            assert 0 < entry["n_resamples"], name

    def test_the_point_estimate_is_the_test_metric_the_run_reports(
        self, runs_with_intervals: dict[str, Path], task: str
    ) -> None:
        record = _read(runs_with_intervals[task] / "run.json")
        for name, entry in record["metric_cis"].items():
            assert entry["value"] == pytest.approx(
                record["metrics"][f"test_{name}"], rel=1e-6, abs=1e-9
            ), name

    def test_the_history_the_run_page_and_the_model_card_read_it(
        self, runs_with_intervals: dict[str, Path], task: str
    ) -> None:
        run_dir = runs_with_intervals[task]
        record = _read(run_dir / "run.json")
        assert run_history.parse_run_summary(run_dir, record).status == "completed"
        detail = runs_routes._build_run_detail(run_dir, record, None)
        assert detail.metric_cis == record["metric_cis"]
        without = {k: v for k, v in record.items() if k != "metric_cis"}
        assert model_card.render_run_markdown(
            run_dir, record
        ) != model_card.render_run_markdown(run_dir, without)

    def test_a_tiny_test_split_writes_no_block_at_all(
        self, run_json_corpus: Corpus, task: str
    ) -> None:
        """The corpus's split is below the 20 images an interval needs: absent, not empty."""
        assert "metric_cis" not in run_json_corpus.record(task)


# ── tests[]: the entries ``POST /api/runs/<id>/test`` appends ────────────────


def _evaluation_folder(corpus: Corpus, task: str) -> Path:
    """The folder of the corpus's own dataset that the route is asked to evaluate."""
    data = corpus.root / "data" / task
    return {
        "classification": data / "test",
        "regression": data / "test.csv",
        "segmentation": data / "test",
        "anomaly": data / "test",
        "detection": data,
    }[task]


def _copy_run(corpus: Corpus, task: str, tmp_path: Path) -> Path:
    run_dir = tmp_path / "models" / task / "20261205_000000_000000"
    shutil.copytree(corpus.runs[task], run_dir)
    return run_dir


def _test_a_run(run_dir: Path, folder: Path, label: str | None = None) -> Any:
    request = RunTestRequest(data_dir=str(folder), label=label)  # type: ignore[arg-type]
    return evaluation_routes._execute_run_test(run_dir, request)


@pytest.mark.parametrize("task", sorted(TEST_METRICS))
class TestEntriesOfTests:
    """What a saved model accumulates in ``tests[]``, task by task."""

    def test_the_entry_has_the_declared_keys_and_types(
        self, run_json_corpus: Corpus, tmp_path: Path, task: str
    ) -> None:
        run_dir = _copy_run(run_json_corpus, task, tmp_path)
        before = _read(run_dir / "run.json")
        folder = _evaluation_folder(run_json_corpus, task)
        assert before["tests"] == []

        response = _test_a_run(run_dir, folder)

        after = _read(run_dir / "run.json")
        assert FIELDS["tests"].types == (list,)
        assert isinstance(after["tests"], list)
        (entry,) = after["tests"]
        assert set(entry) == set(TEST_ENTRY)
        for key, kind in TEST_ENTRY.items():
            assert isinstance(entry[key], kind), key
        assert TEST_ID.fullmatch(entry["test_id"])
        assert entry["label"] == folder.name
        assert entry["base_dir"] == str(folder.resolve())
        assert datetime.fromisoformat(entry["timestamp"])
        # The response says what was written.
        assert response.test_id == entry["test_id"]
        assert response.run_id == run_dir.name
        assert response.metrics == entry["metrics"]
        # Nothing else in the record moved.
        assert {k: v for k, v in after.items() if k != "tests"} == {
            k: v for k, v in before.items() if k != "tests"
        }

    def test_the_metrics_are_the_ones_the_task_evaluates(
        self, run_json_corpus: Corpus, tmp_path: Path, task: str
    ) -> None:
        run_dir = _copy_run(run_json_corpus, task, tmp_path)
        _test_a_run(run_dir, _evaluation_folder(run_json_corpus, task))
        (entry,) = _read(run_dir / "run.json")["tests"]
        metrics = entry["metrics"]
        assert set(metrics) == TEST_METRICS[task]
        for name, value in metrics.items():
            assert type(value) is float, name
            assert value == value, f"{name} is NaN"  # finite or inf, never NaN

    def test_the_artifacts_are_files_of_the_run_or_empty(
        self, run_json_corpus: Corpus, tmp_path: Path, task: str
    ) -> None:
        run_dir = _copy_run(run_json_corpus, task, tmp_path)
        _test_a_run(run_dir, _evaluation_folder(run_json_corpus, task))
        (entry,) = _read(run_dir / "run.json")["tests"]
        artifacts = entry["artifacts"]
        if task != "classification":
            assert artifacts == {}
            return
        assert set(artifacts) == TEST_ARTIFACTS
        for name, path in artifacts.items():
            assert Path(path).is_file(), name
            assert Path(path).parent == run_dir / "tests", name
            assert Path(path).name.startswith(entry["test_id"]), name

    def test_a_second_test_is_appended_not_substituted(
        self, run_json_corpus: Corpus, tmp_path: Path, task: str
    ) -> None:
        run_dir = _copy_run(run_json_corpus, task, tmp_path)
        folder = _evaluation_folder(run_json_corpus, task)
        _test_a_run(run_dir, folder, label="first")
        _test_a_run(run_dir, folder, label="second")
        first, second = _read(run_dir / "run.json")["tests"]
        assert (first["label"], second["label"]) == ("first", "second")
        assert first["test_id"] != second["test_id"]
        assert first["timestamp"] <= second["timestamp"]

    def test_the_product_reads_the_entries(
        self, run_json_corpus: Corpus, tmp_path: Path, task: str
    ) -> None:
        run_dir = _copy_run(run_json_corpus, task, tmp_path)
        _test_a_run(
            run_dir, _evaluation_folder(run_json_corpus, task), label="held out"
        )
        record = _read(run_dir / "run.json")
        assert set(record) <= set(FIELDS)
        assert run_history.parse_run_summary(run_dir, record).status == "completed"
        detail = runs_routes._build_run_detail(run_dir, record, None)
        assert detail.tests == record["tests"]
        card = model_card.render_run_markdown(run_dir, record)
        assert "held out" in card
        assert all(f"| {name} |" in card for name in TEST_METRICS[task])
        experiment_bundle.export_experiment_bundle(run_dir, tmp_path / "bundle.zip")


@pytest.fixture(scope="module")
def entry(run_json_corpus: Corpus, tmp_path_factory: pytest.TempPathFactory) -> Record:
    """The entry a detection run gets from an evaluation folder of ``N_TEST`` images."""
    tmp_path = tmp_path_factory.mktemp("detection_entry")
    run_dir = _copy_run(run_json_corpus, "detection", tmp_path)
    base = selftest_data.build_detection_dataset(
        tmp_path / "held_out", per_split=N_TEST
    )
    _test_a_run(run_dir, base)
    (written,) = _read(run_dir / "run.json")["tests"]
    assert isinstance(written, dict)
    return written


class TestIntervalsInsideAnEntry:
    """Detection's entry carries its ``metric_cis`` inside ``metrics`` (ADR-087)."""

    def test_the_block_sits_beside_the_map(self, entry: Record) -> None:
        metrics = entry["metrics"]
        assert set(metrics) == {"map50", "metric_cis"}
        cis = metrics["metric_cis"]
        assert isinstance(cis, dict)
        assert set(cis) == {"map50"}
        interval = cis["map50"]
        assert set(interval) == CI_KEYS
        assert interval["metric"] == "map50"
        for key in ("value", "ci_low", "ci_high", "confidence"):
            assert type(interval[key]) is float, key
        for key in ("n_resamples", "n_samples"):
            assert type(interval[key]) is int, key
        assert interval["n_samples"] == N_TEST
        assert interval["ci_low"] <= interval["value"] <= interval["ci_high"]
        assert interval["value"] == pytest.approx(metrics["map50"])

    def test_a_tiny_evaluation_set_writes_no_block(
        self, run_json_corpus: Corpus, tmp_path: Path
    ) -> None:
        run_dir = _copy_run(run_json_corpus, "detection", tmp_path)
        _test_a_run(run_dir, _evaluation_folder(run_json_corpus, "detection"))
        (entry,) = _read(run_dir / "run.json")["tests"]
        assert "metric_cis" not in entry["metrics"]
