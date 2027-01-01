"""Two ``run.json`` fields the contract corpus cannot produce, written for real.

``metric_cis`` needs a test split of at least 20 samples (``core/metric_ci``),
and the corpus's is smaller; ``dataset_cleanup`` is written by a server-mode job
after the run. Both are read by the History and the model card, so here each is
written by its own writer on synthetic data on the CPU and then read back.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from visionforge.core import experiment_bundle
from visionforge.gui.api import model_card, run_history, runs_routes, upload_cleanup
from visionforge.utils.selftest_data import build_classification_dataset

from .run_json_corpus import Corpus, _payload, _train_builtin
from .run_json_spec import FIELDS

CI_KEYS = {"metric", "value", "ci_low", "ci_high", "confidence"}


def _read(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


@pytest.fixture(scope="module")
def run_with_intervals(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One epoch of classification with 20 test images: enough for an interval."""
    root = tmp_path_factory.mktemp("metric_cis")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "-1")
        base = build_classification_dataset(root / "data", per_class=10)
        return _train_builtin(
            "classification", root, _payload("classification", base, root / "work")
        )


class TestMetricIntervals:
    def test_the_classification_block_writes_them_beside_the_metrics(
        self, run_with_intervals: Path
    ) -> None:
        record = _read(run_with_intervals / "run.json")
        cis: dict[str, Any] = record["metric_cis"]
        assert FIELDS["metric_cis"].types == (dict,)
        assert isinstance(cis, dict)
        assert set(record) <= set(FIELDS)
        assert cis, "a 20-image test split gave no interval"
        for name, entry in cis.items():
            assert CI_KEYS <= set(entry), name
            assert entry["ci_low"] <= entry["value"] <= entry["ci_high"], name
            assert f"test_{entry['metric']}" in record["metrics"], name

    def test_the_run_page_and_the_model_card_read_them(
        self, run_with_intervals: Path
    ) -> None:
        record = _read(run_with_intervals / "run.json")
        detail = runs_routes._build_run_detail(run_with_intervals, record, None)
        assert detail.metric_cis == record["metric_cis"]
        without = {k: v for k, v in record.items() if k != "metric_cis"}
        card = model_card.render_run_markdown(run_with_intervals, record)
        assert card != model_card.render_run_markdown(run_with_intervals, without)


class TestDatasetCleanup:
    def test_a_deletion_after_the_run_is_recorded_and_shown(
        self, run_json_corpus: Corpus, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "models" / "contract" / "20261205_000000_000000"
        shutil.copytree(run_json_corpus.runs["regression"], run_dir)
        own = tmp_path / "profile" / "datasets"
        dataset = own / "uploaded"
        dataset.mkdir(parents=True)
        (dataset / "a.png").write_bytes(b"x" * 10)

        entry = upload_cleanup._delete(dataset, upload_cleanup._hide(dataset))
        upload_cleanup._record(run_dir / "run.json", [entry])

        assert not dataset.exists()
        record = _read(run_dir / "run.json")
        assert set(record) <= set(FIELDS)
        entries: list[dict[str, Any]] = record["dataset_cleanup"]
        assert FIELDS["dataset_cleanup"].types == (list,)
        assert isinstance(entries, list)
        (written,) = entries
        assert written["dataset"] == "uploaded"
        assert written["status"] == "deleted"
        assert written["size_bytes"] == 10
        detail = runs_routes._build_run_detail(run_dir, record, None)
        (shown,) = detail.dataset_cleanup
        assert shown.dataset == "uploaded"
        # Still a run like any other for the History and the bundle.
        (listed,) = run_history.load_runs(tmp_path / "models")
        assert listed.status == "completed"
        experiment_bundle.export_experiment_bundle(run_dir, tmp_path / "b.zip")
