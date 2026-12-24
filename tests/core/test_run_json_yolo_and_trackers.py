"""The Ultralytics record, ``artifacts.onnx`` and the trackers' reading, for real.

``docs/STABILITY.md`` listed the three as not exercised: the contract corpus trains
detection on torchvision, whose record leaves half of the detection names ``null``
and which cannot export to ONNX. Here:

* Ultralytics trains one epoch of ``yolo11n`` from its architecture file (no
  checkpoint, so no download) on the CPU, and the record is checked against the
  ``results.csv`` Ultralytics itself writes;
* that run is exported to ONNX and tested on a folder through the handlers of the
  routes, and what each reader makes of ``artifacts.onnx`` is checked;
* the records the writers left, one per task, go through the MLflow, W&B and Comet
  trackers. Their SDKs are optional and not installed by the suite, so the client on
  the other side is the in-memory stand-in of ``tests/fake_*.py``: this shows what the
  trackers read and send, not that a real server takes it.

The Ultralytics part runs with VisionForge's offline socket guard on (ADR-189).
"""

from __future__ import annotations

import csv
import json
import math
import pickletools
import shutil
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
import torch
from ultralytics import YOLO

from visionforge.core import (
    dvc_export,
    experiment_bundle,
    github_export,
    hub_export,
    reproduce,
    zenodo_export,
)
from visionforge.core.checkpoint_paths import reduce_checkpoint_paths
from visionforge.core.comet_tracking import CometTarget, CometTracker
from visionforge.core.mlflow_tracking import MlflowTracker
from visionforge.core.public_run_record import without_local_paths
from visionforge.core.run_trackers import export_run_record
from visionforge.core.wandb_tracking import WandbTarget, WandbTracker
from visionforge.gui.api import evaluation_routes, model_card, run_history, runs_routes
from visionforge.gui.api.schemas import ExportOnnxRequest, RunTestRequest
from visionforge.utils import selftest_data
from visionforge.utils.third_party_privacy import (
    install_socket_guard,
    remove_socket_guard,
)

from ..fake_comet import install_fake_comet
from ..fake_mlflow import install_fake_mlflow
from ..fake_wandb import install_fake_wandb
from .run_json_corpus import Corpus, _payload, _train_builtin
from .run_json_spec import (
    ARTIFACTS_REQUIRED,
    FIELDS,
    HISTORY_REQUIRED,
    METRICS_REQUIRED,
    RUN_LABELS,
)

Record = dict[str, Any]

IMAGE_SIZE = 64
# Enough images for an interval (``core/metric_ci`` asks for 20).
N_TEST = 20
# run.json history name -> the column of Ultralytics' own ``results.csv``.
RESULTS_CSV = {
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "box_loss": "val/box_loss",
    "train_box_loss": "train/box_loss",
    "train_cls_loss": "train/cls_loss",
    "train_dfl_loss": "train/dfl_loss",
    "val_box_loss": "val/box_loss",
    "val_cls_loss": "val/cls_loss",
    "val_dfl_loss": "val/dfl_loss",
}
TEST_ENTRY = {
    "test_id": str,
    "label": str,
    "base_dir": str,
    "timestamp": str,
    "metrics": dict,
    "artifacts": dict,
}


def _read(run_dir: Path) -> Record:
    loaded: Record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return loaded


def _without_onnx(record: Record) -> Record:
    artifacts = {k: v for k, v in record["artifacts"].items() if k != "onnx"}
    return {**record, "artifacts": artifacts}


def _weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    model = YOLO(str(checkpoint)).model
    assert isinstance(model, torch.nn.Module)
    weights: dict[str, torch.Tensor] = model.state_dict()
    return weights


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    """Refuse every connection that would leave this computer."""
    install_socket_guard()
    try:
        yield
    finally:
        remove_socket_guard()


@pytest.fixture(scope="module")
def trained(offline: None, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One epoch of ``yolo11n`` from scratch; nothing here writes in this folder."""
    root = tmp_path_factory.mktemp("yolo_record")
    base = selftest_data.build_detection_dataset(root / "data", size=IMAGE_SIZE)
    payload = _payload("detection", base, root / "work")
    payload["model"] = {
        "backend": "ultralytics",
        "name": "yolo11n",
        "num_classes": 1,
        "pretrained": False,
    }
    payload["data"]["image_size"] = IMAGE_SIZE
    elsewhere = root / "cwd"
    elsewhere.mkdir()
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "-1")
        env.chdir(elsewhere)
        run_dir = _train_builtin("detection", root, payload)
    # Neither a downloaded checkpoint nor a `runs/` folder (ADR-079).
    assert list(elsewhere.iterdir()) == []
    return run_dir


@pytest.fixture
def yolo_run(trained: Path, tmp_path: Path) -> Path:
    """The trained run as a folder of its own: only the paths in run.json change."""
    run_dir = tmp_path / "models" / "yolo" / trained.name
    shutil.copytree(trained, run_dir)

    def moved(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: moved(item) for key, item in value.items()}
        if isinstance(value, list):
            return [moved(item) for item in value]
        if isinstance(value, str) and value.startswith(str(trained)):
            return str(run_dir) + value[len(str(trained)) :]
        return value

    (run_dir / "run.json").write_text(
        json.dumps(moved(_read(trained))), encoding="utf-8"
    )
    return run_dir


# ------------------------------------------------------------ the Ultralytics record


class TestUltralyticsRecord:
    """The default detection backend writes the record the inventory declares."""

    def test_it_carries_the_declared_fields_and_no_other(self, trained: Path) -> None:
        record = _read(trained)
        assert record["config"]["model"]["backend"] == "ultralytics"
        assert set(record) <= set(FIELDS)
        for name, spec in FIELDS.items():
            if "detection" in spec.in_runs:
                assert name in record, name
        for name, value in record.items():
            assert isinstance(value, FIELDS[name].types), name
        assert record["status"] == "completed"
        assert record["stopped"] is False
        assert record["device_used"] == "cpu"
        assert record["tests"] == []

    def test_every_metric_and_history_name_is_a_number(self, trained: Path) -> None:
        """torchvision leaves half of them ``null``; Ultralytics measures them all."""
        record = _read(trained)
        (row,) = record["history"]
        assert set(HISTORY_REQUIRED["detection"]) <= set(row)
        assert set(row) == {"epoch", *RESULTS_CSV}
        assert set(METRICS_REQUIRED["detection"]) <= set(record["metrics"])
        for name in RESULTS_CSV:
            assert type(row[name]) is float, name
            assert math.isfinite(row[name]), name
        for name in ("map50_95", "map50", "precision", "recall"):
            assert type(record["metrics"][name]) is float, name
            assert record["metrics"][name] == row[name], name
        assert record["metrics"]["best_epoch"] == 1
        # The re-measure of best.pt after the loop is not an epoch (ADR-097).
        assert record["metrics"]["total_epochs"] == 1

    def test_torchvision_declares_the_names_it_does_not_measure_as_null(
        self, run_json_corpus: Corpus
    ) -> None:
        """Why a reader must take ``null`` in a detection name of either backend."""
        record = run_json_corpus.record("detection")
        assert record["config"]["model"]["backend"] == "torchvision"
        assert record["metrics"]["map50_95"] is None
        (row,) = record["history"]
        assert set(row) == {"epoch", *RESULTS_CSV}
        assert row["map50_95"] is None

    def test_the_history_is_what_ultralytics_logged(self, trained: Path) -> None:
        with (trained / "results.csv").open(encoding="utf-8", newline="") as f:
            (logged,) = list(csv.DictReader(f))
        columns = {key.strip(): float(value) for key, value in logged.items()}
        (row,) = _read(trained)["history"]
        assert row["epoch"] == columns["epoch"]
        for name, column in RESULTS_CSV.items():
            assert row[name] == pytest.approx(columns[column], abs=1e-4), name
        # A model that trained: none of its losses is the zero of a missing value.
        assert all(row[name] > 0 for name in RESULTS_CSV if name.endswith("loss"))

    def test_the_artifacts_are_files_of_the_run(self, trained: Path) -> None:
        artifacts = _read(trained)["artifacts"]
        assert set(artifacts) == set(ARTIFACTS_REQUIRED)
        assert Path(artifacts["model"]) == trained / "weights" / "best.pt"
        assert Path(artifacts["model"]).is_file()
        assert artifacts["report"] is None
        assert artifacts["graphics"], "Ultralytics drew nothing"
        for graphic in artifacts["graphics"]:
            assert Path(graphic).is_file(), graphic
            assert Path(graphic).parent == trained

    def test_the_history_the_run_page_and_the_model_card_read_it(
        self, trained: Path
    ) -> None:
        record = _read(trained)
        summary = run_history.parse_run_summary(trained, record)
        assert summary.status == "completed"
        assert summary.model_arch == "yolo11n"
        assert summary.final_metrics == {
            name: record["metrics"][name] for name in ("map50", "map50_95")
        }
        detail = runs_routes._build_run_detail(trained, record, None)
        assert detail.artifacts == record["artifacts"]
        assert len(detail.history) == 1
        card = model_card.render_run_markdown(trained, record)
        assert "yolo11n" in card
        assert record["artifacts"]["model"] in card

    def test_the_bundle_and_the_exporters_package_it(
        self, trained: Path, tmp_path: Path
    ) -> None:
        bundle = tmp_path / "yolo.zip"
        experiment_bundle.export_experiment_bundle(trained, bundle)
        members = experiment_bundle.verify_experiment_bundle(bundle)["files"]
        assert {"run.json", "weights/best.pt"} <= set(members)
        plan = reproduce.plan_reproduction(bundle)
        assert plan.kind == "single"
        assert github_export.preview_run(trained)["files"]
        assert "weights/model.pt" in hub_export.preview_run(trained)["files"]
        assert "run.json" in zenodo_export.preview_run(trained)["files"]
        metrics = json.loads(dvc_export._dvc_files(_read(trained))["metrics.json"])
        assert "map50_95" in metrics

    def test_the_hub_checkpoint_names_no_folder_and_still_loads(
        self, trained: Path, tmp_path: Path
    ) -> None:
        """What Ultralytics itself pickles, so a field it adds shows up here."""
        saved = Path(_read(trained)["artifacts"]["model"])
        shared = tmp_path / "model.pt"
        shutil.copy(saved, shared)
        reduce_checkpoint_paths(shared)

        before = torch.load(saved, map_location="cpu", weights_only=False)
        after = torch.load(shared, map_location="cpu", weights_only=False)
        assert before["train_args"]["project"] != after["train_args"]["project"]
        with zipfile.ZipFile(shared) as archive:
            pickled = next(n for n in archive.namelist() if n.endswith("data.pkl"))
            texts = [
                argument
                for _, argument, _ in pickletools.genops(archive.read(pickled))
                if isinstance(argument, str)
            ]
        assert len(texts) > 100
        assert [text for text in texts if without_local_paths(text) != text] == []
        weights, loaded = _weights(saved), _weights(shared)
        assert weights.keys() == loaded.keys()
        assert all(torch.equal(weights[name], loaded[name]) for name in weights)

    def test_a_test_of_the_saved_model_is_appended(
        self, yolo_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both mAPs, unlike torchvision, and no interval whatever the test size."""
        elsewhere = tmp_path / "cwd"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        folder = selftest_data.build_detection_dataset(
            tmp_path / "held_out", size=IMAGE_SIZE, per_split=N_TEST
        )
        before = _read(yolo_run)

        evaluation_routes._execute_run_test(
            yolo_run, RunTestRequest(data_dir=str(folder), label="held out")
        )

        after = _read(yolo_run)
        (entry,) = after["tests"]
        assert set(entry) == set(TEST_ENTRY)
        for key, kind in TEST_ENTRY.items():
            assert isinstance(entry[key], kind), key
        assert set(entry["metrics"]) == {"map50", "map50_95"}
        for name, value in entry["metrics"].items():
            assert type(value) is float, name
            assert 0.0 <= value <= 1.0, name
        assert entry["artifacts"] == {}
        assert {k: v for k, v in after.items() if k != "tests"} == {
            k: v for k, v in before.items() if k != "tests"
        }
        assert "held out" in model_card.render_run_markdown(yolo_run, after)
        # What Ultralytics draws stays in the run's folder.
        assert (yolo_run / "tests" / "val").is_dir()
        assert list(elsewhere.iterdir()) == []


# ------------------------------------------------------------------- artifacts.onnx


def _export(run_dir: Path, output: Path | None = None) -> Any:
    request = ExportOnnxRequest(
        output_onnx=None if output is None else str(output), benchmark=False
    )
    return evaluation_routes._execute_onnx_export(run_dir, request)


class TestOnnxArtifact:
    """``artifacts.onnx``: written by the export of an Ultralytics run only."""

    def test_the_export_records_the_file_and_changes_nothing_else(
        self, yolo_run: Path
    ) -> None:
        before = _read(yolo_run)
        assert "onnx" not in before["artifacts"]

        response = _export(yolo_run)

        after = _read(yolo_run)
        recorded = after["artifacts"]["onnx"]
        assert type(recorded) is str
        assert Path(recorded) == (yolo_run / "weights" / "best.onnx").resolve()
        assert response.output_onnx == recorded
        assert response.file_size_bytes == Path(recorded).stat().st_size
        assert _without_onnx(after) == before

    def test_the_recorded_file_is_a_model_that_runs(self, yolo_run: Path) -> None:
        _export(yolo_run)
        session = ort.InferenceSession(
            _read(yolo_run)["artifacts"]["onnx"], providers=["CPUExecutionProvider"]
        )
        (declared,) = session.get_inputs()
        image = np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        (boxes,) = session.run(None, {declared.name: image})
        # Four box coordinates and the score of the only class.
        assert np.asarray(boxes).shape[:2] == (1, 5)

    def test_a_chosen_path_is_the_one_recorded(self, yolo_run: Path) -> None:
        chosen = yolo_run / "exported" / "detector.onnx"
        _export(yolo_run, chosen)
        assert Path(_read(yolo_run)["artifacts"]["onnx"]) == chosen.resolve()
        assert chosen.is_file()
        assert not (yolo_run / "weights" / "best.onnx").exists()

        # A later export takes the place of the earlier one: one path, not a list.
        _export(yolo_run)
        assert (
            Path(_read(yolo_run)["artifacts"]["onnx"])
            == (yolo_run / "weights" / "best.onnx").resolve()
        )

    def test_the_run_page_gets_the_path_and_the_model_card_ignores_it(
        self, yolo_run: Path
    ) -> None:
        _export(yolo_run)
        record = _read(yolo_run)
        assert run_history.parse_run_summary(yolo_run, record).status == "completed"
        detail = runs_routes._build_run_detail(yolo_run, record, None)
        assert detail.artifacts["onnx"] == record["artifacts"]["onnx"]
        assert model_card.render_run_markdown(
            yolo_run, record
        ) == model_card.render_run_markdown(yolo_run, _without_onnx(record))

    def test_the_bundle_leaves_the_file_out_and_says_so(
        self, yolo_run: Path, tmp_path: Path
    ) -> None:
        _export(yolo_run)
        bundle = tmp_path / "yolo.zip"
        experiment_bundle.export_experiment_bundle(yolo_run, bundle)
        manifest = experiment_bundle.verify_experiment_bundle(bundle)
        assert not [name for name in manifest["files"] if name.endswith(".onnx")]
        assert {
            "artifact": "unsupported",
            "reason": "unsupported artifact category or value",
        } in manifest["notes"]
        assert reproduce.plan_reproduction(bundle).kind == "single"

        # On the other machine the field is there and empty: no path to a file
        # that did not travel.
        imported = experiment_bundle.import_experiment_bundle(
            bundle, tmp_path / "imported"
        )
        artifacts = _read(imported)["artifacts"]
        assert artifacts["onnx"] is None
        assert Path(artifacts["model"]).is_file()

    def test_the_public_packages_do_not_carry_it(self, yolo_run: Path) -> None:
        _export(yolo_run)
        for package in (github_export, hub_export, zenodo_export):
            assert ".onnx" not in json.dumps(package.preview_run(yolo_run)), package

    @pytest.mark.parametrize(
        "task", ["classification", "regression", "segmentation", "anomaly"]
    )
    def test_the_export_of_another_task_leaves_no_field(
        self, run_json_corpus: Corpus, tmp_path: Path, task: str
    ) -> None:
        run_dir = tmp_path / task / "20261222_000000_000000"
        shutil.copytree(run_json_corpus.runs[task], run_dir)
        before = (run_dir / "run.json").read_bytes()
        response = _export(run_dir, run_dir / "model.onnx")
        assert Path(response.output_onnx).is_file()
        assert (run_dir / "run.json").read_bytes() == before

    def test_a_torchvision_detector_is_refused_and_its_record_kept(
        self, run_json_corpus: Corpus, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "detection" / "20261222_000000_000000"
        shutil.copytree(run_json_corpus.runs["detection"], run_dir)
        before = (run_dir / "run.json").read_bytes()
        with pytest.raises(ValueError, match="torchvision"):
            _export(run_dir)
        assert (run_dir / "run.json").read_bytes() == before


# --------------------------------------------------------------------- the trackers

# run.json history names that reach a tracker under its chart key (ADR-170).
CHART_KEYS = {
    "train_loss": "loss/train",
    "val_loss": "loss/val",
    "train_accuracy": "accuracy/train",
    "val_accuracy": "accuracy/val",
}


@dataclass
class Sent:
    """What one tracker was given for a run."""

    parameters: dict[str, Any]
    epochs: dict[int, dict[str, float]]
    final: dict[str, Any] | None
    status: str
    sidecar: str


def _to_mlflow(run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sent:
    client = install_fake_mlflow(monkeypatch)
    export_run_record([partial(MlflowTracker, tmp_path / "mlflow", "ana")], run_dir)
    (run,) = client.runs.values()
    epochs: dict[int, dict[str, float]] = {}
    for key, values in run.metrics.items():
        for metric in values:
            epochs.setdefault(metric.step, {})[key] = metric.value
    # The final metrics go inside the record, attached to the local store.
    assert run.artifacts == ["run.json"]
    parameters = {key: json.loads(value) for key, value in run.params.items()}
    return Sent(parameters, epochs, None, run.status, "tracking.json")


def _to_wandb(run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sent:
    sdk, _api = install_fake_wandb(monkeypatch)
    target = WandbTarget("lab", token="example-wandb-key")
    export_run_record(
        [partial(WandbTracker, tmp_path / "wandb", "ana", target=target)], run_dir
    )
    (run,) = sdk.runs.values()
    status = "FINISHED" if run.exit_codes == [0] else f"exit {run.exit_codes}"
    return Sent(sdk.inits[0]["config"], run.history, run.summary, status, "wandb.json")


def _to_comet(run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sent:
    sdk = install_fake_comet(monkeypatch)
    target = CometTarget("lab", token="example-comet-key")
    export_run_record([partial(CometTracker, "ana", target=target)], run_dir)
    (experiment,) = sdk.experiments.values()
    epochs = {step: values for values, step in experiment.metrics if step is not None}
    (final,) = [values for values, step in experiment.metrics if step is None]
    return Sent(
        experiment.parameters,
        epochs,
        final,
        experiment.others["visionforge_status"],
        "comet.json",
    )


TRACKERS = {"mlflow": _to_mlflow, "wandb": _to_wandb, "comet": _to_comet}


def _numbers(row: dict[str, Any]) -> dict[str, float]:
    return {name: value for name, value in row.items() if value is not None}


@pytest.mark.parametrize("tracker", sorted(TRACKERS))
@pytest.mark.parametrize("label", [*RUN_LABELS, "ultralytics"])
def test_a_tracker_sends_what_the_record_says(
    run_json_corpus: Corpus,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    tracker: str,
) -> None:
    source: Path = (
        request.getfixturevalue("trained")
        if label == "ultralytics"
        else run_json_corpus.runs[label]
    )
    run_dir = tmp_path / "models" / label / source.name
    shutil.copytree(source, run_dir)
    before = (run_dir / "run.json").read_bytes()
    record = _read(run_dir)

    sent = TRACKERS[tracker](run_dir, tmp_path, monkeypatch)

    assert sent.status == "FINISHED"
    assert json.loads((run_dir / sent.sidecar).read_text("utf-8"))["state"] == (
        "finished"
    )
    assert sent.epochs == {
        row["epoch"]: {
            CHART_KEYS.get(name, name): value
            for name, value in _numbers(row).items()
            if name != "epoch"
        }
        for row in record["history"]
    }
    if sent.final is not None:
        assert sent.final == _numbers(record["metrics"])
    training = record["config"]["training"]
    assert sent.parameters["training.epochs"] == training["epochs"]
    assert sent.parameters["training.seed"] == training["seed"]
    # No folder of this computer goes with the parameters (ADR-172).
    root = run_json_corpus.root.parent
    assert not [v for v in sent.parameters.values() if str(root) in str(v)]
    # Sending is reading: the record is as the trainer left it.
    assert (run_dir / "run.json").read_bytes() == before
