from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from PIL import Image
from torch import nn
from torchvision.models import WeightsEnum

from visionforge.core import detection_trainer as dt_mod
from visionforge.core import materialized_dataset
from visionforge.core.cancellation import CancellationToken
from visionforge.core.detection_trainer import (
    DetectionTrainer,
    _is_worker_spawn_crash,
)
from visionforge.core.resume import RESUME_FILENAME, ResumeStateError
from visionforge.core.training_loop import NonFiniteMetricError
from visionforge.models.detection_factory import build_torchvision_detector
from visionforge.utils.config import PreprocessingConfig
from visionforge.utils.detection_config import DetectionConfig
from visionforge.utils.messages import Lang, using_lang


def _layout(base: Path) -> None:
    for split in ("train", "val"):
        (base / "images" / split).mkdir(parents=True, exist_ok=True)


def _config(tmp_path: Path, model: dict | None = None) -> DetectionConfig:
    base = tmp_path / "ds"
    _layout(base)
    return DetectionConfig.model_validate(
        {
            "name": "det",
            "model": model or {"name": "yolo11n", "num_classes": 2},
            "data": {"base_dir": str(base), "image_size": 640},
            "training": {
                "epochs": 2,
                "batch_size": 8,
                "learning_rate": 0.01,
                "patience": 5,
                "seed": 0,
                "workers": 0,
            },
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }
    )


class _FakeUTrainer:
    def __init__(self, epoch: int, epochs: int) -> None:
        self.epoch = epoch
        self.epochs = epochs
        self.metrics = {
            "metrics/mAP50(B)": 0.5 + 0.1 * epoch,
            "metrics/mAP50-95(B)": 0.3 + 0.1 * epoch,
            "metrics/precision(B)": 0.6 + 0.05 * epoch,
            "metrics/recall(B)": 0.4 + 0.05 * epoch,
            "val/box_loss": 1.0 - 0.1 * epoch,
            "val/cls_loss": 0.8 - 0.1 * epoch,
            "val/dfl_loss": 0.6 - 0.05 * epoch,
        }
        # Ultralytics keeps the training losses out of ``metrics`` (that dict
        # only carries what the validator returned); they live in ``tloss`` and
        # are labelled through ``label_loss_items``.
        self.tloss = [1.2 - 0.1 * epoch, 0.9 - 0.1 * epoch, 0.7 - 0.05 * epoch]

    def label_loss_items(
        self, loss_items: list[float] | None = None, prefix: str = "train"
    ) -> dict[str, float]:
        keys = [f"{prefix}/{n}" for n in ("box_loss", "cls_loss", "dfl_loss")]
        return dict(
            zip(keys, [round(float(x), 5) for x in loss_items or []], strict=True)
        )


def _make_fake_yolo(record: dict[str, Any]) -> type:
    class _FakeYOLO:
        def __init__(self, weights: str) -> None:
            record["weights"] = weights
            self._callbacks: dict[str, list] = {}

        def add_callback(self, event: str, fn: Any) -> None:
            self._callbacks.setdefault(event, []).append(fn)

        def train(self, **kwargs: Any) -> object:
            record["train_kwargs"] = kwargs
            run_dir = Path(kwargs["project"]) / kwargs["name"]
            (run_dir / "weights").mkdir(parents=True, exist_ok=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"fake")
            epochs = int(kwargs["epochs"])
            for e in range(epochs):
                ft = _FakeUTrainer(e, epochs)
                for fn in self._callbacks.get("on_fit_epoch_end", []):
                    fn(ft)
                if getattr(ft, "stop", False):
                    break
            # `final_eval` fires the same callback once more, at epoch + 1, to
            # log the metrics of best.pt. Real Ultralytics does this; the fake
            # has to, or the tests cannot see the phantom epoch it caused.
            final = _FakeUTrainer(epochs, epochs)
            # Better numbers than any real epoch, which is what made the phantom
            # steal `best_epoch` instead of merely padding the history.
            final.metrics = {k: v + 1.0 for k, v in final.metrics.items()}
            for fn in self._callbacks.get("on_fit_epoch_end", []):
                fn(final)
            return object()

    return _FakeYOLO


# ── backend guards ────────────────────────────────────────────────────────────


class TestWorkerSpawnCrashDetection:
    """WinError 1455 (page file too small for N workers to reload torch's
    CUDA DLLs) surfaces under several disguises — all must be recognized so
    the trainer can raise an actionable message instead of the raw crash."""

    @pytest.mark.parametrize(
        "message",
        [
            "[WinError 1455] O arquivo de paginação é muito pequeno",
            'Error loading "...\\torch\\lib\\shm.dll" or one of its dependencies.',
            "The paging file is too small for this operation to complete.",
            "DataLoader worker (pid 1234) exited unexpectedly",
            "Ran out of input",
        ],
    )
    def test_recognizes_page_file_exhaustion_disguises(self, message: str) -> None:
        assert _is_worker_spawn_crash(message)

    def test_unrelated_errors_pass_through(self) -> None:
        assert not _is_worker_spawn_crash("CUDA out of memory")
        assert not _is_worker_spawn_crash("dataset.yaml not found")


class TestBackendGuards:
    def test_missing_ultralytics_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", None)
        trainer = DetectionTrainer(_config(tmp_path))
        with pytest.raises(RuntimeError, match="force-reinstall"):
            trainer.fit()


# ── ultralytics path (mocked) ─────────────────────────────────────────────────


class TestUltralyticsPath:
    def test_passes_translated_args_to_yolo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        DetectionTrainer(_config(tmp_path)).fit()

        kw = record["train_kwargs"]
        assert kw["epochs"] == 2
        assert kw["imgsz"] == 640
        assert kw["lr0"] == 0.01
        assert kw["batch"] == 8
        assert kw["device"] == "cpu"
        assert kw["data"].endswith("data.yaml")
        assert record["weights"] == "yolo11n.pt"

    def test_passes_extended_hyperparameters_to_yolo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Optimizer, schedule, loss-gain, and augmentation knobs all reach train()."""
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        cfg = _config(tmp_path)
        # default values flow through unchanged (behaviour-preserving)
        DetectionTrainer(cfg).fit()

        kw = record["train_kwargs"]
        # optimizer
        assert kw["optimizer"] == "auto"
        assert kw["momentum"] == pytest.approx(0.937)
        assert kw["weight_decay"] == pytest.approx(0.0005)
        # schedule
        assert kw["lrf"] == pytest.approx(0.01)
        assert kw["cos_lr"] is False
        assert kw["warmup_epochs"] == pytest.approx(3.0)
        # loss gains
        assert kw["box"] == pytest.approx(7.5)
        assert kw["cls"] == pytest.approx(0.5)
        assert kw["dfl"] == pytest.approx(1.5)
        # regularization / mechanics
        assert kw["close_mosaic"] == 10
        assert kw["amp"] is True
        assert kw["single_cls"] is False
        # augmentation
        assert kw["fliplr"] == pytest.approx(0.5)
        assert kw["mosaic"] == pytest.approx(1.0)
        assert kw["hsv_h"] == pytest.approx(0.015)
        assert kw["auto_augment"] == "randaugment"

    def test_custom_hyperparameters_are_forwarded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        cfg = _config(tmp_path)
        cfg = cfg.model_copy(
            update={
                "training": cfg.training.model_copy(
                    update={"optimizer": "AdamW", "cos_lr": True, "box": 9.0}
                )
            }
        )
        DetectionTrainer(cfg).fit()
        kw = record["train_kwargs"]
        assert kw["optimizer"] == "AdamW"
        assert kw["cos_lr"] is True
        assert kw["box"] == pytest.approx(9.0)

    def test_streams_progress_events(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        events: list[dict[str, Any]] = []
        DetectionTrainer(_config(tmp_path)).fit(progress_callback=events.append)

        kinds = [e["event"] for e in events]
        assert kinds == ["start", "epoch_end", "epoch_end", "end"]
        epoch_events = [e for e in events if e["event"] == "epoch_end"]
        assert all("map50_95" in e for e in epoch_events)
        assert epoch_events[-1]["epoch"] == 2

    def test_streams_extended_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Precision/recall + train & val loss components reach the SSE event."""
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        events: list[dict[str, Any]] = []
        DetectionTrainer(_config(tmp_path)).fit(progress_callback=events.append)

        last = [e for e in events if e["event"] == "epoch_end"][-1]
        for key in (
            "precision",
            "recall",
            "train_box_loss",
            "train_cls_loss",
            "train_dfl_loss",
            "val_box_loss",
            "val_cls_loss",
            "val_dfl_loss",
        ):
            assert last[key] is not None, key

    def test_train_losses_come_from_tloss_not_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ultralytics keeps train losses in ``trainer.tloss``; ``metrics`` only
        holds the validation ones, so ``train_loss`` must not be the val loss."""
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        events: list[dict[str, Any]] = []
        DetectionTrainer(_config(tmp_path)).fit(progress_callback=events.append)

        last = [e for e in events if e["event"] == "epoch_end"][-1]  # epoch index 1
        assert last["train_box_loss"] == pytest.approx(1.1)
        assert last["train_cls_loss"] == pytest.approx(0.8)
        assert last["train_dfl_loss"] == pytest.approx(0.65)
        assert last["train_loss"] == pytest.approx(1.1)
        assert last["val_loss"] == pytest.approx(0.9)

    def test_run_json_history_carries_extended_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        result = DetectionTrainer(_config(tmp_path)).fit()

        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["metrics"]["precision"] is not None
        assert run_json["metrics"]["recall"] is not None
        last_epoch = run_json["history"][-1]
        assert last_epoch["train_box_loss"] is not None
        assert last_epoch["val_cls_loss"] is not None

    def test_writes_compatible_run_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        result = DetectionTrainer(_config(tmp_path)).fit()

        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["status"] == "completed"
        assert run_json["metrics"]["map50_95"] == pytest.approx(0.4)
        assert len(run_json["history"]) == 2
        assert run_json["artifacts"]["model"].endswith("best.pt")
        assert run_json["device_used"] == "cpu"
        assert "torch" in run_json["environment"]

    def test_best_epoch_selected_by_map(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        result = DetectionTrainer(_config(tmp_path)).fit()
        assert result.best_epoch == 2
        assert result.best_map50_95 == pytest.approx(0.4)

    # ── weight resolution ─────────────────────────────────────────────────────────

    def test_a_tie_in_map_goes_to_the_epoch_best_pt_holds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ultralytics rewrites best.pt on an equal fitness, so the last tie wins."""
        scores = [0.3, 0.995, 0.7, 0.995]

        class _TyingYOLO:
            def __init__(self, weights: str) -> None:
                self.callbacks: list[Any] = []

            def add_callback(self, event: str, fn: Any) -> None:
                if event == "on_fit_epoch_end":
                    self.callbacks.append(fn)

            def train(self, **kwargs: Any) -> None:
                weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
                weights.mkdir(parents=True)
                for epoch, score in enumerate(scores):
                    # BaseTrainer.save_model: if self.best_fitness == self.fitness
                    if score == max(scores[: epoch + 1]):
                        torch.save({"epoch": epoch}, weights / "best.pt")
                    trainer = _FakeUTrainer(epoch, len(scores))
                    trainer.metrics["metrics/mAP50-95(B)"] = score
                    for fn in self.callbacks:
                        fn(trainer)

        monkeypatch.setattr(dt_mod, "YOLO", _TyingYOLO)
        cfg = _config(tmp_path)
        cfg.training.epochs = len(scores)

        result = DetectionTrainer(cfg).fit()

        assert result.best_epoch == torch.load(result.model_path)["epoch"] + 1 == 4
        metrics = json.loads((result.run_dir / "run.json").read_text("utf-8"))[
            "metrics"
        ]
        assert metrics["precision"] == result.history[3].precision


class _FakeDetector(nn.Module):
    """Minimal stand-in: returns a real loss dict in train mode so the loop runs."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(1, 1)

    def forward(self, images: Any, targets: Any = None) -> Any:
        if self.training:
            loss = self.lin(torch.zeros(1, 1)).sum()
            return {"loss_box_reg": loss}
        return [
            {
                "boxes": torch.zeros((0, 4)),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "scores": torch.zeros((0,)),
            }
            for _ in images
        ]


def _tv_config(tmp_path: Path) -> DetectionConfig:
    base = tmp_path / "ds"
    for split in ("train", "val"):
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (100, 100, 100)).save(img_dir / "a.jpg")
        (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    return DetectionConfig.model_validate(
        {
            "name": "det_tv",
            "model": {
                "backend": "torchvision",
                "name": "fasterrcnn_resnet50_fpn",
                "num_classes": 2,
                "pretrained": False,
            },
            "data": {"base_dir": str(base), "image_size": 320},
            "training": {
                "epochs": 2,
                "batch_size": 1,
                "learning_rate": 0.005,
                "workers": 0,
            },
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }
    )


class TestTorchvisionPath:
    def test_requires_base_dir(self, tmp_path: Path) -> None:
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text("train: t\nval: v\nnames: [a]\n", encoding="utf-8")
        cfg = DetectionConfig.model_validate(
            {
                "name": "det_tv",
                "model": {"backend": "torchvision", "name": "ssd300_vgg16"},
                "data": {"data_yaml": str(data_yaml)},
                "training": {"epochs": 1, "batch_size": 1, "learning_rate": 0.01},
                "output": {"models_dir": str(tmp_path / "models")},
            }
        )
        trainer = DetectionTrainer(cfg)
        with pytest.raises(ValueError, match="base_dir"):
            trainer.fit()

    def test_a_slow_epoch_streams_its_batches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        monkeypatch.setattr(dt_mod.training_loop, "BATCH_PROGRESS_INTERVAL_S", 0.0)
        cfg = _tv_config(tmp_path)
        # A second training image: a middle batch besides the last one.
        train_images = tmp_path / "ds" / "images" / "train"
        Image.new("RGB", (32, 32), (90, 90, 90)).save(train_images / "b.jpg")
        (tmp_path / "ds" / "labels" / "train" / "b.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
        )
        events: list[dict[str, Any]] = []
        DetectionTrainer(cfg).fit(progress_callback=events.append)

        batches = [(e["epoch"], e["batch"]) for e in events if e["event"] == "batch"]
        assert batches == [(1, 1), (1, 2), (2, 1), (2, 2)]
        rates = [e["lr"] for e in events if e["event"] == "epoch_end"]
        assert rates == pytest.approx([0.005, 0.005])

    def test_trains_streams_and_writes_run_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        events: list[dict[str, Any]] = []
        result = DetectionTrainer(_tv_config(tmp_path)).fit(
            progress_callback=events.append
        )

        kinds = [e["event"] for e in events]
        # One training batch per epoch, always reported as its last (ADR-205).
        assert kinds == ["start", "batch", "epoch_end", "batch", "epoch_end", "end"]
        assert result.total_epochs == 2
        assert result.model_path.exists()  # best.pt saved

        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["status"] == "completed"
        assert run_json["metrics"]["box_loss"] is not None
        # mAP@50 is computed and recorded (0.0 here: the fake emits no boxes).
        assert run_json["metrics"]["map50"] is not None
        assert run_json["device_used"] == "cpu"
        assert len(run_json["history"]) == 2
        assert all(e.get("map50") is not None for e in run_json["history"])

    def test_trains_and_validates_on_the_filtered_images(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The copy of ADR-084 was made and then ignored by this backend."""
        seen: dict[bool, list[torch.Tensor]] = {True: [], False: []}

        class Recorder(_FakeDetector):
            def forward(self, images: Any, targets: Any = None) -> Any:
                seen[self.training] += [image.clone() for image in images]
                return super().forward(images, targets)

        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: Recorder()
        )
        cfg = _tv_config(tmp_path)
        for split in ("train", "val"):
            image = tmp_path / "ds" / "images" / split / "a.jpg"
            Image.new("RGB", (32, 32), (200, 30, 30)).save(image)
        steps = PreprocessingConfig.model_validate({"steps": [{"kind": "grayscale"}]})
        cfg = cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"preprocessing": steps})}
        )

        DetectionTrainer(cfg).fit()

        assert seen[True] and seen[False]
        for seen_image in seen[True] + seen[False]:
            assert torch.equal(
                seen_image[0], seen_image[1]
            )  # grey: the channels are equal
        assert list((tmp_path / "models" / "_filtered").iterdir()) == []

    def test_writes_results_plot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """torchvision has no Ultralytics results.png, so the trainer renders one."""
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        result = DetectionTrainer(_tv_config(tmp_path)).fit()

        assert (result.run_dir / "results.png").exists()
        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        graphics = run_json["artifacts"]["graphics"]
        assert any(g.endswith("results.png") for g in graphics)


class TestFiltersNeedTheDatasetFolder:
    """Filters run on a copy of data.base_dir, never on the current folder (ADR-084)."""

    @staticmethod
    def _dataset(tmp_path: Path) -> Path:
        """A YOLO dataset described by its own data.yaml."""
        ds = tmp_path / "ds"
        for split in ("train", "val"):
            image = ds / "images" / split / "a.jpg"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (32, 32), (200, 30, 30)).save(image)
            label = ds / "labels" / split / "a.txt"
            label.parent.mkdir(parents=True)
            label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        (ds / "data.yaml").write_text(
            f"path: {ds.as_posix()}\ntrain: images/train\nval: images/val\n"
            "names: [a]\n",
            encoding="utf-8",
        )
        return ds

    @staticmethod
    def _raw(
        tmp_path: Path, data: dict[str, Any], backend: str = "ultralytics"
    ) -> dict[str, Any]:
        name = "yolo11n" if backend == "ultralytics" else "ssd300_vgg16"
        return {
            "name": "det",
            "model": {"backend": backend, "name": name, "num_classes": 1},
            "data": data,
            "training": {"epochs": 1, "batch_size": 1, "workers": 0},
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }

    @staticmethod
    def _with_filter(cfg: DetectionConfig) -> DetectionConfig:
        """The filter added past the validation, which refuses some of these."""
        steps = PreprocessingConfig.model_validate({"steps": [{"kind": "grayscale"}]})
        return cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"preprocessing": steps})}
        )

    @pytest.fixture
    def read(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        """Run from a folder with a private file; the folders read for a copy."""
        here = tmp_path / "here"
        here.mkdir()
        (here / "private.txt").write_text("secret", encoding="utf-8")
        monkeypatch.chdir(here)
        folders: list[Path] = []
        fingerprint = materialized_dataset.fingerprint_dataset

        def recorded(source: Path) -> Any:
            folders.append(source.resolve())
            return fingerprint(source)

        monkeypatch.setattr(materialized_dataset, "fingerprint_dataset", recorded)
        return folders

    @pytest.mark.parametrize("backend", ["ultralytics", "torchvision"])
    def test_a_data_yaml_with_filters_copies_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        read: list[Path],
        backend: str,
    ) -> None:
        ds = self._dataset(tmp_path)
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        raw = self._raw(tmp_path, {"data_yaml": str(ds / "data.yaml")}, backend)
        cfg = self._with_filter(DetectionConfig.model_validate(raw))

        error = ""
        try:
            DetectionTrainer(cfg).fit()
        except ValueError as exc:
            error = str(exc)

        assert read == []
        assert not (tmp_path / "models").exists()
        assert "data.preprocessing" in error
        assert "data.base_dir" in error

    def test_ultralytics_with_both_sources_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: list[Path]
    ) -> None:
        """It trains on the data.yaml, so a copy of base_dir would go unread."""
        ds = self._dataset(tmp_path)
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        raw = self._raw(
            tmp_path, {"data_yaml": str(ds / "data.yaml"), "base_dir": str(ds)}
        )
        cfg = self._with_filter(DetectionConfig.model_validate(raw))

        with pytest.raises(ValueError, match="data.preprocessing"):
            DetectionTrainer(cfg).fit()

        assert read == []

    @pytest.mark.parametrize("backend", ["ultralytics", "torchvision"])
    def test_an_empty_base_dir_does_not_copy_the_current_folder(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        read: list[Path],
        backend: str,
    ) -> None:
        """Pydantic reads "" as the current folder, which has no YOLO split."""
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        raw = self._raw(tmp_path, {"base_dir": ""}, backend)
        cfg = self._with_filter(DetectionConfig.model_validate(raw))

        with pytest.raises(ValueError, match="train"):
            DetectionTrainer(cfg).fit()

        assert read == []

    def test_a_data_yaml_without_filters_trains_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: list[Path]
    ) -> None:
        ds = self._dataset(tmp_path)
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        raw = self._raw(tmp_path, {"data_yaml": str(ds / "data.yaml")})

        DetectionTrainer(DetectionConfig.model_validate(raw)).fit()

        assert Path(record["train_kwargs"]["data"]) == ds / "data.yaml"
        assert read == []
        assert not (tmp_path / "models" / "_filtered").exists()

    def test_a_base_dir_with_filters_is_the_folder_copied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: list[Path]
    ) -> None:
        ds = self._dataset(tmp_path)
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        raw = self._raw(tmp_path, {"base_dir": str(ds)})
        cfg = self._with_filter(DetectionConfig.model_validate(raw))

        DetectionTrainer(cfg).fit()

        assert read == [ds.resolve()]


class TestFinalValidationIsNotAnEpoch:
    """Ultralytics logs best.pt's metrics through the same callback, at epochs+1."""

    def test_the_history_stops_at_the_configured_epochs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))

        result = DetectionTrainer(_config(tmp_path)).fit()

        assert [h.epoch for h in result.history] == [1, 2]
        assert result.total_epochs == 2

    def test_it_cannot_steal_best_epoch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It reports the best epoch's own numbers; crediting them to a step
        past the last epoch pointed the researcher at a run that never ran."""
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))

        result = DetectionTrainer(_config(tmp_path)).fit()

        assert result.best_epoch == 2

    def test_a_cancelled_run_does_not_gain_one_either(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Its phantom is within the configured count, so the epoch number alone
        cannot tell it apart -- only the loop having ended can."""
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        cfg = _config(tmp_path)
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update={"epochs": 3})}
        )
        token = CancellationToken()

        def stop_after_first(event: dict[str, Any]) -> None:
            if event.get("event") == "epoch_end" and event.get("epoch") == 1:
                token.cancel()

        result = DetectionTrainer(cfg).fit(
            progress_callback=stop_after_first, cancel_token=token
        )

        assert [h.epoch for h in result.history] == [1]
        assert result.total_epochs == 1
        assert result.stopped is True

    def test_an_early_stopped_run_does_not_gain_one_either(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The real loop, whose early stopping ends it within the configured count."""
        from ultralytics.engine.trainer import BaseTrainer

        scores = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
        measure = BaseTrainer.validate

        def worse_each_epoch(self: Any) -> tuple[dict[str, float], float]:
            metrics, _ = measure(self)
            score = scores[self.epoch]
            self.best_fitness = max(scores[: self.epoch + 1])
            return metrics | {"metrics/mAP50-95(B)": score}, score

        monkeypatch.setattr(BaseTrainer, "validate", worse_each_epoch)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        monkeypatch.chdir(tmp_path)
        cfg = _config(
            tmp_path, {"name": "yolo11n", "num_classes": 1, "pretrained": False}
        )
        cfg.data.image_size = 32
        cfg.training.epochs = 6
        cfg.training.batch_size = 4
        cfg.training.patience = 1
        for split in ("train", "val"):
            labels = tmp_path / "ds" / "labels" / split
            labels.mkdir(parents=True)
            for i in range(4):
                image = Image.new("RGB", (32, 32), (60 * i, 90, 120))
                image.save(tmp_path / "ds" / "images" / split / f"{i}.png")
                (labels / f"{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n")

        result = DetectionTrainer(cfg).fit()

        # Ultralytics' own log: a header and one row per epoch it trained.
        logged = (result.run_dir / "results.csv").read_text().splitlines()[1:]
        assert len(logged) == 2
        assert [h.epoch for h in result.history] == [1, 2]
        assert (result.best_epoch, result.stopped) == (1, False)

    def test_a_stop_in_the_last_epoch_does_not_cut_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ultralytics finished every epoch it was given: not cut (ADR-111)."""
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo({}))
        token = CancellationToken()

        def stop_in_the_last(event: dict[str, Any]) -> None:
            if event.get("event") == "epoch_end" and event.get("epoch") == 2:
                token.cancel()

        result = DetectionTrainer(_config(tmp_path)).fit(
            progress_callback=stop_in_the_last, cancel_token=token
        )

        assert result.total_epochs == 2
        assert result.stopped is False


class TestStoppedBeforeTheFirstEpoch:
    """A stop that lands during setup must not cost an epoch, or leave weights."""

    def test_ultralytics_is_never_entered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Ultralytics reads its stop flag only at an epoch's end; handing over a
        # stopped run would train one whole epoch nobody asked for.
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        token = CancellationToken()
        token.cancel()
        events: list[dict[str, Any]] = []

        result = DetectionTrainer(_config(tmp_path)).fit(
            progress_callback=events.append, cancel_token=token
        )

        assert "train_kwargs" not in record
        assert result.total_epochs == 0
        assert result.stopped is True
        assert [e["event"] for e in events] == ["start", "end"]
        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["metrics"]["total_epochs"] == 0
        assert run_json["metrics"]["map50"] is None

    def test_torchvision_saves_no_untrained_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        token = CancellationToken()
        token.cancel()

        result = DetectionTrainer(_tv_config(tmp_path)).fit(cancel_token=token)

        assert result.total_epochs == 0
        assert result.stopped is True
        # The old "epochs=0 guard" saved these weights as best.pt, and every
        # action on the run (test, export) then used a model nothing trained.
        assert not result.model_path.exists()
        run_json = json.loads((result.run_dir / "run.json").read_text("utf-8"))
        assert run_json["metrics"]["total_epochs"] == 0
        assert run_json["artifacts"]["model"] is None


class _NaNDetector(_FakeDetector):
    """A detector whose loss is NaN from the first forward pass."""

    def forward(self, images: Any, targets: Any = None) -> Any:
        out = super().forward(images, targets)
        if self.training:
            return {"loss_box_reg": out["loss_box_reg"] * float("nan")}
        return out


class TestTorchvisionNonFinite:
    def test_nan_loss_stops_in_epoch_one_and_marks_the_run_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A NaN loss used to train every epoch and finish as a completed run."""
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _NaNDetector()
        )
        trainer = DetectionTrainer(_tv_config(tmp_path))
        with pytest.raises(NonFiniteMetricError, match="non-finite") as caught:
            trainer.fit()
        assert "val_loss" in str(caught.value)
        assert caught.value.epoch == 1

        run_dir = next((tmp_path / "models" / "det_tv").iterdir())
        assert not (run_dir / "weights" / "best.pt").exists()
        data = json.loads((run_dir / "run.json").read_text("utf-8"))
        assert data["status"] == "failed"
        assert "non-finite" in data["error"]
        assert [w["code"] for w in data["warnings"]] == ["non_finite_metric"]


class TestUltralyticsResume:
    """Ultralytics keeps its own resume state; the trainer must use it, not ours."""

    @staticmethod
    def _fake_yolo_resuming(record: dict[str, Any]) -> type:
        """Fake that continues its epoch numbering the way `resume=True` does."""

        class _FakeYOLO:
            def __init__(self, weights: str) -> None:
                record["weights"] = weights

            def add_callback(self, event: str, fn: Any) -> None:
                record.setdefault("callbacks", []).append(fn)

            def train(self, **kwargs: Any) -> object:
                record["train_kwargs"] = kwargs
                run_dir = Path(kwargs["project"]) / kwargs["name"]
                (run_dir / "weights").mkdir(parents=True, exist_ok=True)
                (run_dir / "weights" / "best.pt").write_bytes(b"fake")
                (run_dir / "weights" / "last.pt").write_bytes(b"fake")
                first = int(record.get("resume_from", 0))
                for e in range(first, int(kwargs["epochs"])):
                    for fn in record.get("callbacks", []):
                        fn(_FakeUTrainer(e, int(kwargs["epochs"])))
                return object()

        return _FakeYOLO

    def test_continues_from_last_pt_in_the_same_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", self._fake_yolo_resuming(record))
        cfg = _config(tmp_path)
        first = DetectionTrainer(cfg).fit()

        # Second attempt: only the last epoch is missing.
        record["callbacks"] = []
        record["resume_from"] = 1
        second = DetectionTrainer(cfg).fit(resume_dir=first.run_dir)

        assert record["train_kwargs"]["resume"] is True
        assert record["weights"].endswith("last.pt")
        assert second.run_dir == first.run_dir
        # The epochs already recorded came back from run.json, so the history is
        # continuous rather than starting where the second attempt did.
        assert [h.epoch for h in second.history] == [1, 2]

    @staticmethod
    def _yolo_that_checkpoints() -> type:
        """Fake loop over Ultralytics' own checkpoint handling.

        ``last.pt`` is saved before the epoch's callback and stripped when the loop
        ends, however it ended (``BaseTrainer.final_eval``). ``resume=True`` over a
        stripped one trains from the first epoch again (``Model.train``).
        """
        from ultralytics.utils.torch_utils import strip_optimizer

        class _CheckpointingYOLO:
            def __init__(self, weights: str) -> None:
                self.callbacks: list[Any] = []
                self.ckpt: dict[str, Any] | None = None
                if weights.endswith("last.pt"):
                    self.ckpt = torch.load(weights, weights_only=False)

            def add_callback(self, event: str, fn: Any) -> None:
                if event == "on_fit_epoch_end":
                    self.callbacks.append(fn)

            def train(self, **kwargs: Any) -> object:
                weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
                weights.mkdir(parents=True, exist_ok=True)
                first = 0
                if kwargs["resume"] and self.ckpt and self.ckpt["optimizer"]:
                    first = self.ckpt["epoch"] + 1
                for epoch in range(first, int(kwargs["epochs"])):
                    trainer = _FakeUTrainer(epoch, int(kwargs["epochs"]))
                    trainer.stop = False  # type: ignore[attr-defined]
                    state = {"epoch": epoch, "optimizer": {"lr": 0.1}, "ema": None}
                    for name in ("last.pt", "best.pt"):
                        torch.save(state | {"model": nn.Linear(1, 1)}, weights / name)
                    for fn in self.callbacks:
                        fn(trainer)
                    if trainer.stop:  # type: ignore[attr-defined]
                        break
                strip_optimizer(weights / "last.pt")
                strip_optimizer(weights / "best.pt")
                return object()

        return _CheckpointingYOLO

    @staticmethod
    def _stopping_at(epoch: int) -> dict[str, Any]:
        token = CancellationToken()

        def stop(event: dict[str, Any]) -> None:
            if event.get("event") == "epoch_end" and event.get("epoch") == epoch:
                token.cancel()

        return {"progress_callback": stop, "cancel_token": token}

    def test_a_stopped_run_continues_from_the_epoch_it_reached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", self._yolo_that_checkpoints())
        cfg = _config(tmp_path)
        cfg.training.epochs = 5
        stopped = DetectionTrainer(cfg).fit(**self._stopping_at(3))
        assert [h.epoch for h in stopped.history] == [1, 2, 3]

        events: list[dict[str, Any]] = []
        finished = DetectionTrainer(cfg).fit(events.append, resume_dir=stopped.run_dir)

        trained = [e["epoch"] for e in events if e["event"] == "epoch_end"]
        assert trained == [4, 5]
        assert [h.epoch for h in finished.history] == [1, 2, 3, 4, 5]
        # A finished run keeps the small checkpoint Ultralytics leaves.
        last = finished.run_dir / "weights" / "last.pt"
        assert torch.load(last, weights_only=False)["optimizer"] is None
        assert sorted(p.name for p in last.parent.iterdir()) == ["best.pt", "last.pt"]

    @staticmethod
    def _yolo_that_dies(scores: list[float], after: int | None = None) -> type:
        """Fake loop that writes what a killed process leaves on disk.

        ``results.csv`` gets the epoch's row, then ``last.pt`` is saved, then the
        callback runs (``BaseTrainer._do_train``). ``after`` kills the process at
        the end of that epoch: nothing of the trainer runs past it.
        """
        from ultralytics.utils.torch_utils import strip_optimizer

        class _DyingYOLO:
            def __init__(self, weights: str) -> None:
                self.callbacks: list[Any] = []
                last = weights.endswith("last.pt")
                self.ckpt = torch.load(weights, weights_only=False) if last else None

            def add_callback(self, event: str, fn: Any) -> None:
                if event == "on_fit_epoch_end":
                    self.callbacks.append(fn)

            def train(self, **kwargs: Any) -> None:
                run_dir = Path(kwargs["project"]) / kwargs["name"]
                weights = run_dir / "weights"
                weights.mkdir(parents=True, exist_ok=True)
                first = self.ckpt["epoch"] + 1 if kwargs["resume"] and self.ckpt else 0
                for epoch in range(first, int(kwargs["epochs"])):
                    trainer = _FakeUTrainer(epoch, int(kwargs["epochs"]))
                    trainer.stop = False  # type: ignore[attr-defined]
                    trainer.metrics["metrics/mAP50-95(B)"] = scores[epoch]
                    row = {
                        "epoch": epoch + 1,
                        "time": 1.0,
                        **trainer.label_loss_items(trainer.tloss),
                        **trainer.metrics,
                        "lr/pg0": 0.01,
                    }
                    log = run_dir / "results.csv"
                    header = "" if log.exists() else ",".join(row) + "\n"
                    with log.open("a", encoding="utf-8") as f:
                        f.write(header + ",".join(f"{v:.6g}" for v in row.values()))
                        f.write("\n")
                    state = {"epoch": epoch, "optimizer": {"lr": 0.1}, "ema": None}
                    torch.save(state | {"model": nn.Linear(1, 1)}, weights / "last.pt")
                    for fn in self.callbacks:
                        fn(trainer)
                    if after == epoch + 1:
                        raise KeyboardInterrupt
                    if trainer.stop:  # type: ignore[attr-defined]
                        break
                strip_optimizer(weights / "last.pt")

        return _DyingYOLO

    def _killed_continuation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: list[float]
    ) -> tuple[DetectionConfig, Path]:
        """A run stopped at epoch 2 whose continuation died after epoch 4."""
        cfg = _config(tmp_path)
        cfg.training.epochs = len(scores)
        monkeypatch.setattr(dt_mod, "YOLO", self._yolo_that_dies(scores))
        run_dir = DetectionTrainer(cfg).fit(**self._stopping_at(2)).run_dir
        monkeypatch.setattr(dt_mod, "YOLO", self._yolo_that_dies(scores, after=4))
        with pytest.raises(KeyboardInterrupt):
            DetectionTrainer(cfg).fit(resume_dir=run_dir)
        monkeypatch.setattr(dt_mod, "YOLO", self._yolo_that_dies(scores))
        return cfg, run_dir

    def test_the_epochs_of_a_killed_continuation_are_not_lost(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """run.json is only written when a fit ends; last.pt is already ahead of it."""
        scores = [0.1, 0.2, 0.9, 0.3, 0.4, 0.5]
        cfg, run_dir = self._killed_continuation(tmp_path, monkeypatch, scores)
        recorded = json.loads((run_dir / "run.json").read_text("utf-8"))["history"]

        finished = DetectionTrainer(cfg).fit(resume_dir=run_dir)

        assert [h.epoch for h in finished.history] == [1, 2, 3, 4, 5, 6]
        assert (finished.best_epoch, finished.best_map50_95) == (3, 0.9)
        record = json.loads((run_dir / "run.json").read_text("utf-8"))
        assert record["metrics"]["total_epochs"] == 6
        # The epochs run.json already had are the ones it keeps.
        assert record["history"][:2] == recorded
        third = record["history"][2]
        assert third["map50"] == pytest.approx(0.7)
        assert third["box_loss"] == third["val_box_loss"] == pytest.approx(0.8)
        assert third["train_cls_loss"] == pytest.approx(0.7)

    def test_an_epoch_past_the_checkpoint_or_cut_in_the_log_is_not_taken(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ultralytics trains epoch 5 again, and a row cut by the kill is no epoch."""
        scores = [0.1, 0.2, 0.9, 0.3, 0.4, 0.5]
        cfg, run_dir = self._killed_continuation(tmp_path, monkeypatch, scores)
        log = run_dir / "results.csv"
        header, *rows = log.read_text("utf-8").splitlines()
        rows[2] = rows[2][:9]
        rows.append("5" + rows[3][1:].replace("0.3,", "0.99,"))
        log.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")

        finished = DetectionTrainer(cfg).fit(resume_dir=run_dir)

        assert [h.epoch for h in finished.history] == [1, 2, 4, 5, 6]
        assert finished.history[3].map50_95 == 0.4

    def test_a_missing_or_unreadable_log_still_continues(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scores = [0.1, 0.2, 0.9, 0.3, 0.4, 0.5]
        cfg, run_dir = self._killed_continuation(tmp_path, monkeypatch, scores)
        (run_dir / "results.csv").write_bytes(b"epoch,time\n\xff,1\n")

        finished = DetectionTrainer(cfg).fit(resume_dir=run_dir)

        assert [h.epoch for h in finished.history] == [1, 2, 5, 6]

    def test_a_checkpoint_without_training_state_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Runs stopped by an earlier version hold one: never restart them silently."""
        from ultralytics.utils.torch_utils import strip_optimizer

        monkeypatch.setattr(dt_mod, "YOLO", self._yolo_that_checkpoints())
        cfg = _config(tmp_path)
        cfg.training.epochs = 5
        stopped = DetectionTrainer(cfg).fit(**self._stopping_at(3))
        strip_optimizer(stopped.run_dir / "weights" / "last.pt")
        before = (stopped.run_dir / "run.json").read_bytes()

        with pytest.raises(ResumeStateError, match="no training state"):
            DetectionTrainer(cfg).fit(resume_dir=stopped.run_dir)

        assert (stopped.run_dir / "run.json").read_bytes() == before

    def test_a_checkpoint_that_cannot_be_put_back_keeps_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dt_mod, "YOLO", self._yolo_that_checkpoints())
        cfg = _config(tmp_path)
        cfg.training.epochs = 5
        replace = Path.replace

        def full_disk(self: Path, target: Any) -> Path:
            if Path(target).name == "last.pt":
                raise OSError(28, "No space left on device")
            return replace(self, target)

        monkeypatch.setattr(Path, "replace", full_disk)
        stopped = DetectionTrainer(cfg).fit(**self._stopping_at(3))

        assert (stopped.run_dir / "run.json").is_file()
        names = sorted(p.name for p in (stopped.run_dir / "weights").iterdir())
        assert names == ["best.pt", "last.pt"]

    def test_a_fresh_run_never_asks_to_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        DetectionTrainer(_config(tmp_path)).fit()

        assert record["train_kwargs"]["resume"] is False


class TestTorchvisionResume:
    def test_continues_the_same_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stopped run continues in its own directory, with one history."""
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        cfg = _tv_config(tmp_path)
        token = CancellationToken()

        def _stop_after_first(event: dict[str, Any]) -> None:
            if event.get("event") == "epoch_end" and event.get("epoch") == 1:
                token.cancel()

        stopped = DetectionTrainer(cfg).fit(
            progress_callback=_stop_after_first, cancel_token=token
        )
        assert stopped.total_epochs == 1
        assert (stopped.run_dir / RESUME_FILENAME).is_file()

        finished = DetectionTrainer(cfg).fit(resume_dir=stopped.run_dir)

        assert finished.run_dir == stopped.run_dir
        assert [h.epoch for h in finished.history] == [1, 2]
        assert not (finished.run_dir / RESUME_FILENAME).exists()
        # The plot needs one train loss per epoch, including the restored ones.
        assert (finished.run_dir / "results.png").exists()

    def test_unreadable_requested_state_preserves_the_stopped_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        cfg = _tv_config(tmp_path)
        token = CancellationToken()

        def _stop_after_first(event: dict[str, Any]) -> None:
            if event.get("event") == "epoch_end" and event.get("epoch") == 1:
                token.cancel()

        stopped = DetectionTrainer(cfg).fit(
            progress_callback=_stop_after_first, cancel_token=token
        )
        (stopped.run_dir / RESUME_FILENAME).write_bytes(b"not a checkpoint")

        before = (stopped.run_dir / "run.json").read_bytes()
        directories = set(cfg.output.models_dir.rglob("run.json"))
        trainer = DetectionTrainer(cfg)
        with pytest.raises(ResumeStateError, match="unreadable"):
            trainer.fit(resume_dir=stopped.run_dir)

        assert (stopped.run_dir / RESUME_FILENAME).read_bytes() == b"not a checkpoint"
        assert (stopped.run_dir / "run.json").read_bytes() == before
        assert set(cfg.output.models_dir.rglob("run.json")) == directories


class TestTorchvisionWeightsPath:
    """``model.weights_path`` was validated and then never read on this backend."""

    NAME = "ssdlite320_mobilenet_v3_large"
    # torchvision freezes part of this one when its weights are downloaded.
    FROZEN = "fasterrcnn_mobilenet_v3_large_fpn"

    def _start(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        classes: int,
        resume_dir: Path | None = None,
        **fit: Any,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], Path]:
        """The checkpoint's weights and the ones the first epoch starts from."""
        raw = _tv_config(tmp_path).model_dump(mode="json")
        torch.manual_seed(123)
        mine = build_torchvision_detector(self.NAME, classes, pretrained=False)
        ckpt = tmp_path / "mine.pt"
        torch.save(mine.state_dict(), ckpt)
        raw["model"] |= {"name": self.NAME, "pretrained": True, "num_classes": 2}
        raw["model"]["weights_path"] = str(ckpt)
        start: dict[str, torch.Tensor] = {}
        asked: list[bool] = []

        def build(name: str, num_classes: int, pretrained: bool) -> nn.Module:
            """The real builder, never asked to download the COCO weights."""
            asked.append(pretrained)
            return build_torchvision_detector(name, num_classes, False)

        monkeypatch.setattr(dt_mod, "build_torchvision_detector", build)

        def epoch(self: Any, model: nn.Module, *args: Any) -> float:
            if not start:
                start.update({k: v.clone() for k, v in model.state_dict().items()})
            return 0.0

        monkeypatch.setattr(DetectionTrainer, "_run_torchvision_epoch", epoch)
        monkeypatch.setattr(DetectionTrainer, "_eval_torchvision_loss", lambda *a: 0.5)
        monkeypatch.setattr(DetectionTrainer, "_eval_torchvision_map", lambda *a: 0.5)
        config = DetectionConfig.model_validate(raw)
        result = DetectionTrainer(config).fit(resume_dir=resume_dir, **fit)
        assert asked == [False]
        return mine.state_dict(), start, result.run_dir

    @pytest.mark.parametrize("classes", [2, 5])
    def test_training_starts_from_the_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classes: int
    ) -> None:
        mine, start, _ = self._start(tmp_path, monkeypatch, classes)

        other = [k for k in mine if not torch.equal(mine[k], start[k])]
        if classes == 2:
            assert other == []
        else:  # only the class head, which has another size
            assert other
            assert all("classification_head" in k for k in other)

    def test_a_continuation_keeps_its_own_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The state of the run has them; the file may have changed since."""
        token = CancellationToken()
        _, _, run_dir = self._start(
            tmp_path,
            monkeypatch,
            2,
            progress_callback=lambda e: (
                token.cancel() if e["event"] == "epoch_end" else None
            ),
            cancel_token=token,
        )
        monkeypatch.setattr(
            dt_mod, "load_local_weights", lambda *a: pytest.fail("read")
        )

        self._start(tmp_path, monkeypatch, 2, resume_dir=run_dir)

    def test_a_file_that_is_no_checkpoint_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = tmp_path / "mine.pt"
        torch.save(nn.Linear(1, 1), ckpt)
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: nn.Linear(1, 1)
        )
        raw = _tv_config(tmp_path).model_dump(mode="json")
        raw["model"] |= {"pretrained": False, "weights_path": str(ckpt)}
        trainer = DetectionTrainer(DetectionConfig.model_validate(raw))

        with using_lang("en"), pytest.raises(ValueError, match="could not be read"):
            trainer.fit()

    @pytest.mark.parametrize("lang", ["pt", "en"])
    def test_the_refusal_names_the_checkpoint_a_detection_run_saves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lang: Lang
    ) -> None:
        """It sent the user after a file no detection run has."""
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )
        config = _tv_config(tmp_path)
        run = DetectionTrainer(config).fit()
        assert run.model_path.is_file()
        saved = run.model_path.relative_to(run.run_dir).as_posix()
        ckpt = tmp_path / RESUME_FILENAME
        torch.save({"epoch": 1, "model": _FakeDetector().state_dict()}, ckpt)
        raw = config.model_dump(mode="json")
        raw["model"]["weights_path"] = str(ckpt)
        trainer = DetectionTrainer(DetectionConfig.model_validate(raw))

        with using_lang(lang), pytest.raises(ValueError) as error:
            trainer.fit()

        assert f" {saved}, " in str(error.value)
        assert "best_model.pth" not in str(error.value)

    def _pretrained_config(self, tmp_path: Path, ckpt: Path | None) -> DetectionConfig:
        raw = _tv_config(tmp_path).model_dump(mode="json")
        raw["model"] |= {"name": self.FROZEN, "pretrained": True, "num_classes": 2}
        raw["model"]["weights_path"] = None if ckpt is None else str(ckpt)
        return DetectionConfig.model_validate(raw)

    def test_the_backbone_stays_frozen_as_in_a_pretrained_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Small batches must not move the BatchNorm statistics of the checkpoint."""
        ckpt = tmp_path / "mine.pt"
        mine = build_torchvision_detector(self.FROZEN, 2, pretrained=False)
        torch.save(mine.state_dict(), ckpt)
        seen: list[nn.Module] = []
        real_epoch = DetectionTrainer._run_torchvision_epoch

        def epoch(self: Any, model: nn.Module, loader: Any, *args: Any) -> float:
            seen.append(model)
            return real_epoch(self, model, cast(Any, _tiny_loader()), *args)

        monkeypatch.setattr(DetectionTrainer, "_run_torchvision_epoch", epoch)
        monkeypatch.setattr(DetectionTrainer, "_eval_torchvision_loss", lambda *a: 0.5)
        monkeypatch.setattr(DetectionTrainer, "_eval_torchvision_map", lambda *a: 0.5)

        DetectionTrainer(self._pretrained_config(tmp_path, ckpt)).fit()

        before, after = mine.state_dict(), seen[0].state_dict()
        running = [k for k in after if "running_" in k]
        assert running
        assert [k for k in running if not torch.equal(before[k], after[k])] == []
        frozen = [n for n, p in seen[0].named_parameters() if not p.requires_grad]
        assert frozen
        assert all(torch.equal(before[k], after[k]) for k in frozen)
        # The rest did train.
        head = "roi_heads.box_predictor.cls_score.weight"
        assert not torch.equal(before[head], after[head])

    def test_a_run_from_when_the_field_was_ignored_still_continues(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It trained the COCO layout, so its optimizer holds those parameters."""
        coco = build_torchvision_detector(self.FROZEN, 90, pretrained=False)
        ckpt = tmp_path / "mine.pt"
        torch.save(coco.state_dict(), ckpt)
        monkeypatch.setattr(DetectionTrainer, "_run_torchvision_epoch", lambda *a: 0.0)
        monkeypatch.setattr(DetectionTrainer, "_eval_torchvision_loss", lambda *a: 0.5)
        monkeypatch.setattr(DetectionTrainer, "_eval_torchvision_map", lambda *a: 0.5)
        token = CancellationToken()
        with monkeypatch.context() as download:
            download.setattr(
                WeightsEnum, "get_state_dict", lambda *a, **k: coco.state_dict()
            )
            stopped = DetectionTrainer(self._pretrained_config(tmp_path, None)).fit(
                progress_callback=lambda e: (
                    token.cancel() if e["event"] == "epoch_end" else None
                ),
                cancel_token=token,
            )
        assert stopped.total_epochs == 1

        monkeypatch.setattr(
            WeightsEnum, "get_state_dict", lambda *a, **k: pytest.fail("download")
        )
        finished = DetectionTrainer(self._pretrained_config(tmp_path, ckpt)).fit(
            resume_dir=stopped.run_dir
        )

        assert [h.epoch for h in finished.history] == [1, 2]


class TestTorchvisionOptimizer:
    def test_auto_maps_to_sgd(self, tmp_path: Path) -> None:
        trainer = DetectionTrainer(_tv_config(tmp_path))
        param = nn.Parameter(torch.zeros(1))
        opt = trainer._build_torchvision_optimizer([param])
        assert isinstance(opt, torch.optim.SGD)
        assert opt.defaults["momentum"] == pytest.approx(0.937)
        assert opt.defaults["weight_decay"] == pytest.approx(0.0005)

    def test_adamw_selected(self, tmp_path: Path) -> None:
        cfg = _tv_config(tmp_path)
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update={"optimizer": "AdamW"})}
        )
        trainer = DetectionTrainer(cfg)
        opt = trainer._build_torchvision_optimizer([nn.Parameter(torch.zeros(1))])
        assert isinstance(opt, torch.optim.AdamW)


class TestResolveSplitDirs:
    def test_images_split_layout(self, tmp_path: Path) -> None:
        (tmp_path / "images" / "train").mkdir(parents=True)
        trainer = DetectionTrainer(_tv_config(tmp_path / "x"))
        imgs, lbls = trainer._resolve_split_dirs(tmp_path, "train")
        assert imgs == tmp_path / "images" / "train"
        assert lbls == tmp_path / "labels" / "train"

    def test_missing_split_raises(self, tmp_path: Path) -> None:
        trainer = DetectionTrainer(_tv_config(tmp_path / "x"))
        with pytest.raises(ValueError, match="train"):
            trainer._resolve_split_dirs(tmp_path / "empty", "train")


class TestWeightResolution:
    def test_scratch_uses_yaml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        cfg = _config(tmp_path, {"name": "yolo11n", "pretrained": False})
        DetectionTrainer(cfg).fit()
        assert record["weights"] == "yolo11n.yaml"

    def test_checkpoint_path_used(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = tmp_path / "my.pt"
        ckpt.write_bytes(b"x")
        record: dict[str, Any] = {}
        monkeypatch.setattr(dt_mod, "YOLO", _make_fake_yolo(record))
        cfg = _config(tmp_path, {"name": "yolo11n", "weights_path": str(ckpt)})
        DetectionTrainer(cfg).fit()
        assert record["weights"] == str(ckpt)


class TestTensorBoardTracking:
    def test_torchvision_loop_logs_per_epoch_scalars(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        import types

        calls: list[tuple[str, float, int]] = []

        class FakeWriter:
            def __init__(self, log_dir: str) -> None:
                self.log_dir = log_dir

            def add_scalar(self, tag: str, value: float, step: int) -> None:
                calls.append((tag, value, step))

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        fake_mod = types.ModuleType("torch.utils.tensorboard")
        fake_mod.SummaryWriter = FakeWriter  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_mod)
        monkeypatch.setattr(
            dt_mod, "build_torchvision_detector", lambda *a, **k: _FakeDetector()
        )

        DetectionTrainer(_tv_config(tmp_path)).fit()

        tags = {tag for tag, _, _ in calls}
        assert {"loss/train", "loss/val", "map50/val"} <= tags
        steps = sorted({step for _, _, step in calls})
        assert steps == [1, 2]  # one entry per configured epoch


class TestAugmentationToggle:
    """Ultralytics owns its pipeline; the only way off is neutral values."""

    def test_off_sends_neutral_values_and_leaves_the_config_alone(self) -> None:
        from visionforge.core.detection_trainer import _augmentation_kwargs
        from visionforge.utils.detection_config import DetectionAugmentationConfig

        aug = DetectionAugmentationConfig(
            augment=False, mosaic=1.0, fliplr=0.5, hsv_h=0.015
        )

        kwargs = _augmentation_kwargs(aug)

        assert kwargs["mosaic"] == 0.0
        assert kwargs["fliplr"] == 0.0
        assert kwargs["hsv_h"] == 0.0
        assert kwargs["auto_augment"] is None
        # Turning it back on has to restore the tuning, so nothing was zeroed.
        assert aug.mosaic == 1.0
        assert aug.fliplr == 0.5

    def test_off_still_sends_every_key(self) -> None:
        """An omitted argument gets Ultralytics' own default, which augments."""
        from visionforge.core.detection_trainer import (
            _NEUTRAL_AUGMENTATION,
            _augmentation_kwargs,
        )
        from visionforge.utils.detection_config import DetectionAugmentationConfig

        kwargs = _augmentation_kwargs(DetectionAugmentationConfig(augment=False))

        assert set(kwargs) == set(_NEUTRAL_AUGMENTATION)

    def test_on_passes_the_configured_values(self) -> None:
        from visionforge.core.detection_trainer import _augmentation_kwargs
        from visionforge.utils.detection_config import DetectionAugmentationConfig

        kwargs = _augmentation_kwargs(DetectionAugmentationConfig(mosaic=0.8))

        assert kwargs["mosaic"] == 0.8
        assert kwargs["auto_augment"] == "randaugment"

    def test_defaults_to_on(self) -> None:
        from visionforge.utils.detection_config import DetectionAugmentationConfig

        assert DetectionAugmentationConfig().augment is True


class _CallbackModel:
    """Records callbacks the way ``YOLO.add_callback`` does."""

    def __init__(self) -> None:
        self.callbacks: dict[str, list[Any]] = {}

    def add_callback(self, name: str, fn: Any) -> None:
        self.callbacks.setdefault(name, []).append(fn)

    def fire(self, name: str, trainer: Any) -> None:
        for fn in self.callbacks.get(name, []):
            fn(trainer)


def test_ultralytics_batches_are_counted_per_epoch() -> None:
    """Ultralytics keeps no batch index, so the hook counts them itself."""
    events: list[dict[str, Any]] = []
    model = _CallbackModel()
    reporter = dt_mod.training_loop.BatchProgressReporter(
        events.append, 5, interval_s=0.0
    )
    dt_mod._report_ultralytics_batches(model, reporter)
    trainer = type("T", (), {"epoch": 0, "train_loader": [0, 0, 0]})()

    for epoch in (0, 1):  # Ultralytics' epoch is 0-based
        trainer.epoch = epoch
        model.fire("on_train_epoch_start", trainer)
        for _ in range(3):
            model.fire("on_train_batch_end", trainer)

    assert [(e["epoch"], e["batch"]) for e in events] == [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 2),
        (2, 3),
    ]
    assert all(e["total_batches"] == 3 and e["total_epochs"] == 5 for e in events)


def test_ultralytics_rate_is_the_weights_group() -> None:
    trainer = type(
        "T", (), {"lr": {"lr/pg0": 0.002, "lr/pg1": 0.002, "lr/pg2": 0.09}}
    )()
    assert dt_mod._ultralytics_lr(trainer) == pytest.approx(0.002)
    assert dt_mod._ultralytics_lr(type("T", (), {})()) is None


def test_epoch_event_leaves_out_an_unknown_rate() -> None:
    result = dt_mod.DetectionEpochResult(
        epoch=1, map50=0.5, map50_95=None, box_loss=0.1
    )
    assert "lr" not in dt_mod._epoch_event(result, 3)
    assert dt_mod._epoch_event(result, 3, lr=0.01)["lr"] == 0.01


# ── validation loss must not touch BatchNorm statistics (STAT-8) ──────────────

_BN_BUILDERS = ["ssdlite320_mobilenet_v3_large", "fasterrcnn_resnet50_fpn"]


def _bn_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        f"{name}.{key}": cast(torch.Tensor, buf).clone()
        for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
        for key, buf in (
            ("running_mean", module.running_mean),
            ("running_var", module.running_var),
            ("num_batches_tracked", module.num_batches_tracked),
        )
    }


def _tiny_loader() -> list[tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]]:
    gen = torch.Generator().manual_seed(0)
    images = [torch.rand(3, 64, 64, generator=gen) for _ in range(2)]
    targets = [
        {
            "boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]),
            "labels": torch.tensor([1]),
        }
        for _ in images
    ]
    return [(images, targets)]


@pytest.mark.parametrize("name", _BN_BUILDERS)
def test_val_loss_leaves_batchnorm_statistics_untouched(
    tmp_path: Path, name: str
) -> None:
    torch.manual_seed(0)
    model = build_torchvision_detector(name, num_classes=2, pretrained=False)
    model.train()
    modes_before = {n: m.training for n, m in model.named_modules()}
    before = _bn_state(model)
    assert before  # the model really has BatchNorm layers

    trainer = DetectionTrainer(_tv_config(tmp_path))
    val_loss = trainer._eval_torchvision_loss(
        model,
        _tiny_loader(),  # type: ignore[arg-type]
        torch.device("cpu"),
    )

    after = _bn_state(model)
    assert after.keys() == before.keys()
    for key, tensor in before.items():
        assert torch.equal(tensor, after[key]), key
    assert math.isfinite(val_loss)
    assert {n: m.training for n, m in model.named_modules()} == modes_before


def test_val_loss_restores_each_modules_previous_mode(tmp_path: Path) -> None:
    model = nn.Sequential(nn.BatchNorm2d(2), nn.BatchNorm2d(2))
    model[1].eval()  # a layer the caller had already frozen stays in eval

    class _Det(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = model
            self.seen: list[bool] = []

        def forward(self, images: Any, targets: Any = None) -> Any:
            self.seen = [m.training for m in self.body]
            return {"loss": cast(nn.BatchNorm2d, self.body[0]).weight.sum()}

    det = _Det()
    det.train()
    model[1].eval()
    DetectionTrainer(_tv_config(tmp_path))._eval_torchvision_loss(
        det,
        _tiny_loader(),  # type: ignore[arg-type]
        torch.device("cpu"),
    )
    assert det.seen == [False, False]  # BN in eval during the pass
    assert det.training is True
    assert [m.training for m in model] == [True, False]
