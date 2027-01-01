"""Tests for the detection per-model test path (evaluate checkpoint → mAP)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torchvision.models import WeightsEnum, get_model
from torchvision.ops import FrozenBatchNorm2d

from visionforge.core import detection_metrics, materialized_dataset
from visionforge.core.detection_dataset import DetectionDataset
from visionforge.gui.api import detection_testing
from visionforge.gui.api.detection_testing import evaluate_detection_run
from visionforge.gui.api.schemas import RunTestRequest
from visionforge.models import detection_factory


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(path)


def _make_yolo_val(base: Path, *, with_labels: bool = True) -> Path:
    """A minimal YOLO set: images/val + (optionally) labels/val."""
    _write_image(base / "images" / "val" / "img1.jpg")
    if with_labels:
        lbl = base / "labels" / "val" / "img1.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    return base


def _make_run_json(
    run_dir: Path, *, backend: str, model_name: str, num_classes: int, checkpoint: str
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "id": f"det_{run_dir.name}",
        "experiment": "det",
        "timestamp": "2026-06-03T12:00:00",
        "status": "completed",
        "run_dir": str(run_dir.resolve()),
        "config": {
            "name": "det",
            "task": "detection",
            "model": {
                "backend": backend,
                "name": model_name,
                "num_classes": num_classes,
                "pretrained": False,
            },
            "data": {"base_dir": str(run_dir)},  # overwritten per test via base_dir
            "training": {"epochs": 1, "batch_size": 2, "workers": 0},
            "device": {"kind": "cpu"},
        },
        "metrics": {"map50": 0.4, "total_epochs": 1},
        "history": [],
        "artifacts": {"model": checkpoint, "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")
    return data


class TestTorchvisionDetectionTest:
    def test_appends_map_record(self, tmp_path: Path) -> None:
        from visionforge.models.detection_factory import build_torchvision_detector

        ds = _make_yolo_val(tmp_path / "ds")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000000"
        # Save a state_dict matching the rebuilt architecture.
        model = build_torchvision_detector(
            "ssdlite320_mobilenet_v3_large", num_classes=1, pretrained=False
        )
        ckpt = tmp_path / "best.pt"
        torch.save(model.state_dict(), ckpt)
        data = _make_run_json(
            run_dir,
            backend="torchvision",
            model_name="ssdlite320_mobilenet_v3_large",
            num_classes=1,
            checkpoint=str(ckpt),
        )

        resp = evaluate_detection_run(
            run_dir, RunTestRequest(data_dir=str(ds), label="smoke"), data
        )

        assert "map50" in resp.metrics
        assert isinstance(resp.metrics["map50"], float)
        on_disk = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert len(on_disk["tests"]) == 1
        assert on_disk["tests"][0]["label"] == "smoke"

    def test_missing_checkpoint_raises(self, tmp_path: Path) -> None:
        ds = _make_yolo_val(tmp_path / "ds")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000001"
        data = _make_run_json(
            run_dir,
            backend="torchvision",
            model_name="ssdlite320_mobilenet_v3_large",
            num_classes=1,
            checkpoint=str(tmp_path / "missing.pt"),
        )
        request = RunTestRequest(data_dir=str(ds))
        with pytest.raises(FileNotFoundError):
            evaluate_detection_run(run_dir, request, data)

    def test_no_yolo_split_raises(self, tmp_path: Path) -> None:
        from visionforge.models.detection_factory import build_torchvision_detector

        empty = tmp_path / "empty"
        empty.mkdir()
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000002"
        model = build_torchvision_detector(
            "ssdlite320_mobilenet_v3_large", num_classes=1, pretrained=False
        )
        ckpt = tmp_path / "best.pt"
        torch.save(model.state_dict(), ckpt)
        data = _make_run_json(
            run_dir,
            backend="torchvision",
            model_name="ssdlite320_mobilenet_v3_large",
            num_classes=1,
            checkpoint=str(ckpt),
        )
        request = RunTestRequest(data_dir=str(empty))
        with pytest.raises(ValueError, match="split"):
            evaluate_detection_run(run_dir, request, data)


class TestUltralyticsDetectionTest:
    def test_mocked_val_records_map(self, tmp_path: Path) -> None:
        # Ultralytics needs train + val image dirs to synthesize data.yaml.
        ds = tmp_path / "ds"
        _write_image(ds / "images" / "train" / "t.jpg")
        _write_image(ds / "images" / "val" / "v.jpg")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000003"
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")  # YOLO is mocked; file only needs to exist
        data = _make_run_json(
            run_dir,
            backend="ultralytics",
            model_name="yolo11n",
            num_classes=2,
            checkpoint=str(ckpt),
        )

        fake_results = SimpleNamespace(box=SimpleNamespace(map50=0.6, map=0.42))
        fake_model = MagicMock()
        fake_model.val.return_value = fake_results
        fake_yolo = MagicMock(return_value=fake_model)

        with patch("visionforge.core.detection_trainer.YOLO", fake_yolo):
            resp = evaluate_detection_run(
                run_dir, RunTestRequest(data_dir=str(ds)), data
            )

        assert resp.metrics == {
            "map50": pytest.approx(0.6),
            "map50_95": pytest.approx(0.42),
        }
        fake_model.val.assert_called_once()
        on_disk = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert len(on_disk["tests"]) == 1

    def test_a_test_written_during_the_evaluation_is_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000004"
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")
        data = _make_run_json(
            run_dir,
            backend="ultralytics",
            model_name="yolo11n",
            num_classes=2,
            checkpoint=str(ckpt),
        )

        def evaluate(*args: Any) -> dict[str, float]:
            other = {**data, "tests": [{"label": "quick"}]}
            (run_dir / "run.json").write_text(json.dumps(other), encoding="utf-8")
            return {"map50": 0.6}

        monkeypatch.setattr(detection_testing, "_evaluate_ultralytics", evaluate)
        evaluate_detection_run(
            run_dir, RunTestRequest(data_dir=str(tmp_path), label="slow"), data
        )

        on_disk = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert [t["label"] for t in on_disk["tests"]] == ["quick", "slow"]

    def test_val_output_stays_inside_the_run_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ultralytics' default project is ``runs/detect`` under the cwd; the
        test must pin project/name so nothing lands outside the run."""
        ds = tmp_path / "ds"
        _write_image(ds / "images" / "train" / "t.jpg")
        _write_image(ds / "images" / "val" / "v.jpg")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000004"
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")
        data = _make_run_json(
            run_dir,
            backend="ultralytics",
            model_name="yolo11n",
            num_classes=2,
            checkpoint=str(ckpt),
        )
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)

        seen: dict[str, Any] = {}

        def fake_val(**kwargs: Any) -> SimpleNamespace:
            seen.update(kwargs)
            # Mimic Ultralytics: with no project it falls back to cwd/runs/detect.
            project = Path(kwargs.get("project") or Path.cwd() / "runs" / "detect")
            (project / kwargs.get("name", "val")).mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(box=SimpleNamespace(map50=0.6, map=0.42))

        fake_model = MagicMock()
        fake_model.val.side_effect = fake_val
        with patch(
            "visionforge.core.detection_trainer.YOLO",
            MagicMock(return_value=fake_model),
        ):
            evaluate_detection_run(run_dir, RunTestRequest(data_dir=str(ds)), data)

        assert Path(seen["project"]).is_absolute()
        assert Path(seen["project"]).resolve().is_relative_to(run_dir.resolve())
        assert seen["exist_ok"] is True
        assert list(cwd.iterdir()) == []

    @pytest.mark.parametrize(
        ("requested", "expected"), [(0, 0), (2, 2), (-1, 3), (64, 3)]
    )
    def test_val_loads_images_with_the_workers_of_the_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        requested: int,
        expected: int,
    ) -> None:
        """Without ``workers`` Ultralytics starts its own default of 8 processes."""
        ds = tmp_path / "ds"
        _write_image(ds / "images" / "train" / "t.jpg")
        _write_image(ds / "images" / "val" / "v.jpg")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000005"
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")
        data = _make_run_json(
            run_dir,
            backend="ultralytics",
            model_name="yolo11n",
            num_classes=2,
            checkpoint=str(ckpt),
        )
        data["config"]["training"]["workers"] = requested
        monkeypatch.setattr(
            "visionforge.core.detection_trainer.suggested_workers",
            lambda *, loader_pools: 3,
        )
        fake_model = MagicMock()
        fake_model.val.return_value = SimpleNamespace(
            box=SimpleNamespace(map50=0.6, map=0.42)
        )
        with patch(
            "visionforge.core.detection_trainer.YOLO",
            MagicMock(return_value=fake_model),
        ):
            evaluate_detection_run(run_dir, RunTestRequest(data_dir=str(ds)), data)

        assert fake_model.val.call_args.kwargs["workers"] == expected

    def test_val_loads_batches_of_the_size_of_the_run(self, tmp_path: Path) -> None:
        """Without ``batch`` Ultralytics validates 16 images at a time."""
        ds = tmp_path / "ds"
        _write_image(ds / "images" / "train" / "t.jpg")
        _write_image(ds / "images" / "val" / "v.jpg")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000006"
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")
        data = _make_run_json(
            run_dir,
            backend="ultralytics",
            model_name="yolo11n",
            num_classes=2,
            checkpoint=str(ckpt),
        )
        data["config"]["training"]["batch_size"] = 5
        fake_model = MagicMock()
        fake_model.val.return_value = SimpleNamespace(
            box=SimpleNamespace(map50=0.6, map=0.42)
        )
        with patch(
            "visionforge.core.detection_trainer.YOLO",
            MagicMock(return_value=fake_model),
        ):
            evaluate_detection_run(run_dir, RunTestRequest(data_dir=str(ds)), data)

        assert fake_model.val.call_args.kwargs["batch"] == 5

    def test_raises_when_ultralytics_absent(self, tmp_path: Path) -> None:
        ds = tmp_path / "ds"
        _write_image(ds / "images" / "train" / "t.jpg")
        _write_image(ds / "images" / "val" / "v.jpg")
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000004"
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")
        data = _make_run_json(
            run_dir,
            backend="ultralytics",
            model_name="yolo11n",
            num_classes=2,
            checkpoint=str(ckpt),
        )
        request = RunTestRequest(data_dir=str(ds))
        with patch("visionforge.core.detection_trainer.YOLO", None):
            with pytest.raises(RuntimeError, match="force-reinstall"):
                evaluate_detection_run(run_dir, request, data)


class TestLayoutOfTheTraining:
    """The checkpoint is scored in the detector that trained it (ADR-027).

    A state dict does not tell the kind of BatchNorm nor its eps, so a detector
    of another layout loads it and answers with other scores.
    """

    @staticmethod
    def _norms(model: torch.nn.Module) -> list[tuple[str, type, float]]:
        return [
            (name, type(module), module.eps)
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.BatchNorm2d | FrozenBatchNorm2d)
        ]

    @staticmethod
    def _trained(
        name: str, pretrained: bool, monkeypatch: pytest.MonkeyPatch
    ) -> torch.nn.Module:
        """What the trainer builds, with random values for the COCO weights."""

        def coco(*_a: Any, **_k: Any) -> dict[str, torch.Tensor]:
            model = get_model(name, weights=None, weights_backbone=None, num_classes=91)
            state: dict[str, torch.Tensor] = model.state_dict()
            return state

        torch.manual_seed(0)
        with monkeypatch.context() as download:
            download.setattr(WeightsEnum, "get_state_dict", coco)
            model = detection_factory.build_torchvision_detector(name, 2, pretrained)
        for key, value in model.state_dict().items():
            if key.endswith("running_var"):
                # A channel that hardly varies is where eps weighs in.
                value.fill_(1e-5)
                break
        if name == "retinanet_resnet50_fpn":
            # It starts at a confidence of 0.01, below the score threshold.
            bias = model.get_parameter("head.classification_head.cls_logits.bias")
            torch.nn.init.zeros_(bias)
        elif name == "fasterrcnn_resnet50_fpn":
            # Random weights give it huge features, and boxes outside the image.
            for value in model.get_submodule("backbone.fpn.layer_blocks").parameters():
                value.data.mul_(1e-4)
        return model.eval()

    @pytest.mark.parametrize(
        ("name", "pretrained", "kinds"),
        [
            ("fasterrcnn_resnet50_fpn", True, {(FrozenBatchNorm2d, 0.0)}),
            ("retinanet_resnet50_fpn", True, {(FrozenBatchNorm2d, 0.0)}),
            ("fasterrcnn_mobilenet_v3_large_fpn", True, {(FrozenBatchNorm2d, 1e-5)}),
            ("ssdlite320_mobilenet_v3_large", True, {(torch.nn.BatchNorm2d, 1e-3)}),
            ("ssd300_vgg16", True, set()),
            ("fasterrcnn_resnet50_fpn", False, {(torch.nn.BatchNorm2d, 1e-5)}),
            ("retinanet_resnet50_fpn", False, {(torch.nn.BatchNorm2d, 1e-5)}),
        ],
    )
    def test_the_test_answers_as_the_trained_detector(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        pretrained: bool,
        kinds: set[tuple[type, float]],
    ) -> None:
        self._assert_same_answer(tmp_path, monkeypatch, name, pretrained, kinds)

    def test_a_run_that_started_from_a_checkpoint_has_the_same_layout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``weights_path`` only replaces the download (``pretrained`` decides)."""
        start = tmp_path / "start.pt"
        start.write_bytes(b"fake")
        self._assert_same_answer(
            tmp_path,
            monkeypatch,
            "fasterrcnn_resnet50_fpn",
            True,
            {(FrozenBatchNorm2d, 0.0)},
            weights_path=str(start),
        )

    def _assert_same_answer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        pretrained: bool,
        kinds: set[tuple[type, float]],
        weights_path: str | None = None,
    ) -> None:
        ds = _make_yolo_val(tmp_path / "ds")
        pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), np.uint8)
        Image.fromarray(pixels).save(ds / "images" / "val" / "img1.jpg")
        image, _ = DetectionDataset(ds / "images" / "val", ds / "labels" / "val")[0]

        trained = self._trained(name, pretrained, monkeypatch)
        norms = self._norms(trained)
        with torch.no_grad():
            (expected,) = trained([image])
        assert len(expected["scores"]) > 0
        state = trained.state_dict()
        del trained

        # The weights stay in memory: the file of a real one has over 100 MB.
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"fake")
        monkeypatch.setattr(torch, "load", lambda *_a, **_k: state)
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000008"
        data = _make_run_json(
            run_dir,
            backend="torchvision",
            model_name=name,
            num_classes=2,
            checkpoint=str(ckpt),
        )
        data["config"]["model"] |= {
            "pretrained": pretrained,
            "weights_path": weights_path,
        }

        rebuilt: list[torch.nn.Module] = []
        answers: list[dict[str, torch.Tensor]] = []
        build = detection_factory.build_torchvision_detector
        score = detection_metrics.mean_average_precision_50

        def recorded_build(*args: Any, **kwargs: Any) -> torch.nn.Module:
            rebuilt.append(build(*args, **kwargs))
            return rebuilt[-1]

        def recorded_score(preds: Any, gts: Any) -> Any:
            answers.extend(preds)
            return score(preds, gts)

        monkeypatch.setattr(
            detection_factory, "build_torchvision_detector", recorded_build
        )
        monkeypatch.setattr(
            detection_metrics, "mean_average_precision_50", recorded_score
        )
        monkeypatch.setattr(
            WeightsEnum, "get_state_dict", lambda *_a, **_k: pytest.fail("download")
        )

        evaluate_detection_run(run_dir, RunTestRequest(data_dir=str(ds)), data)

        (model,) = rebuilt
        assert self._norms(model) == norms
        assert {(kind, eps) for _, kind, eps in norms} == kinds
        answer = answers[0]
        assert answer.keys() == expected.keys()
        assert [k for k in expected if not torch.equal(answer[k], expected[k])] == []


class TestTrainingFilters:
    """The checkpoint is scored on images filtered as in its training (ADR-084)."""

    @staticmethod
    def _run(tmp_path: Path, backend: str, model_name: str) -> tuple[Path, Path, dict]:
        ds = tmp_path / "ds"
        for split in ("train", "val"):
            path = ds / "images" / split / "a.jpg"
            path.parent.mkdir(parents=True)
            Image.new("RGB", (32, 32), (200, 30, 30)).save(path)
            label = ds / "labels" / split / "a.txt"
            label.parent.mkdir(parents=True)
            label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        ckpt = tmp_path / "best.pt"
        torch.save({}, ckpt)
        run_dir = tmp_path / "models" / "det" / "20260603_120000_000007"
        data = _make_run_json(
            run_dir,
            backend=backend,
            model_name=model_name,
            num_classes=1,
            checkpoint=str(ckpt),
        )
        data["config"]["data"]["preprocessing"] = {"steps": [{"kind": "grayscale"}]}
        return ds, run_dir, data

    def test_ultralytics_reads_the_filtered_copy(self, tmp_path: Path) -> None:
        ds, run_dir, data = self._run(tmp_path, "ultralytics", "yolo11n")
        seen: list[Any] = []

        def fake_val(**kwargs: Any) -> SimpleNamespace:
            spec = yaml.safe_load(Path(kwargs["data"]).read_text(encoding="utf-8"))
            (image,) = (Path(spec["path"]) / spec["val"]).iterdir()
            with Image.open(image) as opened:
                seen.append(opened.convert("RGB").getpixel((0, 0)))
            return SimpleNamespace(box=SimpleNamespace(map50=0.6, map=0.42))

        fake_model = MagicMock()
        fake_model.val.side_effect = fake_val
        with patch(
            "visionforge.core.detection_trainer.YOLO",
            MagicMock(return_value=fake_model),
        ):
            evaluate_detection_run(run_dir, RunTestRequest(data_dir=str(ds)), data)

        ((red, green, blue),) = seen
        assert red == green == blue
        assert list((tmp_path / "models" / "_filtered").iterdir()) == []

    def test_torchvision_reads_the_filtered_copy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds, run_dir, data = self._run(tmp_path, "torchvision", "ssd300_vgg16")
        seen: list[torch.Tensor] = []

        class Recorder(torch.nn.Module):
            def forward(self, images: list[torch.Tensor]) -> list[dict]:
                seen.extend(image.clone() for image in images)
                return [
                    {
                        "boxes": torch.zeros((0, 4)),
                        "labels": torch.zeros(0, dtype=torch.int64),
                        "scores": torch.zeros(0),
                    }
                    for _ in images
                ]

        monkeypatch.setattr(
            "visionforge.models.detection_factory.build_torchvision_detector",
            lambda *_a, **_k: Recorder(),
        )

        response = evaluate_detection_run(
            run_dir, RunTestRequest(data_dir=str(ds)), data
        )

        (image,) = seen
        assert torch.equal(image[0], image[1])
        # The label came along with the copy: one box, missed by this detector.
        assert response.metrics["map50"] == 0.0
        assert list((tmp_path / "models" / "_filtered").iterdir()) == []

    def test_a_folder_without_a_split_is_named_in_the_error(
        self, tmp_path: Path
    ) -> None:
        """Not the temporary copy, which is gone when the message is read."""
        _, run_dir, data = self._run(tmp_path, "torchvision", "ssd300_vgg16")
        empty = tmp_path / "empty"
        empty.mkdir()
        request = RunTestRequest(data_dir=str(empty))

        with pytest.raises(ValueError, match="split") as raised:
            evaluate_detection_run(run_dir, request, data)

        assert str(empty) in str(raised.value)

    @pytest.mark.parametrize(
        ("backend", "model_name"),
        [("ultralytics", "yolo11n"), ("torchvision", "ssd300_vgg16")],
    )
    def test_a_folder_without_a_split_is_not_copied(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
        model_name: str,
    ) -> None:
        """An empty path is the current folder, whatever it holds."""
        _, run_dir, data = self._run(tmp_path, backend, model_name)
        here = tmp_path / "here"
        here.mkdir()
        (here / "private.txt").write_text("secret", encoding="utf-8")
        monkeypatch.chdir(here)
        read: list[Path] = []
        fingerprint = materialized_dataset.fingerprint_dataset

        def recorded(source: Path) -> Any:
            read.append(source.resolve())
            return fingerprint(source)

        monkeypatch.setattr(materialized_dataset, "fingerprint_dataset", recorded)

        with pytest.raises(ValueError, match="split"):
            evaluate_detection_run(run_dir, RunTestRequest(data_dir=""), data)

        assert read == []

    def test_a_run_trained_from_a_data_yaml_is_tested_on_the_chosen_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Its config is refused for a new training, not for the test."""
        ds, run_dir, data = self._run(tmp_path, "ultralytics", "yolo11n")
        spec = tmp_path / "data.yaml"
        spec.write_text("train: t\nval: v\nnames: [a]\n", encoding="utf-8")
        data["config"]["data"].update({"data_yaml": str(spec), "base_dir": None})
        here = tmp_path / "here"
        here.mkdir()
        (here / "private.txt").write_text("secret", encoding="utf-8")
        monkeypatch.chdir(here)
        copied: list[str] = []

        def fake_val(**kwargs: Any) -> SimpleNamespace:
            used = yaml.safe_load(Path(kwargs["data"]).read_text(encoding="utf-8"))
            copied.extend(p.name for p in Path(used["path"]).rglob("*") if p.is_file())
            return SimpleNamespace(box=SimpleNamespace(map50=0.6, map=0.42))

        fake_model = MagicMock()
        fake_model.val.side_effect = fake_val
        with patch(
            "visionforge.core.detection_trainer.YOLO",
            MagicMock(return_value=fake_model),
        ):
            evaluate_detection_run(run_dir, RunTestRequest(data_dir=str(ds)), data)

        assert "a.png" in copied
        assert "private.txt" not in copied
