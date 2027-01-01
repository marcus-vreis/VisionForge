from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from visionforge.core.segmentation_data import SegmentationDataset
from visionforge.gui.api.evaluation_routes import _execute_run_gradcam
from visionforge.gui.api.schemas import GradCamRequest
from visionforge.gui.api.torch_gradcam import build_gradcam
from visionforge.utils.config import PreprocessingConfig, TransformConfig


def _make_run_dir(tmp: Path, *, task: str = "binary", num_classes: int = 2) -> Path:
    run_dir = tmp / "models" / "exp1" / "20260604_120000_000000"
    run_dir.mkdir(parents=True)

    from visionforge.models.factory import ModelFactory
    from visionforge.utils.config import ModelConfig

    model = ModelFactory.create(
        ModelConfig(name="resnet18", num_classes=num_classes, pretrained=False)
    )
    ckpt_path = run_dir / "best_model.pth"
    torch.save(model.state_dict(), ckpt_path)

    run_json = {
        "id": "exp1_20260604_120000_000000",
        "experiment": "exp1",
        "status": "completed",
        "config": {
            "name": "exp1",
            "task": task,
            "model": {
                "name": "resnet18",
                "num_classes": num_classes,
                "pretrained": False,
            },
            "data": {"base_dir": str(tmp), "transforms": {"image_size": 32}},
        },
        "artifacts": {"model": str(ckpt_path), "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    return run_dir


def _make_input_dir(tmp: Path, n: int = 3) -> Path:
    d = tmp / "samples"
    d.mkdir(parents=True)
    for i in range(n):
        arr = np.random.default_rng(i).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        Image.fromarray(arr, "RGB").save(d / f"img{i}.png")
    return d


class TestExecuteRunGradcam:
    def test_generates_overlays_for_samples(self, tmp_path: Path) -> None:
        run_dir = _make_run_dir(tmp_path)
        input_dir = _make_input_dir(tmp_path, n=3)
        resp = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(input_dir), num_samples=3)
        )
        assert resp.count == 3
        assert len(resp.items) == 3
        for item in resp.items:
            assert Path(item.overlay).is_file()
            assert item.overlay.endswith(".png")

    def test_respects_num_samples_cap(self, tmp_path: Path) -> None:
        run_dir = _make_run_dir(tmp_path)
        input_dir = _make_input_dir(tmp_path, n=5)
        resp = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(input_dir), num_samples=2)
        )
        assert resp.count == 2

    def test_target_class_is_predicted_when_unset(self, tmp_path: Path) -> None:
        run_dir = _make_run_dir(tmp_path, num_classes=2)
        input_dir = _make_input_dir(tmp_path, n=1)
        resp = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(input_dir), num_samples=1)
        )
        assert resp.items[0].predicted_class in (0, 1)

    def test_detection_run_rejected(self, tmp_path: Path) -> None:
        run_dir = _make_run_dir(tmp_path, task="detection")
        input_dir = _make_input_dir(tmp_path, n=1)
        request = GradCamRequest(input_dir=str(input_dir), num_samples=1)
        with pytest.raises(ValueError, match="classification"):
            _execute_run_gradcam(run_dir, request)

    def test_empty_input_dir_raises(self, tmp_path: Path) -> None:
        run_dir = _make_run_dir(tmp_path)
        empty = tmp_path / "empty"
        empty.mkdir()
        request = GradCamRequest(input_dir=str(empty), num_samples=3)
        with pytest.raises(ValueError, match="[Nn]o image"):
            _execute_run_gradcam(run_dir, request)

    def test_anomaly_run_rejected(self, tmp_path: Path) -> None:
        run_dir = _make_run_dir(tmp_path, task="anomaly")
        input_dir = _make_input_dir(tmp_path, n=1)
        request = GradCamRequest(input_dir=str(input_dir), num_samples=1)
        with pytest.raises(ValueError, match="não está disponível"):
            _execute_run_gradcam(run_dir, request)


class TestOverlayFiles:
    """Each image of one call keeps its own overlay file."""

    @pytest.mark.parametrize(
        ("red", "blue"),
        [("cat/001.png", "dog/001.png"), ("a.bmp", "a.png"), ("x/y.png", "x_y.png")],
    )
    def test_same_name_images_do_not_share_an_overlay(
        self, tmp_path: Path, red: str, blue: str
    ) -> None:
        run_dir = _make_run_dir(tmp_path)
        folder = tmp_path / "s"
        for name, color in ((red, (255, 0, 0)), (blue, (0, 0, 255))):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 40), color).save(folder / name)

        # alpha=0: the overlay is the source image, so its color tells which one.
        items = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(folder), alpha=0.0)
        ).items

        got = {}
        for item in items:
            pixel = np.array(Image.open(item.overlay))[16, 16]
            got[Path(item.source).relative_to(folder).as_posix()] = (
                "red" if pixel[0] > pixel[2] else "blue"
            )
            assert Path(item.overlay).is_relative_to(run_dir / "gradcam")
        assert got == {red: "red", blue: "blue"}
        assert len({item.overlay for item in items}) == 2


class TestBinaryGradcam:
    """A binary run has one logit: its sign, not an argmax, is the class."""

    @staticmethod
    def _run(tmp: Path, logit: float) -> tuple[Path, Path]:
        """A one-logit run that always answers ``logit``, and a folder of 'pos'."""
        run_dir = _make_run_dir(tmp, num_classes=1)
        ckpt = run_dir / "best_model.pth"
        state = torch.load(ckpt, weights_only=True)
        # A small weight keeps a gradient to draw; the bias decides the class.
        state["fc.weight"].fill_(1e-4)
        state["fc.bias"].fill_(logit)
        torch.save(state, ckpt)
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        record["class_names"] = ["neg", "pos"]
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        (tmp / "in" / "pos").mkdir(parents=True)
        Image.new("RGB", (40, 40), (90, 120, 30)).save(tmp / "in" / "pos" / "a.png")
        return run_dir, tmp / "in"

    @pytest.mark.parametrize(
        ("logit", "expected"), [(5.0, (1, "pos", True)), (-5.0, (0, "neg", False))]
    )
    def test_the_sign_of_the_logit_is_the_predicted_class(
        self, tmp_path: Path, logit: float, expected: tuple[int, str, bool]
    ) -> None:
        run_dir, images = self._run(tmp_path, logit)
        item = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(images))
        ).items[0]
        assert (item.predicted_class, item.predicted_label, item.correct) == expected

    @pytest.mark.parametrize(
        ("target", "logit", "score"),
        [(1, 2.0, 2.0), (0, 2.0, -2.0), (None, 2.0, 2.0), (None, -2.0, 2.0)],
    )
    def test_the_map_explains_the_asked_or_the_predicted_class(
        self, tmp_path: Path, target: int | None, logit: float, score: float
    ) -> None:
        from visionforge.gui.api.torch_gradcam import build_gradcam

        run_dir = _make_run_dir(tmp_path, num_classes=1)
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        setup = build_gradcam(
            record, target_index=target, checkpoint=record["artifacts"]["model"]
        )
        assert setup.target_fn(torch.tensor([[logit]])).item() == score

    def test_the_positive_class_can_be_asked_for(self, tmp_path: Path) -> None:
        run_dir, images = self._run(tmp_path, 5.0)
        resp = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(images), target_class=1)
        )
        assert resp.count == 1


@pytest.mark.parametrize("target", [-1, 2])
@pytest.mark.parametrize("num_classes", [1, 2])
def test_a_class_the_model_does_not_have_is_refused(
    tmp_path: Path, num_classes: int, target: int
) -> None:
    run_dir = _make_run_dir(tmp_path, num_classes=num_classes)
    input_dir = _make_input_dir(tmp_path, n=1)
    request = GradCamRequest(input_dir=str(input_dir), target_class=target)
    with pytest.raises(ValueError, match="de 0 a 1"):
        _execute_run_gradcam(run_dir, request)


def _make_regression_run_dir(tmp: Path) -> Path:
    from visionforge.models.regression_factory import RegressionModelFactory
    from visionforge.utils.regression_config import RegressionModelConfig

    run_dir = tmp / "models" / "reg1" / "20260604_120000_000000"
    run_dir.mkdir(parents=True)
    model = RegressionModelFactory.create(
        RegressionModelConfig(name="resnet18", num_targets=2, pretrained=False)
    )
    ckpt = run_dir / "best_model.pth"
    torch.save(model.state_dict(), ckpt)
    run_json = {
        "id": "reg1_20260604_120000_000000",
        "experiment": "reg1",
        "status": "completed",
        "config": {
            "name": "reg1",
            "task": "regression",
            "model": {"name": "resnet18", "num_targets": 2, "pretrained": False},
            "data": {"base_dir": str(tmp), "transforms": {"image_size": 32}},
        },
        "artifacts": {"model": str(ckpt), "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    return run_dir


def _make_segmentation_run_dir(tmp: Path) -> Path:
    from visionforge.models.segmentation_factory import SegmentationModelFactory
    from visionforge.utils.segmentation_config import SegmentationModelConfig

    run_dir = tmp / "models" / "seg1" / "20260604_120000_000000"
    run_dir.mkdir(parents=True)
    model = SegmentationModelFactory.create(
        SegmentationModelConfig(
            name="lraspp_mobilenet_v3_large", num_classes=3, pretrained=False
        )
    )
    ckpt = run_dir / "best_model.pth"
    torch.save(model.state_dict(), ckpt)
    run_json = {
        "id": "seg1_20260604_120000_000000",
        "experiment": "seg1",
        "status": "completed",
        "config": {
            "name": "seg1",
            "task": "segmentation",
            "model": {
                "name": "lraspp_mobilenet_v3_large",
                "num_classes": 3,
                "pretrained": False,
            },
            "data": {"base_dir": str(tmp), "image_size": 64},
        },
        "artifacts": {"model": str(ckpt), "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    return run_dir


class TestRegressionGradcam:
    def test_saliency_overlays_with_value_label(self, tmp_path: Path) -> None:
        run_dir = _make_regression_run_dir(tmp_path)
        input_dir = _make_input_dir(tmp_path, n=2)
        resp = _execute_run_gradcam(
            run_dir, GradCamRequest(input_dir=str(input_dir), num_samples=2)
        )
        assert resp.count == 2
        for item in resp.items:
            assert Path(item.overlay).is_file()
            assert item.predicted_class is None
            assert item.prediction is not None
            assert item.prediction.startswith("pred=")


class TestSegmentationGradcam:
    def test_per_class_cam_overlays(self, tmp_path: Path) -> None:
        run_dir = _make_segmentation_run_dir(tmp_path)
        input_dir = _make_input_dir(tmp_path, n=2)
        resp = _execute_run_gradcam(
            run_dir,
            GradCamRequest(input_dir=str(input_dir), num_samples=2, target_class=1),
        )
        assert resp.count == 2
        for item in resp.items:
            assert Path(item.overlay).is_file()
            assert item.predicted_class == 1  # the requested target class
            assert item.prediction is not None
            assert "class 1" in item.prediction

    def test_the_whole_image_goes_in_as_in_the_evaluation(self, tmp_path: Path) -> None:
        """A 96x32 image, white at the sides: a centre crop sees only black."""
        pixels = np.zeros((32, 96, 3), dtype=np.uint8)
        pixels[:, :32] = pixels[:, 64:] = 255
        for folder, array in (("images", pixels), ("masks", pixels[..., 0] // 255)):
            (tmp_path / folder).mkdir()
            Image.fromarray(array).save(tmp_path / folder / "x.png")
        data = json.loads(
            (_make_segmentation_run_dir(tmp_path) / "run.json").read_text("utf-8")
        )
        steps = {"steps": [{"kind": "gaussian_blur", "params": {"radius": 1.0}}]}
        data["config"]["data"]["preprocessing"] = steps
        evaluated, _ = SegmentationDataset(
            tmp_path / "images",
            tmp_path / "masks",
            image_size=64,
            ignore_index=255,
            transform_cfg=TransformConfig(),
            preprocessing_cfg=PreprocessingConfig.model_validate(steps),
            is_train=False,
        )[0]

        setup = build_gradcam(
            data, target_index=1, checkpoint=data["artifacts"]["model"]
        )

        with Image.open(tmp_path / "images" / "x.png") as image:
            explained = setup.transform(image.convert("RGB"))
        assert torch.equal(explained, evaluated)


class TestClassNamesSurviveARename:
    """Recovering them from the training folder breaks when a dataset moves."""

    def test_recorded_names_are_used_even_with_the_folder_gone(self) -> None:
        from visionforge.gui.api.evaluation_routes import _gradcam_class_names

        data = {
            "class_names": ["defect", "longberry", "peaberry", "premium"],
            "config": {
                "task": "multiclass",
                "data": {"base_dir": "/dataset/that/was/renamed"},
            },
        }

        assert _gradcam_class_names(data) == [
            "defect",
            "longberry",
            "peaberry",
            "premium",
        ]

    def test_falls_back_to_the_folder_for_runs_written_before(self, tmp_path) -> None:
        base = tmp_path / "ds"
        for cls in ("b_class", "a_class"):
            (base / "train" / cls).mkdir(parents=True)

        from visionforge.gui.api.evaluation_routes import _gradcam_class_names

        data = {"config": {"task": "multiclass", "data": {"base_dir": str(base)}}}

        # Sorted, because that is the order ImageFolder assigned at training time.
        assert _gradcam_class_names(data) == ["a_class", "b_class"]

    def test_an_empty_recorded_list_does_not_shadow_the_folder(self, tmp_path) -> None:
        base = tmp_path / "ds"
        (base / "train" / "only").mkdir(parents=True)

        from visionforge.gui.api.evaluation_routes import _gradcam_class_names

        data = {
            "class_names": [],
            "config": {"task": "multiclass", "data": {"base_dir": str(base)}},
        }

        assert _gradcam_class_names(data) == ["only"]


class TestGradCamRoute:
    @staticmethod
    def _setup(tmp_path, monkeypatch, raises):  # type: ignore[no-untyped-def]
        import json

        from fastapi.testclient import TestClient

        from visionforge.gui.api import evaluation_routes
        from visionforge.gui.api import routes as routes_mod
        from visionforge.gui.server import app

        run_dir = tmp_path / "models" / "e" / "20260923_000000_000000"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(
            json.dumps({"experiment": "e", "config": {"task": "multiclass"}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(routes_mod, "_MODELS_DIR", tmp_path / "models")

        calls: list[Path] = []

        def boom(got_run_dir, _req):  # type: ignore[no-untyped-def]
            calls.append(got_run_dir)
            raise raises

        monkeypatch.setattr(evaluation_routes, "_execute_run_gradcam", boom)
        return TestClient(app), run_dir, calls

    def test_an_unknown_run_is_a_404(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        client, _, _ = self._setup(tmp_path, monkeypatch, RuntimeError())

        resp = client.post("/api/runs/nope/gradcam", json={"input_dir": "x"})

        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "exc", [FileNotFoundError("sem imagens"), ValueError("pasta errada")]
    )
    def test_user_errors_are_400(self, tmp_path, monkeypatch, exc) -> None:  # type: ignore[no-untyped-def]
        client, run_dir, calls = self._setup(tmp_path, monkeypatch, exc)

        resp = client.post(f"/api/runs/{run_dir.name}/gradcam", json={"input_dir": "x"})

        assert resp.status_code == 400
        assert resp.json()["detail"] == str(exc)
        assert calls == [run_dir]

    def test_anything_else_is_a_500_that_names_the_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, run_dir, calls = self._setup(
            tmp_path, monkeypatch, RuntimeError("cuda oom")
        )

        resp = client.post(f"/api/runs/{run_dir.name}/gradcam", json={"input_dir": "x"})

        assert resp.status_code == 500
        assert resp.json()["detail"] == (
            "Algo deu errado no servidor. Detalhe técnico: RuntimeError: cuda oom"
        )
        assert calls == [run_dir]
