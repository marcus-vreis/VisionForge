from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _write_image(path: Path, size: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color=(120, 80, 40)).save(path)


def _make_regression_run(tmp_path: Path) -> Path:
    """Build a real regression run.json + random-init checkpoint on disk."""
    from visionforge.models.regression_factory import RegressionModelFactory
    from visionforge.utils.regression_config import RegressionModelConfig

    base_dir = tmp_path / "ds"
    base_dir.mkdir(parents=True, exist_ok=True)

    run_dir = tmp_path / "models" / "reg1" / "20260601_120000_000000"
    ckpt = run_dir / "weights" / "best.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    model = RegressionModelFactory.create(
        RegressionModelConfig(name="resnet18", num_targets=2, pretrained=False)
    )
    torch.save(model.state_dict(), ckpt)

    config = {
        "name": "reg1",
        "task": "regression",
        "model": {"name": "resnet18", "num_targets": 2, "pretrained": False},
        "data": {
            "base_dir": str(base_dir),
            "target_columns": ["height", "weight"],
            "transforms": {"image_size": 64},
        },
        "training": {"epochs": 1},
    }
    run_json = {
        "id": "reg1_20260601_120000_000000",
        "experiment": "reg1",
        "status": "completed",
        "run_dir": str(run_dir.resolve()),
        "config": config,
        "metrics": {"r2": 0.8},
        "history": [],
        "artifacts": {"model": str(ckpt.resolve()), "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    return run_dir


class TestRegressionBatchPredict:
    def test_writes_target_columns_csv(self, tmp_path: Path) -> None:
        from visionforge.gui.api.evaluation_routes import _execute_batch_predict
        from visionforge.gui.api.schemas import BatchPredictRequest

        run_dir = _make_regression_run(tmp_path)
        inbox = tmp_path / "inbox"
        _write_image(inbox / "a.png")
        _write_image(inbox / "b.png")

        resp = _execute_batch_predict(
            run_dir, BatchPredictRequest(input_dir=str(inbox), recursive=False)
        )

        assert resp.total_processed == 2
        assert resp.failed_count == 0

        out = Path(resp.output_csv)
        assert out.exists()
        with out.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ["filename", "height", "weight"]
            rows = list(reader)
        assert len(rows) == 2
        # every target column holds a parseable float prediction
        for row in rows:
            float(row["height"])
            float(row["weight"])


@pytest.mark.parametrize("steps", [[], [{"kind": "grayscale"}]])
def test_the_folder_goes_through_the_filters_the_run_was_scored_with(
    tmp_path: Path, steps: list[dict[str, str]]
) -> None:
    from visionforge.core.regression_data import RegressionDataModule
    from visionforge.gui.api.torch_batch_predict import batch_predict_regression_run
    from visionforge.models.regression_factory import RegressionModelFactory
    from visionforge.utils.regression_config import RegressionConfig

    images = tmp_path / "ds" / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        pixels = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(images / f"{i}.png")
    rows = "image,target\n" + "".join(f"{i}.png,{i}\n" for i in range(3))
    for split in ("train", "val", "test"):
        (tmp_path / "ds" / f"{split}.csv").write_text(rows, encoding="utf-8")
    cfg = RegressionConfig.model_validate(
        {
            "model": {"pretrained": False},
            "data": {
                "base_dir": str(tmp_path / "ds"),
                "num_workers": 0,
                "pin_memory": False,
                "transforms": {"image_size": 32},
                "preprocessing": {"steps": steps},
            },
            "output": {"models_dir": str(tmp_path / "out")},
            "device": {"kind": "cpu"},
        }
    )
    torch.manual_seed(0)
    model = RegressionModelFactory.create(cfg.model).eval()
    torch.save(model.state_dict(), tmp_path / "m.pth")
    loader = RegressionDataModule(cfg).test_loader()
    assert loader is not None
    batch, _ = next(iter(loader))
    with torch.no_grad():
        expected = model(batch).squeeze(1).tolist()  # what test_* metrics score

    batch_predict_regression_run(
        run_name="r",
        data={
            "config": cfg.model_dump(mode="json"),
            "artifacts": {"model": str(tmp_path / "m.pth")},
        },
        input_dir=images,
        output_csv=tmp_path / "pred.csv",
        recursive=False,
    )

    with (tmp_path / "pred.csv").open(encoding="utf-8") as f:
        got = [float(r["target"]) for r in csv.DictReader(f)]
    assert got == pytest.approx(expected, abs=1e-4)


class TestBatchPredictUnsupportedTasks:
    @staticmethod
    def _make_run(tmp_path: Path, task: str) -> Path:
        run_dir = tmp_path / "models" / task / "20260601_120000_000000"
        run_dir.mkdir(parents=True)
        run_json = {
            "config": {"name": task, "task": task, "model": {"name": "x"}},
            "artifacts": {"model": str(run_dir / "best.pt")},
        }
        (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
        return run_dir

    # Segmentation writes masks + fractions (test_routes_batch_predict_segmentation);
    # detection has no per-image output yet and is still refused.
    @pytest.mark.parametrize("task", ["detection"])
    def test_unsupported_task_is_rejected(self, tmp_path: Path, task: str) -> None:
        from visionforge.gui.api.evaluation_routes import _execute_batch_predict
        from visionforge.gui.api.schemas import BatchPredictRequest

        run_dir = self._make_run(tmp_path, task)
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        request = BatchPredictRequest(input_dir=str(inbox))
        with pytest.raises(ValueError, match=task):
            _execute_batch_predict(run_dir, request)
