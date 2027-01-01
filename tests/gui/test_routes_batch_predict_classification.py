"""Batch prediction of a classification run, with a real checkpoint."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from visionforge.gui.api.evaluation_routes import _execute_batch_predict
from visionforge.gui.api.schemas import BatchPredictRequest
from visionforge.models.factory import ModelFactory
from visionforge.utils.config import ModelConfig


def _make_run_dir(tmp: Path) -> Path:
    run_dir = tmp / "run"
    run_dir.mkdir()
    model = ModelFactory.create(
        ModelConfig(name="resnet18", num_classes=2, pretrained=False)
    )
    checkpoint = run_dir / "best_model.pth"
    torch.save(model.state_dict(), checkpoint)
    record = {
        "config": {
            "name": "e",
            "task": "multiclass",
            "model": {"name": "resnet18", "num_classes": 2, "pretrained": False},
            "data": {"base_dir": str(tmp), "transforms": {"image_size": 32}},
        },
        "artifacts": {"model": str(checkpoint)},
    }
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


@pytest.mark.parametrize("ext", [".tif", ".webp"])
def test_reads_the_formats_training_reads(tmp_path: Path, ext: str) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    names = ["a.png", f"b{ext}", f"c{ext}"]
    for name in names:
        Image.new("RGB", (40, 40), (90, 120, 30)).save(folder / name)

    resp = _execute_batch_predict(
        _make_run_dir(tmp_path), BatchPredictRequest(input_dir=str(folder))
    )

    assert (resp.total_processed, resp.failed_count) == (3, 0)
    with open(resp.output_csv, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [Path(row["filename"]).name for row in rows] == names
