"""Folder batch prediction for segmentation runs, against a real U-Net checkpoint.

The U-Net's 1x1 output conv is zeroed and its bias favours class 2, so every
pixel of every image is predicted as class 2: the masks and fractions written
are known exactly, not just parseable.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from visionforge.gui.api.schemas import BatchPredictRequest

_NUM_CLASSES = 3


def _write_image(path: Path, size: tuple[int, int] = (40, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 80, 40)).save(path)


@pytest.fixture(scope="module")
def seg_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A segmentation run.json + U-Net checkpoint that predicts class 2 everywhere."""
    from visionforge.models.segmentation_factory import SegmentationModelFactory, UNet
    from visionforge.utils.segmentation_config import SegmentationModelConfig

    root: Path = tmp_path_factory.mktemp("seg")
    base_dir = root / "ds"
    base_dir.mkdir()
    run_dir = root / "models" / "seg1" / "20261213_120000_000000"
    ckpt = run_dir / "weights" / "best.pth"
    ckpt.parent.mkdir(parents=True)

    model_cfg = {"name": "unet", "num_classes": _NUM_CLASSES, "pretrained": False}
    model = SegmentationModelFactory.create(
        SegmentationModelConfig.model_validate(model_cfg)
    )
    assert isinstance(model, UNet)
    assert model.outc.bias is not None
    with torch.no_grad():
        model.outc.weight.zero_()
        model.outc.bias.copy_(torch.tensor([0.0, 0.0, 5.0]))
    torch.save(model.state_dict(), ckpt)

    run_json = {
        "id": "seg1_20261213_120000_000000",
        "experiment": "seg1",
        "status": "completed",
        "run_dir": str(run_dir.resolve()),
        "config": {
            "name": "seg1",
            "task": "segmentation",
            "model": model_cfg,
            "data": {"base_dir": str(base_dir), "image_size": 32, "num_workers": 0},
            "training": {"epochs": 1, "batch_size": 2},
        },
        "metrics": {"test_miou": 0.5},
        "history": [],
        "artifacts": {"model": str(ckpt.resolve()), "graphics": []},
        "tests": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    return run_dir


def _run_record(run_dir: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(
        (run_dir / "run.json").read_text(encoding="utf-8")
    )
    return record


class TestSegmentationBatchPredict:
    def test_writes_index_masks_at_source_size_and_fraction_csv(
        self, seg_run: Path, tmp_path: Path
    ) -> None:
        from visionforge.gui.api.torch_batch_predict import (
            batch_predict_segmentation_run,
        )

        inbox = tmp_path / "inbox"
        _write_image(inbox / "a.png", size=(40, 24))
        _write_image(inbox / "x" / "img.jpg", size=(33, 50))
        # Same stem in another folder: the mirrored layout keeps both masks.
        _write_image(inbox / "y" / "img.png", size=(16, 16))
        out_csv = tmp_path / "out" / "preds.csv"

        summary = batch_predict_segmentation_run(
            run_name=seg_run.name,
            data=_run_record(seg_run),
            input_dir=inbox,
            output_csv=out_csv,
            recursive=True,
        )

        assert summary.total_processed == 3
        assert summary.failed_files == []
        with out_csv.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == [
                "filename",
                "mask_path",
                "fraction_0",
                "fraction_1",
                "fraction_2",
            ]
            rows = {
                Path(r["filename"]).relative_to(inbox).as_posix(): r for r in reader
            }

        masks_dir = tmp_path / "out" / "preds_masks"
        expected = {
            "a.png": (masks_dir / "a.png", (40, 24)),
            "x/img.jpg": (masks_dir / "x" / "img.png", (33, 50)),
            "y/img.png": (masks_dir / "y" / "img.png", (16, 16)),
        }
        assert set(rows) == set(expected)
        for name, (mask_path, size) in expected.items():
            row = rows[name]
            assert Path(row["mask_path"]) == mask_path
            assert (row["fraction_0"], row["fraction_1"], row["fraction_2"]) == (
                "0.000000",
                "0.000000",
                "1.000000",
            )
            with Image.open(mask_path) as mask:
                # The segmentation dataset reads single-channel id masks.
                assert mask.mode == "L"
                assert mask.size == size
                assert np.unique(np.array(mask)).tolist() == [2]

    def test_two_images_sharing_a_mask_name_are_refused_before_writing(
        self, seg_run: Path, tmp_path: Path
    ) -> None:
        from visionforge.gui.api.torch_batch_predict import (
            batch_predict_segmentation_run,
        )

        inbox = tmp_path / "inbox"
        _write_image(inbox / "a.jpg")
        _write_image(inbox / "a.png")
        out_csv = tmp_path / "out" / "preds.csv"

        with pytest.raises(ValueError, match=r"a\.jpg.*a\.png"):
            batch_predict_segmentation_run(
                run_name=seg_run.name,
                data=_run_record(seg_run),
                input_dir=inbox,
                output_csv=out_csv,
                recursive=False,
            )

        assert not (tmp_path / "out").exists()

    def test_dispatch_returns_the_batch_contract(
        self, seg_run: Path, tmp_path: Path
    ) -> None:
        from visionforge.gui.api.evaluation_routes import _execute_batch_predict

        inbox = tmp_path / "inbox"
        _write_image(inbox / "good.png")
        (inbox / "broken.png").write_bytes(b"not a real image")

        resp = _execute_batch_predict(
            seg_run, BatchPredictRequest(input_dir=str(inbox), recursive=False)
        )

        assert resp.total_processed == 1
        assert resp.failed_count == 1
        assert [Path(p).name for p in resp.failed_files] == ["broken.png"]
        out = Path(resp.output_csv)
        assert out.parent == (seg_run / "predictions").resolve()
        assert (out.parent / f"{out.stem}_masks" / "good.png").is_file()

    def test_a_run_without_checkpoint_is_refused(
        self, seg_run: Path, tmp_path: Path
    ) -> None:
        from visionforge.gui.api.torch_batch_predict import (
            batch_predict_segmentation_run,
        )

        data = _run_record(seg_run)
        data["artifacts"]["model"] = None
        inbox = tmp_path / "inbox"
        _write_image(inbox / "a.png")

        with pytest.raises(FileNotFoundError, match=seg_run.name):
            batch_predict_segmentation_run(
                run_name=seg_run.name,
                data=data,
                input_dir=inbox,
                output_csv=tmp_path / "preds.csv",
                recursive=False,
            )


class TestIndexMaskHelpers:
    def test_ids_are_resized_nearest_and_kept_exact(self, tmp_path: Path) -> None:
        from visionforge.gui.api.torch_batch_predict import _save_index_mask

        ids = torch.tensor([[0, 1], [2, 1]])
        path = tmp_path / "m" / "a.png"

        saved = _save_index_mask(ids, (4, 4), 3, path)

        expected = np.kron(np.array([[0, 1], [2, 1]]), np.ones((2, 2), dtype=int))
        assert saved.tolist() == expected.tolist()
        with Image.open(path) as mask:
            assert mask.mode == "L"
            assert np.array(mask).tolist() == expected.tolist()

    def test_more_than_256_classes_are_saved_as_16_bit(self, tmp_path: Path) -> None:
        """An 8-bit PNG would wrap class 299 to 43."""
        from visionforge.gui.api.torch_batch_predict import _save_index_mask

        ids = torch.tensor([[0, 299]])
        path = tmp_path / "wide.png"

        _save_index_mask(ids, (2, 1), 300, path)

        with Image.open(path) as mask:
            assert np.array(mask).tolist() == [[0, 299]]

    def test_class_fractions_cover_every_class(self) -> None:
        from visionforge.gui.api.torch_batch_predict import _class_fractions

        ids = np.array([[0, 0], [2, 0]])

        assert _class_fractions(ids, 3) == {
            "fraction_0": "0.750000",
            "fraction_1": "0.000000",
            "fraction_2": "0.250000",
        }
