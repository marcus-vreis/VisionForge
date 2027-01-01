from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch
from PIL import Image

from visionforge.core.data import _build_transforms
from visionforge.core.regression_data import (
    RegressionCsvDataset,
    RegressionDataModule,
)
from visionforge.utils.config import TransformConfig
from visionforge.utils.messages import using_lang
from visionforge.utils.regression_config import RegressionConfig


@pytest.fixture(autouse=True)
def _portuguese_messages():  # type: ignore[no-untyped-def]
    """The asserts below match the Portuguese wording; pin it, whatever ran before."""
    with using_lang("pt"):
        yield


def _make_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (120, 120, 120)).save(path)


@pytest.fixture
def regression_root(tmp_path: Path) -> Path:
    """A CSV-manifest regression dataset with tiny RGB images."""
    images = tmp_path / "images"
    rows = {"train": ["a", "b", "c"], "val": ["d", "e"], "test": ["f"]}
    for split, names in rows.items():
        lines = ["image,target"]
        for i, name in enumerate(names):
            rel = f"{split}/{name}.png"
            _make_image(images / rel)
            lines.append(f"{rel},{float(i)}")
        (tmp_path / f"{split}.csv").write_text("\n".join(lines), encoding="utf-8")
    return tmp_path


def _config(root: Path, overrides: dict | None = None) -> RegressionConfig:
    raw: dict = {
        "name": "reg",
        "model": {"name": "resnet18", "num_targets": 1, "pretrained": False},
        "data": {
            "base_dir": str(root),
            "target_columns": ["target"],
            "num_workers": 0,
            "transforms": {"image_size": 32},
        },
        "training": {"epochs": 1, "batch_size": 2, "learning_rate": 0.001},
    }
    if overrides:
        raw["data"].update(overrides)
    return RegressionConfig.model_validate(raw)


def _transform() -> object:
    return _build_transforms(TransformConfig(image_size=32), is_train=False)


# ── RegressionCsvDataset ──────────────────────────────────────────────────────


class TestRegressionCsvDataset:
    def test_yields_image_and_target_tensors(self, regression_root: Path) -> None:
        ds = RegressionCsvDataset(
            regression_root / "train.csv",
            regression_root / "images",
            "image",
            ["target"],
            _transform(),  # type: ignore[arg-type]
        )
        assert len(ds) == 3
        image, target = ds[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 32, 32)
        assert target.dtype == torch.float32
        assert target.shape == (1,)

    def test_multi_target_vector(self, tmp_path: Path) -> None:
        _make_image(tmp_path / "images" / "x.png")
        (tmp_path / "train.csv").write_text(
            "image,a,b\nx.png,1.5,2.5\n", encoding="utf-8"
        )
        ds = RegressionCsvDataset(
            tmp_path / "train.csv",
            tmp_path / "images",
            "image",
            ["a", "b"],
            _transform(),  # type: ignore[arg-type]
        )
        _, target = ds[0]
        assert target.tolist() == [1.5, 2.5]

    def test_a_manifest_saved_by_excel_is_read(self, regression_root: Path) -> None:
        """Excel's "CSV UTF-8" opens with a byte order mark."""
        manifest = regression_root / "val.csv"
        text = manifest.read_text(encoding="utf-8")
        manifest.write_text(text, encoding="utf-8-sig")
        data = RegressionCsvDataset(
            manifest,
            regression_root / "images",
            "image",
            ["target"],
            _transform(),  # type: ignore[arg-type]
        )
        assert [data[i][1].tolist() for i in range(len(data))] == [[0.0], [1.0]]

    def test_missing_csv_raises(self, tmp_path: Path) -> None:
        transform = _transform()
        with pytest.raises(
            FileNotFoundError, match="Manifest de regressão não encontrado"
        ):
            RegressionCsvDataset(
                tmp_path / "nope.csv",
                tmp_path,
                "image",
                ["target"],
                transform,  # type: ignore[arg-type]
            )

    def test_missing_column_raises(self, tmp_path: Path) -> None:
        (tmp_path / "m.csv").write_text("image,wrong\nx.png,1\n", encoding="utf-8")
        transform = _transform()
        with pytest.raises(ValueError, match=r"não tem a\(s\) coluna"):
            RegressionCsvDataset(
                tmp_path / "m.csv",
                tmp_path,
                "image",
                ["target"],
                transform,  # type: ignore[arg-type]
            )

    def test_non_numeric_target_raises(self, tmp_path: Path) -> None:
        (tmp_path / "m.csv").write_text(
            "image,target\nx.png,notanumber\n", encoding="utf-8"
        )
        transform = _transform()
        with pytest.raises(ValueError, match="alvo não numérico"):
            RegressionCsvDataset(
                tmp_path / "m.csv",
                tmp_path,
                "image",
                ["target"],
                transform,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("cell", ["nan", "inf", "-inf", "NaN"])
    def test_non_finite_target_raises_with_its_row(
        self, tmp_path: Path, cell: str
    ) -> None:
        """float() accepts 'nan' and 'inf'; a non-finite target would turn every
        metric of the split into NaN (and used to fake a finite R²)."""
        (tmp_path / "m.csv").write_text(
            f"image,target\na.png,1.0\nb.png,{cell}\n", encoding="utf-8"
        )
        transform = _transform()
        with pytest.raises(ValueError, match=r"linha 3.*'target'.*não finito"):
            RegressionCsvDataset(
                tmp_path / "m.csv",
                tmp_path,
                "image",
                ["target"],
                transform,  # type: ignore[arg-type]
            )

    def test_empty_manifest_raises(self, tmp_path: Path) -> None:
        (tmp_path / "m.csv").write_text("image,target\n", encoding="utf-8")
        transform = _transform()
        with pytest.raises(ValueError, match="no rows"):
            RegressionCsvDataset(
                tmp_path / "m.csv",
                tmp_path,
                "image",
                ["target"],
                transform,  # type: ignore[arg-type]
            )


# ── RegressionDataModule ──────────────────────────────────────────────────────


class TestRegressionDataModule:
    def test_loaders_yield_batches(self, regression_root: Path) -> None:
        dm = RegressionDataModule(_config(regression_root))
        images, targets = next(iter(dm.train_loader()))
        assert images.shape[1:] == (3, 32, 32)
        assert targets.shape[1:] == (1,)
        assert images.shape[0] == targets.shape[0]

    def test_val_loader_present(self, regression_root: Path) -> None:
        dm = RegressionDataModule(_config(regression_root))
        assert sum(len(t) for _, t in dm.val_loader()) == 2

    def test_test_loader_present_when_csv_exists(self, regression_root: Path) -> None:
        dm = RegressionDataModule(_config(regression_root))
        loader = dm.test_loader()
        assert loader is not None
        assert sum(len(t) for _, t in loader) == 1

    def test_test_loader_none_when_absent(self, regression_root: Path) -> None:
        (regression_root / "test.csv").unlink()
        dm = RegressionDataModule(_config(regression_root))
        assert dm.test_loader() is None

    def test_small_dataset_downgrades_workers(self, regression_root: Path) -> None:
        dm = RegressionDataModule(_config(regression_root, {"num_workers": 4}))
        assert dm._num_workers == 0

    def test_training_still_needs_train_csv_up_front(
        self, regression_root: Path
    ) -> None:
        (regression_root / "train.csv").unlink()
        config = _config(regression_root)
        with pytest.raises(
            FileNotFoundError, match=r"Manifest de regressão não encontrado.*train\.csv"
        ):
            RegressionDataModule(config)

    def test_training_still_needs_val_csv_up_front(self, regression_root: Path) -> None:
        (regression_root / "val.csv").unlink()
        config = _config(regression_root)
        with pytest.raises(
            FileNotFoundError, match=r"Manifest de regressão não encontrado.*val\.csv"
        ):
            RegressionDataModule(config)


class TestRegressionDataModuleEvaluationOnly:
    def test_scores_the_test_manifest_without_train_or_val(
        self, regression_root: Path
    ) -> None:
        (regression_root / "train.csv").unlink()
        (regression_root / "val.csv").unlink()
        dm = RegressionDataModule(_config(regression_root), evaluation_only=True)
        loader = dm.test_loader()
        assert loader is not None
        assert sum(len(t) for _, t in loader) == 1

    def test_does_not_read_a_train_manifest_that_is_there(
        self, regression_root: Path
    ) -> None:
        # A train.csv with other columns would raise if it were parsed.
        (regression_root / "train.csv").write_text("other\n1\n", encoding="utf-8")
        dm = RegressionDataModule(_config(regression_root), evaluation_only=True)
        assert dm.test_loader() is not None

    def test_has_no_train_or_val_loader(self, regression_root: Path) -> None:
        dm = RegressionDataModule(_config(regression_root), evaluation_only=True)
        with pytest.raises(RuntimeError, match="train"):
            dm.train_loader()
        with pytest.raises(RuntimeError, match="val"):
            dm.val_loader()

    def test_small_test_set_downgrades_workers(self, regression_root: Path) -> None:
        dm = RegressionDataModule(
            _config(regression_root, {"num_workers": 4}), evaluation_only=True
        )
        assert dm._num_workers == 0

    def test_without_a_test_manifest_there_is_no_loader(
        self, regression_root: Path
    ) -> None:
        (regression_root / "test.csv").unlink()
        dm = RegressionDataModule(
            _config(regression_root, {"num_workers": 4}), evaluation_only=True
        )
        assert dm.test_loader() is None

    def test_dataset_is_picklable(self, regression_root: Path) -> None:
        # DataLoader workers must pickle the dataset under Windows 'spawn'.
        ds = RegressionCsvDataset(
            regression_root / "train.csv",
            regression_root / "images",
            "image",
            ["target"],
            _transform(),  # type: ignore[arg-type]
        )
        restored = pickle.loads(pickle.dumps(ds))
        assert len(restored) == len(ds)
