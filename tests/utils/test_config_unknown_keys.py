"""A key the schema does not know is named in a warning, not dropped in silence."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from loguru import logger

from visionforge.utils.anomaly_config import load_anomaly_config
from visionforge.utils.config import load_config
from visionforge.utils.detection_config import load_detection_config
from visionforge.utils.regression_config import load_regression_config
from visionforge.utils.segmentation_config import load_segmentation_config

_LOADERS: dict[str, Callable[[Path], Any]] = {
    "multiclass": load_config,
    "regression": load_regression_config,
    "segmentation": load_segmentation_config,
    "anomaly": load_anomaly_config,
    "detection": load_detection_config,
}
_DATA: dict[str, Any] = {"regression": {"target_columns": ["target"]}}


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(sink)


def _write(tmp_path: Path, task: str, raw: dict[str, Any]) -> Path:
    data = {"base_dir": str(tmp_path), **_DATA.get(task, {}), **raw.pop("data", {})}
    path = tmp_path / "exp.yaml"
    path.write_text(
        yaml.safe_dump({"task": task, "data": data, **raw}), encoding="utf-8"
    )
    return path


@pytest.mark.parametrize("task", list(_LOADERS))
@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ({"training": {"learing_rate": 0.0001, "epochs": 5}}, "training.learing_rate"),
        ({"trainig_opts": {"epochs": 5}}, "trainig_opts"),
        ({"data": {"transform": {"image_size": 64}}}, "data.transform"),
    ],
)
def test_an_unknown_key_is_named_and_the_config_still_loads(
    tmp_path: Path, warnings: list[str], task: str, raw: dict[str, Any], key: str
) -> None:
    _LOADERS[task](_write(tmp_path, task, dict(raw)))

    [message] = warnings
    assert f"'{key}'" in message


def test_every_unknown_key_is_reported_at_any_depth(
    tmp_path: Path, warnings: list[str]
) -> None:
    raw: dict[Any, Any] = {"data": {"transforms": {"flip": False}}, "seed": 1, 2: "x"}

    load_config(_write(tmp_path, "multiclass", raw))

    text = "".join(warnings)
    assert all(f"'{key}'" in text for key in ("data.transforms.flip", "seed", "2"))


def test_known_keys_aliases_and_free_mappings_are_not_reported(
    tmp_path: Path, warnings: list[str]
) -> None:
    checkpoint = tmp_path / "m.pth"
    checkpoint.write_bytes(b"x")
    onnx = {"checkpoint_path": str(checkpoint), "output_onnx": "m.onnx"}
    for name in ("validate", "run_validate"):
        raw = {
            "data": {
                "preprocessing": {"steps": [{"kind": "gaussian_blur", "radius": 1.5}]}
            },
            "grid_search": {"hyperparameters": {"training.learning_rate": [0.1]}},
            "random_search": None,
            "export_onnx": {**onnx, name: False},
        }
        config = load_config(_write(tmp_path, "multiclass", raw))
        assert config.export_onnx is not None
        assert config.export_onnx.run_validate is False

    assert warnings == []


@pytest.mark.parametrize(
    "example", sorted((Path(__file__).parents[2] / "configs").glob("*.yaml"))
)
def test_the_example_configs_have_no_unknown_key(
    tmp_path: Path,
    warnings: list[str],
    example: Path,
) -> None:
    raw = yaml.safe_load(example.read_text(encoding="utf-8"))
    raw["data"]["base_dir"] = str(tmp_path)
    copy = tmp_path / "example.yaml"
    copy.write_text(yaml.safe_dump(raw), encoding="utf-8")

    _LOADERS[raw["task"] if raw["task"] in _LOADERS else "multiclass"](copy)

    assert warnings == []
