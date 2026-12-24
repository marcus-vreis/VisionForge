"""Configs written by 0.x releases migrate to the current schema (ADR-039).

Every fixture in ``fixtures/config_releases/`` is a file a release shipped or a
run of that release wrote, copied verbatim from its git tag (the tag and path
are in ``RELEASES`` and in the first line of each YAML). The steps of
``migrate_config_dict`` so far (v1 -> v2, ADR-158; v2 -> v3, ADR-242) change
no shape: the fields they added have defaults that keep an old file training
as written. So each test checks that a real file reaches the current version,
validates in the current schema and keeps every value it wrote.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from visionforge.utils.anomaly_config import load_anomaly_config
from visionforge.utils.config import (
    CURRENT_SCHEMA_VERSION,
    load_config,
    migrate_config_dict,
)
from visionforge.utils.detection_config import load_detection_config
from visionforge.utils.regression_config import load_regression_config
from visionforge.utils.segmentation_config import load_segmentation_config

_FIXTURES = Path(__file__).parent / "fixtures" / "config_releases"


@dataclass(frozen=True)
class Release:
    """A config file from a 0.x release and the loader its task uses."""

    fixture: str
    tag: str
    source: str
    written_version: int | None  # ``None``: the file has no ``schema_version``
    loader: Callable[[Path], BaseModel]

    @property
    def schema_version(self) -> int:
        """The schema the file belongs to; no field means v1 (ADR-039)."""
        return 1 if self.written_version is None else self.written_version


RELEASES = [
    Release(
        "v0.19.0_synthetic_test.yaml",
        "v0.19.0",
        "configs/synthetic_test.yaml",
        None,
        load_config,
    ),
    Release(
        "v0.19.0_regression.yaml",
        "v0.19.0",
        "configs/regression.yaml",
        None,
        load_regression_config,
    ),
    Release(
        "v0.19.0_segmentation.yaml",
        "v0.19.0",
        "configs/segmentation.yaml",
        None,
        load_segmentation_config,
    ),
    Release(
        "v0.19.0_anomaly.yaml",
        "v0.19.0",
        "configs/anomaly.yaml",
        None,
        load_anomaly_config,
    ),
    Release(
        "v0.19.0_detection.yaml",
        "v0.19.0",
        "configs/detection.yaml",
        None,
        load_detection_config,
    ),
    Release(
        "v0.19.0_baseline.yaml", "v0.19.0", "configs/baseline.yaml", 1, load_config
    ),
    # The `config` block of a run.json a v1 build wrote. `visionforge
    # reproduce` writes this block back to a YAML and loads it.
    Release(
        "v0.22.0_seed_variance_run.json",
        "v0.22.0",
        "research/seed_variance/runs/seedvar_beans_convnext_tiny_baseline_s0.json",
        1,
        load_config,
    ),
    Release(
        "v0.22.0_workflow_benchmark_seg.yaml",
        "v0.22.0",
        "research/workflow_benchmark/results/real-v1/seg/seed37/vf/config.yaml",
        1,
        load_segmentation_config,
    ),
    Release(
        "v0.22.0_workflow_benchmark_det.yaml",
        "v0.22.0",
        "research/workflow_benchmark/results/real-v1/det/seed37/vf/config.yaml",
        1,
        load_detection_config,
    ),
    Release(
        "v0.22.3_baseline.yaml", "v0.22.3", "configs/baseline.yaml", 2, load_config
    ),
]


def _read(release: Release) -> dict[str, Any]:
    text = (_FIXTURES / release.fixture).read_text(encoding="utf-8")
    if release.fixture.endswith(".json"):
        config: dict[str, Any] = json.loads(text)["config"]
        return config
    raw: dict[str, Any] = yaml.safe_load(text)
    return raw


def _on_this_machine(raw: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """The file with its dataset paths moved to ``tmp_path``.

    The validators require the dataset to exist; nothing else changes.
    """
    data = dict(raw["data"])
    if "base_dir" in data:
        data["base_dir"] = str(tmp_path)
    if "data_yaml" in data:
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text("path: .\n", encoding="utf-8")
        data["data_yaml"] = str(data_yaml)
    return {**raw, "data": data}


def _load(release: Release, raw: dict[str, Any], tmp_path: Path) -> BaseModel:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return release.loader(path)


def _leaves(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, (*path, key))
    else:
        yield path, value


def _same(written: Any, loaded: Any) -> bool:
    """Equal, or the same path: a Path field dumps with the OS separator."""
    if written == loaded:
        return True
    return (
        isinstance(written, str)
        and isinstance(loaded, str)
        and Path(written) == Path(loaded)
    )


def test_every_schema_below_the_current_one_has_a_real_config() -> None:
    """A schema bump fails here until a real file of the old version is added."""
    covered = {release.schema_version for release in RELEASES}
    assert covered == set(range(1, CURRENT_SCHEMA_VERSION))
    assert None in {release.written_version for release in RELEASES}


@pytest.mark.parametrize("release", RELEASES, ids=lambda r: r.fixture)
class TestReleaseConfigMigrates:
    def test_the_fixture_has_the_version_it_is_listed_with(
        self, release: Release
    ) -> None:
        assert _read(release).get("schema_version") == release.written_version

    def test_migration_only_moves_the_version_to_the_current_one(
        self, release: Release
    ) -> None:
        raw = _read(release)

        migrated = migrate_config_dict(raw)

        assert migrated == {**raw, "schema_version": CURRENT_SCHEMA_VERSION}
        assert raw.get("schema_version") == release.written_version

    def test_it_validates_in_the_current_schema(
        self, release: Release, tmp_path: Path
    ) -> None:
        config = _load(release, _on_this_machine(_read(release), tmp_path), tmp_path)

        assert config.model_dump()["schema_version"] == CURRENT_SCHEMA_VERSION

    def test_every_value_the_file_wrote_survives(
        self, release: Release, tmp_path: Path
    ) -> None:
        raw = _on_this_machine(_read(release), tmp_path)

        dumped = _load(release, raw, tmp_path).model_dump(mode="json")

        changed = []
        for path, written in _leaves(raw):
            loaded: Any = dumped
            for key in path:
                loaded = loaded.get(key) if isinstance(loaded, dict) else None
            if path != ("schema_version",) and not _same(written, loaded):
                changed.append((".".join(path), written, loaded))
        assert changed == []

    def test_the_migrated_config_loads_again_unchanged(
        self, release: Release, tmp_path: Path
    ) -> None:
        raw = _on_this_machine(_read(release), tmp_path)
        first = _load(release, raw, tmp_path).model_dump(mode="json")

        second = _load(release, first, tmp_path).model_dump(mode="json")

        assert second == first
