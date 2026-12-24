"""Configs written by 0.x releases migrate to the current schema (ADR-039).

Every fixture in ``fixtures/config_releases/`` is a file a release shipped or a
run of that release wrote, copied byte for byte from its git tag. The example
configs in ``configs/`` are there for every tag from ``v0.1.0`` to ``v0.24.0``,
one fixture per distinct content: ``Release.tags`` lists the tags that hold it
and ``Release.blob`` is its git object id, so ``git rev-parse <tag>:<source>``
checks the copy. The steps of ``migrate_config_dict`` so far (v1 -> v2, ADR-158;
v2 -> v3, ADR-242) change no shape: the fields they added have defaults that
keep an old file training as written. So each test checks that a real file
reaches the current version, validates in the current schema and keeps every
value it wrote. A field the file leaves out is not covered: it takes the default
of the build that loads it (see the README of the fixtures).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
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

# Every 0.x tag, oldest first. 0.2.0 has a CHANGELOG entry and no tag.
TAGS = tuple(
    """
    v0.1.0 v0.3.0 v0.3.1 v0.4.0 v0.5.0 v0.5.1 v0.6.0 v0.7.0 v0.8.0 v0.9.0 v0.9.1
    v0.10.0 v0.11.0 v0.12.0 v0.13.0 v0.14.0 v0.15.0 v0.16.0 v0.17.0 v0.18.0 v0.18.1
    v0.18.2 v0.19.0 v0.20.0 v0.20.1 v0.20.2 v0.21.0 v0.22.0 v0.22.1 v0.22.2 v0.22.3
    v0.23.0 v0.24.0
    """.split()
)

# The config files each of those tags ships, and the loader of the task of each.
SHIPPED: dict[str, Callable[[Path], BaseModel]] = {
    "configs/baseline.yaml": load_config,
    "configs/synthetic_test.yaml": load_config,
    "configs/regression.yaml": load_regression_config,
    "configs/segmentation.yaml": load_segmentation_config,
    "configs/anomaly.yaml": load_anomaly_config,
    "configs/detection.yaml": load_detection_config,
}


def _tags(first: str, last: str) -> tuple[str, ...]:
    """The tags from ``first`` to ``last``, both included."""
    return TAGS[TAGS.index(first) : TAGS.index(last) + 1]


@dataclass(frozen=True)
class Release:
    """A config file from 0.x releases and the loader its task uses."""

    fixture: str
    tags: tuple[str, ...]  # every tag whose ``source`` is this exact file
    source: str
    blob: str  # ``git rev-parse <tag>:<source>``
    written_version: int | None  # ``None``: the file has no ``schema_version``
    loader: Callable[[Path], BaseModel]

    @property
    def schema_version(self) -> int:
        """The schema the file belongs to; no field means v1 (ADR-039)."""
        return 1 if self.written_version is None else self.written_version


def _shipped(
    fixture: str, first: str, last: str, source: str, blob: str, version: int | None
) -> Release:
    return Release(fixture, _tags(first, last), source, blob, version, SHIPPED[source])


RELEASES = [
    _shipped(
        "v0.1.0_synthetic_test.yaml",
        "v0.1.0",
        "v0.6.0",
        "configs/synthetic_test.yaml",
        "10ed365efd9d8c9072f529562f7d72e2457588dd",
        None,
    ),
    _shipped(
        "v0.19.0_synthetic_test.yaml",
        "v0.7.0",
        "v0.24.0",
        "configs/synthetic_test.yaml",
        "8179e8db5fc07e489ff9784a789be7263055292c",
        None,
    ),
    _shipped(
        "v0.19.0_regression.yaml",
        "v0.1.0",
        "v0.24.0",
        "configs/regression.yaml",
        "466b6ca394286f1f487a13b6ba58ade98f9e7542",
        None,
    ),
    _shipped(
        "v0.19.0_segmentation.yaml",
        "v0.1.0",
        "v0.24.0",
        "configs/segmentation.yaml",
        "4a80fd655953ea62b1383feb2dd3fe080d966b1c",
        None,
    ),
    _shipped(
        "v0.19.0_anomaly.yaml",
        "v0.1.0",
        "v0.24.0",
        "configs/anomaly.yaml",
        "53c552cf285e805507282f96fdc91ea055fbe92c",
        None,
    ),
    _shipped(
        "v0.19.0_detection.yaml",
        "v0.1.0",
        "v0.24.0",
        "configs/detection.yaml",
        "3abc6391e0983a864d48a0fb388a7a9ffeeee430",
        None,
    ),
    _shipped(
        "v0.19.0_baseline.yaml",
        "v0.1.0",
        "v0.21.0",
        "configs/baseline.yaml",
        "cd8c74446ada79a3e363c66fddecb66a0ca238b3",
        1,
    ),
    _shipped(
        "v0.22.3_baseline.yaml",
        "v0.22.0",
        "v0.23.0",
        "configs/baseline.yaml",
        "b0ffc0af932a58d2638a362ff1f06fffa7f6cbd7",
        2,
    ),
    _shipped(
        "v0.24.0_baseline.yaml",
        "v0.24.0",
        "v0.24.0",
        "configs/baseline.yaml",
        "ebece06639539c4aba2b6ab2f7452eff8ce7aef8",
        3,
    ),
    # The `config` block of a run.json a v1 build wrote. `visionforge
    # reproduce` writes this block back to a YAML and loads it.
    Release(
        "v0.22.0_seed_variance_run.json",
        _tags("v0.22.0", "v0.24.0"),
        "research/seed_variance/runs/seedvar_beans_convnext_tiny_baseline_s0.json",
        "090a26af468507363910ed6cd7119cf6ca14d84b",
        1,
        load_config,
    ),
    Release(
        "v0.22.0_workflow_benchmark_seg.yaml",
        _tags("v0.22.0", "v0.24.0"),
        "research/workflow_benchmark/results/real-v1/seg/seed37/vf/config.yaml",
        "fc66c6b07bda57cd77f5cea5b930020c4677b61c",
        1,
        load_segmentation_config,
    ),
    Release(
        "v0.22.0_workflow_benchmark_det.yaml",
        _tags("v0.22.0", "v0.24.0"),
        "research/workflow_benchmark/results/real-v1/det/seed37/vf/config.yaml",
        "4ca7a5d3d9caa63bebbdd6b209bd6e05dea97efc",
        1,
        load_detection_config,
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
    versions = {release.schema_version for release in RELEASES}
    # A file of the current version may be here too; one of a later version may not.
    assert versions - {CURRENT_SCHEMA_VERSION} == set(range(1, CURRENT_SCHEMA_VERSION))
    assert None in {release.written_version for release in RELEASES}


def test_every_tag_has_each_config_it_shipped() -> None:
    """Each tag and file under ``configs/`` is held by exactly one fixture."""
    held = Counter(
        (tag, release.source)
        for release in RELEASES
        if release.source in SHIPPED
        for tag in release.tags
    )
    assert held == Counter((tag, source) for tag in TAGS for source in SHIPPED)


def test_every_fixture_on_disk_is_listed() -> None:
    on_disk = {p.name for p in _FIXTURES.iterdir() if p.name != "README.md"}
    assert on_disk == {release.fixture for release in RELEASES}


@pytest.mark.parametrize("release", RELEASES, ids=lambda r: r.fixture)
class TestReleaseConfigMigrates:
    def test_the_fixture_is_the_file_git_has(self, release: Release) -> None:
        """Byte for byte: the git object id is the hash of the file's content."""
        content = (_FIXTURES / release.fixture).read_bytes()
        header = b"blob %d\0" % len(content)
        digest = hashlib.sha1(header + content, usedforsecurity=False).hexdigest()
        assert digest == release.blob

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
