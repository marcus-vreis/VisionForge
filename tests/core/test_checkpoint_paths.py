"""A checkpoint's pickled texts lose their local paths without being unpickled."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch

from visionforge.core import checkpoint_paths
from visionforge.core.checkpoint_paths import reduce_checkpoint_paths

RECORD = {
    "data": "/home/ana/dados/gatos.yaml",
    "same": "/home/ana/dados/gatos.yaml",
    "log": r"lido de C:\Users\ana\x.csv",
    "long": "/data/ana/" + "b" * 300,
    "names": ["peça", "a/b"],
    "epochs": 3,
}
REDUCED = {
    "data": "gatos.yaml",
    "same": "gatos.yaml",
    "log": "lido de x.csv",
    "long": "b" * 300,
    "names": ["peça", "a/b"],
    "epochs": 3,
}


def _archive(path: Path, pickled: bytes, *, compression: int = 0) -> Path:
    with zipfile.ZipFile(path, "w", compression) as archive:
        archive.writestr("best/data.pkl", pickled)
        archive.writestr("best/data/0", b"/home/ana/tensor bytes")
    return path


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_every_pickle_protocol_still_loads(tmp_path: Path, protocol: int) -> None:
    path = _archive(tmp_path / "best.pt", pickle.dumps(RECORD, protocol))
    reduce_checkpoint_paths(path)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        pickled = archive.read("best/data.pkl")
        # Tensor bytes are not text, whatever they look like.
        assert archive.read("best/data/0") == b"/home/ana/tensor bytes"
    assert b"ana" not in pickled
    assert pickle.loads(pickled) == REDUCED


def test_no_code_of_the_checkpoint_runs(tmp_path: Path) -> None:
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self) -> tuple[Any, ...]:
            return (Path.touch, (marker,))

    path = _archive(
        tmp_path / "best.pt", pickle.dumps([Payload(), "/home/ana/x"], protocol=2)
    )
    before = path.read_bytes()
    reduce_checkpoint_paths(path)
    assert path.read_bytes() != before
    assert not marker.exists()


def test_the_result_is_the_same_each_time(tmp_path: Path) -> None:
    """The upload must match the digest of the preview, prepared apart."""
    copies = []
    torch.save({"w": torch.ones(5), "data": "/home/ana/x"}, tmp_path / "model.pt")
    for name in ("a.pt", "b.pt"):
        copy = tmp_path / name
        copy.write_bytes((tmp_path / "model.pt").read_bytes())
        reduce_checkpoint_paths(copy)
        copies.append(copy.read_bytes())
    assert copies[0] == copies[1]


def test_a_file_that_is_not_an_archive_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "old.pt"
    path.write_bytes(pickle.dumps("/home/ana/x"))
    before = path.read_bytes()
    reduce_checkpoint_paths(path)
    assert path.read_bytes() == before


def test_an_oversized_pickle_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint_paths, "_MAX_PICKLE_BYTES", 10)
    path = _archive(
        tmp_path / "best.pt", pickle.dumps(RECORD), compression=zipfile.ZIP_DEFLATED
    )
    with pytest.raises(ValueError, match="Checkpoint cannot be read"):
        reduce_checkpoint_paths(path)
