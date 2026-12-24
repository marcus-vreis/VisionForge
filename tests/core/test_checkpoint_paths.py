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


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        ("https://ana:canary@host.org/ana/repo.git", "https://host.org/ana/repo.git"),
        # GitHub takes a token alone, in the place of the user.
        ("https://canary@github.com/lab/repo", "https://github.com/lab/repo"),
        ("https://ana:p@canary@host.org/repo", "https://host.org/repo"),
        ("HTTPS://ana:canary@host.org:8443/repo", "HTTPS://host.org:8443/repo"),
        ("ssh://ana:canary@host.org:22/repo", "ssh://host.org:22/repo"),
        ("ssh://git:canary@host.org/repo", "ssh://host.org/repo"),
        (
            "falhou em https://ana:canary@host.org/repo agora",
            "falhou em https://host.org/repo agora",
        ),
    ],
)
def test_the_credential_of_an_address_stays_behind(
    tmp_path: Path, origin: str, expected: str
) -> None:
    record = {"git": {"origin": origin, "branch": "main"}}
    path = _archive(tmp_path / "best.pt", pickle.dumps(record, protocol=2))
    reduce_checkpoint_paths(path)
    with zipfile.ZipFile(path) as archive:
        pickled = archive.read("best/data.pkl")
    assert b"canary" not in pickled
    assert pickle.loads(pickled) == {"git": {"origin": expected, "branch": "main"}}


@pytest.mark.parametrize(
    "origin",
    [
        "https://github.com/lab/repo.git",
        # The user every Git host shares says nothing of the account.
        "git@github.com:lab/repo.git",
        "ssh://git@github.com/lab/repo.git",
        "https://host.org/@lab/repo",
        "https://host.org/busca?autor=ana@lab.org",
    ],
)
def test_an_address_without_a_credential_keeps_the_bytes(
    tmp_path: Path, origin: str
) -> None:
    record = {"git": {"origin": origin}}
    path = _archive(tmp_path / "best.pt", pickle.dumps(record, protocol=2))
    before = path.read_bytes()
    reduce_checkpoint_paths(path)
    assert path.read_bytes() == before
