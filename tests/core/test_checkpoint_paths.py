"""A checkpoint's pickled texts lose their local paths without being unpickled."""

from __future__ import annotations

import pickle
import zipfile
from collections import OrderedDict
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
        ("canary@interno.example:repos/x.git", "interno.example:repos/x.git"),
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
        # The @ belongs to the text after the address.
        'https://a.com","b@c.com',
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


# Open Images names its classes by id, /m/... and /g/..., the form of a POSIX path.
OPEN_IMAGES = ["/m/01g317", "/g/11bc6s", "~ana/x", "peça"]
CLASS_NAMES: dict[str, Any] = {
    "dict": dict(enumerate(OPEN_IMAGES)),
    "one": {0: "/m/01g317"},
    "list": OPEN_IMAGES,
    "tuple": tuple(OPEN_IMAGES),
    "pair": ("/m/01g317", "/g/11bc6s"),
    "ordered": OrderedDict(enumerate(OPEN_IMAGES)),
    # The pickler writes a long container in batches of 1000.
    "long": {index: f"/m/{index:05d}" for index in range(2500)},
}


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("names", CLASS_NAMES.values(), ids=CLASS_NAMES)
def test_class_names_keep_the_form_of_a_path(
    tmp_path: Path, names: Any, protocol: int
) -> None:
    record = {
        "data": {"names": names, "path": "/home/ana/dados"},
        # The model holds the same object: the pickle only points back to it.
        "model": {"names": names, "yaml_file": "/home/ana/yolo.yaml"},
    }
    path = _archive(tmp_path / "best.pt", pickle.dumps(record, protocol))
    reduce_checkpoint_paths(path)
    with zipfile.ZipFile(path) as archive:
        loaded = pickle.loads(archive.read("best/data.pkl"))
    assert loaded == {
        "data": {"names": names, "path": "dados"},
        "model": {"names": names, "yaml_file": "yolo.yaml"},
    }


def test_class_names_alone_keep_the_bytes(tmp_path: Path) -> None:
    pickled = pickle.dumps({"names": {0: "/m/01g317"}}, protocol=2)
    path = _archive(tmp_path / "best.pt", pickled)
    before = path.read_bytes()
    reduce_checkpoint_paths(path)
    assert path.read_bytes() == before


def test_a_path_outside_the_class_names_is_still_reduced(tmp_path: Path) -> None:
    """The key "names" protects what it holds, not a text or the keys around it."""
    record = {
        "names": "/home/ana/classes.txt",
        "args": ["names", "/home/ana/a"],
        "by_name": {"/home/ana/b": {"names": ["/m/01g317"], "root": "/home/ana/c"}},
    }
    path = _archive(tmp_path / "best.pt", pickle.dumps(record, protocol=2))
    reduce_checkpoint_paths(path)
    with zipfile.ZipFile(path) as archive:
        loaded = pickle.loads(archive.read("best/data.pkl"))
    assert loaded == {
        "names": "classes.txt",
        "args": ["names", "a"],
        "by_name": {"b": {"names": ["/m/01g317"], "root": "c"}},
    }


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_a_tuple_that_holds_itself_still_loads(tmp_path: Path, protocol: int) -> None:
    """The pickler undoes the tuple it had begun, mark included."""
    inner: list[Any] = ["/home/ana/a"]
    outer = (inner, 1, 2, 3)
    inner.append(outer)
    path = _archive(tmp_path / "best.pt", pickle.dumps(outer, protocol))
    reduce_checkpoint_paths(path)
    with zipfile.ZipFile(path) as archive:
        loaded = pickle.loads(archive.read("best/data.pkl"))
    assert loaded[0][0] == "a"
    assert loaded[0][1] is loaded


def test_a_model_of_ultralytics_keeps_its_class_names(tmp_path: Path) -> None:
    """The model Ultralytics itself pickles, so a move of ``names`` shows up here."""
    from ultralytics.nn.tasks import DetectionModel

    names = {0: "/m/01g317", 1: "/m/0199g"}
    # Any: nn.Module types every attribute as Tensor | Module, and Ultralytics keeps plain data here.
    model: Any = DetectionModel("yolo11n.yaml", nc=2, verbose=False)
    model.names = names
    model.args = {"data": "/home/ana/data.yaml"}
    path = tmp_path / "best.pt"
    torch.save({"model": model, "train_args": model.args}, path)
    reduce_checkpoint_paths(path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["model"].names == names
    assert loaded["model"].args == loaded["train_args"] == {"data": "data.yaml"}
    saved, sent = model.state_dict(), loaded["model"].state_dict()
    assert saved.keys() == sent.keys()
    assert all(torch.equal(saved[name], sent[name]) for name in saved)


@pytest.mark.parametrize(
    "pickled",
    [b"0.", b"\x80\x02}u.", b"h\x05.", b"\x80\x02N", b"(K\x01a.", b"}(K\x01u."],
)
def test_a_pickle_that_does_not_hold_together_is_refused(
    tmp_path: Path, pickled: bytes
) -> None:
    path = _archive(tmp_path / "best.pt", pickled)
    with pytest.raises(ValueError, match="Checkpoint cannot be read"):
        reduce_checkpoint_paths(path)
