"""Local paths out of a PyTorch checkpoint that is about to leave the computer (ADR-288).

Ultralytics pickles its training arguments and the folder of the git repository it
ran in into every ``.pt``, by absolute path. ``torch.save`` writes a ZIP whose
``.pkl`` members hold those texts and whose other members hold the tensors. The
texts are rewritten in the pickle's instruction stream: nothing is unpickled, so a
checkpoint from someone else runs no code here. The address of the repository goes
too, without the user and password a remote may carry.
"""

from __future__ import annotations

import os
import pickletools
import re
import shutil
import struct
import zipfile
import zlib
from pathlib import Path

from visionforge.core.public_run_record import without_local_paths

_MAX_PICKLE_BYTES = 256 * 1024 * 1024
_TEXT_OPCODES = {"UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"}
# torch.save starts each member's data on this boundary; torch.load(mmap=True) maps
# the tensors where they are.
_ALIGNMENT = 64
_LOCAL_HEADER_BYTES = 30
_EXTRA_HEADER_BYTES = 4
# https://user:token@host/... A user alone may be a token too (GitHub takes one).
_USER_INFO = re.compile(r"://([^\s/?#]*)@")
# The user every Git host shares over SSH: no secret, and the address needs it.
_SHARED_GIT_USER = "git"


def reduce_checkpoint_paths(path: Path) -> None:
    """Rewrite the checkpoint at ``path`` without its local paths and credentials.

    A local path becomes its final name and an address loses its user and
    password. A checkpoint with neither, or one that is not the ZIP
    ``torch.save`` writes, keeps its bytes.

    Raises:
        ValueError: the archive or a pickle in it cannot be read.
    """
    if not zipfile.is_zipfile(path):
        return
    try:
        rewritten = _rewritten_pickles(path)
        if rewritten:
            _replace_members(path, rewritten)
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        ValueError,
        RuntimeError,
        NotImplementedError,
    ):
        raise ValueError("Checkpoint cannot be read") from None


def _rewritten_pickles(path: Path) -> dict[str, bytes]:
    """The pickles of the archive with a text to reduce, already reduced."""
    rewritten: dict[str, bytes] = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if not info.filename.endswith(".pkl"):
                continue
            if info.file_size > _MAX_PICKLE_BYTES:
                raise ValueError("pickle exceeds size limit")
            data = archive.read(info)
            reduced = _reduced_pickle(data)
            if reduced != data:
                rewritten[info.filename] = reduced
    return rewritten


def _reduced_pickle(data: bytes) -> bytes:
    """``data`` with its texts reduced; the same bytes when none needs it."""
    instructions = [
        (opcode.name, argument, position or 0)
        for opcode, argument, position in pickletools.genops(data)
    ]
    ends = [position for _, _, position in instructions[1:]]
    pieces: list[bytes] = []
    changed = False
    # Whatever follows STOP is not part of the pickle and is left out with it.
    for (name, argument, start), end in zip(
        instructions, [*ends, instructions[-1][2] + 1], strict=True
    ):
        if name == "FRAME":
            # Optional, and it states a byte count the shorter texts would break.
            continue
        if name in _TEXT_OPCODES and isinstance(argument, str):
            reduced = _reduced_text(argument)
            if reduced != argument:
                text = reduced.encode("utf-8", "surrogatepass")
                pieces.append(b"X" + struct.pack("<I", len(text)) + text)
                changed = True
                continue
        pieces.append(data[start:end])
    return b"".join(pieces) if changed else data


def _reduced_text(text: str) -> str:
    """``text`` with no credential in an address and no local path."""
    reduced: str = without_local_paths(_USER_INFO.sub(_without_user_info, text))
    return reduced


def _without_user_info(address: re.Match[str]) -> str:
    return address.group() if address.group(1) == _SHARED_GIT_USER else "://"


def _replace_members(path: Path, rewritten: dict[str, bytes]) -> None:
    """Write the archive again with the ``rewritten`` members in place of theirs."""
    temporary = path.with_name(f"{path.name}.tmp")
    with (
        zipfile.ZipFile(path) as source,
        temporary.open("xb") as handle,
        zipfile.ZipFile(handle, "w") as target,
    ):
        for info in source.infolist():
            data = rewritten.get(info.filename)
            member = zipfile.ZipInfo(info.filename, info.date_time)
            member.file_size = info.file_size if data is None else len(data)
            member.extra = _padding(handle.tell(), info.filename)
            with target.open(member, "w") as writer:
                if data is not None:
                    writer.write(data)
                    continue
                with source.open(info) as reader:
                    shutil.copyfileobj(reader, writer)
    os.replace(temporary, path)


def _padding(offset: int, name: str) -> bytes:
    """The extra field that puts the data of a member at ``offset`` on the boundary."""
    header = _LOCAL_HEADER_BYTES + len(name.encode()) + _EXTRA_HEADER_BYTES
    size = -(offset + header) % _ALIGNMENT
    return b"FB" + struct.pack("<H", size) + b"Z" * size
