"""Local paths out of a PyTorch checkpoint that is about to leave the computer (ADR-288).

Ultralytics pickles its training arguments and the folder of the git repository it
ran in into every ``.pt``, by absolute path. ``torch.save`` writes a ZIP whose
``.pkl`` members hold those texts and whose other members hold the tensors. The
texts are rewritten in the pickle's instruction stream: nothing is unpickled, so a
checkpoint from someone else runs no code here. The address of the repository goes
too, without the user and password a remote may carry. The class names stay as they
are: an Open Images id, ``/m/01g317``, has the form of a path.
"""

from __future__ import annotations

import os
import pickletools
import re
import shutil
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from visionforge.core.public_run_record import without_local_paths

_MAX_PICKLE_BYTES = 256 * 1024 * 1024
_TEXT_OPCODES = {"UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"}
_MEMO_WRITES = {"PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"}
_MEMO_READS = {"GET", "BINGET", "LONG_BINGET"}
# These change the object below their arguments and leave it on the stack.
_FILLS = {"APPEND", "APPENDS", "ADDITEMS", "SETITEM", "SETITEMS", "BUILD"}
_TAKES_PAIRS = {"SETITEM", "SETITEMS", "DICT"}
_TAKES_ITEMS = {"APPEND", "APPENDS", "LIST", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"}
# Where an Ultralytics model and its data hold the class names: {0: name} or a list.
# A VisionForge checkpoint is a state_dict and holds none.
_CLASS_NAMES = "names"
# torch.save starts each member's data on this boundary; torch.load(mmap=True) maps
# the tensors where they are.
_ALIGNMENT = 64
_LOCAL_HEADER_BYTES = 30
_EXTRA_HEADER_BYTES = 4
# https://user:token@host/... A user alone may be a token too (GitHub takes one).
_USER_INFO = re.compile(r"://([^\s/?#]*)@")
# The user every Git host shares over SSH: no secret, and the address needs it.
_SHARED_GIT_USER = "git"

_Instruction = tuple[pickletools.OpcodeInfo, object, int]


@dataclass(eq=False)
class _Value:
    """An object a pickle builds, as far as finding the class names needs it."""

    text: str | None = None
    start: int = -1
    items: list[_Value] = field(default_factory=list)


_MARK = _Value()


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
        LookupError,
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
    instructions: list[_Instruction] = [
        (opcode, argument, position or 0)
        for opcode, argument, position in pickletools.genops(data)
    ]
    ends = [position for _, _, position in instructions[1:]]
    class_names = _class_name_starts(instructions)
    pieces: list[bytes] = []
    changed = False
    # Whatever follows STOP is not part of the pickle and is left out with it.
    for (opcode, argument, start), end in zip(
        instructions, [*ends, instructions[-1][2] + 1], strict=True
    ):
        if opcode.name == "FRAME":
            # Optional, and it states a byte count the shorter texts would break.
            continue
        if isinstance(argument, str) and _is_text(opcode) and start not in class_names:
            reduced = _reduced_text(argument)
            if reduced != argument:
                text = reduced.encode("utf-8", "surrogatepass")
                pieces.append(b"X" + struct.pack("<I", len(text)) + text)
                changed = True
                continue
        pieces.append(data[start:end])
    return b"".join(pieces) if changed else data


def _is_text(opcode: pickletools.OpcodeInfo) -> bool:
    return opcode.name in _TEXT_OPCODES


def _class_name_starts(instructions: list[_Instruction]) -> set[int]:
    """Where the pickle writes each class name.

    Follows the pickle's stack and memo without building any object: the texts of a
    container stored under the key ``names`` are the class names.

    Raises:
        ValueError, LookupError: an instruction asks for what is not there.
    """
    stack: list[_Value] = []
    memo: dict[object, _Value] = {}
    containers: list[_Value] = []
    for opcode, argument, start in instructions:
        if opcode.name == "MARK":
            stack.append(_MARK)
        elif opcode.name in _MEMO_WRITES:
            memo[len(memo) if argument is None else argument] = stack[-1]
        elif opcode.name in _MEMO_READS:
            stack.append(memo[argument])
        elif isinstance(argument, str) and _is_text(opcode):
            stack.append(_Value(argument, start))
        else:
            taken = _taken_from(stack, opcode)
            result = taken.pop(0) if opcode.name in _FILLS else _Value()
            if opcode.name in _TAKES_PAIRS:
                for key, value in zip(taken[::2], taken[1::2], strict=True):
                    result.items.append(value)
                    if key.text == _CLASS_NAMES:
                        containers.append(value)
            elif opcode.name in _TAKES_ITEMS:
                result.items.extend(taken)
            stack.extend([result] * len(opcode.stack_after))
    return {
        item.start
        for container in containers
        for item in container.items
        if item.text is not None
    }


def _taken_from(stack: list[_Value], opcode: pickletools.OpcodeInfo) -> list[_Value]:
    """Remove from ``stack`` what the instruction consumes, without the mark."""
    before = opcode.stack_before
    if pickletools.markobject in before:
        mark = len(stack) - 1 - stack[::-1].index(_MARK)
        first = mark - before.index(pickletools.markobject)
        above = stack[mark + 1 :]
    else:
        mark = len(stack)
        first = mark - len(before)
        above = []
    taken = stack[max(first, 0) : mark] + above
    # Only POP may remove a mark by itself.
    if first < 0 or (_MARK in taken and opcode.name != "POP"):
        raise ValueError("pickle takes more than it holds")
    del stack[first:]
    return taken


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
