"""Record which ``run.json`` fields a consumer reads.

``Spy`` is a ``dict`` that notes every key looked up (``get``, ``[]``, ``in``) with
its dotted path, descending into nested dicts and lists (a list index is written
``[]``). ``reading_json`` makes every dict ``json.loads`` returns a ``Spy``, so a
consumer that opens the file itself is observed the same way as one handed a dict.
That turns "which fields does this reader depend on" into something a test can
assert, instead of a list somebody has to keep in step with the code.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

ANY = "*"


def _wrap(value: Any, path: str, sink: set[str]) -> Any:
    if isinstance(value, Spy | SpyList):
        return value
    if isinstance(value, dict):
        return Spy(value, path, sink)
    if isinstance(value, list):
        return SpyList(value, path, sink)
    return value


class Spy(dict[str, Any]):
    """A dict that records the dotted path of every key read."""

    def __init__(self, data: dict[str, Any], path: str, sink: set[str]) -> None:
        super().__init__(data)
        self._path = path
        self._sink = sink

    def _note(self, key: object) -> str:
        path = f"{self._path}.{key}" if self._path else str(key)
        self._sink.add(path)
        return path

    def __getitem__(self, key: str) -> Any:
        return _wrap(super().__getitem__(key), self._note(key), self._sink)

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        path = self._note(key)
        if key not in self.keys_without_noting():
            return default
        return _wrap(dict.__getitem__(self, key), path, self._sink)

    def __contains__(self, key: object) -> bool:
        self._note(key)
        return dict.__contains__(self, key)

    def keys_without_noting(self) -> set[str]:
        return set(dict.keys(self))

    def _everything(self) -> str:
        path = f"{self._path}.{ANY}" if self._path else ANY
        self._sink.add(path)
        return path

    # ``__iter__`` is left alone on purpose: CPython copies a dict subclass that does
    # not override it (``{**record}``, ``dict(record)``) without calling ``__getitem__``,
    # and a copy is not a read of every field.

    def keys(self) -> Any:
        self._everything()
        return dict.keys(self)

    def values(self) -> Any:
        path = self._everything()
        return [_wrap(v, path, self._sink) for v in dict.values(self)]

    def items(self) -> Any:
        path = self._everything()
        return [(k, _wrap(v, path, self._sink)) for k, v in dict.items(self)]


class SpyList(list[Any]):
    """A list whose dict items are spied under ``<path>[]``."""

    def __init__(self, data: list[Any], path: str, sink: set[str]) -> None:
        super().__init__(data)
        self._path = f"{path}[]"
        self._sink = sink

    def __iter__(self) -> Iterator[Any]:
        return (_wrap(v, self._path, self._sink) for v in list.__iter__(self))

    def __getitem__(self, index: Any) -> Any:
        found = list.__getitem__(self, index)
        if isinstance(index, slice):
            return [_wrap(v, self._path, self._sink) for v in found]
        return _wrap(found, self._path, self._sink)


def is_run_record(value: Any) -> bool:
    """A ``run.json``: the one JSON the consumers read with both of these keys."""
    return isinstance(value, dict) and "experiment" in value and "history" in value


def watch(record: dict[str, Any], sink: set[str]) -> Spy:
    """``record`` as a ``Spy`` that adds what is read from it to ``sink``."""
    return Spy(record, "", sink)


@contextmanager
def reading_json(sink: set[str]) -> Iterator[None]:
    """Inside the block, every dict ``json.loads`` returns is watched."""
    real = json.loads

    def loads(*args: Any, **kwargs: Any) -> Any:
        loaded = real(*args, **kwargs)
        return watch(loaded, sink) if is_run_record(loaded) else loaded

    json.loads = loads  # type: ignore[assignment]
    try:
        yield
    finally:
        json.loads = real  # type: ignore[assignment]


def top_level(paths: set[str]) -> set[str]:
    """The first segment of each path: the ``run.json`` field it belongs to.

    ``*`` stays in the set when a consumer walks the whole record (a public copy of it).
    """
    return {p.split(".")[0].removesuffix("[]") for p in paths}


def read_by(consume: Callable[[set[str]], Any]) -> set[str]:
    """The paths ``consume`` reads; it receives the sink to build its spy with."""
    sink: set[str] = set()
    consume(sink)
    return sink
