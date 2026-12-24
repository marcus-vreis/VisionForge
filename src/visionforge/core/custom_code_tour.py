"""The code tour of a researcher's own task (ADR-173, ADR-058).

The built-in tours (``code_tour.py``) point at the package's functions. A task
the researcher registered with ``@register_task`` has no such list, so this one
reads the hooks of its registered ``TaskSpec`` class with ``inspect``: the
loaders, the model, the loss, the metrics and, for a Level 2 task, its own
``run``. Nothing of theirs is executed here: the class is already imported by the
registry, and only its source text is read.

A hook whose source ``inspect`` cannot give (a builtin, a C extension, a file
deleted after the import) becomes a section holding one note that says so,
never an error: the rest of the tour is still shown.

The reading (``custom_code_parts``) holds no text in a language, so on a server
a job's child reads the parts and the server words them for each request
(``custom_code_sections``, ADR-255).
"""

from __future__ import annotations

import inspect
import textwrap
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from visionforge.core.code_tour import Note, Step, note_span
from visionforge.tasks.base import TaskSpec
from visionforge.utils.messages import tr

# (section id, hook name on ``TaskSpec``, step of the run it belongs to).
_HOOKS: tuple[tuple[str, str, Step], ...] = (
    ("data", "build_loaders", "data"),
    ("model", "build_model", "model"),
    ("loss", "compute_loss", "loss"),
    ("validate", "compute_metrics", "validate"),
)
_OWN_LOOP: tuple[str, str, Step] = ("train", "run", "train")
SECTION_STEPS: dict[str, Step] = {
    section: step for section, _, step in (*_HOOKS, _OWN_LOOP)
}

# Message keys spelled out, not built from the section id, so the catalog test
# that every key is used somewhere can find them.
_SUMMARY_KEYS: dict[str, str] = {
    "data": "code.custom.summary.data",
    "model": "code.custom.summary.model",
    "loss": "code.custom.summary.loss",
    "validate": "code.custom.summary.validate",
    "train": "code.custom.summary.train",
}
_NOTE_KEYS: dict[str, str] = {
    "data": "code.custom.note.data",
    "model": "code.custom.note.model",
    "loss": "code.custom.note.loss",
    "validate": "code.custom.note.validate",
    "train": "code.custom.note.train",
}


def custom_code_tour(spec_cls: type[TaskSpec]) -> list[dict[str, Any]]:
    """The sections of a researcher's task, in the shape ``GET /api/code-tour`` sends.

    A Level 2 task (its own ``run``) gets one more, the ``train`` step.
    """
    return custom_code_sections(custom_code_parts(spec_cls))


def custom_code_parts(spec_cls: type[TaskSpec]) -> list[dict[str, Any]]:
    """What ``inspect`` reads of each hook, without any text in a language.

    Each part has ``id``, ``name``, ``file``, ``first_line``, ``lines``, the
    0-based ``first`` and ``last`` lines its note covers, and ``readable``
    (False when the source could not be read).
    """
    hooks = list(_HOOKS)
    if spec_cls.run is not TaskSpec.run:
        hooks.append(_OWN_LOOP)
    return [_part(spec_cls, section_id, hook) for section_id, hook, _ in hooks]


def custom_code_sections(parts: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The parts as sections, worded in the request's language."""
    return [_section(part) for part in parts]


def _part(spec_cls: type[TaskSpec], section_id: str, hook: str) -> dict[str, Any]:
    qualified = f"{spec_cls.__qualname__}.{hook}"
    target = getattr(spec_cls, hook, None)
    try:
        raw, first_line = inspect.getsourcelines(target)  # type: ignore[arg-type]
    except (OSError, TypeError):
        return {
            "id": section_id,
            "name": qualified,
            "file": "",
            "first_line": 1,
            "lines": [f"# {hook}"],
            "first": 0,
            "last": 0,
            "readable": False,
        }
    lines = textwrap.dedent("".join(raw)).rstrip("\n").split("\n")
    try:
        first, last = note_span(Note(f"def {hook}(", _NOTE_KEYS[section_id]), lines)
    except ValueError:  # a hook bound to a function of another name
        first = last = 0
    return {
        "id": section_id,
        "name": getattr(target, "__qualname__", qualified),
        "file": _file(target),
        "first_line": first_line,
        "lines": lines,
        "first": first,
        "last": last,
        "readable": True,
    }


def _section(part: Mapping[str, Any]) -> dict[str, Any]:
    section_id = part["id"]
    text = (
        tr(_NOTE_KEYS[section_id])
        if part["readable"]
        else tr("code.custom.no_source", name=part["name"])
    )
    return {
        "id": section_id,
        "step": SECTION_STEPS[section_id],
        "summary": tr(_SUMMARY_KEYS[section_id]),
        "name": part["name"],
        "file": part["file"],
        "first_line": part["first_line"],
        "lines": list(part["lines"]),
        "notes": [
            {"first": part["first"], "last": part["last"], "text": text, "active": None}
        ],
        "notes_resolved": 1,
        "notes_total": 1,
    }


def _file(target: Any) -> str:
    """The folder and name of the researcher's file, never an absolute path."""
    try:
        path = inspect.getsourcefile(target)
    except TypeError:
        path = None
    return Path(*Path(path).parts[-2:]).as_posix() if path else ""
