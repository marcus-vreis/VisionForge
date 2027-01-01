"""Each health warning the core writes has a heading on the run page (ADR-099)."""

from __future__ import annotations

import re
from pathlib import Path

import visionforge.core

_ROOT = Path(__file__).resolve().parents[2]


def test_the_page_has_a_heading_for_every_code_the_core_writes() -> None:
    """A new health warning needs its heading in both languages of the page."""
    core = Path(visionforge.core.__file__).parent
    written = {
        code
        for name in ("training_health.py", "lone_batch.py")
        for code in re.findall(
            r'\bcode="(\w+)"', (core / name).read_text(encoding="utf-8")
        )
    }
    assert {"lone_batch_dropped", "non_finite_metric", "stagnant_loss"} <= written
    for lang in ("pt", "en"):
        source = (_ROOT / "frontend" / "src" / "i18n" / f"{lang}.ts").read_text(
            encoding="utf-8"
        )
        block = re.search(r"\n    warnings: \{\n(.*?)\n    \}", source, re.DOTALL)
        assert block is not None, lang
        headings = set(re.findall(r"^\s{8}(\w+):", block.group(1), re.MULTILINE))
        assert headings == written, lang
