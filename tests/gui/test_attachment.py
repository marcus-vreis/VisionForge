"""The download header names the file, whatever characters the name has."""

from __future__ import annotations

import re
from urllib.parse import unquote

import pytest

from visionforge.gui.api.attachment import attachment_headers


@pytest.mark.parametrize(
    ("name", "plain"),
    [
        ("exp_1.md", "exp_1.md"),
        # The page reads this field; an accented name reached it whole already.
        ("maçã_1.md", "maçã_1.md"),
        ("folhas – v2.md", "folhas _ v2.md"),
        ("葉.md", "_.md"),
        ('a"b\\c\r\nX: y.md', "a_b_c__X: y.md"),
    ],
)
def test_the_header_can_always_be_sent(name: str, plain: str) -> None:
    header = attachment_headers(name)["Content-Disposition"]

    header.encode("latin-1")
    assert not re.search(r"[\r\n]", header)
    # The expression of downloadRunMarkdown (frontend/src/api/client.ts).
    found = re.search(r'filename="([^"]+)"', header)
    assert found is not None
    assert found.group(1) == plain


def test_the_exact_name_goes_encoded_beside_a_name_that_is_not_ascii() -> None:
    header = attachment_headers("folhas – maçã.md")["Content-Disposition"]

    assert unquote(header.split("filename*=UTF-8''")[1]) == "folhas – maçã.md"
    assert "filename*" not in attachment_headers("exp_1.md")["Content-Disposition"]
