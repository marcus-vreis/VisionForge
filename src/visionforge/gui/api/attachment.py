"""The ``Content-Disposition`` of a file the browser saves (RFC 6266)."""

from __future__ import annotations

import re
from urllib.parse import quote

# What would close the quoted name or the header line.
_UNSAFE = re.compile(r'["\\\x00-\x1f\x7f]')


def attachment_headers(filename: str) -> dict[str, str]:
    """The header that downloads ``filename``, for any name an experiment may have.

    A header travels as Latin-1, so ``filename`` holds ``_`` for each character
    outside it (a dash, Greek, Japanese). The page reads that field. The exact
    name goes in ``filename*``, which a browser prefers, when it is not ASCII.
    """
    plain = "".join(
        char if ord(char) < 256 else "_" for char in _UNSAFE.sub("_", filename)
    )
    value = f'attachment; filename="{plain}"'
    if not filename.isascii():
        value += f"; filename*=UTF-8''{quote(filename, safe='')}"
    return {"Content-Disposition": value}


__all__ = ["attachment_headers"]
