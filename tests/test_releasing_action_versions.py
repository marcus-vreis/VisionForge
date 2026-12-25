"""The action table in docs/dev/RELEASING.md states what the workflows run."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASING = (ROOT / "docs/dev/RELEASING.md").read_text(encoding="utf-8")
WORKFLOWS = "\n".join(
    path.read_text(encoding="utf-8")
    for path in sorted((ROOT / ".github/workflows").glob("*.yml"))
)

# | [name](https://github.com/<owner>/<repo>/releases/tag/<tag>) | `<version>` |
ROW = re.compile(
    r"^\| \[[^\]]+\]\(https://github\.com/([^/]+/[^/]+)/releases/tag/([^)]+)\)"
    r" \| `([^`]+)` \|$",
    re.M,
)


def test_action_table_matches_the_workflows() -> None:
    rows = ROW.findall(RELEASING)
    assert len(rows) >= 9
    for action, tag, version in rows:
        used = set(re.findall(rf"uses:\s*{re.escape(action)}@(\S+)", WORKFLOWS))
        assert used == {version}, f"{action}: table {version}, workflows {used}"
        assert tag == version, f"{action}: the link points at {tag}"
