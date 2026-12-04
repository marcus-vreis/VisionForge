"""Run the pre-push pytest hook with the project's own virtualenv interpreter.

The hook must not go through ``uv run``: even with ``--frozen --no-sync`` it
resolves an environment of its own, and a resync can swap the CUDA build of
torch (ADR-272). This script finds an existing interpreter and runs
``python -m pytest`` with it, never installing or syncing anything.

Where the interpreter comes from, first match wins:

1. ``VISIONFORGE_PYTHON``, the path of a Python executable. Set but not a file
   is an error, not a fall-through.
2. ``.venv`` in this checkout.
3. ``.venv`` in the main checkout, found through ``git rev-parse
   --git-common-dir``. A ``git worktree`` has no ``.venv`` of its own; the tests
   still import the worktree's ``src/`` because ``pythonpath = ["src"]`` in
   ``pyproject.toml`` puts it first.

With none of them the hook fails with a message that says what to create or
set. It never skips the tests. Extra command-line arguments go to pytest.
"""

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

ENV_VAR = "VISIONFORGE_PYTHON"


def venv_python(venv: Path) -> Path:
    """The interpreter inside a virtualenv directory, by the host's layout."""
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def find_interpreter(
    root: Path, env: Mapping[str, str], main_checkout: Path | None
) -> Path:
    """Return the interpreter to run pytest with, or raise ``SystemExit``."""
    override = env.get(ENV_VAR)
    if override:
        path = Path(override)
        if not path.is_file():
            raise SystemExit(f"{ENV_VAR}={override} is not a file; fix or unset it.")
        return path
    searched = [venv_python(root / ".venv")]
    if main_checkout is not None and main_checkout.resolve() != root.resolve():
        searched.append(venv_python(main_checkout / ".venv"))
    for candidate in searched:
        if candidate.is_file():
            return candidate
    tried = "\n".join(f"  - {candidate}" for candidate in searched)
    raise SystemExit(
        "pytest hook: no project virtualenv found. Looked for:\n"
        f"{tried}\n"
        "Create it in the main checkout (see CONTRIBUTING.md) or point "
        f"{ENV_VAR} at the Python executable to use. The hook does not run "
        "`uv run` or `uv sync` and does not skip the tests."
    )


def main_checkout_of(root: Path) -> Path | None:
    """The checkout that owns the shared ``.git`` directory, if git says so."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    common = (root / out).resolve()
    return common.parent if common.name == ".git" else None


def main(argv: list[str]) -> int:
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    python = find_interpreter(root, os.environ, main_checkout_of(root))
    env = dict(os.environ)
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env.pop("VIRTUAL_ENV", None)
    print(f"pytest hook: {python} -m pytest {' '.join(argv)}".rstrip(), flush=True)
    return subprocess.run(
        [str(python), "-m", "pytest", *argv], cwd=root, env=env
    ).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
