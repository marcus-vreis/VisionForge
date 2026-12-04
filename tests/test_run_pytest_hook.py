"""The pre-push pytest hook finds a virtualenv interpreter and never uses uv."""

import os
from pathlib import Path

import pytest
import yaml

from scripts.run_pytest_hook import (
    ENV_VAR,
    find_interpreter,
    main_checkout_of,
    venv_python,
)

ROOT = Path(__file__).resolve().parents[1]


def make_venv(checkout: Path) -> Path:
    python = venv_python(checkout / ".venv")
    python.parent.mkdir(parents=True)
    python.touch()
    return python


def test_own_venv_is_used(tmp_path: Path) -> None:
    python = make_venv(tmp_path)
    assert find_interpreter(tmp_path, {}, None) == python


def test_worktree_falls_back_to_the_main_checkout_venv(tmp_path: Path) -> None:
    main, tree = tmp_path / "main", tmp_path / "tree"
    tree.mkdir()
    python = make_venv(main)
    assert find_interpreter(tree, {}, main) == python


def test_own_venv_wins_over_main_checkout(tmp_path: Path) -> None:
    main, tree = tmp_path / "main", tmp_path / "tree"
    make_venv(main)
    own = make_venv(tree)
    assert find_interpreter(tree, {}, main) == own


def test_env_var_wins_over_any_venv(tmp_path: Path) -> None:
    make_venv(tmp_path)
    chosen = tmp_path / "other-python"
    chosen.touch()
    assert find_interpreter(tmp_path, {ENV_VAR: str(chosen)}, None) == chosen


def test_env_var_pointing_nowhere_is_an_error_not_a_fallthrough(
    tmp_path: Path,
) -> None:
    make_venv(tmp_path)
    with pytest.raises(SystemExit, match=ENV_VAR):
        find_interpreter(tmp_path, {ENV_VAR: str(tmp_path / "missing")}, None)


def test_no_venv_fails_loudly_and_names_the_way_out(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        find_interpreter(tmp_path, {}, tmp_path / "main")
    message = str(caught.value)
    assert ENV_VAR in message
    assert str(tmp_path / ".venv") in message
    assert str(tmp_path / "main" / ".venv") in message


def test_main_checkout_of_this_repo_holds_the_git_dir() -> None:
    main = main_checkout_of(ROOT)
    assert main is not None
    assert (main / ".git").exists()


def test_the_hook_entry_is_the_wrapper_and_not_uv() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text("utf-8"))
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    pytest_hook = hooks["pytest"]
    assert "uv" not in pytest_hook["entry"].split()
    assert "scripts/run_pytest_hook.py" in pytest_hook["entry"]
    assert pytest_hook["stages"] == ["pre-push"]
    assert os.path.isfile(ROOT / "scripts" / "run_pytest_hook.py")
