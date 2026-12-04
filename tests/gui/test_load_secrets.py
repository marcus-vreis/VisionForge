"""``deploy/server/load-secrets.sh``: the operator's secrets from files into the environment (ADR-253)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "server" / "load-secrets.sh"
KEY = "VISIONFORGE_TOKEN_KEY"
GITHUB = "VISIONFORGE_GITHUB_CLIENT_SECRET"
SECRET = "c2VjcmV0LWtleS1mb3ItdGVzdHMtb25seS0xMjM0NTY="

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX sh"
)

_SHOW = (
    "import json, os; print(json.dumps({n: os.environ.get(n) for n in "
    f"({KEY!r}, {KEY + '_FILE'!r}, {GITHUB!r}, {GITHUB + '_FILE'!r})}}))"
)


def _run(
    tmp_path: Path, env: dict[str, str], *command: str
) -> subprocess.CompletedProcess[str]:
    base = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("VISIONFORGE_", "CREDENTIALS_DIRECTORY"))
    }
    # An empty folder by default, so the host's /run/secrets never leaks in.
    base["VISIONFORGE_SECRETS_DIR"] = str(tmp_path / "no-secrets")
    return subprocess.run(
        ["sh", str(SCRIPT), *(command or (sys.executable, "-c", _SHOW))],
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _seen(result: subprocess.CompletedProcess[str]) -> dict[str, str | None]:
    assert result.returncode == 0, result.stderr
    assert SECRET not in result.stderr
    seen: dict[str, str | None] = json.loads(result.stdout)
    return seen


def _file(folder: Path, name: str, body: str = SECRET + "\n") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(body, encoding="utf-8")
    return path


def test_a_file_named_by_the_file_variable_becomes_the_variable(tmp_path: Path) -> None:
    path = _file(tmp_path, "key")
    seen = _seen(_run(tmp_path, {f"{KEY}_FILE": str(path)}))
    # The trailing newline an editor leaves is dropped; the path is not passed on.
    assert seen == {
        KEY: SECRET,
        f"{KEY}_FILE": None,
        GITHUB: None,
        f"{GITHUB}_FILE": None,
    }


def test_a_systemd_credential_is_read(tmp_path: Path) -> None:
    folder = tmp_path / "credentials"
    _file(folder, KEY.lower())
    _file(folder, GITHUB.lower(), "gh-secret")
    seen = _seen(_run(tmp_path, {"CREDENTIALS_DIRECTORY": str(folder)}))
    assert seen[KEY] == SECRET
    assert seen[GITHUB] == "gh-secret"


def test_a_docker_secret_is_read(tmp_path: Path) -> None:
    folder = tmp_path / "run-secrets"
    _file(folder, KEY.lower())
    seen = _seen(_run(tmp_path, {"VISIONFORGE_SECRETS_DIR": str(folder)}))
    assert seen[KEY] == SECRET
    assert seen[GITHUB] is None


def test_a_systemd_credential_comes_before_a_docker_secret(tmp_path: Path) -> None:
    credentials = tmp_path / "credentials"
    _file(credentials, KEY.lower(), "from-systemd")
    secrets = tmp_path / "run-secrets"
    _file(secrets, KEY.lower(), "from-docker")
    seen = _seen(
        _run(
            tmp_path,
            {
                "CREDENTIALS_DIRECTORY": str(credentials),
                "VISIONFORGE_SECRETS_DIR": str(secrets),
            },
        )
    )
    assert seen[KEY] == "from-systemd"


def test_a_value_already_in_the_environment_is_kept(tmp_path: Path) -> None:
    folder = tmp_path / "run-secrets"
    _file(folder, KEY.lower(), "from-docker")
    seen = _seen(
        _run(tmp_path, {KEY: "from-env", "VISIONFORGE_SECRETS_DIR": str(folder)})
    )
    assert seen[KEY] == "from-env"


def test_nothing_given_leaves_the_variable_unset(tmp_path: Path) -> None:
    seen = _seen(_run(tmp_path, {}))
    assert seen[KEY] is None
    assert seen[GITHUB] is None


@pytest.mark.parametrize(
    ("env", "message"),
    [
        pytest.param({KEY: "x", f"{KEY}_FILE": "{key}"}, "both set", id="both"),
        pytest.param({f"{KEY}_FILE": "{missing}"}, "cannot be read", id="missing"),
        pytest.param({f"{KEY}_FILE": "{empty}"}, "is empty", id="empty"),
    ],
)
def test_a_secret_that_did_not_arrive_stops_the_start(
    tmp_path: Path, env: dict[str, str], message: str
) -> None:
    paths = {
        "key": str(_file(tmp_path, "key")),
        "missing": str(tmp_path / "missing"),
        "empty": str(_file(tmp_path, "empty", "\n")),
    }
    result = _run(
        tmp_path, {name: value.format(**paths) for name, value in env.items()}
    )
    assert result.returncode == 78
    assert message in result.stderr
    assert SECRET not in result.stderr
    assert result.stdout == ""


def test_without_a_command_it_refuses(tmp_path: Path) -> None:
    result = subprocess.run(
        ["sh", str(SCRIPT)],
        env={
            "PATH": os.environ.get("PATH", ""),
            "VISIONFORGE_SECRETS_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 78
    assert "no command" in result.stderr


def test_the_command_replaces_the_script_with_its_arguments_intact(
    tmp_path: Path,
) -> None:
    result = _run(
        tmp_path,
        {},
        sys.executable,
        "-c",
        "import sys, json; print(json.dumps(sys.argv[1:]))",
        "a b",
        "--flag=$HOME",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["a b", "--flag=$HOME"]
