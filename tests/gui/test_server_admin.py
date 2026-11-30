"""``visionforge server people|export|remove`` on real profile folders (ADR-257)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import visionforge.__main__ as cli
from visionforge.gui.api import routes
from visionforge.gui.api.colab_connection import profile_home
from visionforge.gui.api.profile_tokens import token_file, write_token
from visionforge.gui.api.profiles import Profile, ensure_profile
from visionforge.gui.server_admin import (
    PROFILES_DIR,
    PersonError,
    export_person,
    find_person,
    list_people,
)
from visionforge.gui.server_mode import user_slug
from visionforge.utils import third_party_privacy as tpp

ANA = "ana@lab.org"
BETO = "beto@lab.org"
ANA_TOKEN = "hf_ana_secret_value"
BETO_TOKEN = "ghp_beto_secret_value"


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A server's working folder with Ana (runs, dataset, upload, tokens) and Beto."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VISIONFORGE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VISIONFORGE_TOKEN_KEY", raising=False)
    ana = ensure_profile(user_slug(ANA), ANA, PROFILES_DIR)
    beto = ensure_profile(user_slug(BETO), BETO, PROFILES_DIR)
    root = PROFILES_DIR / ana.slug
    for name in ("run_a", "run_b"):
        run = root / "models" / "exp" / name
        run.mkdir(parents=True)
        (run / "run.json").write_text("{}", encoding="utf-8")
        (run / "best.pt").write_bytes(b"\0" * 2048)
    (root / "datasets" / "beans").mkdir(parents=True)
    (root / "datasets" / "beans" / "a.txt").write_text("leaf", encoding="utf-8")
    staged = root / "uploads" / ("0" * 32)
    staged.mkdir(parents=True)
    (staged / "archive.zip").write_bytes(b"PK")
    wandb = PROFILES_DIR.parent / "wandb" / ana.slug
    wandb.mkdir(parents=True)
    (wandb / "run.log").write_text("w&b", encoding="utf-8")
    profile_home(ana.slug).mkdir(parents=True)
    (profile_home(ana.slug) / "token.json").write_text("{}", encoding="utf-8")
    write_token("hub", ana, ANA_TOKEN)
    write_token("github", ana, "ghp_ana")
    write_token("github", beto, BETO_TOKEN)
    (PROFILES_DIR / beto.slug / "models" / "exp" / "r").mkdir(parents=True)
    (PROFILES_DIR / beto.slug / "models" / "exp" / "r" / "run.json").write_text("{}")
    return tmp_path


def _profile(login: str) -> Profile:
    return find_person(login)


def _main(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(cli, "_use_utf8_console", lambda: None)  # pytest's streams
    monkeypatch.setattr(sys, "argv", ["visionforge", "server", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _link_dir(link: Path, target: Path) -> None:
    """Make ``link`` a directory link to ``target``, or skip the test."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            check=False,
        )
        if made.returncode == 0:
            return
    pytest.skip("this account cannot create directory links")


def test_the_folder_is_the_one_the_gui_reads() -> None:
    assert PROFILES_DIR == routes._PROFILES_DIR


class TestPeople:
    def test_lists_both_people_with_their_counts(self, server: Path) -> None:
        rows = {p.slug: p for p in list_people()}

        ana = rows[user_slug(ANA)]
        assert set(rows) == {user_slug(ANA), user_slug(BETO)}
        assert ana.login == ANA
        assert (ana.runs, ana.datasets) == (2, 1)
        assert ana.size_bytes >= 2 * 2048
        assert ana.last_activity is not None
        assert rows[user_slug(BETO)].runs == 1

    def test_a_renamed_profile_has_no_login(self, server: Path) -> None:
        meta = PROFILES_DIR / user_slug(BETO) / "profile.json"
        data = json.loads(meta.read_text(encoding="utf-8"))
        meta.write_text(json.dumps({**data, "name": "Beto"}), encoding="utf-8")

        rows = {p.slug: p for p in list_people()}

        assert rows[user_slug(BETO)].login is None
        assert rows[user_slug(BETO)].name == "Beto"

    def test_json_output(
        self,
        server: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        code = _main(["people", "--json"], monkeypatch)

        rows = json.loads(capsys.readouterr().out)
        assert code == 0
        assert sorted(r["login"] for r in rows) == [ANA, BETO]
        assert {r["runs"] for r in rows} == {1, 2}

    def test_table_output(
        self,
        server: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        code = _main(["people"], monkeypatch)

        out = capsys.readouterr().out
        assert code == 0
        assert user_slug(ANA) in out
        assert user_slug(BETO) in out

    def test_no_profiles_folder_is_no_people(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        assert list_people() == []


class TestFindPerson:
    def test_by_login_and_by_slug(self, server: Path) -> None:
        assert find_person(ANA).slug == user_slug(ANA)
        assert find_person(" Ana@Lab.org ").slug == user_slug(ANA)
        assert find_person(user_slug(BETO)).slug == user_slug(BETO)

    @pytest.mark.parametrize(
        "person",
        ["default", "DEFAULT", "../outputs", "..\\x", "nobody@lab.org", "", "a/b"],
    )
    def test_refused(self, server: Path, person: str) -> None:
        with pytest.raises(PersonError):
            find_person(person)

    def test_a_profile_folder_that_is_a_link_is_refused(
        self, server: Path, tmp_path: Path
    ) -> None:
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep", encoding="utf-8")
        _link_dir(PROFILES_DIR / "linked", outside)

        with pytest.raises(PersonError):
            find_person("linked")
        assert (outside / "keep.txt").exists()


class TestExport:
    def test_zips_the_folders_and_a_manifest_without_tokens(
        self, server: Path, tmp_path: Path
    ) -> None:
        target = tmp_path / "ana.zip"

        manifest = export_person(_profile(ANA), target)

        with zipfile.ZipFile(target) as archive:
            names = set(archive.namelist())
            stored = json.loads(archive.read("manifest.json"))
            body = b"".join(archive.read(n) for n in names)
        assert "profile/models/exp/run_a/run.json" in names
        assert "profile/datasets/beans/a.txt" in names
        assert f"profile/uploads/{'0' * 32}/archive.zip" in names
        assert "profile/profile.json" in names
        assert "wandb/run.log" in names
        assert ANA_TOKEN.encode() not in body
        assert b"ghp_ana" not in body
        assert not any("token" in n for n in names)
        assert stored == manifest
        assert stored["slug"] == user_slug(ANA)
        assert stored["login"] == ANA
        assert stored["counts"]["runs"] == 2
        assert stored["counts"]["datasets"] == 1
        assert stored["counts"]["files"] == len(names) - 1
        assert stored["tokens_saved"] == ["hub", "github", "colab"]
        assert stored["tokens_exported"] is False
        assert stored["visionforge_version"]

    def test_refuses_to_overwrite(self, server: Path, tmp_path: Path) -> None:
        target = tmp_path / "ana.zip"
        target.write_bytes(b"mine")
        ana = _profile(ANA)

        with pytest.raises(PersonError):
            export_person(ana, target)
        assert target.read_bytes() == b"mine"

    def test_refuses_a_target_inside_the_persons_folder(self, server: Path) -> None:
        ana = _profile(ANA)
        target = PROFILES_DIR / ana.slug / "me.zip"

        with pytest.raises(PersonError):
            export_person(ana, target)
        assert not target.exists()

    def test_cli_refuses_an_existing_file(
        self, server: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "ana.zip"
        target.write_bytes(b"mine")

        code = _main(["export", ANA, "--to", str(target)], monkeypatch)

        assert code == 2
        assert target.read_bytes() == b"mine"

    def test_cli_writes_the_zip(
        self, server: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "beto.zip"

        code = _main(["export", user_slug(BETO), "--to", str(target)], monkeypatch)

        assert code == 0
        assert zipfile.is_zipfile(target)


class TestRemove:
    def _ana_paths(self) -> list[Path]:
        ana = find_person(ANA)
        return [
            PROFILES_DIR / ana.slug,
            PROFILES_DIR.parent / "wandb" / ana.slug,
            profile_home(ana.slug),
            token_file("hub", ana),
            token_file("github", ana),
        ]

    def test_without_yes_deletes_nothing(
        self, server: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = self._ana_paths()

        code = _main(["remove", ANA], monkeypatch)

        assert code == 1
        assert all(p.exists() for p in paths)

    def test_yes_needs_the_server_stopped(
        self, server: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = self._ana_paths()

        code = _main(["remove", ANA, "--yes"], monkeypatch)

        assert code == 2
        assert all(p.exists() for p in paths)

    def test_erases_everything_of_the_person_only(
        self, server: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = self._ana_paths()
        beto = find_person(BETO)

        code = _main(["remove", ANA, "--yes", "--server-stopped"], monkeypatch)

        assert code == 0
        assert [p for p in paths if p.exists()] == []
        assert not any(PROFILES_DIR.glob(".*deleting*"))
        assert (PROFILES_DIR / beto.slug / "models" / "exp" / "r" / "run.json").exists()
        assert token_file("github", beto).read_text(encoding="utf-8") == BETO_TOKEN
        assert [p.slug for p in list_people()] == [beto.slug]

    def test_the_default_profile_is_refused(
        self, server: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (PROFILES_DIR.parent / "models").mkdir(parents=True)

        code = _main(["remove", "default", "--yes", "--server-stopped"], monkeypatch)

        assert code == 2
        assert (PROFILES_DIR.parent / "models").is_dir()

    def test_a_traversal_is_refused(
        self, server: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code = _main(["remove", "..", "--yes", "--server-stopped"], monkeypatch)

        assert code == 2
        assert PROFILES_DIR.is_dir()


class TestLinksInsideAProfile:
    @pytest.fixture
    def outside(self, server: Path, tmp_path: Path) -> Path:
        target = tmp_path / "not_ana"
        target.mkdir()
        (target / "secret.txt").write_text("not hers", encoding="utf-8")
        _link_dir(PROFILES_DIR / user_slug(ANA) / "datasets" / "planted", target)
        return target

    def test_export_does_not_follow_it(self, outside: Path, tmp_path: Path) -> None:
        target = tmp_path / "ana.zip"

        manifest = export_person(find_person(ANA), target)

        with zipfile.ZipFile(target) as archive:
            names = archive.namelist()
        assert not any("secret.txt" in n for n in names)
        assert manifest["links_skipped"] == ["profile/datasets/planted"]

    def test_remove_does_not_follow_it(
        self, outside: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code = _main(["remove", ANA, "--yes", "--server-stopped"], monkeypatch)

        assert code == 0
        assert (outside / "secret.txt").read_text(encoding="utf-8") == "not hers"
        assert not (PROFILES_DIR / user_slug(ANA)).exists()


def test_the_server_command_does_not_import_ultralytics(
    server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(tpp, "apply_env_opt_outs", lambda: calls.append("env"))
    monkeypatch.setattr(tpp, "apply_opt_outs", lambda: calls.append("full"))

    code = _main(["people", "--json"], monkeypatch)

    assert code == 0
    assert calls == ["env"]
