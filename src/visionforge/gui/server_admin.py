"""What a server keeps of each person, for the operator's commands (ADR-257).

``visionforge server people|export|remove`` read and erase what this module
finds on disk; nothing here talks to a running server. A person's data is:

- the profile folder ``outputs/profiles/<slug>/`` (runs, plots, logs, reports,
  own datasets, upload staging in ``uploads/``, the ``delete_after_run`` marks
  and ``profile.json``);
- the W&B local run folder ``outputs/wandb/<slug>/`` (ADR-172);
- one token file per service under the config folder, named by a hash of the
  slug and the absolute models folder (``profile_tokens.token_file``);
- the Colab CLI home ``<config>/colab/<slug>/`` (local installs only, ADR-219).

Links and junctions are never followed: a link planted in a profile is neither
copied into an export nor used to delete what it points at.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BufferedWriter
from pathlib import Path
from typing import Any, get_args

from visionforge import __version__
from visionforge.gui.api.colab_connection import profile_home
from visionforge.gui.api.profile_tokens import Service, token_file
from visionforge.gui.api.profiles import (
    DEFAULT_SLUG,
    PROFILE_FILENAME,
    Profile,
    ProfileError,
    is_valid_slug,
    list_profiles,
    resolve_profile,
)
from visionforge.gui.disk_quota import folder_bytes
from visionforge.gui.server_mode import normalize_user, user_slug
from visionforge.utils.messages import tr

# The folder the GUI reads, relative to the directory it was started in
# (``routes._PROFILES_DIR``); token file names depend on its absolute form.
PROFILES_DIR = Path("outputs/profiles")
RUN_FILENAME = "run.json"
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1
SERVICES: tuple[Service, ...] = get_args(Service)


class PersonError(Exception):
    """The person cannot be found, or the operation was refused; nothing changed."""


@dataclass(frozen=True)
class PersonSummary:
    """One row of ``visionforge server people``."""

    slug: str
    name: str
    login: str | None
    size_bytes: int
    runs: int
    datasets: int
    last_activity: datetime | None

    def as_json(self) -> dict[str, Any]:
        """The row as JSON-ready values; times carry their UTC offset."""
        when = self.last_activity
        return {
            "slug": self.slug,
            "name": self.name,
            "login": self.login,
            "size_bytes": self.size_bytes,
            "runs": self.runs,
            "datasets": self.datasets,
            "last_activity": when.isoformat(timespec="seconds") if when else None,
        }


@dataclass(frozen=True)
class Holding:
    """One place that holds data of a person, with what it holds."""

    kind: str
    path: Path
    files: int
    size_bytes: int
    service: str | None = None


@dataclass
class _Archived:
    files: int = 0
    size_bytes: int = 0
    links_skipped: list[str] = field(default_factory=list)


def _is_link(entry: os.DirEntry[str]) -> bool:
    return entry.is_symlink() or entry.is_junction()


def _entries(root: Path) -> Iterator[os.DirEntry[str]]:
    """Every entry under ``root``, without entering a link or a junction."""
    pending = [root]
    while pending:
        try:
            with os.scandir(pending.pop()) as found:
                entries = list(found)
        except OSError:
            continue
        for entry in entries:
            yield entry
            if not _is_link(entry) and entry.is_dir(follow_symlinks=False):
                pending.append(Path(entry.path))


def _is_plain_file(entry: os.DirEntry[str]) -> bool:
    return not _is_link(entry) and entry.is_file(follow_symlinks=False)


def _mtime(path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(path.lstat().st_mtime, UTC)
    except OSError:
        return None


def _run_files(folder: Path) -> list[Path]:
    """The ``run.json`` of every run under the profile's ``models`` folder."""
    models = folder / "models"
    if models.is_symlink() or not models.is_dir():
        return []
    return [
        Path(entry.path)
        for entry in _entries(models)
        if entry.name == RUN_FILENAME and _is_plain_file(entry)
    ]


def _dataset_count(folder: Path) -> int:
    """Folders in the person's own dataset folder, as **Meus datasets** lists them."""
    own = folder / "datasets"
    if own.is_symlink() or not own.is_dir():
        return 0
    try:
        with os.scandir(own) as found:
            return sum(
                1 for e in found if not _is_link(e) and e.is_dir(follow_symlinks=False)
            )
    except OSError:
        return 0


def _login(profile: Profile) -> str | None:
    """The login the profile was made for, when its saved name still is that login.

    Server mode names a new profile after the login it got (``ensure_profile``);
    no other copy of the login is kept, so a renamed profile has none.
    """
    user = normalize_user(profile.name)
    return user if user is not None and user_slug(user) == profile.slug else None


def _summary(profile: Profile, profiles_dir: Path) -> PersonSummary:
    folder = profiles_dir / profile.slug
    runs = _run_files(folder)
    times = [t for t in map(_mtime, [*runs, folder / PROFILE_FILENAME]) if t]
    return PersonSummary(
        slug=profile.slug,
        name=profile.name,
        login=_login(profile),
        size_bytes=folder_bytes(folder),
        runs=len(runs),
        datasets=_dataset_count(folder),
        last_activity=max(times) if times else None,
    )


def list_people(profiles_dir: Path = PROFILES_DIR) -> list[PersonSummary]:
    """Every profile folder of the server, by display name; the default is left out."""
    profiles = list_profiles(profiles_dir, profiles_dir.parent / "models")
    return [_summary(p, profiles_dir) for p in profiles if not p.is_default]


def _candidate_slugs(person: str) -> list[str]:
    """The slug as typed, then the slug server mode gives that login."""
    found = [person] if is_valid_slug(person) else []
    user = normalize_user(person)
    if user is not None:
        found.append(user_slug(user))
    return found


def find_person(person: str, profiles_dir: Path = PROFILES_DIR) -> Profile:
    """The profile named by a slug or by the login the proxy sent.

    Raises:
        PersonError: the default profile, a name that is no person here, or a
            folder that is a link or resolves outside ``profiles_dir``.
    """
    typed = person.strip()
    if typed.casefold() == DEFAULT_SLUG:
        raise PersonError(tr("server_admin.default_refused"))
    for slug in _candidate_slugs(typed):
        folder = profiles_dir / slug
        if not folder.is_dir() and not folder.is_symlink():
            continue
        if folder.is_symlink() or folder.is_junction():
            raise PersonError(tr("server_admin.linked", path=str(folder)))
        try:
            return resolve_profile(slug, profiles_dir, profiles_dir.parent / "models")
        except ProfileError as exc:
            raise PersonError(str(exc)) from None
    raise PersonError(
        tr("server_admin.unknown", person=typed[:80], folder=str(profiles_dir))
    )


def _tree_holding(kind: str, path: Path) -> Holding | None:
    if path.is_symlink() or path.is_junction():
        return Holding(kind, path, 0, 0)
    if not path.is_dir():
        return None
    files = [e for e in _entries(path) if _is_plain_file(e)]
    size = sum(e.stat(follow_symlinks=False).st_size for e in files)
    return Holding(kind, path, len(files), size)


def _token_holdings(profile: Profile) -> list[Holding]:
    found = []
    for service in SERVICES:
        path = token_file(service, profile)
        try:
            size = path.lstat().st_size
        except OSError:
            continue
        found.append(Holding("token", path, 1, size, service=service))
    return found


def holdings(profile: Profile, profiles_dir: Path = PROFILES_DIR) -> list[Holding]:
    """Every place that holds data of ``profile``: folders first, then tokens."""
    trees = [
        _tree_holding("profile", profiles_dir / profile.slug),
        _tree_holding("wandb", profiles_dir.parent / "wandb" / profile.slug),
        _tree_holding("colab", profile_home(profile.slug)),
    ]
    return [h for h in trees if h is not None] + _token_holdings(profile)


def saved_tokens(profile: Profile) -> list[str]:
    """The services that have a token file for ``profile``, plus ``colab``."""
    found = [h.service for h in _token_holdings(profile) if h.service]
    colab = profile_home(profile.slug)
    if colab.is_dir() and not colab.is_symlink():
        found.append("colab")
    return found


def _add_tree(
    archive: zipfile.ZipFile, root: Path, prefix: str, done: _Archived
) -> None:
    """Write every regular file under ``root`` as ``prefix/<relative path>``."""
    for entry in _entries(root):
        relative = Path(entry.path).relative_to(root).as_posix()
        name = f"{prefix}/{relative}"
        if _is_link(entry):
            done.links_skipped.append(name)
            continue
        if not entry.is_file(follow_symlinks=False):
            continue
        try:
            # ``write`` copies in chunks: the archive never sits in memory.
            archive.write(entry.path, name)
        except FileNotFoundError:
            continue
        done.files += 1
        done.size_bytes += entry.stat(follow_symlinks=False).st_size


def _manifest(
    profile: Profile, profiles_dir: Path, done: _Archived, wandb: bool
) -> dict[str, Any]:
    summary = _summary(profile, profiles_dir)
    return {
        "format": MANIFEST_FORMAT,
        "slug": profile.slug,
        "name": profile.name,
        "login": summary.login,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "visionforge_version": __version__,
        "counts": {
            "files": done.files,
            "bytes": done.size_bytes,
            "runs": summary.runs,
            "datasets": summary.datasets,
        },
        "folders": {"profile": "profile/", "wandb": "wandb/" if wandb else None},
        "tokens_saved": saved_tokens(profile),
        "tokens_exported": False,
        "links_skipped": done.links_skipped,
    }


def _open_new(destination: Path) -> BufferedWriter:
    try:
        return destination.open("xb")
    except FileExistsError:
        raise PersonError(
            tr("server_admin.export_exists", path=str(destination))
        ) from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise PersonError(
            tr("server_admin.export_failed", path=str(destination), reason=reason)
        ) from exc


def export_person(
    profile: Profile, destination: Path, profiles_dir: Path = PROFILES_DIR
) -> dict[str, Any]:
    """Zip the person's folders and a manifest into ``destination``; return the manifest.

    Saved tokens stay out: the manifest names the services that had one.

    Raises:
        PersonError: ``destination`` exists, sits inside the person's folder or
            cannot be written; a half-written file is removed.
    """
    folder = (profiles_dir / profile.slug).resolve()
    target = destination.absolute()
    if target.resolve().is_relative_to(folder):
        raise PersonError(tr("server_admin.export_inside", folder=str(folder)))
    handle = _open_new(target)
    done = _Archived()
    try:
        with (
            handle,
            zipfile.ZipFile(
                handle, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False
            ) as archive,
        ):
            _add_tree(archive, folder, "profile", done)
            wandb = profiles_dir.parent / "wandb" / profile.slug
            has_wandb = wandb.is_dir() and not wandb.is_symlink()
            if has_wandb and not wandb.is_junction():
                _add_tree(archive, wandb, "wandb", done)
            manifest = _manifest(profile, profiles_dir, done, has_wandb)
            text = json.dumps(manifest, ensure_ascii=False, indent=2)
            archive.writestr(MANIFEST_NAME, text)
    except OSError as exc:
        target.unlink(missing_ok=True)
        reason = exc.strerror or type(exc).__name__
        raise PersonError(
            tr("server_admin.export_failed", path=str(target), reason=reason)
        ) from exc
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return manifest


def _clear_readonly(func: Callable[..., Any], path: str, exc: BaseException) -> None:
    """``rmtree`` retry for a read-only file, which Windows refuses to delete."""
    if not isinstance(exc, PermissionError):
        raise exc
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _erase(holding: Holding) -> None:
    """Delete one holding; a link is removed itself, never what it points at."""
    path = holding.path
    if path.is_symlink() or path.is_junction() or not path.is_dir():
        path.unlink(missing_ok=True)
        return
    # Renamed first so a half-finished delete never reads as the person's folder.
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
    doomed = path.with_name(f".{path.name}.deleting-{stamp}")
    path.rename(doomed)
    shutil.rmtree(doomed, onexc=_clear_readonly)


def remove_person(
    profile: Profile, profiles_dir: Path = PROFILES_DIR
) -> list[tuple[Holding, str | None]]:
    """Erase every holding of ``profile``; each with ``None`` or why it failed."""
    if profile.is_default:
        raise PersonError(tr("server_admin.default_refused"))
    done: list[tuple[Holding, str | None]] = []
    # Tokens and small folders before the profile: a failure there leaves the
    # profile in place, which ``people`` still shows and a retry finds.
    for holding in reversed(holdings(profile, profiles_dir)):
        try:
            _erase(holding)
        except OSError as exc:
            done.append((holding, exc.strerror or type(exc).__name__))
            continue
        done.append((holding, None))
    return done


__all__ = [
    "MANIFEST_NAME",
    "PROFILES_DIR",
    "Holding",
    "PersonError",
    "PersonSummary",
    "export_person",
    "find_person",
    "holdings",
    "list_people",
    "remove_person",
    "saved_tokens",
]
