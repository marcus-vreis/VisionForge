"""The ``visionforge server`` operator commands: people, export, remove (ADR-257)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from visionforge.utils.messages import current_lang, tr

_DESCRIPTION = (
    "Operate a 'visionforge gui --server' install from its machine, with the\n"
    "server stopped for 'remove'. Run it in the folder the server runs in (it\n"
    "reads outputs/profiles there) with the same VISIONFORGE_HOME (saved tokens)."
)
# Exit status of a ``remove`` that only printed what it would erase.
DRY_RUN_EXIT = 1
_COLUMNS = (
    "server_admin.col_person",
    "server_admin.col_slug",
    "server_admin.col_disk",
    "server_admin.col_runs",
    "server_admin.col_datasets",
    "server_admin.col_last",
)
_KINDS = {
    "profile": "server_admin.kind_profile",
    "wandb": "server_admin.kind_wandb",
    "colab": "server_admin.kind_colab",
}


def add_server_parser(subparsers: Any) -> None:
    """Register ``server`` and its subcommands on the CLI's subparsers."""
    parser = subparsers.add_parser(
        "server",
        help="Operator commands for --server: list, export or remove a person.",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="server_command", required=True)
    people = commands.add_parser(
        "people", help="one row per person: login, slug, disk, runs, datasets"
    )
    people.add_argument("--json", action="store_true", help="print JSON")
    export = commands.add_parser(
        "export", help="zip everything of a person (saved tokens excluded)"
    )
    export.add_argument("person", help="slug or login of the person")
    export.add_argument(
        "--to", type=Path, required=True, metavar="FILE.zip", help="new .zip file"
    )
    remove = commands.add_parser(
        "remove", help="erase a person; without --yes only lists what would go"
    )
    remove.add_argument("person", help="slug or login of the person")
    remove.add_argument("--yes", action="store_true", help="really erase")
    remove.add_argument(
        "--server-stopped",
        action="store_true",
        help=(
            "confirm the server is not running: its queue lives only in memory, "
            "so a job of this person cannot be seen from disk"
        ),
    )


def _size(size: int) -> str:
    from visionforge.gui.disk_quota import size_text

    return size_text(size, current_lang())


def _row(person: Any) -> list[str]:
    when = person.last_activity
    return [
        person.login or person.name,
        person.slug,
        _size(person.size_bytes),
        str(person.runs),
        str(person.datasets),
        when.astimezone().strftime("%Y-%m-%d %H:%M") if when else "-",
    ]


def _print_table(rows: list[list[str]]) -> None:
    header = [tr(key) for key in _COLUMNS]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)))


def _people(args: argparse.Namespace) -> None:
    from visionforge.gui.server_admin import PROFILES_DIR, list_people

    found = list_people()
    if args.json:
        print(json.dumps([p.as_json() for p in found], ensure_ascii=False, indent=2))
        return
    if not found:
        print(tr("server_admin.no_people", folder=str(PROFILES_DIR)))
        return
    _print_table([_row(p) for p in found])


def _export(args: argparse.Namespace) -> None:
    from visionforge.gui.server_admin import export_person, find_person

    manifest = export_person(find_person(args.person), args.to)
    counts = manifest["counts"]
    tokens = ", ".join(manifest["tokens_saved"]) or tr("server_admin.none")
    print(
        tr(
            "server_admin.exported",
            path=str(args.to),
            files=counts["files"],
            size=_size(counts["bytes"]),
            tokens=tokens,
        )
    )


def _describe(holding: Any) -> str:
    if holding.service:
        return tr("server_admin.kind_token", service=holding.service)
    return tr(_KINDS[holding.kind])


def _remove(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from visionforge.gui.server_admin import find_person, holdings, remove_person

    profile = find_person(args.person)
    if args.yes and not args.server_stopped:
        parser.exit(2, f"visionforge: {tr('server_admin.need_stopped')}\n")
    if not args.yes:
        print(tr("server_admin.would_remove", slug=profile.slug, name=profile.name))
        for h in holdings(profile):
            print(
                tr(
                    "server_admin.holding",
                    what=_describe(h),
                    path=h.path,
                    files=h.files,
                    size=_size(h.size_bytes),
                )
            )
        print(tr("server_admin.dry_run"))
        sys.exit(DRY_RUN_EXIT)
    failed = 0
    for holding, error in remove_person(profile):
        if error is None:
            print(
                tr("server_admin.removed", what=_describe(holding), path=holding.path)
            )
            continue
        failed += 1
        print(
            tr("server_admin.remove_failed", path=holding.path, reason=error),
            file=sys.stderr,
        )
    if failed:
        sys.exit(1)


def run_server_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Run ``server <command>``; exit 2 when the person or the request is refused."""
    from visionforge.gui.server_admin import PersonError

    try:
        if args.server_command == "people":
            _people(args)
        elif args.server_command == "export":
            _export(args)
        else:
            _remove(args, parser)
    except PersonError as exc:
        parser.exit(2, f"visionforge: {exc}\n")
