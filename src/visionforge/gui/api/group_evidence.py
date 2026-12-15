"""Evidence report of a replicate group: the model card's counterpart for seeds.

The per-run card (``model_card.py``) describes one training. A replicate group
(ADR-056, ADR-113) is the unit a paper's claim rests on, so its report says what
the seeds support and what they do not: mean ± 95% CI per metric, the seeds
behind it, the smallest p a paired test could reach with that many seeds, whether
every replicate saw the same data and ran in the same environment, and what was
not measured.

Nothing statistical is computed here. The aggregates are the ones the group's
``run.json`` copied from the job's report (``aggregate_replicates``), the p floor
is ``significance.min_achievable_p`` and the dataset check is
``dataset_fingerprint.same_dataset``. ``render_group_evidence_markdown`` is pure
over the group record and its children's records; ``read_group_children`` is the
only function that touches the disk.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loguru import logger

from visionforge.core.dataset_fingerprint import same_dataset
from visionforge.core.run_record_version import load_run_record
from visionforge.core.significance import min_achievable_p
from visionforge.gui.api.model_card import _card_status, _card_value
from visionforge.utils.messages import tr_artifact

REPLICATES_KIND = "replicates"
_RUN_FILENAME = "run.json"
_SUCCESS = "success"
# The level the "five seeds can never be significant" warning is stated at.
_ALPHA = 0.05
_DIGEST_SHOWN = 12

Record = dict[str, Any]


def is_replicate_group(data: Mapping[str, Any]) -> bool:
    """Whether a run.json is a replicate group's (ADR-113)."""
    group = data.get("group")
    return isinstance(group, dict) and group.get("kind") == REPLICATES_KIND


def _inside(root: Path, path: Path, *, confine: bool) -> bool:
    """Whether ``path`` sits under ``root``; a link out counts only when unconfined."""
    if path.resolve().is_relative_to(root.resolve()):
        return True
    return not confine and Path(os.path.abspath(path)).is_relative_to(
        Path(os.path.abspath(root))
    )


def read_group_children(
    data: Mapping[str, Any], models_dir: Path, *, confine: bool
) -> dict[str, Record | None]:
    """The ``run.json`` of every child with a folder, keyed by that folder.

    A child outside ``models_dir`` or whose record cannot be read maps to
    ``None``: the report then says the check could not be made for that seed
    instead of failing. ``confine`` refuses a child reached through a link out
    of ``models_dir``, as ``_find_run_dir`` does for a named profile (ADR-114).
    """
    out: dict[str, Record | None] = {}
    for child in (data.get("group") or {}).get("children") or []:
        run_dir = child.get("run_dir")
        if not run_dir:
            continue
        path = Path(run_dir)
        if not _inside(models_dir, path, confine=confine):
            logger.warning("Evidence report: {} is outside {}", path, models_dir)
            out[run_dir] = None
            continue
        try:
            out[run_dir] = load_run_record(path / _RUN_FILENAME)
        except Exception as exc:  # noqa: BLE001 - one bad seed must not hide the rest
            logger.warning("Evidence report: cannot read {}: {}", path, exc)
            out[run_dir] = None
    return out


def _seed_list(seeds: list[Any]) -> str:
    return ", ".join(str(s) for s in seeds) if seeds else "—"


def _finished(group: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [c for c in group.get("children") or [] if c.get("status") == _SUCCESS]


def _child_record(
    child: Mapping[str, Any], children: Mapping[str, Record | None]
) -> Record | None:
    """A child's record by its folder: two seeds never share one, run ids could."""
    return children.get(child.get("run_dir") or "")


def _identity_lines(run_dir: Path, data: Mapping[str, Any]) -> list[str]:
    """Title, group id, task, headline metric and where the numbers came from."""
    group = data["group"]
    name = data.get("experiment", run_dir.name)
    lines = [
        f"# {tr_artifact('evidence.title', name=name)}",
        "",
        tr_artifact("evidence.intro"),
        "",
        f"- **{tr_artifact('evidence.group_id')}:** `{run_dir.name or data.get('id', '')}`",
        f"- **{tr_artifact('card.timestamp')}:** {data.get('timestamp', '?')}",
        f"- **{tr_artifact('card.status')}:** {_card_status(data.get('status'))}",
    ]
    if group.get("stopped"):
        lines.append(f"- **{tr_artifact('card.stopped')}:** {tr_artifact('card.yes')}")
    task = data.get("task_label") or data.get("task")
    task = task or (data.get("config") or {}).get("task")
    if task:
        lines.append(f"- **{tr_artifact('card.task')}:** {task}")
    if group.get("metric"):
        lines.append(f"- **{tr_artifact('evidence.headline')}:** `{group['metric']}`")
    if group.get("report_path"):
        lines.append(
            f"- **{tr_artifact('evidence.source')}:** `{group['report_path']}`"
        )
    lines.append("")
    return lines


def _seed_lines(group: Mapping[str, Any]) -> list[str]:
    """Seeds asked for, seeds behind the statistics, and the ones left out."""
    requested = list(group.get("seeds") or [])
    used = list(group.get("seeds_finished") or [])
    lines = [
        f"## {tr_artifact('evidence.seeds')}",
        "",
        f"- **{tr_artifact('evidence.seeds_requested', n=len(requested))}:** "
        f"{_seed_list(requested)}",
        f"- **{tr_artifact('evidence.seeds_used', n=len(used))}:** {_seed_list(used)}",
    ]
    for child in group.get("children") or []:
        if child.get("status") != _SUCCESS:
            lines.append(
                "- "
                + tr_artifact(
                    "evidence.seed_not_finished",
                    seed=child.get("seed"),
                    status=child.get("status") or "?",
                )
            )
    lines.append("")
    return lines


def _ordered_metrics(group: Mapping[str, Any]) -> list[str]:
    """The headline metric first, then the others in the report's order."""
    names = list((group.get("aggregates") or {}).keys())
    headline = group.get("metric")
    if headline in names:
        names.remove(headline)
        names.insert(0, headline)
    return names


def _interval(low: Any, high: Any) -> str:
    if low is None or high is None:
        return "—"
    return f"[{low:.4f}, {high:.4f}]"


def _mean_cell(agg: Mapping[str, Any]) -> str:
    """``mean ± half-width`` for a symmetric interval, the mean alone otherwise."""
    mean, high = agg.get("mean"), agg.get("ci95_high")
    if mean is None:
        return "—"
    if high is None or agg.get("ci95_clipped"):
        return _card_value(float(mean))
    return f"{mean:.4f} ± {high - mean:.4f}"


def _metric_lines(group: Mapping[str, Any]) -> list[str]:
    """Mean ± CI, both intervals and the std of every aggregated metric."""
    aggregates: Mapping[str, Any] = group.get("aggregates") or {}
    lines = [f"## {tr_artifact('evidence.metrics')}", ""]
    names = [n for n in _ordered_metrics(group) if isinstance(aggregates[n], dict)]
    if not names:
        return [*lines, tr_artifact("card.none_recorded"), ""]
    lines.extend(
        [
            f"| {tr_artifact('card.metric')} | n | {tr_artifact('evidence.col_mean_ci')} "
            f"| {tr_artifact('evidence.col_ci_t')} | {tr_artifact('card.ci_bootstrap')} "
            f"| {tr_artifact('evidence.col_std')} |",
            "|---|---|---|---|---|---|",
        ]
    )
    notes: list[str] = []
    for name in names:
        agg = aggregates[name]
        t_interval = _interval(agg.get("ci95_low"), agg.get("ci95_high"))
        if agg.get("ci95_clipped"):
            t_interval += " †"
        boot = _interval(agg.get("boot95_low"), agg.get("boot95_high"))
        lines.append(
            f"| {name} | {agg.get('n', '?')} | {_mean_cell(agg)} | {t_interval} "
            f"| {boot} | {_card_value(agg.get('std'))} |"
        )
        if agg.get("n_non_finite"):
            notes.append(
                tr_artifact(
                    "evidence.non_finite_note", metric=name, n=agg["n_non_finite"]
                )
            )
    if any(aggregates[n].get("ci95_clipped") for n in names):
        notes.append(tr_artifact("evidence.clipped_note"))
    if any(aggregates[n].get("n") == 1 for n in names):
        notes.append(tr_artifact("evidence.single_seed_note"))
    lines.append("")
    for note in notes:
        lines.extend([note, ""])
    return lines


def _power_lines(n_seeds: int) -> list[str]:
    """The smallest p a paired rank test can return with this many seeds."""
    floor = min_achievable_p("wilcoxon", n_seeds)
    lines = [
        f"## {tr_artifact('evidence.power')}",
        "",
        tr_artifact("evidence.power_floor", n=n_seeds, floor=floor),
    ]
    if floor > _ALPHA:
        lines.extend(["", tr_artifact("evidence.power_blocked", floor=floor)])
    lines.append("")
    return lines


def _fingerprint(record: Record | None) -> dict[str, Any]:
    if record is None:
        return {}
    fingerprint = record.get("dataset_fingerprint")
    return fingerprint if isinstance(fingerprint, dict) else {}


def _dataset_verdict(
    rows: list[tuple[Any, Record | None]],
) -> str:
    """Same data in every finished seed, different data, or not checkable."""
    if not rows:
        return tr_artifact("evidence.dataset_none")
    unread = [seed for seed, record in rows if record is None]
    missing = [
        seed
        for seed, record in rows
        if record is not None and not _fingerprint(record).get("digest")
    ]
    comparable = [
        (seed, _fingerprint(record))
        for seed, record in rows
        if _fingerprint(record).get("digest")
    ]
    differs: list[Any] = []
    unmatched: list[Any] = []
    if comparable:
        first_seed, first = comparable[0]
        for seed, fingerprint in comparable[1:]:
            same = same_dataset(first, fingerprint)
            if same is False:
                differs.append(seed)
            elif same is None:
                unmatched.append(seed)
    # A digest that does not match is a finding even when other seeds are
    # unreadable: those cannot make the data the same again.
    if differs:
        return tr_artifact(
            "evidence.dataset_differs", seeds=_seed_list(differs), first=first_seed
        )
    reasons: list[str] = []
    if unread:
        reasons.append(tr_artifact("evidence.reason_unread", seeds=_seed_list(unread)))
    if missing:
        reasons.append(
            tr_artifact("evidence.reason_missing", seeds=_seed_list(missing))
        )
    if unmatched:
        reasons.append(
            tr_artifact("evidence.reason_method", seeds=_seed_list(unmatched))
        )
    if reasons:
        return tr_artifact("evidence.dataset_unverifiable", reason="; ".join(reasons))
    return tr_artifact("evidence.dataset_same", n=len(rows))


def _dataset_lines(
    group: Mapping[str, Any], children: Mapping[str, Record | None]
) -> list[str]:
    """Each finished seed's fingerprint, then whether they all agree."""
    rows = [(c.get("seed"), _child_record(c, children)) for c in _finished(group)]
    lines = [f"## {tr_artifact('evidence.dataset')}", ""]
    if rows:
        lines.extend(
            [
                f"| Seed | {tr_artifact('card.run_id')} "
                f"| {tr_artifact('evidence.col_fingerprint')} "
                f"| {tr_artifact('evidence.col_method')} "
                f"| {tr_artifact('evidence.col_files')} |",
                "|---|---|---|---|---|",
            ]
        )
        for child, (seed, record) in zip(_finished(group), rows, strict=True):
            fingerprint = _fingerprint(record)
            if record is None:
                cells = [tr_artifact("evidence.not_read"), "—", "—"]
            elif not fingerprint.get("digest"):
                cells = [tr_artifact("evidence.no_fingerprint"), "—", "—"]
            else:
                cells = [
                    f"`{str(fingerprint['digest'])[:_DIGEST_SHOWN]}`",
                    str(fingerprint.get("method", "?")),
                    str(fingerprint.get("n_files", "?")),
                ]
            lines.append(
                f"| {seed} | `{child.get('run_id')}` | " + " | ".join(cells) + " |"
            )
        lines.append("")
    lines.extend([_dataset_verdict(rows), ""])
    return lines


def _environment_rows(
    entries: list[tuple[Any, dict[str, Any]]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """One row per key: the shared value, or each seed's when they differ."""
    keys = list(dict.fromkeys(k for _, env in entries for k in env))
    rows: list[tuple[str, str]] = []
    differing: list[str] = []
    for key in keys:
        values = [(seed, env.get(key)) for seed, env in entries]
        distinct = {str(v) for _, v in values}
        if len(distinct) == 1:
            rows.append((key, f"`{values[0][1]}`"))
        else:
            differing.append(key)
            rows.append(
                (key, "; ".join(f"seed {seed}: `{value}`" for seed, value in values))
            )
    return rows, differing


def _environment_lines(
    data: Mapping[str, Any],
    group: Mapping[str, Any],
    children: Mapping[str, Record | None],
) -> list[str]:
    """The finished seeds' environments side by side, with their device."""
    lines = [f"## {tr_artifact('evidence.environment')}", ""]
    entries: list[tuple[Any, dict[str, Any]]] = []
    missing: list[Any] = []
    for child in _finished(group):
        record = _child_record(child, children)
        env = (record or {}).get("environment")
        if not isinstance(env, dict):
            missing.append(child.get("seed"))
            continue
        device = (record or {}).get("device_used")
        entries.append((child.get("seed"), {**env, "device_used": device}))
    if not entries and isinstance(data.get("environment"), dict):
        # Every child unreadable: the group copied one child's environment.
        lines.extend([tr_artifact("evidence.env_from_group"), ""])
        entries = [
            ("—", {**data["environment"], "device_used": data.get("device_used")})
        ]
    if not entries:
        return [*lines, tr_artifact("card.none_recorded"), ""]
    rows, differing = _environment_rows(entries)
    if differing:
        lines.append(tr_artifact("evidence.env_differs", keys=", ".join(differing)))
    else:
        lines.append(tr_artifact("evidence.env_same", n=len(entries)))
    if missing:
        lines.extend(
            ["", tr_artifact("evidence.env_missing", seeds=_seed_list(missing))]
        )
    lines.extend(
        [
            "",
            f"| {tr_artifact('card.field')} | {tr_artifact('card.value')} |",
            "|---|---|",
            *(f"| {key} | {value} |" for key, value in rows),
            "",
        ]
    )
    return lines


def _limit_lines(
    group: Mapping[str, Any], children: Mapping[str, Record | None]
) -> list[str]:
    """What these numbers do not cover: fixed limits, then this group's own."""
    n_requested = len(group.get("seeds") or [])
    n_used = len(group.get("seeds_finished") or [])
    items = [
        tr_artifact("evidence.limit_scope"),
        tr_artifact("evidence.limit_no_comparison"),
        tr_artifact("evidence.limit_t_assumption"),
        tr_artifact("evidence.limit_test_noise"),
    ]
    if n_used < 2:
        items.append(tr_artifact("evidence.limit_no_interval"))
    if n_used < n_requested:
        items.append(
            tr_artifact(
                "evidence.limit_unfinished", k=n_requested - n_used, n=n_requested
            )
        )
    if group.get("stopped"):
        items.append(tr_artifact("evidence.limit_stopped"))
    methods = {
        _fingerprint(_child_record(c, children)).get("method") for c in _finished(group)
    }
    if "manifest" in methods:
        items.append(tr_artifact("evidence.limit_manifest"))
    return [
        f"## {tr_artifact('evidence.limits')}",
        "",
        *(f"- {item}" for item in items),
        "",
    ]


def render_group_evidence_markdown(
    run_dir: Path, data: Mapping[str, Any], children: Mapping[str, Record | None]
) -> str:
    """Format a replicate group's run.json and its seeds' records into a report.

    ``children`` maps a child's ``run_dir`` to its ``run.json`` (``None`` when it
    could not be read), as ``read_group_children`` returns it.

    Raises:
        ValueError: when ``data`` is not a replicate group's record.
    """
    if not is_replicate_group(data):
        raise ValueError("not a replicate group run.json")
    group: Mapping[str, Any] = data["group"]
    lines = _identity_lines(run_dir, data)
    lines.extend(_seed_lines(group))
    lines.extend(_metric_lines(group))
    lines.extend(_power_lines(len(group.get("seeds_finished") or [])))
    lines.extend(_dataset_lines(group, children))
    lines.extend(_environment_lines(data, group, children))
    lines.extend(_limit_lines(group, children))
    return "\n".join(lines)


__all__ = [
    "REPLICATES_KIND",
    "is_replicate_group",
    "read_group_children",
    "render_group_evidence_markdown",
]
