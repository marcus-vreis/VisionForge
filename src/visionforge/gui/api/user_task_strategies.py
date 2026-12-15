"""Server mode: a sweep, replicate set or paired comparison of a person's own task.

``POST /api/custom/{key}/{sweep,replicates,replicated-comparison}`` on a server
that allows a person's own code comes here instead of to ``strategies.py``.
The whole job runs in the job's child (``user_task_child.run_user_strategy``):
the config validated against the task's own Config, the orchestrator, and the
summary files and History group, written under the person's own-code folders
(ADR-255). The server checks the request with what it can read without the
task's code (the stored index and the request itself) and checks the report
the child returns as data before it stores it.
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from visionforge.core.run_groups import refuse_output_paths
from visionforge.gui.api import submission
from visionforge.gui.api.dataset_scope import current_scope
from visionforge.gui.api.execution import _job_state
from visionforge.gui.api.job_call import ChildCallFailed, call_in_job
from visionforge.gui.api.profiles import Profile
from visionforge.gui.api.schemas import (
    ReplicatedComparisonRequest,
    ReplicatesRequest,
    RunResponse,
    SweepRequest,
)
from visionforge.gui.api.user_task_child import (
    MAX_OVERRIDE_KEYS,
    MAX_TEXT_CHARS,
    run_user_strategy,
)
from visionforge.gui.api.user_task_runs import (
    OWN_RUNS,
    inside_folder,
    own_code_config,
    own_code_folders,
    own_task_or_404,
    run_label,
)
from visionforge.gui.api.user_task_store import StoredTask, tasks_dir
from visionforge.utils.messages import tr

Strategy = Literal["sweep", "replicates", "replicated-comparison"]
StrategyRequest = SweepRequest | ReplicatesRequest | ReplicatedComparisonRequest

# The built-in strategies have no ceiling on a server beyond their request
# schemas (replicates <= 50 seeds, a paired comparison <= 20), and a grid or an
# explicit seed list has none at all. A person's own code gets one: no job of
# it trains more than this many units, whatever the strategy.
MAX_OWN_STRATEGY_UNITS = 100
# What the child's report may weigh as JSON; the index of a person's tasks has
# the same ceiling (``user_task_store``).
MAX_REPORT_BYTES = 4 * 1024 * 1024

_Name = Annotated[str, Field(max_length=200)]
_Text = Annotated[str, Field(max_length=MAX_TEXT_CHARS)]
_Metrics = Annotated[dict[_Name, float | None], Field(max_length=256)]
_Stats = Annotated[dict[_Name, bool | int | float | None], Field(max_length=64)]
_Aggregates = Annotated[dict[_Name, _Stats], Field(max_length=256)]
_Overrides = Annotated[dict[_Name, JsonValue], Field(max_length=MAX_OVERRIDE_KEYS)]
_Seeds = Annotated[list[int], Field(max_length=MAX_OWN_STRATEGY_UNITS)]
_Direction = Literal["higher", "lower"]


class _Checked(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Row(_Checked):
    """One trained unit, as every strategy reports it."""

    status: _Name
    metrics: _Metrics
    training_time_s: float | None = None
    error: _Text = ""
    run_dir: Annotated[str, Field(max_length=4096)] | None = None


class SweepRow(_Row):
    """One trial of a sweep."""

    trial_index: int
    overrides: _Overrides
    evaluation_metrics: _Metrics
    selection_split: _Name


class ReplicateRow(_Row):
    """One seed of a replicate set or of a comparison's variant."""

    seed: int


class _Report(_Checked):
    metric: _Name
    stopped: bool
    report_dir: Annotated[str, Field(max_length=4096)]
    # Why the job's History entry was not written, when it was not (ADR-278).
    history_error: _Text | None = None

    def rows(self) -> list[_Row]:
        """Every unit the report names a run folder for."""
        raise NotImplementedError


class SweepReport(_Report):
    """A sweep's report, as ``core.run_groups.finish_sweep`` writes it."""

    mode: Literal["grid", "random", "optuna"]
    metric_direction: _Direction
    selection_split: _Name
    trials: Annotated[list[SweepRow], Field(max_length=MAX_OWN_STRATEGY_UNITS)]
    best_trial: SweepRow | None
    total_trials: int
    successful_trials: int
    failed_count: int
    stopped_count: int
    planned_trials: int

    def rows(self) -> list[_Row]:
        """The trials and the best one."""
        best = [self.best_trial] if self.best_trial is not None else []
        return [*self.trials, *best]


class ReplicatesReport(_Report):
    """A replicate set's report, as ``core.run_groups.finish_replicates`` writes it."""

    seeds: _Seeds
    trials: Annotated[list[ReplicateRow], Field(max_length=MAX_OWN_STRATEGY_UNITS)]
    aggregates: _Aggregates
    headline: _Stats | None
    total_replicates: int
    successful_replicates: int

    def rows(self) -> list[_Row]:
        """The seeds."""
        return list(self.trials)


class VariantReport(_Checked):
    """One variant of a paired comparison."""

    overrides: _Overrides
    aggregates: _Aggregates
    trials: Annotated[list[ReplicateRow], Field(max_length=MAX_OWN_STRATEGY_UNITS)]
    successful: int
    per_seed: Annotated[dict[int, float | None], Field(max_length=256)]


class ReplicatedComparisonReport(_Report):
    """A paired comparison's report, as ``core.replicated_comparison`` builds it."""

    kind: Literal["replicated_comparison"]
    metric_direction: _Direction
    seeds: _Seeds
    alpha: float
    variants: Annotated[
        dict[_Name, VariantReport], Field(max_length=MAX_OWN_STRATEGY_UNITS // 2)
    ]
    comparisons: Annotated[list[dict[_Name, JsonValue]], Field(max_length=1300)]
    best_by_mean: _Name | None
    ranked_by_mean: Annotated[list[_Name], Field(max_length=64)]
    ranking_seeds: _Seeds
    significant_pairs: int
    skipped_variants: Annotated[list[_Name], Field(max_length=64)]
    underpowered: bool
    power_note: _Text | None
    non_finite_seeds: Annotated[dict[_Name, _Seeds], Field(max_length=64)]
    not_run: Annotated[list[_Name], Field(max_length=64)]

    def rows(self) -> list[_Row]:
        """Every seed of every variant."""
        return [row for variant in self.variants.values() for row in variant.trials]


_REPORTS: dict[Strategy, type[_Report]] = {
    "sweep": SweepReport,
    "replicates": ReplicatesReport,
    "replicated-comparison": ReplicatedComparisonReport,
}


def checked_strategy_report(raw: Any, strategy: Strategy, root: Path) -> _Report:
    """The child's report of ``strategy``, its folders all the person's own.

    Raises:
        ValueError: for a report too large, of another shape, or naming a
            folder outside ``<root>/models/own_code`` and ``<root>/own_code/reports``.
    """
    size = len(json.dumps(raw, default=str))
    if size > MAX_REPORT_BYTES:
        raise ValueError(f"the report weighs {size} bytes, past {MAX_REPORT_BYTES}")
    try:
        report = _REPORTS[strategy].model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ValueError(f"{where}: {first['msg']}") from None
    if not inside_folder(report.report_dir, root / OWN_RUNS / "reports"):
        raise ValueError("report_dir is outside the person's own reports")
    runs = root / "models" / OWN_RUNS
    if any(
        row.run_dir and not inside_folder(row.run_dir, runs) for row in report.rows()
    ):
        raise ValueError("a run_dir is outside the person's own runs")
    return report


def _too_many(units: int) -> None:
    """422 when a job would train more units than a person's code may.

    Raises:
        HTTPException: 422 naming both numbers.
    """
    if units > MAX_OWN_STRATEGY_UNITS:
        raise HTTPException(
            422,
            tr("user_task.too_many_units", units=units, limit=MAX_OWN_STRATEGY_UNITS),
        )


def _grid_size(space: dict[str, Any]) -> int:
    """How many trials a grid sets out to run.

    Raises:
        HTTPException: 422 for an axis that is not a non-empty list.
    """
    sizes = [
        len(values) if isinstance(values, list) else 0 for values in space.values()
    ]
    if 0 in sizes:
        raise HTTPException(422, tr("user_task.grid_not_lists"))
    return math.prod(sizes)


def _unique_seeds(seeds: list[int] | None, key: str) -> int | None:
    """The number of explicit seeds, refusing a repeated one.

    Raises:
        HTTPException: 422 worded by ``key``.
    """
    if seeds is None:
        return None
    if len(set(seeds)) != len(seeds):
        raise HTTPException(422, tr(key))
    return len(seeds)


def _check_sweep(req: SweepRequest, task: StoredTask) -> None:
    """What the server can refuse of a sweep without the task's code.

    Raises:
        HTTPException: 422 for a path under ``output``, a task that owns its
            loop (no validation split to rank on, ADR-131), too many axes for a report row, or too many trials.
    """
    _refuse_output(req.search_space, "profile.where_sweep")
    if len(req.search_space) > MAX_OVERRIDE_KEYS:
        raise HTTPException(
            422,
            tr(
                "user_task.too_many_axes",
                axes=len(req.search_space),
                limit=MAX_OVERRIDE_KEYS,
            ),
        )
    if task.owns_loop:
        raise HTTPException(
            422, tr("sweep.level2_selection_unavailable", task=task.key)
        )
    _too_many(_grid_size(req.search_space) if req.mode == "grid" else req.n_trials)


def _check_replicates(req: ReplicatesRequest, task: StoredTask) -> None:
    """Repeated seeds and too many of them.

    Raises:
        HTTPException: 422.
    """
    seeds = _unique_seeds(req.seeds, "replicates.seeds_unique")
    _too_many(seeds or req.n_replicates)


def _check_comparison(req: ReplicatedComparisonRequest, task: StoredTask) -> None:
    """Overrides under ``output``, too many overrides, repeated seeds and trainings.

    Raises:
        HTTPException: 422.
    """
    for name, overrides in req.variants.items():
        _refuse_output(overrides, "profile.where_comparison")
        if len(overrides) > MAX_OVERRIDE_KEYS:
            raise HTTPException(
                422,
                tr(
                    "user_task.too_many_overrides",
                    variant=name[:80],
                    overrides=len(overrides),
                    limit=MAX_OVERRIDE_KEYS,
                ),
            )
    seeds = _unique_seeds(req.seeds, "compare.seeds_unique")
    _too_many(len(req.variants) * (seeds or req.n_replicates))


def _refuse_output(paths: Any, where: str) -> None:
    """422 when a dot-path would move a unit's output folders (ADR-114).

    Raises:
        HTTPException: 422 naming the path.
    """
    try:
        refuse_output_paths(paths, where)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


_CHECKS: dict[Strategy, Any] = {
    "sweep": _check_sweep,
    "replicates": _check_replicates,
    "replicated-comparison": _check_comparison,
}


def submit_user_strategy(
    root: Path,
    key: str,
    strategy: Strategy,
    req: StrategyRequest,
    profile: Profile,
) -> RunResponse:
    """Queue a sweep, replicate set or paired comparison of the person's task ``key``.

    The config itself is validated in the child, where the task's Config is:
    a config, a search path or an override it refuses fails the run.

    Raises:
        HTTPException: 404 for a task this person does not have, 422 for a
            request refused before any child starts.
    """
    task = own_task_or_404(root, key)
    _CHECKS[strategy](req, task)
    config = own_code_config(root, req.config)
    request = req.model_dump(exclude={"config"})
    request["metric"] = req.metric or task.primary_metric
    label = run_label(req.config, key)
    run_id = f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    mode = getattr(req, "mode", None)
    return submission._submit_job(
        run_id,
        label,
        f"custom:{task.key}",
        f"sweep:{mode}" if mode else strategy,
        lambda: execute_user_strategy(root, task, strategy, config, request, run_id),
        profile=profile,
        folders=own_code_folders(root, current_scope()),
    )


async def execute_user_strategy(
    root: Path,
    task: StoredTask,
    strategy: Strategy,
    config: dict[str, Any],
    request: dict[str, Any],
    run_id: str,
) -> None:
    """Run the strategy in the job's child and store the report it returns, checked."""
    state = _job_state(run_id)
    loop = asyncio.get_running_loop()
    queue = state.log

    def put_event(event: dict[str, Any]) -> None:
        if queue is not None:
            asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    try:
        if not state.isolated:
            # ``call_in_job`` would run the person's code in a thread of the server.
            raise RuntimeError("a person's own task only runs in a job's child process")
        logger.info(
            "GUI: Starting own task '{}' {} {} (child)", task.key, strategy, run_id
        )
        raw = await call_in_job(
            run_id,
            run_user_strategy,
            str(tasks_dir(root).absolute()),
            task.source,
            task.key,
            strategy,
            config,
            request,
            run_id,
            progress_callback=put_event,
            cancel_token=state.token,
        )
        report = checked_strategy_report(raw, strategy, root).model_dump()
        state.run = _ended(run_id, report, None)
        logger.success("GUI: Own task {} {} completed.", strategy, run_id)
    except Exception as exc:  # noqa: BLE001 - the run records it
        logger.warning("GUI: Own task {} {} failed: {}", strategy, run_id, exc)
        worded = isinstance(exc, ChildCallFailed)
        error = str(exc) if worded else f"{type(exc).__name__}: {exc}"
        state.run = _ended(run_id, None, error or tr("run.no_message"))
    finally:
        if queue is not None:
            await queue.put(None)


def _ended(
    run_id: str, report: dict[str, Any] | None, error: str | None
) -> dict[str, Any]:
    """The run dict of a finished group job: its report, or why it failed."""
    return {
        "run_id": run_id,
        "status": "failed" if error is not None else "completed",
        "error": error,
        "report": report,
        # A group names no single run folder, like the built-in groups.
        "run_dir": None,
    }


__all__ = [
    "MAX_OWN_STRATEGY_UNITS",
    "MAX_REPORT_BYTES",
    "ReplicatedComparisonReport",
    "ReplicatesReport",
    "SweepReport",
    "checked_strategy_report",
    "execute_user_strategy",
    "submit_user_strategy",
]
