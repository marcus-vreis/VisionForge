from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

from loguru import logger

from visionforge.blocks._search_utils import (
    best_trial,
    make_trial_progress_wrapper,
    run_trial,
    validate_dot_keys,
    with_history_error,
    write_best_config_yaml,
    write_sweep_group,
    write_trials_csv,
)
from visionforge.blocks.base import ExperimentBlock
from visionforge.core.cancellation import STOPPED, is_cancelled, job_was_stopped
from visionforge.core.comparison import validate_name_axis
from visionforge.core.learning_rate import grid_trial_rate
from visionforge.utils.config import ExperimentConfig

_LEARNING_RATE_AXIS = "training.learning_rate"


class GridSearchBlock(ExperimentBlock):
    """Exhaustive hyperparameter sweep via Cartesian product of a declared search space."""

    def setup(self, config: ExperimentConfig) -> None:
        """Validate the search space against the base config and store state.

        Raises:
            ValueError: if grid_search config is missing, any dot-key is unknown or
                a ``model.name`` axis would not be read (ADR-265).
        """
        if config.grid_search is None:
            raise ValueError(
                "GridSearchBlock requires grid_search to be set in ExperimentConfig."
            )

        base_raw: dict[str, Any] = config.model_dump(mode="json")
        validate_name_axis(base_raw, config.grid_search.hyperparameters)
        validate_dot_keys(base_raw, config.grid_search.hyperparameters)

        self._config = config
        self._trials: list[dict[str, Any]] = []
        # Why the History entry was not written, when it was not (ADR-278).
        self._history_error: str | None = None
        self._planned = 0
        # Injected by the GUI layer to stream live per-trial progress via SSE.
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None

    def run(self) -> None:
        """Execute all trials in the Cartesian product of the search space."""
        hp = self._config.grid_search.hyperparameters  # type: ignore[union-attr]
        base_seed = self._config.training.seed

        if hp:
            keys = list(hp.keys())
            value_lists = [hp[k] for k in keys]
            combos: list[tuple[Any, ...]] = list(itertools.product(*value_lists))
        else:
            keys = []
            combos = [()]

        self._planned = len(combos)
        for trial_idx, combo in enumerate(combos):
            # One seed for the whole grid: the only thing that differs between
            # trials is the hyperparameters, so a gap in the ranking is theirs
            # and not the seed's. Seed-to-seed spread is what replicates measure.
            trial_seed = base_seed
            trial_overrides, multiplier = self._resolve_learning_rate(
                dict(zip(keys, combo, strict=True))
            )

            trial_record: dict[str, Any] = {
                "trial_index": trial_idx,
                "seed": trial_seed,
                **trial_overrides,
                "effective_learning_rate": trial_overrides.get(
                    _LEARNING_RATE_AXIS, self._config.training.learning_rate
                ),
                **({} if multiplier is None else {"lr_multiplier": multiplier}),
                "status": "failed",
                "error": "",
                "best_val_loss": None,
                "test_accuracy": None,
                "test_f1": None,
            }

            if self._progress_callback is not None:
                self._progress_callback(
                    {
                        "event": "trial_start",
                        "trial_index": trial_idx,
                        "total_trials": len(combos),
                        "overrides": trial_overrides,
                        "seed": trial_seed,
                    }
                )

            run_trial(
                self._config,
                trial_idx,
                len(combos),
                trial_seed,
                trial_overrides,
                trial_record,
                progress_callback=make_trial_progress_wrapper(
                    self._progress_callback, trial_idx, len(combos)
                ),
                cancel_token=self._cancel_token,
            )
            self._trials.append(trial_record)

            # A cancelled sweep stops between trials: the trial that was
            # training already stopped at its own epoch boundary, and the ones
            # not yet started would only burn GPU time nobody asked for.
            if is_cancelled(self._cancel_token):
                logger.info("Sweep cancelled after {} trials.", len(self._trials))
                break

        self._write_artifacts()
        best = best_trial(self._trials)
        self._history_error = write_sweep_group(
            self._config,
            self._trials,
            mode="grid",
            overrides_of=lambda t: {
                **{k: t.get(k) for k in keys},
                **(
                    {"lr_multiplier": t["lr_multiplier"]}
                    if "lr_multiplier" in t
                    else {}
                ),
            },
            # best_trial ranks by validation loss, lowest first.
            metric="best_val_loss",
            direction="lower",
            best_index=best["trial_index"] if best else None,
            planned=self._planned,
            stopped=job_was_stopped(
                [t["status"] for t in self._trials], self._planned, self._cancel_token
            ),
        )

        # Single terminal 'end' after the whole sweep so the GUI closes the SSE
        # stream once — inner trial 'end's were rewritten to 'trial_end'.
        if self._progress_callback is not None:
            self._progress_callback(
                {"event": "end", "total_epochs": 0, "total_trials": len(self._trials)}
            )

    def report(self) -> dict[str, Any]:
        """Return best trial metrics, and how many trials failed or were cut.

        A sweep stopped before any trial finished is reported with no best trial
        rather than as a failure: the researcher asked for the stop (ADR-111).

        Raises:
            RuntimeError: if no trials succeeded and the stop cut nothing.
        """
        successful = [t for t in self._trials if t["status"] == "success"]
        stopped = job_was_stopped(
            [t["status"] for t in self._trials], self._planned, self._cancel_token
        )
        if not successful and not stopped:
            raise RuntimeError(
                "GridSearchBlock: all trials failed — no best trial available."
            )

        report: dict[str, Any] = {
            "best_trial": best_trial(self._trials),
            "total_trials": len(self._trials),
            "successful_trials": len(successful),
            "failed_count": sum(1 for t in self._trials if t["status"] == "failed"),
            "stopped_count": sum(1 for t in self._trials if t["status"] == STOPPED),
            # The stop cut this job (ADR-111): a unit was cut, or units were
            # left unrun -- all of them, if it landed in the first.
            "stopped": stopped,
        }
        return with_history_error(report, self._history_error)

    # ── private ───────────────────────────────────────────────────────────────

    def _resolve_learning_rate(
        self, overrides: dict[str, Any]
    ) -> tuple[dict[str, Any], float | None]:
        """Turn a factor on the rate axis into the rate the trial trains at.

        Returns the overrides to apply and the factor, ``None`` in ``absolute``
        mode, where the axis already holds the rates. Everything downstream
        (the trial's config and run.json, its name, the summary) gets the
        effective rate, so a factor is never mistaken for one.
        """
        grid = self._config.grid_search
        assert grid is not None
        if grid.lr_mode != "suggested_multiplier":
            return overrides, None
        multiplier = overrides[_LEARNING_RATE_AXIS]
        trial = grid_trial_rate(
            overrides["model.name"],
            overrides.get("training.optimizer", self._config.training.optimizer),
            multiplier,
            grid.lr_mode,
        )
        return {**overrides, _LEARNING_RATE_AXIS: trial.learning_rate}, multiplier

    def _write_artifacts(self) -> None:
        """Write grid_search_summary.csv and best_config.yaml to reports_dir."""
        out_dir = self._config.output.reports_dir / self._config.name
        out_dir.mkdir(parents=True, exist_ok=True)

        write_trials_csv(out_dir / "grid_search_summary.csv", self._trials)

        best = best_trial(self._trials)
        if best is None:
            return

        best_idx = best["trial_index"]
        hp = self._config.grid_search.hyperparameters  # type: ignore[union-attr]
        if hp:
            keys = list(hp.keys())
            value_lists = [hp[k] for k in keys]
            combos = list(itertools.product(*value_lists))
            best_overrides, _ = self._resolve_learning_rate(
                dict(zip(keys, combos[best_idx], strict=True))
            )
        else:
            best_overrides = {}

        write_best_config_yaml(
            out_dir / "best_config.yaml",
            self._config,
            best_idx,
            best_overrides,
            seed=self._config.training.seed,
        )


__all__ = ["GridSearchBlock"]
