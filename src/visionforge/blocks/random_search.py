from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field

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
from visionforge.utils.config import ExperimentConfig

# ── search param types (private, flat within this module) ─────────────────────


class _UniformParam(BaseModel):
    """Sample a float uniformly from [low, high]."""

    type: Literal["uniform"]
    low: float
    high: float

    def sample(self, rng: random.Random) -> float:
        return rng.uniform(self.low, self.high)


class _LogUniformParam(BaseModel):
    """Sample a float log-uniformly from [low, high] (both must be > 0)."""

    type: Literal["log_uniform"]
    low: float = Field(gt=0.0)
    high: float = Field(gt=0.0)

    def sample(self, rng: random.Random) -> float:
        return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))


class _ChoiceParam(BaseModel):
    """Sample one element uniformly from a list of options."""

    type: Literal["choice"]
    options: list[Any] = Field(min_length=1)

    def sample(self, rng: random.Random) -> Any:
        return rng.choice(self.options)


_KNOWN_PARAM_TYPES = ("uniform", "log_uniform", "choice")


def _parse_param(
    name: str, raw: Any
) -> _UniformParam | _LogUniformParam | _ChoiceParam:
    """Parse a raw search-space dict into a typed param object.

    Raises:
        ValueError: if 'type' is missing or unknown.
    """
    if not isinstance(raw, dict) or "type" not in raw:
        raise ValueError(
            f"Search param '{name}' must be a dict with a 'type' key, got: {raw!r}"
        )
    param_type = raw["type"]
    if param_type == "uniform":
        return _UniformParam.model_validate(raw)
    elif param_type == "log_uniform":
        return _LogUniformParam.model_validate(raw)
    elif param_type == "choice":
        return _ChoiceParam.model_validate(raw)
    else:
        raise ValueError(
            f"Unknown param type '{param_type}' for '{name}'. "
            f"Must be one of: {list(_KNOWN_PARAM_TYPES)}"
        )


class RandomSearchBlock(ExperimentBlock):
    """Random hyperparameter search: samples n_trials configs and ranks them by val_loss."""

    def setup(self, config: ExperimentConfig) -> None:
        """Validate the search space against the base config and store state.

        Raises:
            ValueError: if random_search config is missing, any dot-key is unknown or
                a ``model.name`` axis would not be read (ADR-265).
        """
        if config.random_search is None:
            raise ValueError(
                "RandomSearchBlock requires random_search to be set in ExperimentConfig."
            )

        rs = config.random_search
        base_raw: dict[str, Any] = config.model_dump(mode="json")

        self._params: dict[str, _UniformParam | _LogUniformParam | _ChoiceParam] = {
            name: _parse_param(name, raw) for name, raw in rs.search_space.items()
        }
        validate_name_axis(base_raw, rs.search_space)
        validate_dot_keys(base_raw, rs.search_space)

        self._config = config
        self._trials: list[dict[str, Any]] = []
        # Why the History entry was not written, when it was not (ADR-278).
        self._history_error: str | None = None
        # Injected by the GUI layer to stream live per-trial progress via SSE.
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None

    def run(self) -> None:
        """Execute n_trials random samples from the search space."""
        rs = self._config.random_search
        assert rs is not None, "random_search must be set on config"
        rng = random.Random(rs.seed)
        base_seed = self._config.training.seed
        n_trials = rs.n_trials

        for trial_idx in range(n_trials):
            # One seed for every trial, as in the grid: a gap between trials is
            # then the hyperparameters' and not the seed's (ADR-124). The sampling
            # of the hyperparameters has its own generator (rs.seed).
            trial_seed = base_seed
            trial_overrides = {
                name: param.sample(rng) for name, param in self._params.items()
            }

            trial_record: dict[str, Any] = {
                "trial_index": trial_idx,
                "trial_seed": trial_seed,
                **trial_overrides,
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
                        "total_trials": n_trials,
                        "overrides": trial_overrides,
                        "seed": trial_seed,
                    }
                )

            run_trial(
                self._config,
                trial_idx,
                n_trials,
                trial_seed,
                trial_overrides,
                trial_record,
                progress_callback=make_trial_progress_wrapper(
                    self._progress_callback, trial_idx, n_trials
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
        names = list(self._params)
        self._history_error = write_sweep_group(
            self._config,
            self._trials,
            mode="random",
            overrides_of=lambda t: {k: t.get(k) for k in names},
            # best_trial ranks by validation loss, lowest first.
            metric="best_val_loss",
            direction="lower",
            best_index=best["trial_index"] if best else None,
            planned=n_trials,
            stopped=job_was_stopped(
                [t["status"] for t in self._trials], n_trials, self._cancel_token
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
            [t["status"] for t in self._trials],
            self._config.random_search.n_trials,  # type: ignore[union-attr]
            self._cancel_token,
        )
        if not successful and not stopped:
            raise RuntimeError(
                "RandomSearchBlock: all trials failed — no best trial available."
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

    def _write_artifacts(self) -> None:
        """Write random_search_summary.csv and best_config.yaml to reports_dir."""
        out_dir = self._config.output.reports_dir / self._config.name
        out_dir.mkdir(parents=True, exist_ok=True)

        write_trials_csv(out_dir / "random_search_summary.csv", self._trials)

        best = best_trial(self._trials)
        if best is None:
            return

        best_idx = best["trial_index"]

        # Replay the RNG to recover the best trial's sampled overrides.
        rng = random.Random(self._config.random_search.seed)  # type: ignore[union-attr]
        best_overrides: dict[str, Any] = {}
        for i in range(best_idx + 1):
            sample = {name: param.sample(rng) for name, param in self._params.items()}
            if i == best_idx:
                best_overrides = sample

        write_best_config_yaml(
            out_dir / "best_config.yaml",
            self._config,
            best_idx,
            best_overrides,
            seed=self._config.training.seed,
        )


__all__ = ["RandomSearchBlock"]
