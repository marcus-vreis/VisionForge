from __future__ import annotations

import csv
import gc
import math
from typing import Any

import torch
from loguru import logger

from visionforge.blocks.base import ExperimentBlock
from visionforge.blocks.classification_runner import ClassificationRunner
from visionforge.core.cancellation import (
    STOPPED,
    STOPPED_NOTE,
    is_cancelled,
    job_was_stopped,
)
from visionforge.core.learning_rate import comparison_trial_rate
from visionforge.core.significance import infer_direction
from visionforge.core.strict_json import dumps_strict
from visionforge.core.task_runner import (
    ProgressCallback,
    UnitProgress,
    discard_cut_unit_resume,
    rank_by_metric,
)
from visionforge.utils.config import ExperimentConfig


class ModelComparisonBlock(ExperimentBlock):
    """Train N architectures on the same dataset and rank them by a chosen metric."""

    # Set by the GUI before run(): each architecture streams as one unit.
    _progress_callback: ProgressCallback | None = None

    def setup(self, config: ExperimentConfig) -> None:
        """Validate config and initialise trial state.

        Raises:
            ValueError: if model_comparison config is missing.
        """
        if config.model_comparison is None:
            raise ValueError(
                "ModelComparisonBlock requires model_comparison to be set in ExperimentConfig."
            )
        self._config = config
        # Populated by run(); sorted descending by metric after all trials complete.
        self._trials: list[dict[str, Any]] = []
        # Why the History entry was not written, when it was not (ADR-278).
        self._history_error: str | None = None

    def run(self) -> None:
        """Execute one ClassificationRunner trial per architecture and collect metrics."""
        mc = self._config.model_comparison
        assert mc is not None

        raw_base: dict[str, Any] = self._config.model_dump(mode="json")
        raw_base["block"] = "classification"
        raw_base["model_comparison"] = None

        runner = ClassificationRunner()
        # The architecture in flight stops at its epoch boundary; the loop
        # below starts no new one after a stop (ADR-111).
        runner._cancel_token = self._cancel_token
        unsorted: list[dict[str, Any]] = []
        progress = UnitProgress(self._progress_callback, len(mc.model_names))

        for index, arch in enumerate(mc.model_names):
            progress.start(runner, index, {"model.name": arch})
            rate = comparison_trial_rate(
                arch,
                self._config.training.optimizer,
                self._config.training.learning_rate,
                mc.lr_policy,
            ).learning_rate
            trial_record: dict[str, Any] = {
                "trial_index": index,
                "model_arch": arch,
                "effective_learning_rate": rate,
                "status": "failed",
                "error": "",
                "accuracy": None,
                "f1": None,
                "auc_roc": None,
                "training_time_s": None,
            }

            try:
                trial_raw = dict(raw_base)
                trial_raw["model"] = dict(raw_base["model"])
                trial_raw["model"]["name"] = arch
                trial_raw["training"] = {
                    **raw_base["training"],
                    "learning_rate": rate,
                }

                trial_config = ExperimentConfig.model_validate(trial_raw)
                result = runner.run(trial_config)

                # The architecture's own run folder (ADR-124).
                trial_record["run_dir"] = (
                    str(result.run_dir) if result.run_dir else None
                )
                if result.status == "success":
                    trial_record["status"] = "success"
                    trial_record["accuracy"] = result.metrics.get("accuracy")
                    trial_record["f1"] = result.metrics.get("f1")
                    trial_record["auc_roc"] = result.metrics.get("auc_roc")
                    trial_record["training_time_s"] = result.training_time_s
                    if result.stopped:
                        # Cut short by the stop: its metrics stay in the record,
                        # but it does not compete with architectures that
                        # trained to the end (ADR-111).
                        trial_record["status"] = STOPPED
                        trial_record["error"] = STOPPED_NOTE
                        discard_cut_unit_resume(result)
                    else:
                        logger.info(
                            "ModelComparison: {} succeeded — accuracy={} f1={} "
                            "auc_roc={}",
                            arch,
                            trial_record["accuracy"],
                            trial_record["f1"],
                            trial_record["auc_roc"],
                        )
                else:
                    trial_record["error"] = result.error
                    logger.warning(
                        "ModelComparison: {} failed — {}", arch, result.error
                    )

            except Exception as exc:  # noqa: BLE001
                trial_record["error"] = str(exc)
                logger.warning("ModelComparison: {} failed — {}", arch, exc)

            finally:
                progress.finish(runner, index, trial_record["status"])
                # Release any references the runner or block may hold before the
                # next arch loads its weights; avoids OOM on VRAM-constrained GPUs.
                gc.collect()
                torch.cuda.empty_cache()

            unsorted.append(trial_record)
            if is_cancelled(self._cancel_token):
                logger.info(
                    "ModelComparison stopped after {} of {} architectures.",
                    len(unsorted),
                    len(mc.model_names),
                )
                break
        progress.end(len(unsorted))

        # Best first by the chosen metric, in its direction; failures go last.
        metric = mc.metric
        successful = [t for t in unsorted if t["status"] == "success"]
        failed = [t for t in unsorted if t["status"] != "success"]
        # A NaN compares False both ways, so sorted() could leave it first; it
        # ranks like a missing value and is never crowned.
        ranked = rank_by_metric(
            successful, lambda t: _finite_or_none(t[metric]), infer_direction(metric)
        )
        best = next((t for t in ranked if _finite_or_none(t[metric]) is not None), None)

        self._trials = ranked + failed
        self._write_artifacts()
        from visionforge.blocks._search_utils import write_sweep_group

        self._history_error = write_sweep_group(
            self._config,
            self._trials,
            mode="models",
            overrides_of=lambda t: _trial_overrides(t, mc.lr_policy),
            metric=metric,
            direction=infer_direction(metric),
            best_index=best["trial_index"] if best is not None else None,
            planned=len(mc.model_names),
            stopped=job_was_stopped(
                [t["status"] for t in self._trials],
                len(mc.model_names),
                self._cancel_token,
            ),
        )

    def report(self) -> dict[str, Any]:
        """Return top-3 architectures plus total/failed/stopped counts.

        A comparison stopped before any architecture finished is reported with
        an empty ranking rather than as a failure (ADR-111).

        Raises:
            RuntimeError: if all architectures failed and the stop cut nothing.
        """
        successful = [t for t in self._trials if t["status"] == "success"]
        mc = self._config.model_comparison
        assert mc is not None
        stopped = job_was_stopped(
            [t["status"] for t in self._trials],
            len(mc.model_names),
            self._cancel_token,
        )
        if not successful and not stopped:
            raise RuntimeError(
                "ModelComparisonBlock: all architectures failed — no ranking available."
            )

        report: dict[str, Any] = {
            "top_3": successful[:3],
            "total_ran": len(self._trials),
            "failed_count": sum(1 for t in self._trials if t["status"] == "failed"),
            "stopped_count": sum(1 for t in self._trials if t["status"] == STOPPED),
            # The stop cut this job (ADR-111): a unit was cut, or units were
            # left unrun -- all of them, if it landed in the first.
            "stopped": stopped,
        }
        from visionforge.blocks._search_utils import with_history_error

        return with_history_error(report, self._history_error)

    # ── private ───────────────────────────────────────────────────────────────

    def _write_artifacts(self) -> None:
        """Write comparison_summary.json and ranking.csv to reports_dir / name."""
        out_dir = self._config.output.reports_dir / self._config.name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Full dump — all trials including failures, preserving insertion order.
        (out_dir / "comparison_summary.json").write_text(
            dumps_strict(self._trials), encoding="utf-8"
        )

        successful = [t for t in self._trials if t["status"] == "success"]
        csv_path = out_dir / "ranking.csv"
        fieldnames = [
            "rank",
            "model_arch",
            "effective_learning_rate",
            "accuracy",
            "f1",
            "auc_roc",
            "training_time_s",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, trial in enumerate(successful, start=1):
                writer.writerow(
                    {
                        "rank": rank,
                        "model_arch": trial["model_arch"],
                        "effective_learning_rate": trial["effective_learning_rate"],
                        "accuracy": trial["accuracy"],
                        "f1": trial["f1"],
                        "auc_roc": trial["auc_roc"],
                        "training_time_s": trial["training_time_s"],
                    }
                )


def _finite_or_none(value: Any) -> float | None:
    """The metric as a rankable number, or None when missing or not finite."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _trial_overrides(trial: dict[str, Any], lr_policy: str) -> dict[str, Any]:
    """What sets this trial apart from the group's config in History.

    Under ``fixed`` the rate is the config's own; under ``suggested`` it differs
    from it, so the row has to say which one the architecture trained at.
    """
    overrides: dict[str, Any] = {"model.name": trial["model_arch"]}
    if lr_policy == "suggested":
        overrides["training.learning_rate"] = trial["effective_learning_rate"]
    return overrides


__all__ = ["ModelComparisonBlock"]
