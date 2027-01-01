"""Image-regression experiment block.

Mirrors the `ExperimentBlock` setup/run/report contract but over the standalone
`RegressionConfig` tree rather than `ExperimentConfig` (see ADR-036). It is not
an `ExperimentBlock` subclass — that ABC is bound to the classification config —
so it is dispatched directly by the regression run endpoint, not the block
registry. Same rationale as detection's ADR-033.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from visionforge.core.cancellation import CancellationToken
from visionforge.core.metric_ci import MetricCI, bootstrap_regression_cis
from visionforge.core.plotter import MetricsPlotter, figure_graphic
from visionforge.core.regression_data import RegressionDataModule
from visionforge.core.regression_trainer import (
    RegressionTrainer,
    RegressionTrainResult,
)
from visionforge.core.run_record_file import write_run_record
from visionforge.core.trainer import seed_before_building
from visionforge.core.training_health import constant_predictions
from visionforge.models.regression_factory import RegressionModelFactory
from visionforge.utils.regression_config import RegressionConfig


class RegressionBlock:
    """End-to-end image-regression training block over `RegressionConfig`."""

    def setup(self, config: RegressionConfig) -> None:
        self._config = config
        self._train_result: RegressionTrainResult | None = None
        self._test_metrics: tuple[float, float, float, float] | None = None
        self._metric_cis: dict[str, MetricCI] = {}
        self._test_predictions: tuple[Any, Any] | None = None
        # Injected by the GUI layer to stream live epoch progress via SSE.
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None
        # Set by the GUI layer when a queued job starts, so "stop this run"
        # reaches the trainer that is looping (ADR-088). None is the CLI case.
        self._cancel_token: CancellationToken | None = None
        # Set the same way to continue a stopped run in its own directory
        # (ADR-092/093); None is a fresh run.
        self._resume_dir: Path | None = None

    def run(self) -> None:
        seed_before_building(self._config.training)
        model = RegressionModelFactory.create(self._config.model)
        data = RegressionDataModule(self._config)
        trainer = RegressionTrainer(self._config)

        # The worker pools have to be stopped even when the run raises: inside
        # `visionforge gui` the traceback keeps `data` alive, so without this the
        # processes outlive the run and each retry stacks more of them.
        try:
            self._train_result = trainer.fit(
                model,
                data,
                progress_callback=self._progress_callback,
                cancel_token=self._cancel_token,
                resume_dir=self._resume_dir,
            )

            # Stopped before its first epoch (ADR-111): no checkpoint exists,
            # and the run.json the trainer wrote already says 0 epochs.
            if self._train_result.total_epochs == 0:
                return

            # Reload the best checkpoint before test-set evaluation.
            state_dict = torch.load(
                str(self._train_result.model_path),
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state_dict)  # type: ignore[arg-type]

            test_loader = data.test_loader()
            if test_loader is not None:
                self._test_metrics, y_true, y_pred = trainer.evaluate_with_predictions(
                    model, test_loader
                )
                self._metric_cis = bootstrap_regression_cis(
                    y_true, y_pred, seed=self._config.training.seed
                )
                self._test_predictions = (y_true, y_pred)
                # A regressor that outputs the mean for every image still
                # reports an R² — a negative one, which reads as "bad model"
                # rather than "did not use the image" (ADR-101).
                collapse = constant_predictions(y_pred.ravel().tolist())
                if collapse is not None:
                    logger.warning("{}", collapse.message)
                    self._train_result.warnings.append(collapse.to_dict())

            run_dir = self._train_result.model_path.parent
            graphics = self._render_plots(run_dir)
            self._update_run_json(run_dir, graphics)
        finally:
            data.close()

    def report(self) -> dict[str, Any]:
        """Return a summary of the run for logging and GUI display."""
        result: dict[str, Any] = {}
        if self._train_result is not None:
            r = self._train_result
            result["train"] = {
                "best_epoch": r.best_epoch,
                # inf until an epoch runs, and inf is not JSON (ADR-111).
                "best_val_loss": r.best_val_loss if r.total_epochs else None,
                "total_epochs": r.total_epochs,
                # True only when the stop cut the training (ADR-111).
                "stopped": r.stopped,
                "device_used": r.device_used,
                "run_dir": str(r.model_path.parent),
            }
        if self._test_metrics is not None:
            mse, rmse, mae, r2 = self._test_metrics
            result["test"] = {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}
            if self._metric_cis:
                result["test"]["confidence_intervals"] = {
                    name: ci.to_dict() for name, ci in self._metric_cis.items()
                }
        return result

    # ── private ───────────────────────────────────────────────────────────────

    def _render_plots(self, run_dir: Path) -> list[Path]:
        """Render the train/val loss curve (reuses the classification plotter)."""
        assert self._train_result is not None
        fmts = self._config.output.figure_formats
        dpi = self._config.output.figure_dpi
        loss_path = run_dir / "loss.png"
        # RegressionEpochResult exposes epoch/train_loss/val_loss, which is all
        # loss_curve reads — duck-typed reuse of the classification plotter.
        history: Any = self._train_result.history
        MetricsPlotter.loss_curve(history, loss_path, formats=fmts, dpi=dpi)
        graphics = [figure_graphic(loss_path, fmts)]

        # Test-set diagnostics (ADR-077). Only meaningful once a test split has
        # been scored, so an evaluate-less run still gets its loss curve.
        if self._test_predictions is not None:
            y_true, y_pred = self._test_predictions
            target = ", ".join(self._config.data.target_columns)
            scatter_path = run_dir / "pred_vs_true.png"
            MetricsPlotter.regression_scatter(
                y_true, y_pred, scatter_path, target_name=target, formats=fmts, dpi=dpi
            )
            residual_path = run_dir / "residuals.png"
            MetricsPlotter.residual_histogram(
                y_true, y_pred, residual_path, formats=fmts, dpi=dpi
            )
            graphics += [
                figure_graphic(scatter_path, fmts),
                figure_graphic(residual_path, fmts),
            ]
        return graphics

    def _update_run_json(self, run_dir: Path, graphics: list[Path]) -> None:
        """Rewrite run.json with test metrics and artifact paths."""
        run_json_path = run_dir / "run.json"
        if not run_json_path.exists():
            return

        data: dict[str, Any] = json.loads(run_json_path.read_text(encoding="utf-8"))
        if self._test_metrics is not None:
            mse, rmse, mae, r2 = self._test_metrics
            data["metrics"].update(
                {
                    "test_mse": mse,
                    "test_rmse": rmse,
                    "test_mae": mae,
                    "test_r2": r2,
                }
            )
        if self._metric_cis:
            data["metric_cis"] = {
                name: ci.to_dict() for name, ci in self._metric_cis.items()
            }
        # The test evaluation adds its own check after the trainer wrote this file.
        if self._train_result is not None:
            warnings: list[dict[str, str]] = data.setdefault("warnings", [])
            known = {w.get("code") for w in warnings}
            warnings.extend(
                w for w in self._train_result.warnings if w["code"] not in known
            )
        data["artifacts"]["graphics"] = [str(p) for p in graphics]
        write_run_record(run_json_path, data)


__all__ = ["RegressionBlock"]
