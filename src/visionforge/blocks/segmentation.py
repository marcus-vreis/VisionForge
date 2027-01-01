"""Semantic-segmentation experiment block.

Mirrors the `ExperimentBlock` setup/run/report contract but over the standalone
`SegmentationConfig` tree rather than `ExperimentConfig` (see ADR-037). It is not
an `ExperimentBlock` subclass — that ABC is bound to the classification config —
so it is dispatched directly by the segmentation run endpoint, not the block
registry. Same rationale as detection's ADR-033 and regression's ADR-036.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from visionforge.core.cancellation import CancellationToken
from visionforge.core.metric_ci import MetricCI, bootstrap_segmentation_cis
from visionforge.core.plotter import MetricsPlotter, figure_graphic
from visionforge.core.run_record_file import write_run_record
from visionforge.core.segmentation_data import SegmentationDataModule
from visionforge.core.segmentation_trainer import (
    SegmentationTrainer,
    SegmentationTrainResult,
)
from visionforge.core.trainer import seed_before_building
from visionforge.models.segmentation_factory import SegmentationModelFactory
from visionforge.utils.segmentation_config import SegmentationConfig


class SegmentationBlock:
    """End-to-end semantic-segmentation training block over `SegmentationConfig`."""

    def setup(self, config: SegmentationConfig) -> None:
        self._config = config
        self._train_result: SegmentationTrainResult | None = None
        self._test_metrics: tuple[float, float, float] | None = None
        self._metric_cis: dict[str, MetricCI] = {}
        self._test_confusion: Any | None = None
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
        model = SegmentationModelFactory.create(self._config.model)
        data = SegmentationDataModule(self._config)
        trainer = SegmentationTrainer(self._config)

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
                self._test_metrics, per_image = trainer.evaluate_with_confusion(
                    model, test_loader
                )
                self._metric_cis = bootstrap_segmentation_cis(
                    per_image, seed=self._config.training.seed
                )
                self._test_confusion = per_image.sum(axis=0) if len(per_image) else None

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
                # The -1 sentinel until an epoch runs (ADR-111).
                "best_val_miou": r.best_val_miou if r.total_epochs else None,
                "total_epochs": r.total_epochs,
                # True only when the stop cut the training (ADR-111).
                "stopped": r.stopped,
                "device_used": r.device_used,
                "run_dir": str(r.model_path.parent),
            }
        if self._test_metrics is not None:
            miou, dice, pixel_acc = self._test_metrics
            result["test"] = {"miou": miou, "dice": dice, "pixel_acc": pixel_acc}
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
        # SegmentationEpochResult exposes epoch/train_loss/val_loss, which is all
        # loss_curve reads — duck-typed reuse of the classification plotter.
        history: Any = self._train_result.history
        MetricsPlotter.loss_curve(history, loss_path, formats=fmts, dpi=dpi)
        graphics = [figure_graphic(loss_path, fmts)]

        # Test-set diagnostics (ADR-077): the mean hides which class the model
        # never finds, and the confusion matrix says which one it confuses it with.
        if self._test_confusion is not None:
            confusion = self._test_confusion
            names = [f"classe {i}" for i in range(confusion.shape[0])]
            diagonal = confusion.diagonal()
            union = confusion.sum(axis=1) + confusion.sum(axis=0) - diagonal
            # A class in neither the masks nor the predictions has no IoU, and
            # the run's mean IoU leaves it out too (ADR-076).
            iou = [
                float(diagonal[i] / union[i]) if union[i] > 0 else float("nan")
                for i in range(confusion.shape[0])
            ]
            iou_path = run_dir / "iou_per_class.png"
            MetricsPlotter.per_class_bars(
                iou,
                names,
                iou_path,
                metric_label="IoU",
                formats=fmts,
                dpi=dpi,
            )
            cm_path = run_dir / "confusion_matrix.png"
            MetricsPlotter.confusion_matrix_plot(
                confusion.astype(int).tolist(), names, cm_path, formats=fmts, dpi=dpi
            )
            graphics += [figure_graphic(iou_path, fmts), figure_graphic(cm_path, fmts)]
        return graphics

    def _update_run_json(self, run_dir: Path, graphics: list[Path]) -> None:
        """Rewrite run.json with test metrics and artifact paths."""
        run_json_path = run_dir / "run.json"
        if not run_json_path.exists():
            return

        data: dict[str, Any] = json.loads(run_json_path.read_text(encoding="utf-8"))
        if self._test_metrics is not None:
            miou, dice, pixel_acc = self._test_metrics
            data["metrics"].update(
                {
                    "test_miou": miou,
                    "test_dice": dice,
                    "test_pixel_acc": pixel_acc,
                }
            )
        if self._metric_cis:
            data["metric_cis"] = {
                name: ci.to_dict() for name, ci in self._metric_cis.items()
            }
        data["artifacts"]["graphics"] = [str(p) for p in graphics]
        write_run_record(run_json_path, data)


__all__ = ["SegmentationBlock"]
