import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

from visionforge.core import plotter
from visionforge.core.plotter import MetricsPlotter, figure_graphic, figure_paths
from visionforge.core.trainer import EpochResult


def make_history(n: int = 5) -> list[EpochResult]:
    return [
        EpochResult(
            epoch=i,
            train_loss=1.0 / i,
            train_accuracy=0.4 + i * 0.05,
            val_loss=1.2 / i,
            val_accuracy=0.5 + i * 0.05,
        )
        for i in range(1, n + 1)
    ]


class TestLossCurve:
    def test_creates_png(self, tmp_path: Path) -> None:
        """loss_curve() must create a .png file at save_path."""
        save_path = tmp_path / "loss.png"
        MetricsPlotter.loss_curve(make_history(), save_path)
        assert save_path.exists()

    def test_file_is_not_empty(self, tmp_path: Path) -> None:
        """The generated PNG must not be empty."""
        save_path = tmp_path / "loss.png"
        MetricsPlotter.loss_curve(make_history(), save_path)
        assert save_path.stat().st_size > 0

    def test_creates_parent_dir_if_missing(self, tmp_path: Path) -> None:
        """loss_curve() must create the parent directory when it does not exist."""
        save_path = tmp_path / "subdir" / "loss.png"
        MetricsPlotter.loss_curve(make_history(), save_path)
        assert save_path.exists()


class TestMetricCurve:
    def test_creates_png(self, tmp_path: Path) -> None:
        save_path = tmp_path / "auroc.png"
        MetricsPlotter.metric_curve(
            [1, 2, 3], [0.7, 0.8, 0.9], save_path, label="AUROC", ylabel="AUROC"
        )
        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_creates_parent_dir_if_missing(self, tmp_path: Path) -> None:
        save_path = tmp_path / "sub" / "auroc.png"
        MetricsPlotter.metric_curve([1], [0.5], save_path, label="AUROC")
        assert save_path.exists()


class TestDetectionResults:
    def test_creates_png(self, tmp_path: Path) -> None:
        save_path = tmp_path / "results.png"
        MetricsPlotter.detection_results(
            epochs=[1, 2, 3],
            train_losses=[1.0, 0.8, 0.6],
            val_losses=[1.1, 0.9, 0.7],
            map50s=[0.3, 0.5, 0.6],
            save_path=save_path,
        )
        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_tolerates_missing_points(self, tmp_path: Path) -> None:
        """A metric absent for some epochs (None) must not raise."""
        save_path = tmp_path / "sub" / "results.png"
        MetricsPlotter.detection_results(
            epochs=[1, 2],
            train_losses=[None, 0.8],
            val_losses=[1.1, None],
            map50s=[None, None],
            save_path=save_path,
        )
        assert save_path.exists()


class TestConfusionMatrixPlot:
    def test_creates_png(self, tmp_path: Path) -> None:
        """confusion_matrix_plot() must create a .png file at save_path."""
        cm = [[3, 1], [0, 4]]
        save_path = tmp_path / "cm.png"
        MetricsPlotter.confusion_matrix_plot(cm, ["cat", "dog"], save_path)
        assert save_path.exists()

    def test_file_is_not_empty(self, tmp_path: Path) -> None:
        """The generated PNG must not be empty."""
        cm = [[3, 1], [0, 4]]
        save_path = tmp_path / "cm.png"
        MetricsPlotter.confusion_matrix_plot(cm, ["cat", "dog"], save_path)
        assert save_path.stat().st_size > 0

    def test_creates_parent_dir_if_missing(self, tmp_path: Path) -> None:
        """confusion_matrix_plot() must create the parent directory when needed."""
        cm = [[3, 1], [0, 4]]
        save_path = tmp_path / "subdir" / "cm.png"
        MetricsPlotter.confusion_matrix_plot(cm, ["cat", "dog"], save_path)
        assert save_path.exists()


class TestAccuracyCurve:
    def test_creates_png(self, tmp_path: Path) -> None:
        """accuracy_curve() must create a .png file at save_path."""
        save_path = tmp_path / "acc.png"
        MetricsPlotter.accuracy_curve(make_history(), save_path)
        assert save_path.exists()
        assert save_path.stat().st_size > 0


class TestConfusionMatrixNormalized:
    def test_creates_png(self, tmp_path: Path) -> None:
        """confusion_matrix_normalized() must create a non-empty .png."""
        cm = [[3, 1], [0, 4]]
        save_path = tmp_path / "cm_norm.png"
        MetricsPlotter.confusion_matrix_normalized(cm, ["cat", "dog"], save_path)
        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_handles_zero_row(self, tmp_path: Path) -> None:
        """A row that sums to zero must not raise (divide-by-zero safe)."""
        cm = [[0, 0], [0, 4]]
        save_path = tmp_path / "cm_norm_zero.png"
        MetricsPlotter.confusion_matrix_normalized(cm, ["cat", "dog"], save_path)
        assert save_path.exists()


class TestROCCurve:
    def test_binary_creates_png(self, tmp_path: Path) -> None:
        """ROC curve for binary tasks must save a non-empty .png."""
        save_path = tmp_path / "roc.png"
        y_true = [0, 0, 1, 1]
        y_proba_full = [[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]]
        ok = MetricsPlotter.roc_curve_plot(
            y_true, y_proba_full, ["neg", "pos"], save_path
        )
        assert ok is True
        assert save_path.exists()

    def test_single_class_returns_false(self, tmp_path: Path) -> None:
        """ROC is undefined for a single class — must return False and not write."""
        save_path = tmp_path / "roc_undef.png"
        ok = MetricsPlotter.roc_curve_plot(
            [0, 0, 0], [[1.0, 0.0]] * 3, ["a", "b"], save_path
        )
        assert ok is False
        assert not save_path.exists()

    def test_multiclass_creates_png(self, tmp_path: Path) -> None:
        """ROC curve for multiclass must save a non-empty .png."""
        save_path = tmp_path / "roc_mc.png"
        y_true = [0, 1, 2, 0, 1, 2]
        y_proba_full = [
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
            [0.6, 0.3, 0.1],
            [0.3, 0.5, 0.2],
            [0.2, 0.2, 0.6],
        ]
        ok = MetricsPlotter.roc_curve_plot(
            y_true, y_proba_full, ["a", "b", "c"], save_path
        )
        assert ok is True
        assert save_path.exists()

    def test_macro_legend_is_the_reported_macro_auc(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not the area under the interpolated curve, which is off by rounding."""
        rng = np.random.default_rng(13)
        y_true = rng.integers(0, 5, 40)
        logits = rng.normal(size=(40, 5))
        logits[np.arange(40), y_true] += 1
        proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        legend: list[str] = []
        monkeypatch.setattr(
            plotter,
            "save_figure",
            lambda fig, *_a, **_k: legend.extend(
                text.get_text() for text in fig.axes[0].get_legend().get_texts()
            ),
        )

        MetricsPlotter.roc_curve_plot(
            y_true.tolist(), proba.tolist(), list("abcde"), tmp_path / "roc.png"
        )

        reported = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
        assert f"macro (AUC = {reported:.3f})" in legend


class TestPrecisionRecallCurve:
    def test_binary_creates_png(self, tmp_path: Path) -> None:
        """Precision-recall curve for binary tasks must save a non-empty .png."""
        save_path = tmp_path / "pr.png"
        y_true = [0, 0, 1, 1]
        y_proba_full = [[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]]
        ok = MetricsPlotter.precision_recall_curve_plot(
            y_true, y_proba_full, ["neg", "pos"], save_path
        )
        assert ok is True
        assert save_path.exists()

    def test_multiclass_creates_png(self, tmp_path: Path) -> None:
        """Precision-recall curve for multiclass must save a non-empty .png."""
        save_path = tmp_path / "pr_mc.png"
        y_true = [0, 1, 2, 0, 1, 2]
        y_proba_full = [
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
            [0.6, 0.3, 0.1],
            [0.3, 0.5, 0.2],
            [0.2, 0.2, 0.6],
        ]
        ok = MetricsPlotter.precision_recall_curve_plot(
            y_true, y_proba_full, ["a", "b", "c"], save_path
        )
        assert ok is True
        assert save_path.exists()

    def test_single_class_returns_false(self, tmp_path: Path) -> None:
        """Precision-recall undefined for a single class — must return False."""
        save_path = tmp_path / "pr_undef.png"
        ok = MetricsPlotter.precision_recall_curve_plot(
            [1, 1, 1], [[0.0, 1.0]] * 3, ["a", "b"], save_path
        )
        assert ok is False
        assert not save_path.exists()

    def test_misshaped_probs_returns_false(self, tmp_path: Path) -> None:
        """proba.shape[0] != len(y_true) must return False without writing."""
        save_path = tmp_path / "pr_bad.png"
        ok = MetricsPlotter.precision_recall_curve_plot(
            [0, 1], [[0.5, 0.5]], ["a", "b"], save_path
        )
        assert ok is False
        assert not save_path.exists()


class TestROCCurveEdgeCases:
    def test_misshaped_probs_returns_false(self, tmp_path: Path) -> None:
        """ROC must refuse a proba array whose length disagrees with y_true."""
        save_path = tmp_path / "roc_bad.png"
        ok = MetricsPlotter.roc_curve_plot(
            [0, 1, 0], [[0.5, 0.5]], ["a", "b"], save_path
        )
        assert ok is False
        assert not save_path.exists()

    def test_multiclass_skips_classes_with_no_samples(self, tmp_path: Path) -> None:
        """A class that never appears in y_true must be skipped without erroring."""
        save_path = tmp_path / "roc_mc_skip.png"
        # 3-class probas but only classes 0 and 2 ever appear.
        y_true = [0, 2, 0, 2]
        y_proba_full = [
            [0.7, 0.1, 0.2],
            [0.1, 0.2, 0.7],
            [0.6, 0.2, 0.2],
            [0.2, 0.1, 0.7],
        ]
        ok = MetricsPlotter.roc_curve_plot(
            y_true, y_proba_full, ["a", "b", "c"], save_path
        )
        assert ok is True
        assert save_path.exists()


class TestTaskDiagnostics:
    """Per-task test-set plots (ADR-077).

    These render matplotlib figures, so the assertions are about the contract a
    caller depends on — a file appears, degenerate input does not raise — rather
    than about pixels.
    """

    def test_regression_scatter_is_written(self, tmp_path: Path) -> None:
        save_path = tmp_path / "pred_vs_true.png"

        MetricsPlotter.regression_scatter(
            [1.0, 2.0, 3.0], [1.1, 1.9, 3.4], save_path, target_name="age"
        )

        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_regression_scatter_survives_an_empty_split(self, tmp_path: Path) -> None:
        """No test rows must not raise — the block still wants its other plots."""
        save_path = tmp_path / "empty_scatter.png"

        MetricsPlotter.regression_scatter([], [], save_path)

        assert save_path.exists()

    def test_regression_scatter_accepts_multi_target_columns(
        self, tmp_path: Path
    ) -> None:
        """Multi-target arrays are flattened, matching how the metrics pool them."""
        save_path = tmp_path / "multi.png"

        MetricsPlotter.regression_scatter(
            [[1.0, 5.0], [2.0, 6.0]], [[1.2, 4.8], [1.9, 6.3]], save_path
        )

        assert save_path.exists()

    def test_residual_histogram_is_written(self, tmp_path: Path) -> None:
        save_path = tmp_path / "residuals.png"

        MetricsPlotter.residual_histogram([1.0, 2.0, 3.0], [1.5, 2.5, 3.5], save_path)

        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_residual_histogram_survives_an_empty_split(self, tmp_path: Path) -> None:
        save_path = tmp_path / "empty_residuals.png"

        MetricsPlotter.residual_histogram([], [], save_path)

        assert save_path.exists()

    def test_per_class_bars_is_written(self, tmp_path: Path) -> None:
        save_path = tmp_path / "iou.png"

        MetricsPlotter.per_class_bars(
            [0.8, 0.4, 0.0], ["fundo", "gato", "borda"], save_path
        )

        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_per_class_bars_falls_back_to_indices_without_names(
        self, tmp_path: Path
    ) -> None:
        """A task that never named its classes still gets a readable chart."""
        save_path = tmp_path / "iou_unnamed.png"

        MetricsPlotter.per_class_bars([0.5, 0.6], [], save_path)

        assert save_path.exists()

    def test_per_class_bars_survives_classes_without_a_score(
        self, tmp_path: Path
    ) -> None:
        save_path = tmp_path / "iou_absent.png"

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the mean of nothing would warn
            MetricsPlotter.per_class_bars(
                [float("nan"), float("nan")], ["a", "b"], save_path
            )

        assert save_path.exists()

    def test_score_histogram_is_written(self, tmp_path: Path) -> None:
        save_path = tmp_path / "scores.png"

        MetricsPlotter.score_histogram(
            [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], save_path, threshold=0.5
        )

        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_score_histogram_handles_a_single_class(self, tmp_path: Path) -> None:
        """A split with no defects must still plot the normals it does have."""
        save_path = tmp_path / "scores_one_class.png"

        MetricsPlotter.score_histogram([0, 0, 0], [0.1, 0.2, 0.3], save_path)

        assert save_path.exists()


class TestFigureFormats:
    def test_png_pdf_svg_are_all_written(self, tmp_path: Path) -> None:
        base = tmp_path / "loss.png"
        MetricsPlotter.loss_curve(
            make_history(), base, formats=["png", "pdf", "svg"], dpi=100
        )
        assert base.read_bytes().startswith(b"\x89PNG")
        assert (tmp_path / "loss.pdf").read_bytes().startswith(b"%PDF")
        assert b"<svg" in (tmp_path / "loss.svg").read_bytes()

    def test_png_defaults_to_300_dpi(self, tmp_path: Path) -> None:
        base = tmp_path / "loss.png"
        MetricsPlotter.loss_curve(make_history(), base)
        with Image.open(base) as img:
            dpi = img.info["dpi"]
        assert round(dpi[0]) == 300
        assert round(dpi[1]) == 300
        assert not (tmp_path / "loss.pdf").exists()

    def test_png_dpi_follows_the_argument(self, tmp_path: Path) -> None:
        base = tmp_path / "loss.png"
        MetricsPlotter.loss_curve(make_history(), base, dpi=96)
        with Image.open(base) as img:
            assert round(img.info["dpi"][0]) == 96

    def test_pdf_only_does_not_write_a_png(self, tmp_path: Path) -> None:
        base = tmp_path / "acc.png"
        MetricsPlotter.accuracy_curve(make_history(), base, formats=["pdf"])
        assert (tmp_path / "acc.pdf").is_file()
        assert not base.exists()

    def test_repeated_formats_are_written_once(self) -> None:
        paths = figure_paths(Path("x/a.png"), ["svg", "SVG", ".svg"])
        assert paths == [Path("x/a.svg")]

    def test_listed_figure_is_the_png_else_the_first_format(self) -> None:
        base = Path("x/a.png")
        assert figure_graphic(base, ["pdf", "png"]) == base
        assert figure_graphic(base, ["svg", "pdf"]) == Path("x/a.svg")

    def test_replicates_strip_writes_every_format(self, tmp_path: Path) -> None:
        base = tmp_path / "replicates_strip.png"
        MetricsPlotter.replicates_strip(
            [1, 2, 3], [0.8, 0.82, 0.79], base, metric="accuracy", formats=["pdf"]
        )
        assert (tmp_path / "replicates_strip.pdf").read_bytes().startswith(b"%PDF")
