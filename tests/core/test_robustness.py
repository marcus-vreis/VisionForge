"""Scoring a classification model on its test split under corruptions.

Real images on disk (``tmp_path``), the real loader and ``Evaluator``, small
models defined here. Nothing under test is mocked.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
import torch.nn as nn
import torchvision.transforms.functional as F

from visionforge.core.data import class_folder_test_loader
from visionforge.core.evaluator import Evaluator, bootstrap_eval_cis
from visionforge.core.robustness import (
    CLEAN,
    CORRUPTION_SEED,
    CorruptedBatches,
    classification_metrics,
    evaluate_under_corruptions,
    relative_drop,
)
from visionforge.utils import selftest_data
from visionforge.utils.config import ExperimentConfig

CLASSES = ["class_a", "class_b"]
METRICS = {"accuracy", "f1", "precision", "recall", "auc_roc"}


class _ChannelContrast(nn.Module):
    """Binary logit: green minus red mean; the dataset tints one channel per class."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, 1].mean(dim=(1, 2)) - x[:, 0].mean(dim=(1, 2))).unsqueeze(1)


class _Recording(_ChannelContrast):
    """Keeps every batch it is given, to check what reached the model."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen.append(x.detach().clone())
        return cast(torch.Tensor, super().forward(x))


def _config(base: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "robust",
            "task": "binary",
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
            "training": {"epochs": 1, "batch_size": 4, "seed": 4},
            "data": {
                "base_dir": str(base),
                "num_workers": 0,
                "pin_memory": False,
                "transforms": {"image_size": 32},
            },
            "device": {"kind": "cpu"},
        }
    )


@pytest.fixture
def split(tmp_path: Path) -> tuple[ExperimentConfig, Path]:
    """A 20-image test split (10 per class): enough for a bootstrap interval."""
    base = selftest_data.build_classification_dataset(tmp_path / "ds", per_class=10)
    return _config(base), base / "test"


def _raw_loader(config: ExperimentConfig, folder: Path) -> torch.utils.data.DataLoader:  # type: ignore[type-arg]
    return class_folder_test_loader(config, folder, CLASSES, normalize=False)


class TestTheLoaderWithoutNormalize:
    def test_it_yields_pixels_in_zero_one(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        inputs, _ = next(iter(_raw_loader(config, folder)))
        assert float(inputs.min()) >= 0.0
        assert float(inputs.max()) <= 1.0

    def test_normalize_stays_the_default(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        normalized, _ = next(iter(class_folder_test_loader(config, folder, CLASSES)))
        raw, _ = next(iter(_raw_loader(config, folder)))
        tc = config.data.transforms
        expected = F.normalize(raw, tc.normalize_mean, tc.normalize_std)
        assert torch.allclose(normalized, expected)


class TestCorruptedBatches:
    def test_severity_zero_is_what_the_normalized_loader_gives(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        clean = CorruptedBatches(_raw_loader(config, folder), CLEAN, 0, config, seed=0)
        reference = class_folder_test_loader(config, folder, CLASSES)
        for (got, got_labels), (want, want_labels) in zip(
            clean, reference, strict=True
        ):
            assert torch.allclose(got, want)
            assert torch.equal(got_labels, want_labels)

    def test_the_corruption_runs_before_normalize(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        raw, _ = next(iter(_raw_loader(config, folder)))
        got, _ = next(
            iter(
                CorruptedBatches(
                    _raw_loader(config, folder), "brightness", 5, config, seed=0
                )
            )
        )
        tc = config.data.transforms
        expected = F.normalize(
            (raw + 0.5).clamp(0, 1), tc.normalize_mean, tc.normalize_std
        )
        assert torch.allclose(got, expected)

    def test_the_noise_is_the_same_on_every_pass(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        batches = CorruptedBatches(
            _raw_loader(config, folder), "gaussian_noise", 3, config, seed=0
        )
        first = torch.cat([inputs for inputs, _ in batches])
        second = torch.cat([inputs for inputs, _ in batches])
        assert torch.equal(first, second)

    def test_the_noise_does_not_depend_on_the_batch_size(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        other = config.model_copy(
            update={"training": config.training.model_copy(update={"batch_size": 8})}
        )
        by_four = torch.cat(
            [
                x
                for x, _ in CorruptedBatches(
                    _raw_loader(config, folder), "gaussian_noise", 2, config, seed=1
                )
            ]
        )
        by_eight = torch.cat(
            [
                x
                for x, _ in CorruptedBatches(
                    _raw_loader(other, folder), "gaussian_noise", 2, other, seed=1
                )
            ]
        )
        assert torch.equal(by_four, by_eight)


class TestEvaluateUnderCorruptions:
    def test_the_clean_split_comes_first_then_the_cases_in_order(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        cases = [("jpeg", 1), ("gaussian_blur", 5), ("brightness", 2)]
        results = evaluate_under_corruptions(
            _ChannelContrast(), _raw_loader(config, folder), config, cases
        )
        assert [(r.perturbation, r.severity) for r in results] == [
            (CLEAN, 0),
            *cases,
        ]
        for result in results:
            assert set(result.metrics) == METRICS

    def test_the_clean_metrics_are_the_evaluators_on_the_usual_loader(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        model = _ChannelContrast()
        (clean,) = evaluate_under_corruptions(
            model, _raw_loader(config, folder), config, []
        )
        usual = Evaluator(config).evaluate(
            model, class_folder_test_loader(config, folder, CLASSES)
        )
        assert clean.metrics == classification_metrics(usual)
        assert clean.metric_cis == bootstrap_eval_cis(usual, config)

    def test_each_case_carries_the_bootstrap_interval_of_its_metrics(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        results = evaluate_under_corruptions(
            _ChannelContrast(),
            _raw_loader(config, folder),
            config,
            [("gaussian_noise", 5)],
        )
        for result in results:
            assert {"accuracy", "f1", "precision", "recall"} <= set(result.metric_cis)
            accuracy = result.metric_cis["accuracy"]
            assert accuracy.value == pytest.approx(result.metrics["accuracy"])
            assert accuracy.ci_low <= accuracy.value <= accuracy.ci_high
            assert accuracy.n_samples == 20

    def test_the_model_sees_the_corrupted_images(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        model = _Recording()
        evaluate_under_corruptions(
            model, _raw_loader(config, folder), config, [("brightness", 5)]
        )
        clean = torch.cat(model.seen[: len(model.seen) // 2])
        bright = torch.cat(model.seen[len(model.seen) // 2 :])
        assert float(bright.mean()) > float(clean.mean())

    def test_two_suites_give_the_same_numbers(
        self, split: tuple[ExperimentConfig, Path]
    ) -> None:
        config, folder = split
        cases = [("gaussian_noise", 4), ("jpeg", 5)]
        first = evaluate_under_corruptions(
            _ChannelContrast(), _raw_loader(config, folder), config, cases
        )
        second = evaluate_under_corruptions(
            _ChannelContrast(), _raw_loader(config, folder), config, cases
        )
        assert first == second

    def test_the_seed_is_fixed(self) -> None:
        assert CORRUPTION_SEED == 0

    def test_a_tiny_split_has_no_interval(self, tmp_path: Path) -> None:
        base = selftest_data.build_classification_dataset(tmp_path / "ds", per_class=3)
        config = _config(base)
        results = evaluate_under_corruptions(
            _ChannelContrast(),
            _raw_loader(config, base / "test"),
            config,
            [("jpeg", 1)],
        )
        assert [r.metric_cis for r in results] == [{}, {}]


class TestRelativeDrop:
    def test_it_is_the_share_of_the_clean_value_lost(self) -> None:
        assert relative_drop(0.8, 0.6) == pytest.approx(0.25)

    def test_a_better_score_is_a_negative_drop(self) -> None:
        assert relative_drop(0.5, 0.6) == pytest.approx(-0.2)

    def test_no_drop_is_zero(self) -> None:
        assert relative_drop(0.9, 0.9) == 0.0

    @pytest.mark.parametrize(
        ("clean", "value"), [(0.0, 0.5), (None, 0.5), (0.5, None), (None, None)]
    )
    def test_it_is_undefined_without_both_values_or_a_zero_clean(
        self, clean: float | None, value: float | None
    ) -> None:
        assert relative_drop(clean, value) is None
