"""A classification model scored on its test split under corruptions (ADR-286).

The clean split is scored first, then each ``(corruption, severity)`` asked
for, all through the same path: the loader stops at ``ToTensor``, the batch is
corrupted (severity 0 leaves it alone) and normalized here, and ``Evaluator``
and ``bootstrap_eval_cis`` score it exactly as they score a test split. The
corruption seed is fixed, so two suites over the same model and split give the
same numbers, and two models see the same noisy images.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torchvision.transforms.functional as F

from visionforge.core.corruptions import apply_corruption
from visionforge.core.evaluator import EvalResult, Evaluator, bootstrap_eval_cis
from visionforge.core.metric_ci import MetricCI
from visionforge.utils.config import ExperimentConfig

# The name of the uncorrupted pass, scored at severity 0.
CLEAN = "clean"
# One seed for every suite: the noise is part of the benchmark, not of the run.
CORRUPTION_SEED = 0


@dataclass(frozen=True)
class RobustnessCase:
    """One pass of the suite: the corruption, its severity and what it scored."""

    perturbation: str
    severity: int
    metrics: dict[str, float | None]
    metric_cis: dict[str, MetricCI]


class CorruptedBatches:
    """Normalized, corrupted batches from a loader that stops at ``ToTensor``.

    Iterable more than once; each pass starts the image count at 0, so an image
    gets the same noise on every pass.
    """

    def __init__(
        self,
        loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        perturbation: str,
        severity: int,
        config: ExperimentConfig,
        *,
        seed: int,
    ) -> None:
        self._loader = loader
        self._perturbation = perturbation
        self._severity = severity
        self._mean = config.data.transforms.normalize_mean
        self._std = config.data.transforms.normalize_std
        self._seed = seed

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        index = 0
        for inputs, labels in self._loader:
            if self._severity > 0:
                inputs = apply_corruption(
                    inputs,
                    self._perturbation,
                    self._severity,
                    seed=self._seed,
                    first_index=index,
                )
            index += inputs.shape[0]
            yield F.normalize(inputs, self._mean, self._std), labels


def classification_metrics(result: EvalResult) -> dict[str, float | None]:
    """The metrics a test entry of a classification run records."""
    return {
        "accuracy": result.accuracy,
        "f1": result.f1,
        "precision": result.precision,
        "recall": result.recall,
        "auc_roc": result.auc_roc,
    }


def evaluate_under_corruptions(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    config: ExperimentConfig,
    cases: Sequence[tuple[str, int]],
    *,
    seed: int = CORRUPTION_SEED,
) -> list[RobustnessCase]:
    """Score the clean split, then each ``(corruption, severity)`` in order.

    ``loader`` must yield un-normalized ``[0, 1]`` batches in a fixed order
    (``class_folder_test_loader(..., normalize=False)``).
    """
    evaluator = Evaluator(config)
    results: list[RobustnessCase] = []
    for perturbation, severity in [(CLEAN, 0), *cases]:
        batches: Any = CorruptedBatches(
            loader, perturbation, severity, config, seed=seed
        )
        evaluated = evaluator.evaluate(model, batches)
        results.append(
            RobustnessCase(
                perturbation=perturbation,
                severity=severity,
                metrics=classification_metrics(evaluated),
                metric_cis=bootstrap_eval_cis(evaluated, config),
            )
        )
    return results


def relative_drop(clean: float | None, value: float | None) -> float | None:
    """Share of the clean value lost: ``(clean - value) / clean``.

    None when either value is missing or the clean one is 0, where a share of
    it means nothing. A corruption that scores higher gives a negative drop.
    """
    if clean is None or value is None or clean == 0:
        return None
    return (clean - value) / clean


__all__ = [
    "CLEAN",
    "CORRUPTION_SEED",
    "CorruptedBatches",
    "RobustnessCase",
    "classification_metrics",
    "evaluate_under_corruptions",
    "relative_drop",
]
