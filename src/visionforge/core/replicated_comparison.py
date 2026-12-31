"""Replicated comparison: N seeds per variant, then a paired test (ADR-061).

The honest way to claim "A beats B". A sweep ranks one run per configuration,
so its winner partly reflects seed luck (ADR-045 says so in its own table
note); replicates quantify one configuration's spread but compare nothing.
This module closes the loop: every variant is trained on the **same seed
list**, and the resulting per-seed vectors go into the paired analysis of
``core.significance`` — same seed, same split and initialization, so the
difference isolates the change under study.

Task-agnostic: it drives the uniform ``TaskRunner`` handle, so classification,
regression, segmentation, detection, anomaly and researcher-defined tasks all
get it from the same code.
"""

from __future__ import annotations

import copy
import math
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from loguru import logger

from visionforge.core.cancellation import is_cancelled
from visionforge.core.comparison import fixed_model_source
from visionforge.core.replicates import (
    ReplicateTrial,
    aggregate_replicates,
    run_replicates,
)
from visionforge.core.significance import (
    comparison_matrix,
    infer_direction,
    validate_alpha,
)
from visionforge.core.task_runner import (
    TaskRunner,
    UnitProgress,
    runner_cancel_token,
    runner_metric_direction,
)
from visionforge.utils.messages import tr


@dataclass
class VariantResult:
    """One variant's replicate set."""

    label: str
    overrides: dict[str, Any]
    trials: list[ReplicateTrial] = field(default_factory=list)

    @property
    def successful(self) -> list[ReplicateTrial]:
        """Trials that produced metrics."""
        return [t for t in self.trials if t.status == "success"]

    def per_seed(self, metric: str) -> dict[int, float]:
        """``seed -> metric`` for successful trials that reported a finite value.

        A NaN or infinite value is not a measurement: it would stop the Holm
        step-down, lead the ranking (``sorted`` keeps NaN where it finds it)
        and crash the aggregate. Its seed is left out of this variant's tests
        and ranking, and :meth:`non_finite_seeds` names it for the report.
        """
        return {
            t.seed: value
            for t in self.successful
            if t.metrics.get(metric) is not None
            and math.isfinite(value := float(t.metrics[metric]))
        }

    def non_finite_seeds(self, metric: str) -> list[int]:
        """Seeds of successful trials whose ``metric`` came back NaN or inf."""
        return [
            t.seed
            for t in self.successful
            if t.metrics.get(metric) is not None
            and not math.isfinite(float(t.metrics[metric]))
        ]


def _set_nested(target: dict[str, Any], dot_key: str, value: Any) -> None:
    """Set a dot-path on a config dict; raise when the path does not exist."""
    keys = dot_key.split(".")
    node = target
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            raise ValueError(f"Unknown override path '{dot_key}' (failed at '{key}')")
        node = nxt
    if keys[-1] not in node:
        raise ValueError(f"Unknown override path '{dot_key}' (failed at '{keys[-1]}')")
    node[keys[-1]] = value


def validate_variants(
    base_config_dict: dict[str, Any], variants: dict[str, dict[str, Any]]
) -> None:
    """Reject variants that cannot be compared, before any GPU time is spent.

    Raises:
        ValueError: for an empty variant set, a single variant (nothing to
            compare against), an override path the config does not have, or a
            variant that sets ``model.name`` over a config whose
            ``model.custom_model`` or ``model.timm_model`` replaces it (ADR-265).
    """
    if len(variants) < 2:
        raise ValueError(
            f"A comparison needs at least 2 variants, got {len(variants)}. "
            "Add the baseline as its own variant with no overrides."
        )
    for label, overrides in variants.items():
        config = copy.deepcopy(base_config_dict)
        for path, value in overrides.items():
            try:
                _set_nested(config, path, value)
            except ValueError as exc:
                raise ValueError(f"Variant '{label}': {exc}") from exc
        if "model.name" in overrides and (fixed := fixed_model_source(config)):
            raise ValueError(
                tr("compare.variant_source_fixed", label=label, field=fixed)
            )


def run_replicated_comparison(
    runner: TaskRunner,
    base_config_dict: dict[str, Any],
    variants: dict[str, dict[str, Any]],
    seeds: list[int],
    metric: str,
    *,
    alpha: float = 0.05,
    direction: Literal["higher", "lower"] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train every variant over ``seeds`` and return the comparison report.

    Each variant's name is suffixed onto the run name so its checkpoints and
    ``run.json`` land in their own directory. A variant that fails entirely is
    kept in the report (with its error) but takes no part in the tests —
    silently dropping it would make the matrix look complete when it is not.

    A stop carried by the runner (ADR-111) ends the variant in flight at its
    current replicate and starts no further variant; the report then covers
    the variants and seeds that actually ran, paired on the seeds they share.

    ``progress_callback`` receives the live stream, one unit per (variant,
    seed): announced with both in ``overrides``, its epochs, and closed
    (``UnitProgress``, ADR-118), then a single ``end`` after the last one.

    Raises:
        ValueError: for invalid variants (see :func:`validate_variants`), a
            repeated seed (one sample counted twice), or fewer than two seeds,
            which leaves no dispersion to test.
    """
    validate_alpha(alpha)  # before any variant trains
    validate_variants(base_config_dict, variants)
    if len(set(seeds)) != len(seeds):
        raise ValueError(tr("compare.seeds_unique"))
    if len(seeds) < 2:
        raise ValueError(
            f"A paired comparison needs at least 2 seeds, got {len(seeds)}."
        )

    base_name = str(base_config_dict.get("name", "comparison"))
    results: list[VariantResult] = []
    total = len(variants)
    progress = UnitProgress(progress_callback, total * len(seeds))

    for index, (label, overrides) in enumerate(variants.items()):
        variant_config = copy.deepcopy(base_config_dict)
        variant_config["name"] = f"{base_name}_{label}"
        for path, value in overrides.items():
            _set_nested(variant_config, path, value)

        logger.info(
            "Replicated comparison: variant '{}' ({}/{}) over {} seeds",
            label,
            index + 1,
            total,
            len(seeds),
        )
        # The job's units are the (variant, seed) pairs, numbered across the
        # variants; the job, not each variant's set, owns the terminal "end".
        trials = run_replicates(
            runner,
            variant_config,
            seeds,
            metric,
            progress=progress,
            unit_offset=index * len(seeds),
            unit_overrides={"variant": label, **overrides},
        )
        results.append(VariantResult(label=label, overrides=overrides, trials=trials))

        if is_cancelled(runner_cancel_token(runner)):
            logger.info(
                "Replicated comparison stopped after {} of {} variants.",
                index + 1,
                total,
            )
            break
    progress.end(sum(len(r.trials) for r in results))

    ran = {r.label for r in results}
    # The task's declared direction, where it has one, over the name heuristic.
    direction = direction or runner_metric_direction(runner, metric)
    return build_report(
        results,
        seeds,
        metric,
        alpha=alpha,
        direction=direction,
        not_run=[label for label in variants if label not in ran],
    )


def build_report(
    results: list[VariantResult],
    seeds: list[int],
    metric: str,
    *,
    alpha: float = 0.05,
    direction: Literal["higher", "lower"] | None = None,
    not_run: list[str] | None = None,
) -> dict[str, Any]:
    """Shape variant results + the paired matrix into a GUI/JSON report.

    ``direction`` says whether the metric is better high or low; when omitted
    it is inferred from the name. Getting this wrong crowns the *worst*
    variant — and the mistake reads as authoritative because it arrives with
    a p-value beside it. ``not_run`` names requested variants that never
    started, so a stopped comparison does not simply lose them (ADR-111).

    A seed whose metric came back NaN or inf leaves that variant's tests and
    the ranking; ``non_finite_seeds`` names it per variant, so the report
    never looks complete when it is not.
    """
    validate_alpha(alpha)
    groups = {r.label: r.per_seed(metric) for r in results}
    non_finite = {
        r.label: seeds_ for r in results if (seeds_ := r.non_finite_seeds(metric))
    }
    for label, bad in non_finite.items():
        logger.warning(
            "Replicated comparison: variant '{}' reported a non-finite {} for "
            "seed(s) {}; left out of its tests and of the ranking.",
            label,
            metric,
            bad,
        )
    comparable = {label: values for label, values in groups.items() if len(values) >= 2}
    comparisons = comparison_matrix(metric, comparable, alpha=alpha)

    variants: dict[str, Any] = {}
    for result in results:
        variants[result.label] = {
            "overrides": result.overrides,
            "aggregates": aggregate_replicates(result.trials),
            "trials": [asdict(t) for t in result.trials],
            "successful": len(result.successful),
            "per_seed": result.per_seed(metric),
        }

    # "Best" is reported by mean only, deliberately without a claim of
    # significance — that is what the comparison matrix is for.
    resolved_direction = direction or infer_direction(metric)
    ranking_seeds, ranked = _rank_on_shared_seeds(comparable, resolved_direction)

    return {
        "kind": "replicated_comparison",
        "metric": metric,
        "metric_direction": resolved_direction,
        "seeds": list(seeds),
        "alpha": alpha,
        "variants": variants,
        "comparisons": [c.to_dict() for c in comparisons],
        "best_by_mean": ranked[0] if ranked else None,
        "ranked_by_mean": ranked,
        "ranking_seeds": ranking_seeds,
        "significant_pairs": sum(1 for c in comparisons if c.significant),
        "skipped_variants": [label for label in groups if label not in comparable],
        # Loudest possible flag: when every comparison is underpowered, a "not
        # significant" verdict says nothing about the effect — only that there
        # were too few seeds for the test to ever reject.
        "underpowered": bool(comparisons) and all(c.underpowered for c in comparisons),
        "power_note": _power_note(comparisons, alpha),
        "non_finite_seeds": non_finite,
        "not_run": list(not_run or []),
    }


def _rank_on_shared_seeds(
    comparable: dict[str, dict[int, float]], direction: Literal["higher", "lower"]
) -> tuple[list[int], list[str]]:
    """Order the comparable variants by their mean over the seeds all of them finished.

    A ranking is a comparison too. Means over different seed sets (a variant
    stopped after one seed, or one whose seed failed) compare seed luck as much
    as the variants, so only variants that the paired tests could take are
    ranked, and only on their shared seeds. With every seed finished this is
    the plain mean of each variant.
    """
    if not comparable:
        return [], []
    shared = sorted(set.intersection(*(set(v) for v in comparable.values())))
    if len(shared) < 2:
        return [], []
    means = {
        label: statistics.fmean(values[seed] for seed in shared)
        for label, values in comparable.items()
    }
    ranked = sorted(means, key=means.__getitem__, reverse=direction == "higher")
    return shared, ranked


def min_untied_pairs(alpha: float) -> int:
    """Fewest untied pairs whose Wilcoxon floor ``2 / 2**n`` reaches ``alpha``.

    ``2**(1 - n) <= alpha`` gives ``n >= 1 - log2(alpha)``: 6 at 0.05, 8 at 0.01.
    """
    validate_alpha(alpha)
    return math.ceil(1.0 - math.log2(alpha))


def _power_note(comparisons: list[Any], alpha: float) -> str:
    """Explain, in the report, when the seed count caps what can be concluded.

    The note quotes the pairs the rank test kept (scipy drops tied pairs,
    ADR-177), how many tied, and the minimum for the configured ``alpha``.
    """
    blocked = [c for c in comparisons if c.underpowered]
    if not blocked:
        return ""
    # The seeds actually paired, not the ones requested: after a stop or a
    # failed seed the test ran on fewer, and that is what capped it.
    worst = max(blocked, key=lambda c: c.min_achievable_p)
    tested = worst.n_pairs if worst.n_tested is None else worst.n_tested
    return tr(
        "replicated.power_note",
        tested=tested,
        n_pairs=worst.n_pairs,
        ties=worst.n_pairs - tested,
        floor=worst.min_achievable_p,
        alpha=alpha,
        needed=min_untied_pairs(alpha),
    )


__all__ = [
    "VariantResult",
    "build_report",
    "run_replicated_comparison",
    "validate_variants",
]
