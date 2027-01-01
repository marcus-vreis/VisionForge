"""Re-train one seed of a verified experiment bundle and compare it with the record.

``visionforge reproduce BUNDLE.zip`` is the third party's check of a published
result: the bundle (ADR-135) says what was trained and what came out; this
module plans a new training of one of its seeds, on a dataset the reproducer
has locally, and compares what that training reports with what the bundle
recorded. Nothing here trains or picks a task: the caller hands in the same
``runner_for`` dispatcher ``visionforge run`` uses for its strategies, so the
reproduction trains through the code that produced the record.

The recorded values come from the bundle's ``run.json`` (a replicate group's
``group.aggregates``, written by ``core.run_groups``) and the reproduced values
from the runner's own result. The group's ``ci95`` is shown as recorded, but it
does not judge the seed: it is the Student-t interval of the *mean* of the
seeds (half-width t·s/√n), and one new seed legitimately falls outside it far
more often than 5% of the time. The verdict uses the 95% *prediction* interval
for one new observation, ``mean ± t(0.975, n-1) · std · sqrt(1 + 1/n)``,
computed here from the recorded ``n``, ``mean`` and ``std`` with the same t
quantile and the same clipping to the metric's domain as the recorded ``ci95``
(``core.replicates``). It is the only number derived here; it is not written
back into any record. The bundle is read member by member from the ZIP;
nothing is extracted, and the original run is never written to: the new run
gets its own name (``<name>_repro``) and lands in the outputs folder.

A researcher-defined task is planned under its recorded ``custom:<key>``; the
dispatcher finds its code in this machine's ``user_tasks/``, since a bundle
carries no code (ADR-259). A config naming ``model.custom_model`` likewise
builds that model from this machine's ``user_models/``. The run.json records
a hash of each such file (``user_code``, ADR-266); the report says whether the
local files hash alike, and a difference is information only: it changes
neither the verdict nor the exit code. A record from before ADR-266 has no
hash, and the report says so.

A paired comparison (``replicated_comparison``, ADR-061) is reproduced by
re-training every variant on one seed they all finished, and its verdict is on
the quantity the comparison publishes: the paired difference (ADR-260). For
each pair of variants (A, B) and each metric, the recorded differences
``d_s = x_A(s) - x_B(s)`` are rebuilt from the group's children over the seeds
both finished, and the reproduced difference ``x_A' - x_B'`` must fall inside
``d̄ ± t(1 - 0.025/m, n-1) · s_d · sqrt(1 + 1/n)``, the prediction interval of
one new difference with a Bonferroni split over the ``m = V(V-1)/2`` pairs. It
answers "does the paired difference repeat on one seed?"; it does not say that
the comparison's significance or conclusion would repeat. Each variant is also
judged against its own aggregates as a replicate seed is, for information.

A sweep (or a single-seed model comparison, which History records as a sweep)
is reproduced by re-training its winner: the recorded config with the winning
trial's ``overrides``, on the winner's own seed. The report gives the delta of
each metric the trial was ranked by and no verdict (ADR-267): a sweep records
one value per configuration and no spread between seeds, so there is nothing
to judge the delta against, and the winner's value is the best of several
noisy ones, which overstates it. A classification search (blocks
``grid_search``, ``random_search`` and ``model_comparison``) follows the same
rule (ADR-273): its winner trains as the plain classification run the search
trained it as, and a grid or random search, ranked by ``best_val_loss``, is
compared on that and on the test accuracy and F1 it also recorded.

A K-fold is reproduced by re-running the whole K-fold on the recorded folds
(the same ``n_folds``, ``shuffle`` and ``fold_seed``) with the same epoch rule
(``select_on``) and the recorded training seed, through the strategy
``visionforge run`` uses (ADR-268). The verdict is on the K-fold's mean: the
new mean of each metric must fall inside
``mean ± t(0.975, n-1) · std · sqrt(2 · (1/n + n_te/n_tr))``, the
Nadeau-Bengio corrected variance of a K-fold mean doubled for the difference
of two such means. ``n_te/n_tr`` is the mean, over the folds in the recorded
mean, of each fold's recorded ``val_size/train_size``; a record that does not
hold those sizes (before ADR-287) is judged with ``1/(K-1)``, and each metric
says which was used. The doubling is this project's inference, not a published
form, so the verdict is reported as provisional. A record written before
ADR-268 does not say how its folds were drawn and is refused. A classification
K-fold (block ``cross_validation``) follows the same rule; its stratification
and group manifest come from the recorded config's ``cross_validation``
section, which must agree with the group (ADR-271).
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
import statistics
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

import yaml
from loguru import logger
from scipy import stats

from visionforge.core.experiment_bundle import (
    RUN_FILENAME,
    read_run_record,
    verify_experiment_bundle,
)
from visionforge.core.replicated_comparison import _set_nested
from visionforge.core.replicates import (
    _clip_to_domain,
    _t_critical_95,
    metric_domain,
)
from visionforge.core.reproduce_dataset import compare_dataset, log_dataset
from visionforge.core.run_groups import _writes_bare_names
from visionforge.core.run_record_version import (
    UnsupportedRecordVersionError,
    record_version,
)
from visionforge.core.significance import infer_direction
from visionforge.core.trial_name import trial_name
from visionforge.core.user_code import USER_CODE_KEY, compare_user_code, log_user_code
from visionforge.utils.environment import capture_environment

if TYPE_CHECKING:
    from visionforge.core.task_runner import RunResult, TaskRunner

Kind = Literal["single", "replicates", "replicated_comparison", "sweep", "kfold"]
COMPARISON: Kind = "replicated_comparison"
SWEEP: Kind = "sweep"
KFOLD: Kind = "kfold"
# What a K-fold group must record for its folds to be re-run (ADR-268).
KFOLD_FIELDS = ("select_on", "shuffle", "fold_seed")
_SELECT_ON = ("best", "last")
# Where a K-fold interval's n_te/n_tr came from (``test_train_ratio_source``):
# the sizes the record holds for each fold, or 1/(K-1) without them (ADR-287).
RatioSource = Literal["fold_sizes", "approximation"]
FOLD_SIZES_RATIO: RatioSource = "fold_sizes"
APPROXIMATED_RATIO: RatioSource = "approximation"
# The classification block that runs a K-fold; its config's
# ``cross_validation`` section also says how the folds were drawn (ADR-271).
CLASSIFICATION_KFOLD_BLOCK = "cross_validation"
# What a K-fold's verdict answers, what it does not, and why it is provisional;
# printed in its report (ADR-268).
KFOLD_QUESTION = (
    "Does the K-fold's mean repeat when the whole K-fold is re-trained on its "
    "recorded folds?"
)
KFOLD_LIMIT = (
    "It does not say that each fold's value repeats, nor that the K-fold's "
    "estimate is right: no unbiased estimator of a K-fold's variance exists, "
    "so any interval on its mean rests on an approximation."
)
KFOLD_PROVISIONAL = (
    "Provisional: the interval doubles the Nadeau-Bengio corrected variance of "
    "a K-fold mean, (1/n + n_te/n_tr) * std^2, to cover the difference of two "
    "K-fold means. That doubling is this project's inference, not a published "
    "form, and it was checked only on a toy simulation, not on a real K-fold. "
    "It was derived for a new partition and a new training seed; on the "
    "recorded folds it is expected to be more tolerant than that."
)
# The sweep mode a single-seed model comparison is recorded under (ADR-262):
# its trials are ranked by the final (test) metrics, not the validation ones.
MODELS_MODE = "models"
# The classification blocks that record a sweep group, and the ``mode`` each
# writes in it (``blocks._search_utils.write_sweep_group``, ADR-273).
CLASSIFICATION_SWEEP_BLOCKS = {
    "grid_search": "grid",
    "random_search": "random",
    "model_comparison": MODELS_MODE,
}
# A grid trial's row records the factor of the suggested rate (ADR-158) beside
# the rate it trained at; the factor is not a config path.
_LR_MULTIPLIER = "lr_multiplier"
_LEARNING_RATE = "training.learning_rate"
# A classification grid or random search records each trial's test scores
# under these names, taken from the run's final metrics (``run_trial``).
_CLASSIFICATION_TRIAL_TEST = {"test_accuracy": "accuracy", "test_f1": "f1"}
# ... and the best validation loss it ranks them by, which the run's run.json
# writes under the same name in ``metrics``.
_BEST_VAL_LOSS = "best_val_loss"
# What a sweep's reproduction answers, why it has no verdict, and what it
# does not say; printed in its report (ADR-267).
SWEEP_QUESTION = (
    "Does the winning configuration's recorded value repeat when it is "
    "re-trained on its recorded seed?"
)
SWEEP_NO_VERDICT = (
    "No verdict: a sweep records one value per configuration and no spread "
    "between seeds, so there is no interval to judge the delta by; and the "
    "winner's value is the best of several noisy ones, which overstates it "
    "(selection bias). The delta is reported as it is."
)
SWEEP_LIMIT = (
    "It does not say that the ranking or the choice of the winner would "
    "repeat; a replicated comparison of the finalists is the check for that."
)
# What the paired verdict answers and what it does not; printed in its report.
PAIRED_QUESTION = (
    "Does the paired difference between two variants repeat when both are "
    "re-trained on one recorded seed?"
)
PAIRED_LIMIT = (
    "It does not say that the comparison's significance or conclusion would "
    "repeat: one seed cannot say that."
)
# How close a recorded mean_difference must be to the one rebuilt from the
# children; both come from the same JSON floats, only the summing order differs.
_DIFFERENCE_RTOL = 1e-9
_DIFFERENCE_ATOL = 1e-12
Split = Literal["test", "validation"]
Verdict = Literal["inside_interval", "outside_interval", "no_interval"]

REPRO_SUFFIX = "_repro"
# How a researcher-defined task's run.json names its task (``tasks.engine``).
CUSTOM_PREFIX = "custom:"
# How every K-fold names a fold's own run.
_FOLD_NAME = re.compile(r"_fold\d+$")
# The versions that can move a metric between two otherwise identical runs.
ENVIRONMENT_KEYS = ("python", "torch", "torchvision", "visionforge")
# Where a config names its dataset; ``data_yaml`` exists only for detection.
DATASET_FIELDS = ("base_dir", "data_yaml")
_OUTPUT_DIRS = ("models_dir", "graphics_dir", "logs_dir", "reports_dir")
_CONFIG_MEMBERS = ("config.json", "config.yaml", "config.yml")
_CLASSIFICATION_TASKS = ("binary", "multiclass")
_MAX_RECORD_BYTES = 16 * 1024 * 1024
_SUCCESS = "success"


class ReproduceError(ValueError):
    """The bundle, its kind, the seed or the dataset cannot be reproduced."""


@dataclass(frozen=True)
class BundleRecord:
    """A verified bundle's ``run.json`` and the task config it trained."""

    path: Path
    record: dict[str, Any]
    config: dict[str, Any]


@dataclass(frozen=True)
class VariantPlan:
    """One variant of a paired comparison: its label, its config and its seed's entry."""

    label: str
    # The recorded config with the variant's overrides, then the new run's
    # name, seed, dataset and outputs.
    config: dict[str, Any]
    child: dict[str, Any]


@dataclass(frozen=True)
class ReproductionPlan:
    """Everything decided before training: what to train and what to compare with."""

    bundle: Path
    kind: Kind
    seed: int
    task: str
    record: dict[str, Any]
    # The seed's own entry in a replicate group, the winning trial's in a
    # sweep (None for a single run).
    child: dict[str, Any] | None
    # The config the new run trains: recorded one (a sweep's with the winner's
    # overrides), new seed, name, data, outputs. For a paired comparison, the
    # base config; the variants train their own.
    config: dict[str, Any]
    # False when the bundle's recorded scores belong to another seed (a single
    # run re-trained with --seed) or to a single run or replicate that did not
    # finish: then there is no recorded value or delta to report.
    recorded_is_this_seed: bool = True
    # A paired comparison's variants, in the group's order (empty otherwise).
    variants: tuple[VariantPlan, ...] = ()
    # A K-fold's recorded n_folds, shuffle, fold_seed and select_on: what the
    # new K-fold runs with (None otherwise).
    fold_split: dict[str, Any] | None = None
    # Why a single run's record may be one fold of a K-fold (None otherwise).
    possible_fold: str | None = None


@dataclass(frozen=True)
class PairedInterval:
    """The prediction interval of one new paired difference, and what built it."""

    n: int
    mean: float
    std: float
    family_size: int
    # The two-sided level of each pair's quantile: 1 - 0.025/m.
    quantile_level: float
    t_quantile: float
    low: float
    high: float


@dataclass(frozen=True)
class KFoldInterval:
    """The corrected interval of a re-run K-fold's mean, and what built it."""

    n: int
    n_folds: int
    mean: float
    std: float
    t_quantile: float
    # n_te/n_tr: the folds' mean ratio, or 1/(K-1) when their sizes are not
    # recorded; ``ratio_source`` says which.
    test_train_ratio: float
    ratio_source: RatioSource
    # The half-width over the recorded std: t · sqrt(2 · (1/n + n_te/n_tr)).
    half_width_factor: float
    low: float
    high: float


# What re-runs a K-fold: (task, config, recorded split) -> the report
# ``run_groups.finish_kfold`` writes (``cli_strategies.reproduce_kfold``).
KFoldRunner = Callable[[str, dict[str, Any], Mapping[str, Any]], Mapping[str, Any]]


def _read_member(bundle: zipfile.ZipFile, name: str) -> bytes:
    if bundle.getinfo(name).file_size > _MAX_RECORD_BYTES:
        raise ReproduceError(f"{name} in the bundle exceeds the size limit")
    return bundle.read(name)


def _parse_config(name: str, raw: bytes) -> Any:
    try:
        if name.endswith(".json"):
            return json.loads(raw)
        return yaml.safe_load(raw)
    except (ValueError, yaml.YAMLError) as exc:
        raise ReproduceError(f"{name} in the bundle does not parse") from exc


def read_bundle_record(bundle_path: Path | str) -> BundleRecord:
    """Verify the bundle and read its ``run.json`` and config, without extracting.

    The config is the one ``run.json`` recorded; a run.json without one falls
    back to a ``config.json``/``config.yaml`` member of the bundle.

    Raises:
        ValueError: the bundle fails verification, or its run.json or config
            is not a usable record (``ReproduceError``).
        OSError: the file cannot be read.
    """
    path = Path(bundle_path)
    manifest = verify_experiment_bundle(path)
    members = set(manifest["files"])
    with zipfile.ZipFile(path) as bundle:
        try:
            record = json.loads(_read_member(bundle, RUN_FILENAME))
        except ValueError as exc:
            raise ReproduceError("run.json in the bundle does not parse") from exc
        if not isinstance(record, dict):
            raise ReproduceError("run.json in the bundle is not a run record")
        try:
            # A newer contract is refused before anything is judged by it (ADR-275).
            record_version(record)
        except UnsupportedRecordVersionError as exc:
            raise ReproduceError(str(exc)) from exc
        config = record.get("config")
        if not isinstance(config, dict):
            name = next((n for n in _CONFIG_MEMBERS if n in members), None)
            if name is not None:
                config = _parse_config(name, _read_member(bundle, name))
    if not isinstance(config, dict):
        raise ReproduceError("the bundle records no task config")
    return BundleRecord(path=path, record=record, config=config)


def bundle_kind(record: Mapping[str, Any]) -> Kind:
    """``single``, ``replicates``, ``replicated_comparison``, ``sweep`` or ``kfold``.

    Raises:
        ReproduceError: for any other group kind, and for the own run.json of
            one fold of a K-fold, which is no whole training.
    """
    block = record.get("block")
    group = record.get("group")
    if block is None and group is None:
        if record.get("group_kind") == KFOLD:
            raise ReproduceError(
                f"this is the run.json of fold {record.get('fold')} of the K-fold "
                f"'{record.get('group_id')}': trained alone it would read the whole "
                "train split, not that fold's part of it; export and reproduce the "
                "bundle of the K-fold itself"
            )
        return "single"
    if block is not None:
        kind = block
    else:
        kind = group.get("kind") if isinstance(group, dict) else None
    if kind == "replicates" and isinstance(group, dict):
        return "replicates"
    if kind == COMPARISON and isinstance(group, dict):
        return COMPARISON
    if kind == SWEEP and isinstance(group, dict):
        return SWEEP
    if kind == KFOLD and isinstance(group, dict):
        return KFOLD
    raise ReproduceError(
        f"reproducing a '{kind}' bundle is not supported yet; supported: a "
        "single run, a replicates group, a paired comparison, a sweep and a K-fold"
    )


def possible_fold(record: Mapping[str, Any]) -> str | None:
    """Why a single run's record looks like one fold of a K-fold, or None.

    A fold recorded before ``group_kind`` names its group but not the group's
    kind; the ``_fold<i>`` a K-fold puts in the name is what is left. A name
    proves nothing, so it is said and not refused.
    """
    name = record.get("experiment")
    if record.get("group_id") is None or not isinstance(name, str):
        return None
    if _FOLD_NAME.search(name) is None:
        return None
    return (
        f"'{name}' belongs to the group '{record['group_id']}' and is named as one "
        "fold of a K-fold, but its record was written before folds were marked. If "
        "it is a fold, this is not its reproduction: the whole train split is "
        "trained on, not that fold's part of it. Reproduce the bundle of the K-fold."
    )


def _section(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """The config's ``key`` section, empty when absent.

    Raises:
        ReproduceError: the section is present but not a mapping.
    """
    section = config.get(key) or {}
    if not isinstance(section, Mapping):
        raise ReproduceError(f"the bundle's config has a '{key}' that is not a mapping")
    return section


def task_of(record: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    """The task the runner dispatcher knows the config by.

    A researcher-defined task is ``custom:<key>``, as its run.json stamps it.

    A classification K-fold (block ``cross_validation``) is accepted only as
    the K-fold group it records (ADR-271): one fold's own run.json carries the
    same block, and re-training it as a plain run would not train that fold.
    Likewise a classification search (``grid_search``, ``random_search``,
    ``model_comparison``) only as its sweep group (ADR-273): a grid or random
    trial's own run.json carries the search's block too.

    Raises:
        ReproduceError: for a record that does not say its task, a
            ``custom:`` without a key, or a classification config whose
            block is neither a plain training nor the K-fold or search of
            its group.
    """
    top = record.get("task")
    if isinstance(top, str) and top.startswith(CUSTOM_PREFIX):
        if not top.removeprefix(CUSTOM_PREFIX):
            raise ReproduceError("the bundle names a custom task without a key")
        return top
    if top is None and "task" not in config and "block" not in config:
        # Every built-in config names its task or its classification block. A
        # custom task's group stopped before any seed wrote run.json inherits
        # no ``custom:<key>`` (issue 343); training classification would be wrong.
        raise ReproduceError(
            "the bundle does not say which task it trained (a custom task group "
            "stopped before any run finished?); nothing to reproduce"
        )
    task = str(config.get("task", "multiclass"))
    block = config.get("block", "classification")
    group = record.get("group")
    group_kind = group.get("kind") if isinstance(group, Mapping) else None
    if block == CLASSIFICATION_KFOLD_BLOCK and group_kind == KFOLD:
        return task
    if block in CLASSIFICATION_SWEEP_BLOCKS and group_kind == SWEEP:
        return task
    if task in _CLASSIFICATION_TASKS and block != "classification":
        raise ReproduceError(
            f"reproducing a classification '{block}' run is not supported yet"
        )
    return task


def pick_seed(
    kind: Kind,
    record: Mapping[str, Any],
    config: Mapping[str, Any],
    requested: int | None,
) -> tuple[int, dict[str, Any] | None]:
    """The seed to train and, for a replicate group, that seed's recorded entry.

    A single run trains ``requested`` or its recorded ``training.seed``. A
    replicate group trains ``requested`` when it is one of the group's seeds,
    else the first seed that finished (the first child when none did). A
    paired comparison trains a seed every variant finished: ``requested``, or
    the first such seed of the group; it has no single entry to return. A
    sweep trains its winner on ``requested`` or the winner's own seed (the
    recorded ``training.seed``, or the trial's override of it) and returns the
    winner's entry. A K-fold trains every fold on ``requested`` or its recorded
    ``training.seed``, as a single run.

    Raises:
        ReproduceError: the seed is not one of the group's, a comparison's
            variants did not all finish it, none is recorded, or a sweep
            has no winner to train.
    """
    if kind in ("single", KFOLD):
        return _single_seed(config, requested)
    if kind == COMPARISON:
        return _comparison_seed(record["group"], requested), None
    if kind == SWEEP:
        winner = sweep_winner(record["group"])
        seed, _ = _single_seed(sweep_trial_config(config, winner), requested)
        return seed, winner
    return _group_seed(record["group"], requested)


def _single_seed(
    config: Mapping[str, Any], requested: int | None
) -> tuple[int, dict[str, Any] | None]:
    """``requested`` or the recorded ``training.seed`` of a single run."""
    if requested is not None:
        return requested, None
    seed = _section(config, "training").get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ReproduceError("the bundle records no training seed; pass --seed N")
    return seed, None


def _group_seed(
    group: Mapping[str, Any], requested: int | None
) -> tuple[int, dict[str, Any] | None]:
    """``requested`` when it is a group seed, else the first that finished."""
    children: list[dict[str, Any]] = [
        c for c in group.get("children") or [] if isinstance(c, dict)
    ]
    seeds = [s for s in group.get("seeds") or [] if isinstance(s, int)]
    if requested is not None:
        if requested not in seeds:
            listed = ", ".join(str(s) for s in seeds) or "none"
            raise ReproduceError(
                f"seed {requested} is not one of the group's seeds: {listed}"
            )
        by_seed = {c.get("seed"): c for c in children}
        return requested, by_seed.get(requested)
    finished = [c for c in children if c.get("status") == _SUCCESS]
    for child in finished or children:
        if isinstance(child.get("seed"), int):
            return int(child["seed"]), child
    if seeds:
        return seeds[0], None
    raise ReproduceError("the replicate group records no seed")


def _is_seed(value: Any) -> TypeGuard[int]:
    """An int that is not a bool: a seed or a count."""
    return isinstance(value, int) and not isinstance(value, bool)


def variant_children(group: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Each variant's recorded children (one per seed), in the group's order.

    Raises:
        ReproduceError: the comparison records fewer than two variants.
    """
    variants = group.get("variants")
    children: dict[str, list[dict[str, Any]]] = {}
    if isinstance(variants, Mapping):
        for label, entry in variants.items():
            rows = entry.get("children") if isinstance(entry, Mapping) else None
            children[str(label)] = [c for c in rows or [] if isinstance(c, dict)]
    if len(children) < 2:
        raise ReproduceError(
            "the paired comparison records fewer than two variants; nothing to compare"
        )
    return children


def _finished_seeds(children: list[dict[str, Any]]) -> set[int]:
    return {
        int(c["seed"])
        for c in children
        if c.get("status") == _SUCCESS and _is_seed(c.get("seed"))
    }


def _comparison_seed(group: Mapping[str, Any], requested: int | None) -> int:
    """``requested`` when every variant finished it, else the first such seed."""
    finished = [_finished_seeds(c) for c in variant_children(group).values()]
    common = set.intersection(*finished)
    seeds = [int(s) for s in group.get("seeds") or [] if _is_seed(s)]
    usable = [s for s in seeds or sorted(common) if s in common]
    listed = ", ".join(str(s) for s in usable) or "none"
    if requested is not None:
        if requested not in seeds:
            group_seeds = ", ".join(str(s) for s in seeds) or "none"
            raise ReproduceError(
                f"seed {requested} is not one of the group's seeds: {group_seeds}"
            )
        if requested not in common:
            raise ReproduceError(
                f"seed {requested} was not finished by every variant; "
                f"seeds every variant finished: {listed}"
            )
        return requested
    if not usable:
        raise ReproduceError(
            "no seed was finished by every variant of the paired comparison; "
            "nothing to reproduce"
        )
    return usable[0]


def sweep_winner(group: Mapping[str, Any]) -> dict[str, Any]:
    """The recorded winner of a sweep: its entry among the group's children.

    The group names the winner by ``best_index``, a ``trial_index``; a record
    without one falls back to the first finished child, since the children
    are stored in ranking order, best first (``run_groups``).

    Raises:
        ReproduceError: no trial finished, or ``best_index`` names no
            finished trial of the group.
    """
    finished = [
        c
        for c in group.get("children") or []
        if isinstance(c, dict) and c.get("status") == _SUCCESS
    ]
    if not finished:
        raise ReproduceError(
            "the sweep records no finished trial; nothing to reproduce"
        )
    best = group.get("best_index")
    if best is None:
        return finished[0]
    winner = next((c for c in finished if c.get("trial_index") == best), None)
    if winner is None:
        raise ReproduceError(
            f"the bundle is inconsistent: the sweep's best_index {best} names "
            "no finished trial"
        )
    return winner


def check_classification_sweep(
    config: Mapping[str, Any], group: Mapping[str, Any]
) -> None:
    """Check that a classification search's record says what it ran (ADR-273).

    The config's block must be the one that writes the group's ``mode`` and
    carry its section. A grid or random search lists its trials in the order
    they ran, not best first, so a finished trial with no ``best_index`` leaves
    the winner unknown; a model comparison lists them best first, as every
    other sweep does.

    Raises:
        ReproduceError: the block and the mode disagree, the block's section
            is missing, or a grid or random search names no winner.
    """
    block = str(config.get("block"))
    mode = CLASSIFICATION_SWEEP_BLOCKS[block]
    if group.get("mode") != mode:
        raise ReproduceError(
            f"the bundle is inconsistent: its config's block '{block}' records "
            f"a '{mode}' sweep, but the group records mode {group.get('mode')!r}"
        )
    if not isinstance(config.get(block), Mapping):
        raise ReproduceError(
            f"the bundle is inconsistent: its config's block is '{block}', "
            f"but it records no '{block}' section"
        )
    finished = any(
        isinstance(c, Mapping) and c.get("status") == _SUCCESS
        for c in group.get("children") or []
    )
    if mode != MODELS_MODE and finished and group.get("best_index") is None:
        raise ReproduceError(
            f"the bundle is inconsistent: the {block} lists its trials in the "
            "order they ran and records no best_index, so its winner is not known"
        )


def sweep_trial_overrides(
    config: Mapping[str, Any], trial: Mapping[str, Any]
) -> dict[str, Any]:
    """The config paths a trial set: its ``overrides``, less a grid's ``lr_multiplier``.

    A classification grid in ``suggested_multiplier`` mode records the factor
    beside the rate it resolved to; the trial trained at that rate, and the
    factor is not a config path (ADR-273).

    Raises:
        ReproduceError: the overrides are not a mapping.
    """
    overrides = trial.get("overrides") or {}
    if not isinstance(overrides, Mapping):
        index = trial.get("trial_index")
        raise ReproduceError(f"trial {index} records overrides that are not a mapping")
    paths = {str(path): value for path, value in overrides.items()}
    if config.get("block") == "grid_search":
        paths.pop(_LR_MULTIPLIER, None)
    return paths


def _check_classification_trial(
    config: Mapping[str, Any], block: str, overrides: Mapping[str, Any], index: Any
) -> None:
    """Refuse a classification trial whose overrides miss what set it apart.

    Raises:
        ReproduceError: a model comparison's trial names no ``model.name``, or
            a trial whose rate the search chose (``lr_policy: suggested``,
            ``lr_mode: suggested_multiplier``) records no rate.
    """
    section = _section(config, block)
    if block == "model_comparison" and "model.name" not in overrides:
        raise ReproduceError(
            f"the bundle is inconsistent: trial {index} of the model comparison "
            "records no model.name"
        )
    chosen_rate = (
        block == "grid_search" and section.get("lr_mode") == "suggested_multiplier"
    ) or (block == "model_comparison" and section.get("lr_policy") == "suggested")
    if chosen_rate and _LEARNING_RATE not in overrides:
        raise ReproduceError(
            f"the bundle is inconsistent: trial {index} records no "
            f"{_LEARNING_RATE}, the rate the {block} chose for it"
        )


def sweep_trial_config(
    config: Mapping[str, Any], trial: Mapping[str, Any]
) -> dict[str, Any]:
    """The recorded config with one trial's ``overrides`` applied, as the sweep did.

    A classification search's trial trained as a plain classification run
    (``ClassificationBlock``), so its config becomes one: block
    ``classification`` and no search section, as the model comparison already
    builds each trial's (ADR-273).

    Raises:
        ReproduceError: the overrides are not a mapping, name a path the
            recorded config does not have, or miss what set a classification
            trial apart.
    """
    overrides = sweep_trial_overrides(config, trial)
    index = trial.get("trial_index")
    block = config.get("block")
    if block in CLASSIFICATION_SWEEP_BLOCKS:
        _check_classification_trial(config, str(block), overrides, index)
    trial_config = copy.deepcopy(dict(config))
    for path, value in overrides.items():
        try:
            _set_nested(trial_config, path, value)
        except ValueError as exc:
            raise ReproduceError(f"trial {index}: {exc}") from exc
    if block in CLASSIFICATION_SWEEP_BLOCKS:
        trial_config["block"] = "classification"
        trial_config[str(block)] = None
    return trial_config


def kfold_split(group: Mapping[str, Any]) -> dict[str, Any]:
    """How the recorded K-fold drew and scored its folds: what re-running it needs.

    Raises:
        ReproduceError: ``select_on``, ``shuffle`` or ``fold_seed`` is not
            recorded (a record from before ADR-268), or a value is not one a
            K-fold can take.
    """
    missing = [name for name in KFOLD_FIELDS if group.get(name) is None]
    if missing:
        raise ReproduceError(
            "this K-fold bundle does not record how its folds were drawn and "
            f"scored ({', '.join(missing)}): it was written before ADR-268, and "
            "a re-run on other folds or with another epoch rule would not be "
            "the same experiment. Run the K-fold again with this version of "
            "VisionForge to get a bundle that can be reproduced"
        )
    split = {
        "n_folds": group.get("n_folds"),
        "shuffle": group["shuffle"],
        "fold_seed": group["fold_seed"],
        "select_on": group["select_on"],
    }
    n_folds = split["n_folds"]
    if (
        not _is_seed(n_folds)
        or n_folds < 2
        or not isinstance(split["shuffle"], bool)
        or not _is_seed(split["fold_seed"])
        or split["select_on"] not in _SELECT_ON
    ):
        listed = ", ".join(f"{key}={value!r}" for key, value in split.items())
        raise ReproduceError(f"the bundle is inconsistent: its K-fold records {listed}")
    return split


def check_classification_kfold(
    config: Mapping[str, Any], split: Mapping[str, Any], data: Mapping[str, Any]
) -> None:
    """Check that a classification K-fold's config draws the recorded folds (ADR-271).

    Besides the group's ``n_folds``, ``shuffle`` and ``fold_seed``, the
    classification block draws its folds by ``stratified`` and, when set,
    ``group_manifest``, which only its config's ``cross_validation`` section
    records. That section must say ``stratified`` and agree with the group, and
    a group manifest must be in the dataset the new K-fold reads (``data``),
    since it is resolved against ``data.base_dir``.

    Raises:
        ReproduceError: the section is missing, does not say ``stratified``,
            disagrees with the group, or names a manifest not found here.
    """
    cv = config.get("cross_validation")
    if not isinstance(cv, Mapping) or not isinstance(cv.get("stratified"), bool):
        raise ReproduceError(
            "the bundle is inconsistent: its classification K-fold config does "
            "not record cross_validation.stratified"
        )
    differing = [key for key in split if cv.get(key) != split[key]]
    if differing:
        listed = ", ".join(
            f"{key}={split[key]!r} in the group, {cv.get(key)!r} in the config"
            for key in differing
        )
        raise ReproduceError(f"the bundle is inconsistent: {listed}")
    manifest = cv.get("group_manifest")
    if manifest:
        found = Path(str(data.get("base_dir") or "")) / str(manifest)
        if not found.is_file():
            raise ReproduceError(
                f"the K-fold's group manifest '{manifest}' is not in the dataset "
                f"at '{data.get('base_dir')}'; the folds cannot be drawn again "
                "without it"
            )


def dataset_section(
    config: Mapping[str, Any], task: str, data: Path | None
) -> dict[str, Any]:
    """The config's ``data`` section pointing at a dataset that exists here.

    ``data`` replaces the recorded path(s): a folder becomes ``base_dir``, and
    for detection a file becomes ``data_yaml`` (the other source is cleared).
    Without it, the recorded paths are kept when they all exist on this machine.

    Raises:
        ReproduceError: ``data`` is missing or of the wrong kind, or a recorded
            path is not here and ``data`` was not given.
    """
    section = dict(config.get("data") or {})
    if data is not None:
        if task == "detection" and data.is_file():
            section.update({"data_yaml": str(data), "base_dir": None})
        elif data.is_dir():
            section["base_dir"] = str(data)
            if task == "detection":
                section["data_yaml"] = None
        else:
            raise ReproduceError(f"--data {data} is not an existing dataset folder")
        return section
    recorded = [str(section[f]) for f in DATASET_FIELDS if section.get(f)]
    if not recorded:
        raise ReproduceError(
            "the bundle records no dataset path; pass --data DATASET_DIR"
        )
    for value in recorded:
        if not Path(value).exists():
            raise ReproduceError(
                f"the recorded dataset '{value}' is not on this machine; "
                "pass --data DATASET_DIR"
            )
    return section


def reproduction_config(
    config: Mapping[str, Any],
    *,
    name: str,
    seed: int,
    data: dict[str, Any],
    output: Path | None,
) -> dict[str, Any]:
    """The recorded config with the new run's name, seed, dataset and outputs.

    The recorded output folders belong to the machine that trained; they are
    dropped, so the run lands in the default outputs folder, or under
    ``output`` (``output/models``, ``output/graphics``...) when one is given.
    """
    new = copy.deepcopy(dict(config))
    new["name"] = name
    new["training"] = {**_section(new, "training"), "seed": seed}
    new["data"] = data
    section = {
        k: v for k, v in _section(new, "output").items() if k not in _OUTPUT_DIRS
    }
    if output is not None:
        section.update(
            {key: str(output / key.removesuffix("_dir")) for key in _OUTPUT_DIRS}
        )
    new["output"] = section
    return new


def plan_reproduction(
    bundle_path: Path | str,
    *,
    data: Path | None = None,
    seed: int | None = None,
    output: Path | None = None,
) -> ReproductionPlan:
    """Verify the bundle and decide the seed, dataset and config to train.

    Raises:
        ValueError: anything that makes the bundle not reproducible as asked
            (exit code 2 on the command line).
        OSError: the bundle cannot be read.
    """
    if output is not None and output.exists() and not output.is_dir():
        raise ReproduceError(f"--output {output} is a file, not a folder")
    bundle = read_bundle_record(bundle_path)
    kind = bundle_kind(bundle.record)
    task = task_of(bundle.record, bundle.config)
    # Before the seed and the dataset: a K-fold that cannot be re-run on its
    # own folds is refused whatever else is asked.
    fold_split = kfold_split(bundle.record["group"]) if kind == KFOLD else None
    if kind == SWEEP and bundle.config.get("block") in CLASSIFICATION_SWEEP_BLOCKS:
        check_classification_sweep(bundle.config, bundle.record["group"])
    chosen, child = pick_seed(kind, bundle.record, bundle.config, seed)
    base = str(bundle.config.get("name") or bundle.record.get("experiment") or "run")
    trained = bundle.config
    if kind == SWEEP:
        assert child is not None  # pick_seed returns the winner or raises
        trained = sweep_trial_config(bundle.config, child)
        # The name the sweep gave the trial (``core.trial_name``), plus the suffix.
        name = trial_name(base, sweep_trial_overrides(bundle.config, child))
    else:
        # A K-fold's folds are named ``<name>_repro_fold<i>`` by its runner.
        name = base if kind in ("single", KFOLD) else f"{base}_s{chosen}"
    if data is None and _is_public(bundle.record):
        # A folder here with the recorded final name is not the recorded dataset.
        raise ReproduceError(
            "a public bundle records only the dataset's final name, not where "
            "it is; pass --data DATASET_DIR"
        )
    data_section = dataset_section(trained, task, data)
    if fold_split is not None and trained.get("block") == CLASSIFICATION_KFOLD_BLOCK:
        check_classification_kfold(trained, fold_split, data_section)
    config = reproduction_config(
        trained,
        name=f"{name}{REPRO_SUFFIX}",
        seed=chosen,
        data=data_section,
        output=output,
    )
    variants: tuple[VariantPlan, ...] = ()
    if kind == COMPARISON:
        check_recorded_differences(bundle.record["group"])
        variants = _variant_plans(
            bundle, task, base=base, seed=chosen, data=data, output=output
        )
    fold_note = possible_fold(bundle.record) if kind == "single" else None
    if fold_note is not None:
        logger.warning("{}", fold_note)
    return ReproductionPlan(
        bundle=bundle.path,
        kind=kind,
        seed=chosen,
        task=task,
        record=bundle.record,
        child=child,
        config=config,
        recorded_is_this_seed=_recorded_is_this_seed(
            kind, bundle.record, trained, chosen, child
        ),
        variants=variants,
        fold_split=fold_split,
        possible_fold=fold_note,
    )


def _is_public(record: Mapping[str, Any]) -> bool:
    """Whether the record was written for a public bundle (ADR-174).

    Its paths are reduced to their final names, so they locate nothing here.
    """
    return record.get("run_dir") == "."


def _check_one_dataset(
    record: Mapping[str, Any], variants: Mapping[str, Mapping[str, Any]]
) -> None:
    """Refuse one ``--data`` for variants that were trained on different datasets.

    ``variants`` maps each label to its config with the overrides applied. In a
    public record two folders may share the final name that is left of them, so
    there an override of the dataset is enough.

    Raises:
        ReproduceError: the variants do not share one dataset.
    """
    datasets = {
        tuple(Path(str(section[f])) if section.get(f) else None for f in DATASET_FIELDS)
        for section in (_section(v, "data") for v in variants.values())
    }
    overridden = any(
        str(path) == "data" or str(path) in {f"data.{f}" for f in DATASET_FIELDS}
        for entry in record["group"]["variants"].values()
        for path in entry.get("overrides") or {}
    )
    if len(datasets) > 1 or (_is_public(record) and overridden):
        raise ReproduceError(
            "the comparison's variants were trained on different datasets, and "
            "one --data would train them all on the same one; only a bundle "
            "that is not public and whose recorded dataset paths exist on this "
            "machine can be reproduced, without --data"
        )


def _variant_plans(
    bundle: BundleRecord,
    task: str,
    *,
    base: str,
    seed: int,
    data: Path | None,
    output: Path | None,
) -> tuple[VariantPlan, ...]:
    """Each variant's config: the recorded one, its overrides, then the new run's.

    The run is named ``<name>_<variant>_s<seed>_repro``, the name the
    comparison gave that seed's run plus the suffix.

    Raises:
        ReproduceError: an override names a path the recorded config does not
            have, the variant records no overrides mapping, or ``data`` was
            given and the variants do not share one dataset.
    """
    group = bundle.record["group"]
    children = variant_children(group)
    configs: dict[str, dict[str, Any]] = {}
    for label, entry in group["variants"].items():
        overrides = entry.get("overrides") or {}
        if not isinstance(overrides, Mapping):
            raise ReproduceError(
                f"variant '{label}' records overrides that are not a mapping"
            )
        variant = copy.deepcopy(bundle.config)
        for path, value in overrides.items():
            try:
                _set_nested(variant, str(path), value)
            except ValueError as exc:
                raise ReproduceError(f"variant '{label}': {exc}") from exc
        configs[str(label)] = variant
    if data is not None:
        _check_one_dataset(bundle.record, configs)
    plans: list[VariantPlan] = []
    for label, variant in configs.items():
        config = reproduction_config(
            variant,
            name=f"{base}_{label}_s{seed}{REPRO_SUFFIX}",
            seed=seed,
            data=dataset_section(variant, task, data),
            output=output,
        )
        # pick_seed chose a seed every variant finished, so this child exists.
        child = next(
            c
            for c in children[label]
            if c.get("seed") == seed and c.get("status") == _SUCCESS
        )
        plans.append(VariantPlan(label=label, config=config, child=child))
    return tuple(plans)


def _recorded_is_this_seed(
    kind: Kind,
    record: Mapping[str, Any],
    config: Mapping[str, Any],
    seed: int,
    child: Mapping[str, Any] | None,
) -> bool:
    """Whether the bundle's recorded scores come from ``seed``'s finished run.

    ``config`` is the config that trained the record: a sweep's is the winning
    trial's, whose own seed may be an override.
    """
    if kind == "single" and record.get("stopped") is True:
        return False  # cut before its last epoch; the reproduction trains them all
    if kind in ("single", SWEEP, KFOLD):
        return _section(config, "training").get("seed") == seed
    if kind == COMPARISON:
        return True  # the seed was picked among those every variant finished
    return child is not None and child.get("status") == _SUCCESS


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def recorded_value(plan: ReproductionPlan, name: str, split: Split) -> float | None:
    """What the bundle recorded for metric ``name`` of the reproduced seed.

    A replicate group's and a sweep's children carry the runner's own metric
    names. A single run's run.json writes the test score as ``test_<name>``
    (the bare name for detection and custom tasks, ``core.run_groups``) and a
    validation score as ``val_<name>``, or the bare name in older records. None
    when the recorded scores belong to another seed or to an unfinished
    replicate.
    """
    if not plan.recorded_is_this_seed:
        return None
    if plan.kind in ("replicates", SWEEP):
        child = plan.child or {}
        if child.get("status") != _SUCCESS:
            return None
        return _finite((child.get("metrics") or {}).get(name))
    metrics: Mapping[str, Any] = plan.record.get("metrics") or {}
    if split == "test":
        bare = _writes_bare_names(plan.config, plan.record)
        return _finite(metrics.get(name if bare else f"test_{name}"))
    value = _finite(metrics.get(f"val_{name}"))
    return value if value is not None else _finite(metrics.get(name))


def recorded_intervals(record: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """The group's Student-t 95% interval per metric, where it has both ends."""
    aggregates = (record.get("group") or {}).get("aggregates") or {}
    intervals: dict[str, tuple[float, float]] = {}
    for name, agg in aggregates.items():
        if not isinstance(agg, Mapping):
            continue
        low, high = _finite(agg.get("ci95_low")), _finite(agg.get("ci95_high"))
        if low is not None and high is not None:
            intervals[str(name)] = (low, high)
    return intervals


def _in_domain(value: float, domain: tuple[float | None, float | None]) -> bool:
    floor, ceiling = domain
    return (floor is None or value >= floor) and (ceiling is None or value <= ceiling)


def prediction_intervals(
    record: Mapping[str, Any],
) -> dict[str, tuple[float, float]]:
    """The 95% prediction interval of one new seed per metric of the group.

    ``mean ± t(0.975, n-1) · std · sqrt(1 + 1/n)`` from the recorded ``n``,
    ``mean`` and ``std`` (sample, ddof=1, as ``aggregate_replicates`` writes
    it), clipped to the metric's domain (only when every observed value is inside it). A metric
    without ``n >= 2`` and a finite mean and std gets none.
    """
    return _prediction_intervals((record.get("group") or {}).get("aggregates") or {})


def _recorded_intervals(
    aggregates: Mapping[str, Any],
) -> dict[str, tuple[float, float]]:
    """``recorded_intervals`` over one aggregates mapping (a comparison's variant)."""
    return recorded_intervals({"group": {"aggregates": aggregates}})


def _prediction_intervals(
    aggregates: Mapping[str, Any],
) -> dict[str, tuple[float, float]]:
    """``prediction_intervals`` over one aggregates mapping."""
    intervals: dict[str, tuple[float, float]] = {}
    for name, agg in aggregates.items():
        if not isinstance(agg, Mapping):
            continue
        n = agg.get("n")
        mean, std = _finite(agg.get("mean")), _finite(agg.get("std"))
        if not isinstance(n, int) or isinstance(n, bool) or n < 2:
            continue
        if mean is None or std is None:
            continue
        half = _t_critical_95(n - 1) * std * math.sqrt(1 + 1 / n)
        low, high = mean - half, mean + half
        domain = metric_domain(str(name))
        observed = [mean] + [
            v
            for v in (_finite(agg.get("min")), _finite(agg.get("max")))
            if v is not None
        ]
        # The name only guesses the scale: clip only when every observed value
        # sits inside the guessed domain, else (accuracy in 0-100) the cut
        # would invert the interval or leave out the values it summarises.
        if all(_in_domain(v, domain) for v in observed):
            low, high, _ = _clip_to_domain(low, high, domain)
        intervals[str(name)] = (min(low, high), max(low, high))
    return intervals


def compare_metrics(
    names: list[str],
    recorded: Mapping[str, float | None],
    reproduced: Mapping[str, float | None],
    intervals: Mapping[str, tuple[float, float]],
    predictions: Mapping[str, tuple[float, float]],
) -> list[dict[str, Any]]:
    """One row per metric: both values, their difference and the interval check.

    ``ci95`` (the recorded interval of the mean) is reported for context;
    ``inside`` is judged against ``pi95``, the prediction interval of one seed.
    A metric the reproduction reported as None (a NaN or infinite score) with
    a ``pi95`` is outside it; one it did not report at all is not judged.
    """
    rows: list[dict[str, Any]] = []
    for name in names:
        old, new = recorded.get(name), reproduced.get(name)
        interval, prediction = intervals.get(name), predictions.get(name)
        inside: bool | None = None
        if prediction is not None and name in reproduced:
            inside = new is not None and prediction[0] <= new <= prediction[1]
        rows.append(
            {
                "name": name,
                "recorded": old,
                "reproduced": new,
                "delta": None if old is None or new is None else new - old,
                "ci95": list(interval) if interval is not None else None,
                "pi95": list(prediction) if prediction is not None else None,
                "inside": inside,
            }
        )
    return rows


def overall_verdict(rows: list[dict[str, Any]]) -> Verdict:
    """Outside if any metric left its pi95, inside if any was checked, else none."""
    checked = [row["inside"] for row in rows if row["inside"] is not None]
    if not checked:
        return "no_interval"
    return "inside_interval" if all(checked) else "outside_interval"


def paired_differences(
    a: list[dict[str, Any]], b: list[dict[str, Any]], metric: str
) -> dict[int, float]:
    """``seed -> x_A(seed) - x_B(seed)`` over the seeds both variants finished.

    ``a`` and ``b`` are two variants' recorded children. A seed whose metric
    is missing or not finite on either side is not a pair, as in the
    comparison's own tests (``significance.paired_comparison``).
    """

    def values(children: list[dict[str, Any]]) -> dict[int, float]:
        out: dict[int, float] = {}
        for child in children:
            if child.get("status") != _SUCCESS or not _is_seed(child.get("seed")):
                continue
            value = _finite((child.get("metrics") or {}).get(metric))
            if value is not None:
                out[int(child["seed"])] = value
        return out

    x_a, x_b = values(a), values(b)
    return {seed: x_a[seed] - x_b[seed] for seed in sorted(set(x_a) & set(x_b))}


def _mean_and_std(values: list[float]) -> tuple[float | None, float | None]:
    """Mean and sample std (ddof=1) when finite; the std needs two values.

    ``statistics`` sums exactly, so equal values give their own value as the
    mean and a std of exactly 0. A difference that overflowed to infinity
    leaves both undefined.
    """
    if not all(math.isfinite(v) for v in values):
        return None, None
    mean = _finite(statistics.mean(values)) if values else None
    try:
        std = _finite(statistics.stdev(values)) if len(values) >= 2 else None
    except OverflowError:  # a spread too large for a float
        std = None
    return mean, std


def paired_prediction_interval(
    differences: list[float], family_size: int
) -> PairedInterval | None:
    """The prediction interval of one new paired difference, Bonferroni over pairs.

    ``d̄ ± t(1 - 0.025/m, n-1) · s_d · sqrt(1 + 1/n)``, ``s_d`` the sample
    standard deviation (ddof=1). With ``m = 1`` the quantile is ADR-210's
    ``t(0.975, n-1)``. Not clipped to any domain: a difference of two [0, 1]
    scores lives in [-1, 1], and the name-based guess of ``metric_domain`` is
    about the scores, not their difference. None below two differences or
    when the mean or the deviation is not finite; with every difference equal
    (``s_d = 0``) the interval is the point ``d̄``, as a replicate group's
    with ``std = 0``.
    """
    n = len(differences)
    if n < 2 or family_size < 1:
        return None
    mean, std = _mean_and_std(differences)
    if mean is None or std is None:
        return None
    level = 1 - 0.025 / family_size
    quantile = float(stats.t.ppf(level, n - 1))
    half = quantile * std * math.sqrt(1 + 1 / n)
    if not math.isfinite(mean - half) or not math.isfinite(mean + half):
        return None  # an unbounded interval would pass anything
    return PairedInterval(
        n=n,
        mean=mean,
        std=std,
        family_size=family_size,
        quantile_level=level,
        t_quantile=quantile,
        low=mean - half,
        high=mean + half,
    )


def check_recorded_differences(group: Mapping[str, Any]) -> None:
    """Refuse a comparison whose recorded ``mean_difference`` its children contradict.

    Each recorded comparison says ``mean_difference = mean(x_A - x_B)`` over
    ``n_pairs`` seeds, with A its ``label_a``. The verdict is built from the
    children, so a record that disagrees with them would be judged with
    numbers it does not state; it is refused instead.

    Raises:
        ReproduceError: a comparison names a variant the group does not record,
            or its ``mean_difference`` or ``n_pairs`` does not match the
            children's.
    """
    children = variant_children(group)
    for entry in group.get("comparisons") or []:
        if not isinstance(entry, Mapping):
            continue
        recorded = _finite(entry.get("mean_difference"))
        if recorded is None:
            continue
        a, b = str(entry.get("label_a")), str(entry.get("label_b"))
        metric = str(entry.get("metric") or group.get("metric"))
        if a not in children or b not in children:
            raise ReproduceError(
                f"the bundle is inconsistent: its comparison of '{a}' and '{b}' "
                "names a variant the group does not record"
            )
        diffs = list(paired_differences(children[a], children[b], metric).values())
        rebuilt, _ = _mean_and_std(diffs)
        n_pairs = entry.get("n_pairs")
        if (
            rebuilt is None
            or not math.isclose(
                rebuilt, recorded, rel_tol=_DIFFERENCE_RTOL, abs_tol=_DIFFERENCE_ATOL
            )
            or (_is_seed(n_pairs) and n_pairs != len(diffs))
        ):
            raise ReproduceError(
                f"the bundle is inconsistent: the recorded mean difference of "
                f"'{metric}' between '{a}' and '{b}' is {recorded} over "
                f"{n_pairs} pairs, but its variants' seeds give {rebuilt} over "
                f"{len(diffs)}"
            )


def _difference(
    a: Mapping[str, float | None], b: Mapping[str, float | None], name: str
) -> tuple[bool, float | None]:
    """Whether both runs reported ``name``, and ``x_A' - x_B'`` when both are finite."""
    if name not in a or name not in b:
        return False, None
    x_a, x_b = a[name], b[name]
    if x_a is None or x_b is None:
        return True, None
    return True, _finite(x_a - x_b)


def _direction(group: Mapping[str, Any], name: str) -> str:
    """Whether ``name`` is better high or low: the group's word for its metric."""
    recorded = group.get("metric_direction")
    if name == group.get("metric") and recorded in ("higher", "lower"):
        return str(recorded)
    return infer_direction(name)


def compare_pairs(
    group: Mapping[str, Any],
    seed: int,
    names: list[str],
    reproduced: Mapping[str, Mapping[str, float | None]],
) -> list[dict[str, Any]]:
    """One row per pair of variants and metric: the paired-difference check.

    Pairs are taken in the group's variant order, the difference is always
    ``A - B`` with A the earlier variant, as the comparison records it, and
    the metric's direction is reported, never used to flip the sign: the
    interval is two-sided. ``recorded`` is the difference of the reproduced
    seed in the record; ``inside`` is judged as ``compare_metrics`` does: a
    difference the runs reported as None (a NaN on either side) with an
    interval is outside, one they did not report at all is not judged.
    """
    children = variant_children(group)
    pairs = list(itertools.combinations(children, 2))
    family = len(pairs)
    rows: list[dict[str, Any]] = []
    for a, b in pairs:
        for name in names:
            diffs = paired_differences(children[a], children[b], name)
            interval = paired_prediction_interval(list(diffs.values()), family)
            reported, new = _difference(
                reproduced.get(a, {}), reproduced.get(b, {}), name
            )
            old = diffs.get(seed)
            inside: bool | None = None
            if interval is not None and reported:
                inside = new is not None and interval.low <= new <= interval.high
            mean, std = _mean_and_std(list(diffs.values()))
            rows.append(
                {
                    "variant_a": a,
                    "variant_b": b,
                    "name": name,
                    "direction": _direction(group, name),
                    "n_pairs": len(diffs),
                    "mean_difference": mean,
                    "std_difference": std,
                    "recorded": old,
                    "reproduced": new,
                    "delta": None if old is None or new is None else new - old,
                    "pi95": [interval.low, interval.high] if interval else None,
                    "family_size": family,
                    "quantile_level": 1 - 0.025 / family,
                    "t_quantile": interval.t_quantile if interval else None,
                    "inside": inside,
                }
            )
    return rows


def _fold_ratio(child: Mapping[str, Any]) -> float | None:
    """One fold's ``n_te/n_tr``, or None when its sizes are not recorded."""
    train, val = child.get("train_size"), child.get("val_size")
    if not _is_seed(train) or not _is_seed(val) or train < 1 or val < 1:
        return None
    return val / train


def recorded_test_train_ratio(
    name: str, n: int, children: Sequence[Mapping[str, Any]]
) -> float | None:
    """The mean ``n_te/n_tr`` of the folds the recorded mean of ``name`` is over.

    Those are the finished folds with a finite value of ``name``, as the
    aggregate counts them (``blocks._cv_common.aggregate_folds``). The mean of
    the ratios is the mean of the corrected variances each fold's own sizes
    would give (ADR-287); over a whole partition it is ``1/(K-1)`` when the
    folds are equal and larger when they are not. None when one of those folds
    does not record its sizes, or when they are not the ``n`` of the aggregate.
    """
    ratios = [
        _fold_ratio(child)
        for child in children
        if child.get("status") == _SUCCESS
        and _finite((child.get("metrics") or {}).get(name)) is not None
    ]
    known = [ratio for ratio in ratios if ratio is not None]
    if not known or len(known) != len(ratios) or len(known) != n:
        return None
    return statistics.fmean(known)


def kfold_mean_interval(
    name: str,
    aggregate: Mapping[str, Any],
    n_folds: int,
    children: Sequence[Mapping[str, Any]] = (),
) -> KFoldInterval | None:
    """The interval a re-run K-fold's mean of ``name`` is judged by (ADR-268).

    ``mean ± t(0.975, n-1) · std · sqrt(2 · (1/n + n_te/n_tr))`` from the
    recorded aggregate (``n`` folds with a finite value, their ``mean`` and
    sample ``std``). ``n_te/n_tr`` comes from the sizes the recorded
    ``children`` hold (``recorded_test_train_ratio``); without them it is
    ``1/(K-1)`` for ``K = n_folds``, the ratio of folds of equal size.
    The bracket is the Nadeau-Bengio corrected variance of a K-fold mean; the
    factor 2 covers the difference of two such means and is this project's
    inference. With equal folds the half-width is 2.63 std for K = 5 and 1.47
    std for K = 10.
    Clipped to the metric's domain as ADR-210's interval is, when the mean
    lies inside it. None below two folds or without a finite mean and std.
    """
    n = aggregate.get("n")
    mean, std = _finite(aggregate.get("mean")), _finite(aggregate.get("std"))
    if not _is_seed(n) or n < 2 or n_folds < 2 or mean is None or std is None:
        return None
    quantile = _t_critical_95(n - 1)
    ratio = recorded_test_train_ratio(name, n, children)
    source = FOLD_SIZES_RATIO
    if ratio is None:
        ratio, source = 1 / (n_folds - 1), APPROXIMATED_RATIO
    factor = quantile * math.sqrt(2 * (1 / n + ratio))
    low, high = mean - factor * std, mean + factor * std
    domain = metric_domain(name)
    if _in_domain(mean, domain):
        low, high, _ = _clip_to_domain(low, high, domain)
    return KFoldInterval(
        n=n,
        n_folds=n_folds,
        mean=mean,
        std=std,
        t_quantile=quantile,
        test_train_ratio=ratio,
        ratio_source=source,
        half_width_factor=factor,
        low=min(low, high),
        high=max(low, high),
    )


def compare_kfold_means(
    names: list[str],
    recorded: Mapping[str, Any],
    reproduced: Mapping[str, Any],
    n_folds: int,
    children: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """One row per metric: the recorded and the re-run K-fold's means, and the check.

    ``recorded`` and ``reproduced`` are two K-folds' aggregates (metric ->
    ``mean``, ``std``, ``n``), the first from the record's group and the
    second from the new K-fold's report, computed by the same code.
    ``children`` are the record's folds, whose sizes give the interval's
    ``n_te/n_tr``; ``test_train_ratio_source`` says whether they did. A metric
    the new K-fold reported with no finite fold (``mean`` None), where there is
    an interval, is outside; one it did not report at all is not judged.
    """
    rows: list[dict[str, Any]] = []
    for name in names:
        old_agg = recorded.get(name)
        old_agg = old_agg if isinstance(old_agg, Mapping) else {}
        new_agg = reproduced.get(name)
        reported = isinstance(new_agg, Mapping)
        new_stats: Mapping[str, Any] = new_agg if isinstance(new_agg, Mapping) else {}
        old, new = _finite(old_agg.get("mean")), _finite(new_stats.get("mean"))
        interval = kfold_mean_interval(name, old_agg, n_folds, children)
        inside: bool | None = None
        if interval is not None and reported:
            inside = new is not None and interval.low <= new <= interval.high
        rows.append(
            {
                "name": name,
                "recorded": old,
                "reproduced": new,
                "delta": None if old is None or new is None else new - old,
                "std": _finite(old_agg.get("std")),
                "n": old_agg.get("n"),
                "reproduced_std": _finite(new_stats.get("std")),
                "reproduced_n": new_stats.get("n"),
                "pi95": [interval.low, interval.high] if interval else None,
                "t_quantile": interval.t_quantile if interval else None,
                "test_train_ratio": interval.test_train_ratio if interval else None,
                "test_train_ratio_source": interval.ratio_source if interval else None,
                "half_width_factor": interval.half_width_factor if interval else None,
                "inside": inside,
            }
        )
    return rows


def environment_diff(
    recorded: Mapping[str, Any], current: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Recorded against current library versions and device, from two run.json.

    ``same`` is None when either side did not record the value.
    """
    old_env: Mapping[str, Any] = recorded.get("environment") or {}
    new_env: Mapping[str, Any] = current.get("environment") or {}
    pairs = {key: (old_env.get(key), new_env.get(key)) for key in ENVIRONMENT_KEYS}
    pairs["device"] = (recorded.get("device_used"), current.get("device_used"))
    return {
        key: {
            "recorded": old,
            "current": new,
            "same": None if old is None or new is None else old == new,
        }
        for key, (old, new) in pairs.items()
    }


def _current_record(run_dir: Path | None) -> dict[str, Any]:
    """The new run's run.json, or this process's environment when it has none."""
    if run_dir is not None:
        try:
            return read_run_record(run_dir)[1]
        except (OSError, ValueError):
            pass
    return {"environment": capture_environment()}


def _warn_own_model(config: Mapping[str, Any]) -> None:
    """Say on the log that a ``model.custom_model`` is built from local code."""
    name = _section(config, "model").get("custom_model")
    if isinstance(name, str) and name:
        logger.warning(
            "The config names the custom model '{}': it is built from "
            "user_models/ on this machine. The bundle does not carry that code; "
            "its hash is compared with the record's when the training ends.",
            name,
        )


def user_code_report(
    record: Mapping[str, Any], current: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The record's ``user_code`` against the new runs', logged; information only."""
    report = compare_user_code(
        record.get(USER_CODE_KEY), [run.get(USER_CODE_KEY) for run in current]
    )
    log_user_code(report)
    return report


def _one_childs_dataset(record: Mapping[str, Any]) -> str | None:
    """Why the group's dataset fingerprint answers for its first child alone.

    A group takes the fingerprint of its first readable child; None when every
    child read that same folder.
    """
    group = record.get("group")
    if not isinstance(group, Mapping):
        return None
    kind = group.get("kind")
    if kind == COMPARISON:
        return (
            "a comparison records the dataset fingerprint of its first run only, "
            "and its variants may read different datasets"
        )
    config = record.get("config") or {}
    if kind == KFOLD and config.get("task") == "detection":
        return (
            "each fold of a detection K-fold trains on a tree of its own, and the "
            "record holds the fingerprint of the first one"
        )
    overridden = any(
        str(path) == "data" or str(path) in {f"data.{f}" for f in DATASET_FIELDS}
        for child in group.get("children") or []
        if isinstance(child, Mapping) and isinstance(child.get("overrides"), Mapping)
        for path in child["overrides"]
    )
    if kind == SWEEP and overridden:
        return (
            "a trial of this sweep chose its own dataset, and the record holds "
            "the fingerprint of the first trial's"
        )
    return None


def dataset_report(
    record: Mapping[str, Any], current: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The record's dataset fingerprint against the new runs'; information only."""
    report = compare_dataset(
        record, current, not_comparable=_one_childs_dataset(record)
    )
    log_dataset(report)
    return report


def run_reproduction(
    plan: ReproductionPlan,
    runner_for: Callable[[str], TaskRunner],
    kfold_for: KFoldRunner | None = None,
) -> dict[str, Any]:
    """Train the planned seed and return the comparison report.

    The compared metrics are the runner's final ones (test split), or its
    validation ones when the task has no test split, plus every metric the
    group's aggregates name. ``runner_for`` is the dispatcher of ``visionforge
    run`` plus the researcher's tasks (``cli_strategies.reproduce_runner_for``);
    ``kfold_for`` re-runs a K-fold (``cli_strategies.reproduce_kfold``) and is
    needed only for one.

    Raises:
        ValueError: the config does not validate for its task (nothing trained),
            or a replicate group's test scores cannot judge a run that had no
            test split (``ReproduceError``).
        RuntimeError: the training failed.
    """
    if plan.kind == COMPARISON:
        return _run_comparison(plan, runner_for)
    if plan.kind == SWEEP:
        return _run_sweep_winner(plan, runner_for)
    if plan.kind == KFOLD:
        if kfold_for is None:
            raise ReproduceError("reproducing a K-fold needs a K-fold runner")
        return _run_kfold(plan, kfold_for)
    runner = runner_for(plan.task)
    cfg = runner.config_type.model_validate(plan.config)
    _warn_own_model(plan.config)
    result = _train(runner, cfg)
    reproduced: dict[str, float | None] = {
        k: _finite(v) for k, v in runner.metrics(result).items()
    }
    split: Split = "test"
    aggregates = (plan.record.get("group") or {}).get("aggregates") or {}
    if not reproduced:
        if plan.kind == "replicates" and aggregates:
            raise ReproduceError(
                "the reproduced run has no test split, but the group recorded "
                "test scores; pass --data with the dataset's test split"
            )
        reproduced = {k: _finite(v) for k, v in result.selection_metrics.items()}
        split = "validation"
    if not plan.recorded_is_this_seed:
        logger.warning(
            "The bundle records no finished run of seed {}: no recorded value "
            "or delta is reported",
            plan.seed,
        )
    intervals = recorded_intervals(plan.record)
    names = list(dict.fromkeys([*reproduced, *map(str, aggregates)]))
    recorded = {name: recorded_value(plan, name, split) for name in names}
    rows = compare_metrics(
        names, recorded, reproduced, intervals, prediction_intervals(plan.record)
    )
    current = _current_record(result.run_dir)
    return {
        "bundle": str(plan.bundle),
        "kind": plan.kind,
        "seed": plan.seed,
        "run_dir": str(result.run_dir) if result.run_dir is not None else None,
        "environment_diff": environment_diff(plan.record, current),
        "user_code": user_code_report(plan.record, [current]),
        "dataset": dataset_report(plan.record, [current]),
        **({} if plan.possible_fold is None else {"possible_fold": plan.possible_fold}),
        "metrics": rows,
        "verdict": overall_verdict(rows),
    }


def _train(runner: TaskRunner, cfg: Any) -> RunResult:
    result: RunResult = runner.run(cfg)
    if result.status != _SUCCESS:
        raise RuntimeError(f"the reproduction training failed: {result.error}")
    return result


def _run_comparison(
    plan: ReproductionPlan, runner_for: Callable[[str], TaskRunner]
) -> dict[str, Any]:
    """Train every variant on the plan's seed and judge the paired differences.

    Every variant's config is validated before the first one trains. The
    command's verdict is the pairs' (outside when any pair's difference left
    its interval); each variant's own check against its aggregates, as a
    replicate seed is judged (ADR-210), is reported beside it and does not
    change the verdict (ADR-260).

    Raises:
        ValueError: a variant's config does not validate (nothing trained), or
            a variant's run had no test split while the group recorded test
            scores (``ReproduceError``).
        RuntimeError: a training failed.
    """
    runner = runner_for(plan.task)
    configs = [runner.config_type.model_validate(v.config) for v in plan.variants]
    group: Mapping[str, Any] = plan.record["group"]
    reproduced: dict[str, dict[str, float | None]] = {}
    variants: dict[str, dict[str, Any]] = {}
    run_dirs: list[Path | None] = []
    for variant, cfg in zip(plan.variants, configs, strict=True):
        _warn_own_model(variant.config)
        logger.info("Reproduction: variant '{}', seed {}", variant.label, plan.seed)
        result = _train(runner, cfg)
        aggregates = group["variants"][variant.label].get("aggregates") or {}
        metrics = {k: _finite(v) for k, v in runner.metrics(result).items()}
        if not metrics:
            if aggregates:
                raise ReproduceError(
                    f"the reproduced run of variant '{variant.label}' has no test "
                    "split, but the comparison recorded test scores; pass --data "
                    "with the dataset's test split"
                )
            metrics = {k: _finite(v) for k, v in result.selection_metrics.items()}
        reproduced[variant.label] = metrics
        run_dirs.append(result.run_dir)
        names = list(dict.fromkeys([*metrics, *map(str, aggregates)]))
        recorded_metrics = variant.child.get("metrics") or {}
        rows = compare_metrics(
            names,
            {name: _finite(recorded_metrics.get(name)) for name in names},
            metrics,
            _recorded_intervals(aggregates),
            _prediction_intervals(aggregates),
        )
        variants[variant.label] = {
            "run_dir": str(result.run_dir) if result.run_dir is not None else None,
            "metrics": rows,
            "verdict": overall_verdict(rows),
        }
    names = list(
        dict.fromkeys(name for metrics in reproduced.values() for name in metrics)
    )
    for entry in group["variants"].values():
        names.extend(
            n for n in map(str, entry.get("aggregates") or {}) if n not in names
        )
    pairs = compare_pairs(group, plan.seed, names, reproduced)
    current = [_current_record(run_dir) for run_dir in run_dirs]
    return {
        "bundle": str(plan.bundle),
        "kind": plan.kind,
        "seed": plan.seed,
        "environment_diff": environment_diff(plan.record, current[0]),
        "user_code": user_code_report(plan.record, current),
        "dataset": dataset_report(plan.record, current),
        "question": PAIRED_QUESTION,
        "not_guaranteed": PAIRED_LIMIT,
        "pairs": pairs,
        "variants": variants,
        "verdict": overall_verdict(pairs),
    }


def _run_sweep_winner(
    plan: ReproductionPlan, runner_for: Callable[[str], TaskRunner]
) -> dict[str, Any]:
    """Train a sweep's winner and report each ranked metric's delta, with no verdict.

    A sweep's trials were ranked by their validation metrics (ADR-131), so the
    new run's validation metrics are compared; a single-seed model comparison
    (``mode: models``, ADR-262) ranked by the final ones, so those are. The
    new run's final metrics are reported beside the rows either way: the
    group keeps no test value of a sweep's trials to compare them with.

    A classification grid or random search ranked by ``best_val_loss`` and
    recorded each trial's test accuracy and F1 too, so its rows are those
    three numbers of the new run, under the names the search recorded them
    (ADR-273).

    Raises:
        ValueError: the config does not validate for its task (nothing
            trained), or a model comparison's run had no test split while the
            record holds test scores (``ReproduceError``).
        RuntimeError: the training failed.
    """
    runner = runner_for(plan.task)
    cfg = runner.config_type.model_validate(plan.config)
    _warn_own_model(plan.config)
    result = _train(runner, cfg)
    group: Mapping[str, Any] = plan.record["group"]
    winner = plan.child or {}
    recorded_metrics: Mapping[str, Any] = winner.get("metrics") or {}
    evaluation = {k: _finite(v) for k, v in runner.metrics(result).items()}
    current = _current_record(result.run_dir)
    split: Split = "validation"
    reproduced = {k: _finite(v) for k, v in result.selection_metrics.items()}
    if group.get("mode") == MODELS_MODE:
        split = "test"
        reproduced = evaluation
        if not reproduced and recorded_metrics:
            raise ReproduceError(
                "the reproduced run has no test split, but the model comparison "
                "ranked its trials by test scores; pass --data with the "
                "dataset's test split"
            )
    elif plan.task in _CLASSIFICATION_TASKS:
        reproduced = _classification_trial_metrics(evaluation, current)
    if not plan.recorded_is_this_seed:
        logger.warning(
            "Seed {} is not the winner's recorded seed: no recorded value or "
            "delta is reported",
            plan.seed,
        )
    names = list(dict.fromkeys([*reproduced, *map(str, recorded_metrics)]))
    recorded = {name: recorded_value(plan, name, split) for name in names}
    rows = compare_metrics(names, recorded, reproduced, {}, {})
    return {
        "bundle": str(plan.bundle),
        "kind": plan.kind,
        "seed": plan.seed,
        "run_dir": str(result.run_dir) if result.run_dir is not None else None,
        "environment_diff": environment_diff(plan.record, current),
        "user_code": user_code_report(plan.record, [current]),
        "dataset": dataset_report(plan.record, [current]),
        "mode": group.get("mode"),
        "ranked_by": group.get("metric"),
        "metric_direction": group.get("metric_direction"),
        "trial_index": winner.get("trial_index"),
        "overrides": winner.get("overrides") or {},
        "split": split,
        "metrics": rows,
        "evaluation_metrics": evaluation,
        "question": SWEEP_QUESTION,
        "no_verdict": SWEEP_NO_VERDICT,
        "not_guaranteed": SWEEP_LIMIT,
        # Never judged: the delta is reported as it is (ADR-267).
        "verdict": "no_interval",
    }


def _classification_trial_metrics(
    final: Mapping[str, float | None], record: Mapping[str, Any]
) -> dict[str, float | None]:
    """A new run's numbers under the names a classification search records a trial's.

    ``best_val_loss`` comes from the run's run.json, the test scores from its
    final metrics, as ``blocks._search_utils.run_trial`` takes them from the
    block's report.
    """
    metrics = record.get("metrics")
    loss = metrics.get(_BEST_VAL_LOSS) if isinstance(metrics, Mapping) else None
    reproduced: dict[str, float | None] = {_BEST_VAL_LOSS: _finite(loss)}
    for name, source in _CLASSIFICATION_TRIAL_TEST.items():
        if source in final:
            reproduced[name] = final[source]
    return reproduced


def _fold_rows(
    plan: ReproductionPlan, folds: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Each new fold against the same fold of the record, for information.

    The recorded value is the fold's own only when the K-fold re-ran its
    recorded seed and that fold finished in the record; else it is None.
    """
    children = (plan.record.get("group") or {}).get("children") or []
    by_fold = {c.get("fold"): c for c in children if isinstance(c, Mapping)}
    rows: list[dict[str, Any]] = []
    for fold in folds:
        child = by_fold.get(fold.get("fold")) or {}
        recorded_metrics: Mapping[str, Any] = child.get("metrics") or {}
        same = plan.recorded_is_this_seed and child.get("status") == _SUCCESS
        new = {k: _finite(v) for k, v in (fold.get("metrics") or {}).items()}
        names = list(dict.fromkeys([*new, *map(str, recorded_metrics)]))
        old = {n: _finite(recorded_metrics.get(n)) if same else None for n in names}
        rows.append(
            {
                "fold": fold.get("fold"),
                "status": fold.get("status"),
                "run_dir": fold.get("run_dir"),
                "metrics": compare_metrics(names, old, new, {}, {}),
            }
        )
    return rows


def _run_kfold(plan: ReproductionPlan, kfold_for: KFoldRunner) -> dict[str, Any]:
    """Re-run the whole K-fold on its recorded folds and judge each metric's mean.

    The command's verdict is the means' (ADR-268), marked provisional; each
    fold's own delta is reported beside it and judges nothing.

    Raises:
        ValueError: the task has no K-fold here, or the recorded options or
            config do not validate (nothing trained).
        RuntimeError: every fold failed.
    """
    split = dict(plan.fold_split or {})
    group: Mapping[str, Any] = plan.record["group"]
    n_folds = int(split["n_folds"])
    finished = group.get("n_finished")
    if _is_seed(finished) and finished < n_folds:
        logger.warning(
            "The record's means are over {} of its {} folds; the new ones are "
            "over the folds this K-fold finishes",
            finished,
            n_folds,
        )
    if not plan.recorded_is_this_seed:
        logger.warning(
            "Seed {} is not the K-fold's recorded seed: each fold's recorded "
            "value and delta are not reported; the means are still judged",
            plan.seed,
        )
    _warn_own_model(plan.config)
    report = kfold_for(plan.task, plan.config, split)
    recorded: Mapping[str, Any] = group.get("aggregates") or {}
    reproduced: Mapping[str, Any] = report.get("aggregate") or {}
    names = list(dict.fromkeys([*map(str, recorded), *map(str, reproduced)]))
    children = [c for c in group.get("children") or [] if isinstance(c, Mapping)]
    rows = compare_kfold_means(names, recorded, reproduced, n_folds, children)
    folds: list[Mapping[str, Any]] = [
        f for f in report.get("fold_results") or [] if isinstance(f, Mapping)
    ]
    run_dirs = [Path(str(f["run_dir"])) for f in folds if f.get("run_dir")]
    current = [_current_record(d) for d in run_dirs] or [_current_record(None)]
    return {
        "bundle": str(plan.bundle),
        "kind": plan.kind,
        "seed": plan.seed,
        **split,
        "report_dir": report.get("report_dir"),
        "environment_diff": environment_diff(plan.record, current[0]),
        "user_code": user_code_report(plan.record, current),
        "dataset": dataset_report(plan.record, current),
        "metrics": rows,
        "folds": _fold_rows(plan, folds),
        "question": KFOLD_QUESTION,
        "not_guaranteed": KFOLD_LIMIT,
        "provisional": True,
        "provisional_reason": KFOLD_PROVISIONAL,
        "verdict": overall_verdict(rows),
    }


def exit_code(verdict: str) -> int:
    """1 when a metric left its 95% prediction interval, else 0."""
    return 1 if verdict == "outside_interval" else 0


__all__ = [
    "APPROXIMATED_RATIO",
    "CLASSIFICATION_KFOLD_BLOCK",
    "CLASSIFICATION_SWEEP_BLOCKS",
    "COMPARISON",
    "FOLD_SIZES_RATIO",
    "KFOLD",
    "KFOLD_FIELDS",
    "KFOLD_LIMIT",
    "KFOLD_PROVISIONAL",
    "KFOLD_QUESTION",
    "MODELS_MODE",
    "PAIRED_LIMIT",
    "PAIRED_QUESTION",
    "SWEEP",
    "SWEEP_LIMIT",
    "SWEEP_NO_VERDICT",
    "SWEEP_QUESTION",
    "BundleRecord",
    "KFoldInterval",
    "KFoldRunner",
    "PairedInterval",
    "ReproduceError",
    "ReproductionPlan",
    "VariantPlan",
    "bundle_kind",
    "check_classification_kfold",
    "check_classification_sweep",
    "check_recorded_differences",
    "compare_kfold_means",
    "compare_metrics",
    "compare_pairs",
    "dataset_report",
    "dataset_section",
    "environment_diff",
    "exit_code",
    "kfold_mean_interval",
    "kfold_split",
    "overall_verdict",
    "paired_differences",
    "paired_prediction_interval",
    "pick_seed",
    "plan_reproduction",
    "possible_fold",
    "prediction_intervals",
    "read_bundle_record",
    "recorded_intervals",
    "recorded_test_train_ratio",
    "recorded_value",
    "reproduction_config",
    "run_reproduction",
    "sweep_trial_config",
    "sweep_trial_overrides",
    "sweep_winner",
    "task_of",
    "variant_children",
]
