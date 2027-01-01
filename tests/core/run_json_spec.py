"""The ``run.json`` inventory the contract tests hold the code to.

One place says what a record carries today: each top-level field of a run
record, the fields of a group's ``group`` section and the metric and history
names a reader depends on. ``test_run_json_contract.py`` checks it against the
records the writers produce, and ``docs/dev/DOMAIN.md`` repeats it as a table
that a test keeps in step with this file.

``SINCE`` holds, for each field, the first release tag whose source holds the
line that writes it (found with ``git grep`` over the tags, see DOMAIN.md); a
field no tag holds yet is ``unreleased`` and one the history cannot date is
``undetermined``. It is a statement about the writer, not about every task.
"""

from __future__ import annotations

from dataclasses import dataclass

BUILTIN = ("classification", "regression", "segmentation", "anomaly", "detection")
RUN_LABELS = (*BUILTIN, "custom", "custom_model")
GROUP_KINDS = ("replicates", "kfold", "replicated_comparison", "sweep")
UNRELEASED = "unreleased (after v0.23.0)"
UNDETERMINED = "undetermined"


@dataclass(frozen=True)
class Field:
    """One top-level field of a run record."""

    types: tuple[type, ...]
    in_runs: tuple[str, ...]
    """Corpus labels whose single-run record always carries it; empty = optional."""
    in_groups: bool
    """Whether the group record (``block`` + ``group`` present) carries it."""
    writer: str
    since: str


def _f(
    types: type | tuple[type, ...],
    runs: tuple[str, ...],
    writer: str,
    since: str,
    *,
    group: bool = False,
) -> Field:
    kinds = types if isinstance(types, tuple) else (types,)
    return Field(kinds, runs, group, writer, since)


_HEADER = "`core/training_loop.run_json_header`"
_TASKS = "the task trainer"

# Every field a single run or a group record can hold at the top level.
FIELDS: dict[str, Field] = {
    # ADR-275: the version of this contract; a record without it is version 1.
    "record_version": _f(
        int,
        RUN_LABELS,
        f"`core/run_record_version.version_header`, through {_HEADER}, "
        "`tasks/engine` and `core/run_groups`",
        UNRELEASED,
        group=True,
    ),
    "id": _f(str, RUN_LABELS, f"{_HEADER}; `tasks/engine`", "v0.1.0", group=True),
    "experiment": _f(
        str, RUN_LABELS, f"{_HEADER}; `tasks/engine`", "v0.1.0", group=True
    ),
    "task": _f(str, ("custom",), "`tasks/engine` (`custom:<key>`)", "v0.1.0"),
    "task_label": _f(str, ("custom",), "`tasks/engine`", "v0.1.0"),
    "timestamp": _f(
        str, RUN_LABELS, f"{_HEADER}; `tasks/engine`", "v0.1.0", group=True
    ),
    "status": _f(
        str,
        RUN_LABELS,
        f"{_HEADER}; `completed`, or `failed` through `record_non_finite_failure`",
        "v0.1.0",
        group=True,
    ),
    "stopped": _f(
        bool, RUN_LABELS, f"{_HEADER}; `tasks/engine`", "v0.13.0", group=True
    ),
    "device_used": _f(
        str, RUN_LABELS, f"{_HEADER}; `tasks/engine`", "v0.1.0", group=True
    ),
    "environment": _f(
        dict,
        RUN_LABELS,
        "`utils/environment.capture_environment`",
        "v0.1.0",
        group=True,
    ),
    "runtime": _f(dict, (*BUILTIN, "custom_model"), _HEADER, "v0.18.0"),
    "dataset_fingerprint": _f(
        dict, RUN_LABELS, "`core/dataset_fingerprint`", "v0.1.0", group=True
    ),
    "user_code": _f(
        dict,
        (),
        "`core/user_code` (ADR-266): only a run that used a `user_tasks/` or `user_models/` file",
        UNRELEASED,
    ),
    "run_dir": _f(str, RUN_LABELS, f"{_HEADER}; `tasks/engine`", "v0.1.0", group=True),
    "class_names": _f(
        list, ("classification", "custom_model"), "`core/trainer`", "v0.8.0"
    ),
    "config": _f(
        dict, RUN_LABELS, "the task config, `model_dump`", "v0.1.0", group=True
    ),
    "metrics": _f(dict, RUN_LABELS, _TASKS, "v0.1.0", group=True),
    "metric_cis": _f(
        dict,
        (),
        "the task blocks, from per-sample test scores (absent on a tiny test split)",
        "v0.3.0",
    ),
    "history": _f(list, RUN_LABELS, _TASKS, "v0.1.0", group=True),
    "artifacts": _f(dict, RUN_LABELS, _TASKS, "v0.1.0", group=True),
    "tests": _f(
        list,
        RUN_LABELS,
        f"{_TASKS}; appended by `POST /api/runs/<id>/test` and "
        "`POST /api/runs/<id>/robustness`",
        "v0.1.0",
        group=True,
    ),
    "warnings": _f(list, RUN_LABELS, "`run_json_tail`; `tasks/engine`", "v0.9.0"),
    "block": _f(
        str, (), "`core/run_groups` (group record only)", "v0.13.0", group=True
    ),
    "group": _f(
        dict, (), "`core/run_groups` (group record only)", "v0.13.0", group=True
    ),
    "group_id": _f(
        str, (), "`core/run_groups`, on each child run of a group", "v0.13.0"
    ),
    # Only a fold carries these two: alone it is no whole training (ADR-268).
    "group_kind": _f(
        str, (), "`core/run_groups`, on each fold's run of a K-fold", UNRELEASED
    ),
    "fold": _f(
        int, (), "`core/run_groups`, on each fold's run of a K-fold", UNRELEASED
    ),
    "origin": _f(
        dict, (), "`core/experiment_bundle.import_experiment_bundle`", "v0.21.0"
    ),
    "error": _f(
        str, (), "`record_non_finite_failure`, next to `status: failed`", "v0.22.0"
    ),
    "transfer_learning": _f(
        dict, (), "`blocks/transfer_learning` (that block only)", "v0.1.0"
    ),
    "dataset_cleanup": _f(
        list, (), "`gui/api/upload_cleanup` (server mode, ADR-249)", UNRELEASED
    ),
}

# Fields a group record carries beyond the group-wide ones above, by kind.
GROUP_SECTION_COMMON = (
    "kind",
    "metric",
    "seeds",
    "stopped",
    "std_ddof",
    "report_path",
    "report_dir",
    "n_requested",
)
GROUP_SECTION: dict[str, tuple[str, ...]] = {
    "replicates": (
        *GROUP_SECTION_COMMON,
        "n_finished",
        "seeds_finished",
        "children",
        "aggregates",
        "metric_keys",
    ),
    "kfold": (
        *GROUP_SECTION_COMMON,
        "n_finished",
        "n_folds",
        "children",
        "aggregates",
        "select_on",
        "shuffle",
        "fold_seed",
        "metric_keys",
    ),
    "replicated_comparison": (
        *GROUP_SECTION_COMMON,
        "n_finished",
        "metric_direction",
        "alpha",
        "variants",
        "comparisons",
        "best_by_mean",
        "ranked_by_mean",
        "ranking_seeds",
        "significant_pairs",
        "skipped_variants",
        "not_run",
        "underpowered",
        "power_note",
        "non_finite_seeds",
    ),
    "sweep": (
        *GROUP_SECTION_COMMON,
        "n_finished",
        "mode",
        "metric_direction",
        "children",
        "best_index",
    ),
}
# The K-fold group fields ADR-268 added; `visionforge reproduce` exits 2 without them.
KFOLD_ADR_268 = ("select_on", "shuffle", "fold_seed")
# The samples each fold trained on and was scored on, on every K-fold child
# (ADR-287); without them `visionforge reproduce` approximates n_te/n_tr by 1/(K-1).
KFOLD_FOLD_SIZES = ("train_size", "val_size")
CHILD_COMMON = ("seed", "variant", "status", "run_id", "run_dir", "metrics", "error")
CHILD_EXTRA = {
    "replicates": (),
    "kfold": ("fold", *KFOLD_FOLD_SIZES),
    "sweep": ("trial_index", "overrides"),
}

# Names under `metrics` that a reader looks up for each task: the history list and
# the model card print them, `reproduce` compares them. Always written by that task.
METRICS_REQUIRED: dict[str, tuple[str, ...]] = {
    "classification": (
        "best_val_loss",
        "best_epoch",
        "total_epochs",
        "test_accuracy",
        "test_f1",
        "test_precision",
        "test_recall",
        "test_auc_roc",
    ),
    "regression": (
        "best_val_loss",
        "best_epoch",
        "total_epochs",
        "test_r2",
        "test_rmse",
        "test_mae",
        "test_mse",
    ),
    "segmentation": (
        "best_val_miou",
        "best_epoch",
        "total_epochs",
        "test_miou",
        "test_dice",
        "test_pixel_acc",
    ),
    "anomaly": (
        "best_auroc",
        "best_epoch",
        "total_epochs",
        "test_auroc",
        "test_image_f1",
        "test_threshold",
    ),
    "detection": (
        "map50_95",
        "map50",
        "precision",
        "recall",
        "best_epoch",
        "total_epochs",
    ),
    "custom": ("best_epoch", "total_epochs", "mae", "rmse", "test_mae", "test_rmse"),
}
# Names every epoch row of the history carries, by task.
HISTORY_REQUIRED: dict[str, tuple[str, ...]] = {
    "classification": (
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    ),
    "regression": ("epoch", "train_loss", "val_loss", "val_r2", "val_rmse", "val_mae"),
    "segmentation": ("epoch", "train_loss", "val_loss", "val_miou", "val_dice"),
    "anomaly": ("epoch", "train_loss", "test_auroc", "val_image_f1"),
    "detection": ("epoch", "map50", "map50_95", "precision", "recall"),
    "custom": ("epoch", "train_loss", "val_mae", "val_rmse"),
}
ENVIRONMENT_REQUIRED = (
    "python",
    "platform",
    "torch",
    "torchvision",
    "numpy",
    "visionforge",
)
FINGERPRINT_REQUIRED = ("digest", "method", "n_files", "total_bytes", "root")
ARTIFACTS_REQUIRED = ("model", "graphics", "report")
USER_CODE_ENTRY = ("kind", "name", "file", "sha256")

# The top-level fields each consumer was seen reading on the corpus (union over every
# record of it); `*` marks a consumer that walks the whole record to make a public copy. `test_run_json_contract.py` asserts the sets equal what the spy
# records, so a consumer that starts reading a field, or stops, shows up in review.
READS: dict[str, frozenset[str]] = {
    "history list": frozenset(
        "block config dataset_fingerprint experiment group group_id metrics origin status "
        "stopped task task_label timestamp".split()
    ),
    "history detail": frozenset(
        "artifacts config dataset_cleanup dataset_fingerprint device_used environment "
        "experiment group group_id history metric_cis metrics run_dir status stopped task "
        "tests timestamp".split()
    ),
    "model card": frozenset(
        "artifacts config device_used experiment history metric_cis metrics run_dir status "
        "stopped task_label tests timestamp".split()
    ),
    "report": frozenset(
        "* artifacts config experiment history metrics status timestamp".split()
    ),
    "github": frozenset(
        "* artifacts config experiment history metrics record_version status "
        "timestamp".split()
    ),
    "hub": frozenset("artifacts config history metrics record_version status".split()),
    "zenodo": frozenset("* artifacts experiment record_version".split()),
    "trackers": frozenset("config history record_version status stopped task".split()),
    "bundle and reproduce": frozenset(
        "artifacts block config experiment group group_id group_kind record_version "
        "run_dir stopped task".split()
    ),
}
# Readers the spy cannot observe (they open the file inside a request or a trainer);
# read from the code, with the line each lookup sits on, and not asserted by a test.
STATIC_READERS: dict[str, tuple[str, ...]] = {
    "config": (
        "evaluation routes",
        "Grad-CAM",
        "detection export and test",
        "MLflow, W&B, Comet",
        "dataset badge",
    ),
    "artifacts": ("evaluation routes", "detection export and test"),
    "class_names": ("evaluation routes",),
    "dataset_fingerprint": ("resume", "dataset badge", "reproduce (dataset report)"),
    "history": ("MLflow, W&B, Comet",),
    "stopped": ("MLflow, W&B, Comet",),
    "id": ("run lookup",),
    "experiment": ("run download",),
    "run_dir": ("job tracking",),
    "status": ("job tracking",),
    "group": ("evaluation routes",),
    "metrics": ("reproduce (recorded values)", "W&B, Comet"),
    "task": ("W&B, Comet",),
    "environment": ("reproduce (environment diff)",),
    "device_used": ("reproduce (environment diff)",),
    "user_code": ("reproduce (user-code report)",),
    "fold": ("reproduce (the refusal of a fold)",),
    # Checked where the file is opened, before the record is handed on (ADR-275).
    "record_version": (
        "history list and detail (file read)",
        "model card route",
        "resume",
        "evaluation routes",
        "label suspects",
        "tracker retry",
        "exporter plugins",
        "dataset cleanup",
        "group children",
    ),
}
