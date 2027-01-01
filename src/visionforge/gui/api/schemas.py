"""Response models for the VisionForge API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from visionforge.gui.api.dataset_scope import (
    DatasetDir,
    DatasetPart,
    OwnDatasetDir,
    RunFolderFile,
)
from visionforge.gui.api.profiles import (
    ProfileSettings,
    ProfileSettingsUpdate,
    Pronoun,
)


class DatasetCleanup(BaseModel):
    """A dataset of the person's own folder deleted after this run (ADR-249)."""

    dataset: str
    # Relative to the person's profile folder, e.g. ``datasets/beans``.
    path: str
    size_bytes: int
    at: str
    status: Literal["deleted", "failed"]
    error: str | None = None


class RunWarning(BaseModel):
    """One entry of a run's ``warnings``, as the trainer recorded it (ADR-099)."""

    code: str
    # Worded when the run was recorded, in the language it ran with.
    message: str


class RunStatus(BaseModel):
    """Current state of the experiment runner."""

    status: Literal["idle", "running", "completed", "failed"]
    run_id: str | None = None
    error: str | None = None
    # How many submissions are waiting behind the active one (ADR-075). Zero
    # whenever nothing is queued, which is the only state that existed before.
    queued: int = 0
    # The datasets deleted once the run ended (ADR-249).
    dataset_cleanup: list[DatasetCleanup] = []


class RunResponse(BaseModel):
    """Response after submitting an experiment.

    ``queued`` means accepted but not started: the GPU was busy, so the job
    waits its turn (ADR-075). Before the queue existed this could only ever be
    ``running``, because a busy server answered 409 instead.
    """

    run_id: str
    status: Literal["running", "queued"] = "running"


class QueuedJobInfo(BaseModel):
    """One entry in the run queue (ADR-075)."""

    run_id: str
    label: str
    task: str
    strategy: str
    submitted_at: str
    # Where the job stops when asked (ADR-111); None means it cannot be stopped
    # once running, and DELETE answers 409 for it.
    stop_at: (
        Literal["epoch", "trial", "fold", "model", "replicate", "phase", "vm"] | None
    ) = None
    # Whose folders the job writes into (ADR-114); "default" is the legacy layout.
    profile: str = "default"
    profile_name: str = "default"
    # The queue that runs it (ADR-163, phase 4): "local" or "colab:<e-mail>".
    lane: str = "local"


class ProfileInfo(BaseModel):
    """One profile as the picker shows it (ADR-114)."""

    slug: str
    name: str
    is_default: bool = False
    # "ele" / "ela" / "neutro": how the welcome greets (ADR-126); None when unset.
    pronoun: Pronoun | None = None
    settings: ProfileSettings = Field(default_factory=ProfileSettings)


class ProfileListResponse(BaseModel):
    """Every profile, the default one first."""

    profiles: list[ProfileInfo]


class ProfileCreateRequest(BaseModel):
    """Create a profile from the name the researcher typed."""

    name: str = Field(min_length=1, max_length=60)
    pronoun: Pronoun | None = None


class ProfileUpdateRequest(BaseModel):
    """A new display name and/or pronoun for a profile (ADR-126)."""

    name: str | None = Field(default=None, min_length=1, max_length=60)
    pronoun: Pronoun | None = None
    settings: ProfileSettingsUpdate | None = None


class QueueLane(BaseModel):
    """One queue that runs jobs one at a time (ADR-163, phase 4).

    ``lane`` is ``"local"`` for this machine, or ``"colab:<e-mail>"`` for a
    Google account: every profile logged into that account shares it.
    """

    lane: str
    active: QueuedJobInfo | None = None
    pending: list[QueuedJobInfo] = []
    # Server mode (ADR-215): how many jobs of other people run or wait before
    # the first of who asks (all of them when who asks has none). 0 locally.
    others_ahead: int = 0


class QueueSnapshot(BaseModel):
    """The local queue's active job and pending list, and every queue in ``lanes``.

    ``active`` and ``pending`` are the local queue's, as before the Colab queues;
    ``lanes`` holds the local queue first, then one per Google account.
    """

    active: QueuedJobInfo | None = None
    pending: list[QueuedJobInfo] = []
    lanes: list[QueueLane] = []
    # The local queue's ``others_ahead``.
    others_ahead: int = 0


class ComparisonRequest(BaseModel):
    """Compare N architectures for a standalone task (ADR-044).

    ``config`` is the task's base config dict (its ``model.name`` is overridden
    per trial); ``metric`` defaults to the task runner's primary metric.
    """

    config: dict[str, Any]
    model_names: list[str] = Field(min_length=2)
    metric: str | None = None


class SweepRequest(BaseModel):
    """Grid/random/Optuna hyperparameter sweep for a standalone task (ADR-045/052).

    ``config`` is the task's base config dict. For ``mode="grid"`` the
    ``search_space`` is ``{dot.path: [values]}``; for ``mode="random"`` and
    ``mode="optuna"`` each entry is
    ``{dot.path: {"type": "uniform"|"log_uniform"|"choice", ...}}`` (optuna needs
    the optional ``optuna`` extra). ``metric`` defaults to the runner's primary.
    """

    config: dict[str, Any]
    mode: Literal["grid", "random", "optuna"] = "grid"
    search_space: dict[str, Any] = Field(min_length=1)
    metric: str | None = None
    n_trials: int = Field(default=10, ge=1)
    seed: int = 0


class TaskDescriptor(BaseModel):
    """One task the GUI can render as a tab — built-in or custom (ADR-058)."""

    key: str
    label: str
    accent: str
    description: str = ""
    custom: bool = False
    metrics: dict[str, str] = Field(default_factory=dict)
    primary_metric: str = ""


class TaskListResponse(BaseModel):
    """Every renderable task: the five built-ins + registered custom tasks."""

    tasks: list[TaskDescriptor]


class TaskCvRequest(BaseModel):
    """K-fold cross-validation for a standalone task (ADR-050 + parity).

    ``config`` is the task's config dict; the pooled train samples are split
    into ``n_folds`` (each fold trains fresh and scores on its held-out part).
    Serves regression (CSV rows), segmentation (image/mask pairs) and
    detection (YOLO images, ADR-270).
    """

    config: dict[str, Any]
    n_folds: int = Field(default=5, ge=2, le=20)
    shuffle: bool = True
    fold_seed: int = 42
    # Which epoch scores each fold (ADR-242): "best" reloads the checkpoint the
    # fold's own validation split chose, "last" scores the final epoch.
    select_on: Literal["best", "last"] = "best"

    @model_validator(mode="after")
    def _last_needs_no_fold_validation(self) -> TaskCvRequest:
        from visionforge.utils.config import check_select_on_last

        training = self.config.get("training")
        if not isinstance(training, dict):
            return self
        patience = training.get("early_stopping_patience", 0)
        scheduler = training.get("scheduler")
        kind = scheduler.get("kind", "none") if isinstance(scheduler, dict) else "none"
        check_select_on_last(
            self.select_on,
            patience=patience if isinstance(patience, int) else 0,
            scheduler_kind=kind if isinstance(kind, str) else "none",
        )
        return self


class ReplicatesRequest(BaseModel):
    """Multi-seed replicates of one config for any task (ADR-056).

    ``config`` is the task's base config dict, trained once per seed
    (``training.seed`` overridden per replicate). Explicit ``seeds`` win;
    otherwise ``n_replicates`` consecutive seeds are derived from the config's
    own ``training.seed``. ``metric`` defaults to the runner's primary and
    names the headline aggregate of the report.
    """

    config: dict[str, Any]
    seeds: list[int] | None = Field(default=None, min_length=2)
    n_replicates: int = Field(default=5, ge=2, le=50)
    metric: str | None = None


class ReplicatedComparisonRequest(BaseModel):
    """Compare N configurations over the same seeds, with a paired test (ADR-061).

    ``variants`` maps a label to the dot-path overrides applied on top of
    ``config`` (the baseline is a variant with no overrides). Every variant is
    trained on the *same* seed list, which is what makes the comparison paired
    — same seed, same split and initialization, so the difference isolates the
    change instead of seed noise. Cost is ``len(variants) * len(seeds)``
    trainings, so the seed count is capped conservatively.
    """

    config: dict[str, Any]
    variants: dict[str, dict[str, Any]] = Field(min_length=2)
    seeds: list[int] | None = Field(default=None, min_length=2)
    n_replicates: int = Field(default=5, ge=2, le=20)
    metric: str | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)


class RunResult(BaseModel):
    """Full result of a completed experiment run."""

    run_id: str
    metrics: dict[str, Any]
    # Same shape and field name as RunDetail.metric_cis (ADR-074) so the results
    # view and the run-detail panel read one contract instead of two.
    metric_cis: dict[str, Any] = {}
    report: dict[str, Any]
    artifacts: dict[str, Any]
    # True when a user stop cut this run (ADR-111): a single run whose epoch
    # loop broke on the stop, or a multi-unit job with a unit cut or units left
    # unrun -- including one stopped before any unit finished.
    stopped: bool = False
    # The datasets deleted once the run ended (ADR-249).
    dataset_cleanup: list[DatasetCleanup] = []


class DatasetInfo(BaseModel):
    """The dataset a run trained on, as far as its run.json can prove it.

    `name` and `root` come from the config and exist for every run. Everything
    below them comes from the fingerprint (ADR-061), which only runs written from
    2026-07-26 on carry — so they are optional, and their absence is what the
    comparison reports as "not verifiable" instead of guessing.
    """

    name: str
    root: str
    n_files: int | None = None
    total_bytes: int | None = None
    method: str | None = None
    digest: str | None = None
    note: str | None = None


class RunGroupBrief(BaseModel):
    """What the history list needs to show a replicate group as one entry.

    A group is a replicate set, a replicated comparison (ADR-113) or a K-fold
    (ADR-123): one job made of several trainings, each of them a run of its own. Everything here
    is copied from the group's ``run.json``, which copied it from the job's
    report; nothing is computed on the way. The full section, with the paired
    tests, is served by the run detail.
    """

    kind: Literal["replicates", "replicated_comparison", "kfold", "sweep"]
    metric: str | None = None
    seeds: list[int] = []
    n_requested: int = 0
    n_finished: int = 0
    stopped: bool = False
    # Run ids of the seeds' own runs (the ones that exist on disk).
    child_ids: list[str] = []
    # Replicates: the aggregate (mean / std / CI95, as the report recorded it)
    # of each metric the card shows, keyed like ``RunSummary.final_metrics``.
    # Empty for a comparison, which has one set per variant instead (in the run
    # detail).
    final_aggregates: dict[str, Any] = {}
    # Replicated comparison: the variants compared and the one with the best
    # mean on the seeds they share (None when no ranking is possible).
    variants: list[str] = []
    best_by_mean: str | None = None
    # Sweep or model comparison (ADR-124): how it searched ("grid", "random",
    # "optuna", "models") and the hyperparameters of the trial ranked first.
    mode: str | None = None
    best_overrides: dict[str, Any] | None = None


class RunSummary(BaseModel):
    """Summary of one historical experiment run for the history browser."""

    run_id: str
    experiment_name: str
    model_arch: str
    task: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    epochs_completed: int
    final_metrics: dict[str, float]
    preprocessing_count: int = 0
    # Defaults to "classification" so legacy run.json files (which never
    # serialized a block field) still parse without migration.
    block: str = "classification"
    # Dataset the run trained on. Derived rather than stored: the name falls back
    # to config.data.base_dir, so it resolves on every run ever written.
    dataset_name: str | None = None
    dataset_root: str | None = None
    # The fingerprint behind that dataset (ADR-061), when the run carries one:
    # what the History ranking groups runs by, since two runs with the same path
    # may have seen different files. The digest only means something next to its
    # method (a manifest digest never equals a content digest of the same data).
    # None on a run older than the fingerprint, or whose fingerprint was
    # ``unavailable`` -- the ranking then falls back to the path.
    dataset_digest: str | None = None
    dataset_method: str | None = None
    # True when a user stop cut this run (ADR-111): a stopped run is listed in the
    # ranking but never ranked, because it did not finish what it was asked.
    stopped: bool = False
    # Which way each of ``final_metrics`` improves, by the rule the rankings use
    # (see ``RunDetail.metric_directions``): the History ranking reads it instead
    # of repeating the rule in the page.
    metric_directions: dict[str, Literal["higher", "lower"]] = {}
    # True when the run stopped before its configured last epoch and left usable
    # state behind (ADR-092/093). Derived from the resume file's presence, not
    # from `status`, so no stored flag can disagree with what is on disk.
    resumable: bool = False
    # How far it got and where it was going, so the button can say so.
    configured_epochs: int | None = None
    # Set on a run that is one seed of a replicate group: the group's run id.
    # History folds such a run under the group (ADR-113).
    group_id: str | None = None
    # Set on the group itself, which is listed as one run.
    group: RunGroupBrief | None = None
    # Where the run trained when not on this machine: "colab" for a run a Colab
    # job brought back (ADR-163, phase 3). None for a local run.
    origin: str | None = None


class DatasetDetectRequest(BaseModel):
    """Path to a candidate dataset root for split auto-detection."""

    base_dir: DatasetDir


class DatasetDetectResponse(BaseModel):
    """Result of attempting to map train/val/test subdirectories."""

    base_dir: str
    detected: bool
    train_dir: str | None = None
    val_dir: str | None = None
    test_dir: str | None = None
    candidates: list[str] = []
    message: str


class DatasetPickResponse(BaseModel):
    """Result of server-side native folder picker.

    Empty path means the user cancelled or the OS dialog is unavailable.
    """

    path: str
    cancelled: bool = False
    message: str | None = None


class CheckpointPickResponse(BaseModel):
    """Result of server-side native .pth file picker.

    Empty path means the user cancelled or the OS dialog is unavailable.
    """

    path: str
    cancelled: bool = False
    message: str | None = None


class GPUInfo(BaseModel):
    """Per-GPU details for the device selector UI."""

    index: int
    name: str
    total_memory_mb: int
    compute_capability: str | None = None


class DeviceInfoResponse(BaseModel):
    """Runtime device probe — what the user can actually pick."""

    cuda_available: bool
    cuda_version: str | None = None
    # Apple's Metal GPU, experimental (ADR-192). A flag rather than an entry in
    # ``gpus``: it has no index, memory figure or compute capability to show.
    mps_available: bool = False
    cpu_name: str
    gpus: list[GPUInfo] = []


class MlflowStatus(BaseModel):
    """Public export diagnostics from a local classification run."""

    state: Literal["running", "finished", "disabled", "failed"]
    status: Literal["RUNNING", "FINISHED", "KILLED", "FAILED"]
    error: str | None = None
    run_id: str | None = None


class WandbStatus(BaseModel):
    """Public Weights & Biases export diagnostics of one run (ADR-172)."""

    state: Literal["running", "finished", "disabled", "failed"]
    status: Literal["RUNNING", "FINISHED", "KILLED", "FAILED"]
    error: str | None = None
    # Only an https link reaches the page, never a scheme a click would run.
    url: str | None = Field(default=None, pattern=r"^https://\S+$", max_length=2048)
    project: str | None = None
    entity: str | None = None


class CometStatus(BaseModel):
    """Public Comet export diagnostics of one run (ADR-200)."""

    state: Literal["running", "finished", "disabled", "failed"]
    status: Literal["RUNNING", "FINISHED", "KILLED", "FAILED"]
    error: str | None = None
    # Only an https link reaches the page, never a scheme a click would run.
    url: str | None = Field(default=None, pattern=r"^https://\S+$", max_length=2048)
    project: str | None = None
    workspace: str | None = None


class RunDetail(BaseModel):
    """Full run record served from /api/runs/{run_id}.

    Mirrors run.json on disk plus a few computed convenience fields.
    """

    tracking: MlflowStatus | None = None
    wandb: WandbStatus | None = None
    comet: CometStatus | None = None

    run_id: str
    experiment_name: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    device_used: str | None = None
    environment: dict[str, str] = {}
    run_dir: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    # Bootstrap interval per test metric (ADR-074). Empty for runs written
    # before it existed, and for tasks that do not keep per-sample predictions.
    metric_cis: dict[str, Any] = {}
    history: list[dict[str, Any]]
    artifacts: dict[str, Any]
    tests: list[dict[str, Any]] = []
    # None when the run.json records no dataset path at all.
    dataset: DatasetInfo | None = None
    # See RunSummary: derived from the resume file on disk (ADR-092/093).
    resumable: bool = False
    configured_epochs: int | None = None
    # True when a user stop cut this run (ADR-111); the summary carries it too.
    stopped: bool = False
    # A seed of a replicate group names the group; the group carries its whole
    # section: seeds, children, per-metric aggregates and, for a replicated
    # comparison, the variants and the paired tests, as the report recorded
    # them (ADR-113).
    group_id: str | None = None
    group: dict[str, Any] | None = None
    # The server deleted these datasets once the run ended (ADR-249).
    dataset_cleanup: list[DatasetCleanup] = []
    # What the run warned about (ADR-099): a collapsed model, a loss that did not
    # move, the metric that stopped it. Empty when the record has none.
    warnings: list[RunWarning] = []
    # Why a failed run failed (ADR-182), without its traceback and with the local
    # paths that are recognized cut to the final name (ADR-174): one outside the
    # known folders, such as /data/x, stays whole. None when the record does not say.
    error: str | None = None
    # The task family, by the rule `_run_task` applies to run.json: a built-in
    # name or `custom:<key>`. Not `config.task`, which for classification holds
    # the problem type and which a researcher-defined task does not carry at
    # all. History compares runs only inside one family.
    task: str = "classification"
    # Whether the page may offer "open folder": the request came from the machine
    # the server runs on, which is the only place the file manager's window
    # would appear in front of whoever clicked. Computed per request, never
    # stored in run.json.
    can_reveal: bool = False
    # Which way each metric of the run improves (its `metrics` keys and its
    # history series), by the rule the orchestrators rank with: the task's own
    # declaration where it made one, else `infer_direction`. The comparison reads
    # this instead of keeping a second copy of the rule. Computed, not stored.
    metric_directions: dict[str, Literal["higher", "lower"]] = {}


class RunTestRequest(BaseModel):
    """Evaluate a saved checkpoint on **one** labelled folder (ADR-080).

    A test needs an evaluation set, not a dataset root: asking for a `base_dir`
    plus three split names made the researcher describe a whole training layout
    to score a single folder, and it is the reason this action only ever worked
    for classification.

    ``data_dir`` is that folder, in the label shape the run was trained with —
    class sub-folders for classification, images + YOLO labels for detection,
    the paired image/mask folders for segmentation, normal + defect for anomaly.
    Regression is the exception its data model forces: a CSV manifest, so
    ``data_dir`` points at the ``.csv``.

    Everything else — which sub-folder holds masks, what the normal class is
    called — is read from the run's own config rather than asked again, because
    the model was trained under those conventions and a test set that does not
    follow them is not comparable anyway.
    """

    data_dir: DatasetDir
    label: str | None = None


class ExportOnnxRequest(BaseModel):
    """Settings for exporting a run's checkpoint to ONNX.

    ``output_onnx`` is optional — when omitted, the file is written next to
    the checkpoint as ``<run_dir>/best_model.onnx``. ``validate`` is exposed
    by alias because the literal name shadows a deprecated BaseModel
    classmethod (same trick the underlying ``ExportONNXConfig`` uses).
    """

    model_config = ConfigDict(populate_by_name=True)

    output_onnx: RunFolderFile = None
    opset_version: int = 17
    dynamic_axes: bool = True
    run_validate: bool = Field(default=True, alias="validate")
    benchmark: bool = True
    benchmark_runs: int = 50
    benchmark_provider: str = "CPUExecutionProvider"


class ExportOnnxResponse(BaseModel):
    """Result of a successful ONNX export, mirroring ExportONNXBlock.report()."""

    output_onnx: str
    file_size_bytes: int
    validation: dict[str, Any] | None = None
    benchmark: dict[str, Any] | None = None


class BatchPredictRequest(BaseModel):
    """Settings for running batch inference with a run's checkpoint.

    ``output_csv`` is optional — when omitted, predictions are written to
    ``<run_dir>/predictions/<timestamp>.csv`` so each batch run gets its own
    file without clobbering previous ones.
    """

    input_dir: DatasetDir
    output_csv: RunFolderFile = None
    recursive: bool = True
    class_names: list[str] | None = None


class BatchPredictResponse(BaseModel):
    """Result of a successful batch prediction run."""

    output_csv: str
    total_processed: int
    failed_count: int
    failed_files: list[str] = []


class GradCamRequest(BaseModel):
    """Settings for generating Grad-CAM overlays from a run's checkpoint."""

    input_dir: DatasetDir
    num_samples: int = Field(default=8, ge=1, le=64)
    target_class: int | None = None
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    recursive: bool = True


class GradCamItem(BaseModel):
    """One Grad-CAM overlay: source image + overlay artifact + a prediction label.

    ``predicted_class`` is the argmax class for classification/segmentation runs
    (None for regression); ``prediction`` is a human-readable label that also
    carries the regression values / segmentation target so the GUI can show it for
    every task.

    ``true_class`` and ``correct`` are filled only when the ground truth is
    actually knowable — a classification run whose images sit in class-named
    folders (ADR-077). A heatmap is far easier to read next to "the answer was X"
    than on its own, and the interesting overlays are usually the wrong ones.
    """

    source: str
    overlay: str
    predicted_class: int | None = None
    prediction: str | None = None
    # Class-name form of predicted_class, when the run's class list is recoverable.
    predicted_label: str | None = None
    # From the image's parent folder (the ImageFolder convention), never guessed.
    true_class: str | None = None
    correct: bool | None = None


class GradCamResponse(BaseModel):
    """Result of a Grad-CAM run over a folder of sample images."""

    run_id: str
    count: int
    target_layer: str
    items: list[GradCamItem] = []


class RunTestResponse(BaseModel):
    """Result of a single test run on a saved checkpoint."""

    test_id: str
    run_id: str
    label: str
    base_dir: str
    timestamp: datetime
    metrics: dict[str, Any]
    artifacts: dict[str, Any] = {}


class DatasetSamplesRequest(BaseModel):
    """Request thumbnail paths for the first N images per class in a split."""

    base_dir: DatasetDir
    split: Literal["train", "val", "test"] = "train"
    per_class: int = 4


class DatasetSamplesResponse(BaseModel):
    """Per-class sample image paths so the UI can show thumbnails for label sanity-check."""

    base_dir: str
    split: str
    samples: dict[str, list[str]]
    message: str | None = None


class PreprocessPreviewRequest(BaseModel):
    """Request a strip of preview images for a preprocessing pipeline."""

    base_dir: DatasetDir
    split: Literal["train", "val", "test"] = "train"
    class_name: str | None = None  # None → first class found
    steps: list[dict[str, Any]] = []  # each: {kind, ...params}


class PreprocessPreviewStep(BaseModel):
    """One step's rendered preview image + the step config that produced it."""

    kind: str
    artifact: str
    params: dict[str, Any] = {}


class PreprocessPreviewResponse(BaseModel):
    """Original + per-step + final preview artifacts for the requested pipeline."""

    original: str  # artifact path
    steps: list[PreprocessPreviewStep]
    final: str  # artifact path (equals steps[-1].artifact when steps non-empty)
    source_image: str  # absolute path of the source image
    available_kinds: list[str]
    message: str | None = None


class AugmentPreviewRequest(BaseModel):
    """Request a strip of randomly-augmented variants of one dataset image."""

    base_dir: DatasetDir
    split: Literal["train", "val", "test"] = "train"
    class_name: str | None = None  # None → first class found
    transforms: dict[str, Any] = {}  # validated into TransformConfig
    num_variants: int = Field(default=4, ge=1, le=12)


class AugmentPreviewResponse(BaseModel):
    """Original + N randomly-augmented variant artifacts for the source image."""

    original: str  # artifact path
    variants: list[str] = []  # artifact paths
    source_image: str  # absolute path of the source image
    active: list[str] = []  # which augmentations were applied (flip/rotation/jitter)
    message: str | None = None


class DetectionDatasetStatsRequest(BaseModel):
    """Path to a YOLO-layout dataset root for annotation distribution analysis."""

    base_dir: DatasetDir


class DetectionSplitStats(BaseModel):
    """Per-split detection dataset counts.

    ``class_counts`` tallies *instances* (annotated boxes) per class, not images
    — the relevant balance signal for detection. ``unlabeled_images`` flags
    images without a matching/non-empty label file (background-only or missing
    annotations).
    """

    total_images: int
    total_annotations: int
    class_counts: dict[str, int]
    unlabeled_images: int = 0
    missing: bool = False
    # Which layout matched, relative to base_dir. YOLO accepts both
    # `images/<split>` and `<split>/images`, and a dataset that half-follows one
    # convention resolves in a way the researcher did not intend -- showing the
    # resolved pair is how that gets caught before the GPU is booked.
    images_dir: str | None = None
    labels_dir: str | None = None


class DetectionDatasetStatsResponse(BaseModel):
    """Per-split annotation distribution + imbalance verdict for a YOLO dataset.

    ``imbalanced`` is True when, across all splits, the ratio
    max(count) / min(count) over per-class instance totals exceeds 2.0.
    """

    base_dir: str
    splits: dict[str, DetectionSplitStats]
    class_names: list[str]
    imbalanced: bool
    message: str | None = None


class DetectionDatasetSamplesRequest(BaseModel):
    """A YOLO dataset root to crop one labelled example per class from."""

    base_dir: DatasetDir
    split: Literal["train", "val", "test"] = "train"
    per_class: int = Field(default=3, ge=1, le=8)


class DetectionDatasetSamplesResponse(BaseModel):
    """Per-class box crops, as data URIs.

    Classification can hand back file paths because a class *is* a folder there.
    A detection label is a box inside an image that may hold several classes, so
    a path would show the researcher a picture and leave them guessing which
    part of it the label refers to. The crop is the answer to "is this labelled
    correctly", which is what the panel is for.
    """

    base_dir: str
    split: str
    crops: dict[str, list[str]]
    message: str | None = None


class SegmentationDatasetStatsRequest(BaseModel):
    """Paired image/mask dataset root + dir names for pre-training inspection."""

    base_dir: DatasetDir
    images_subdir: DatasetPart = "images"
    masks_subdir: DatasetPart = "masks"
    train_dir: DatasetPart = "train"
    val_dir: DatasetPart = "val"
    test_dir: DatasetPart = "test"


class SegmentationSplitStats(BaseModel):
    """Per-split paired-dataset counts; unpaired files signal stem mismatches."""

    images: int
    masks: int
    paired: int
    unpaired_images: int = 0
    unpaired_masks: int = 0
    missing: bool = False


class SegmentationDatasetStatsResponse(BaseModel):
    """Per-split pairing stats + class ids sampled from up to 20 train masks.

    ``mask_class_ids`` helps set ``num_classes`` and spot an ``ignore_index``
    collision before GPU time.
    """

    base_dir: str
    splits: dict[str, SegmentationSplitStats]
    mask_class_ids: list[int]
    message: str | None = None


class AnomalyDatasetStatsRequest(BaseModel):
    """MVTec-style dataset root + dir names for pre-training inspection."""

    base_dir: DatasetDir
    train_dir: DatasetPart = "train"
    test_dir: DatasetPart = "test"
    normal_dir: DatasetPart = "good"


class AnomalyDatasetStatsResponse(BaseModel):
    """Normal-only train count + per-subdir test counts (normal vs defects)."""

    base_dir: str
    train_normal: int
    test_normal: int
    test_anomalous: dict[str, int]
    missing_train: bool = False
    missing_test: bool = False
    message: str | None = None


class RegressionTargetStats(BaseModel):
    """Distribution summary of one numeric target column within a split."""

    count: int
    mean: float | None = None
    min: float | None = None
    max: float | None = None


class RegressionSplitStats(BaseModel):
    """Per-CSV manifest counts; ``missing_images`` is checked on a sample."""

    rows: int
    missing_columns: list[str] = Field(default_factory=list)
    missing_images: int = 0
    checked_images: int = 0
    targets: dict[str, RegressionTargetStats] = Field(default_factory=dict)
    missing: bool = False


class RegressionDatasetStatsRequest(BaseModel):
    """CSV-manifest dataset root + column names for pre-training inspection."""

    base_dir: DatasetDir
    images_dir: DatasetPart = "images"
    train_csv: DatasetPart = "train.csv"
    val_csv: DatasetPart = "val.csv"
    test_csv: DatasetPart = "test.csv"
    image_column: str = "image"
    target_columns: list[str] = Field(default_factory=lambda: ["target"])


class RegressionDatasetStatsResponse(BaseModel):
    """Per-split manifest stats + target distributions for a regression dataset."""

    base_dir: str
    splits: dict[str, RegressionSplitStats]
    message: str | None = None


class ModelDefaultsRequest(BaseModel):
    """Ask what settings suit an architecture, before training with it.

    ``base_dir`` is sampled for the image size; on a server it is a dataset
    path like any other and must sit in the person's scope (ADR-214).
    """

    architecture: str
    base_dir: DatasetDir | None = None
    pretrained: bool = True


class CollapseEvidenceResponse(BaseModel):
    """What was measured for an architecture's family at Adam 1e-3 (ADR-099/100).

    ``measured_on`` is the one model that was actually run; the family's other
    members share the suggestion but not the measurement.
    """

    measured_on: str
    accuracy: float
    outcome: Literal["collapse", "fails_to_learn"]
    # What ``measured_on`` reached at the suggested setting, on the same data;
    # None where that run was never made on this setup, so nothing is claimed.
    recovered_accuracy: float | None = None


class LearningRatePlanRequest(BaseModel):
    """The form's search settings, before the dataset or the rest are valid."""

    block: str
    model_name: str
    optimizer: str
    learning_rate: float
    hyperparameters: dict[str, list[Any]] = Field(default_factory=dict)
    lr_mode: Literal["absolute", "suggested_multiplier"] = "absolute"
    model_names: list[str] = Field(default_factory=list)
    lr_policy: Literal["fixed", "suggested"] = "fixed"


class TrialLearningRateResponse(BaseModel):
    """One combination of a job and the rate it will train at (ADR-158)."""

    architecture: str
    optimizer: str
    learning_rate: float
    multiplier: float | None = None
    collapse_prone: bool = False
    collapse_evidence: CollapseEvidenceResponse | None = None


class LearningRatePlanResponse(BaseModel):
    """Empty for a block whose rates are not known in advance (random search)."""

    trials: list[TrialLearningRateResponse]


class ModelDefaultsResponse(BaseModel):
    """Suggested starting points for this architecture (ADR-099/100).

    ``collapse_prone`` marks the architectures where Adam at 1e-3 is expected to
    fail, which is what makes this worth surfacing rather than quietly applying.
    ``collapse_evidence`` is the measurement behind that, and is ``None`` when
    the family was never run: the flag then rests on its family's remedy, not on
    a number, and the interface must not quote one.
    """

    architecture: str
    optimizer: str
    learning_rate: float
    image_size: int | None = None
    dataset_median_side: int | None = None
    collapse_prone: bool = False
    collapse_evidence: CollapseEvidenceResponse | None = None
    note: str | None = None


class CustomModelsResponse(BaseModel):
    """The models registered with ``@register_model`` in ``user_models/`` (ADR-048).

    ``models`` holds the names ``model.custom_model`` accepts, sorted; it is
    empty when the folder is missing or registers nothing. A file that fails to
    import is skipped by the registry, so it is not listed.
    """

    models: list[str]


class SystemInfo(BaseModel):
    """System probe for sensible UI defaults (workers, threads)."""

    cpu_count: int
    suggested_workers: int
    platform: str
    # Shown in the header so a screenshot of a bug carries its own version.
    version: str


class DatasetStatsRequest(BaseModel):
    """Path to a dataset root for class distribution analysis."""

    base_dir: DatasetDir
    train_dir: DatasetPart = "train"
    val_dir: DatasetPart = "val"
    test_dir: DatasetPart = "test"


class SplitStats(BaseModel):
    """Image counts per class for a single split."""

    total_images: int
    classes: dict[str, int]
    missing: bool = False


class DatasetStatsResponse(BaseModel):
    """Per-split class distribution + imbalance verdict.

    ``imbalanced`` is True when, in any present split, the ratio
    max(count) / min(count) over classes exceeds 2.0 — a conventional rule of
    thumb past which loss weighting or resampling becomes worth considering.
    """

    base_dir: str
    splits: dict[str, SplitStats]
    class_names: list[str]
    imbalanced: bool
    message: str | None = None


class DatasetDownloadRequest(BaseModel):
    """One-shot dataset download to a local folder (ADR-055).

    ``provider`` selects the source; ``dataset`` is its identifier (e.g. "cifar10"
    for torchvision, "owner/project" for Roboflow). ``out_dir`` is the local target.
    ``limit`` caps images per class per split (None = all). Provider credentials
    (api_key/token) are passed through for the providers that need them.
    """

    provider: Literal["torchvision", "roboflow", "kaggle", "huggingface"] = (
        "torchvision"
    )
    dataset: str
    out_dir: OwnDatasetDir
    splits: list[DatasetPart] = ["train", "test"]
    limit: int | None = Field(default=None, ge=1)
    api_key: SecretStr | None = None
    token: SecretStr | None = None
    version: int | None = Field(default=None, ge=1)  # Roboflow dataset version
    dataset_format: str | None = None  # Roboflow export format (e.g. folder, yolov8)


class DatasetDownloadResponse(BaseModel):
    """Result of a one-shot dataset download."""

    provider: str
    dataset: str
    out_dir: str
    total_images: int
    splits: dict[str, int] = {}
    classes: list[str] = []
    revision: str | None = None  # commit SHA a Hugging Face download was pinned to


class SampleDatasetRequest(BaseModel):
    """Ask for the synthetic sample dataset of a task (ADR-115).

    ``task`` is a plain string, not a ``Literal``: an unknown task is a 400 with a
    message the page can show, where a ``Literal`` would turn it into an opaque 422.
    """

    task: str = "classification"


class SampleDatasetResponse(BaseModel):
    """Where the sample dataset is and what is in it (ADR-117).

    ``counts`` is items per split in the unit the task reads (images, CSV rows,
    image and mask pairs); ``classes`` is what the layout declares (class folders,
    ``classes.txt`` names, mask pixel values, or the ``test/`` subfolders of an
    anomaly dataset); ``targets`` is the CSV target columns of a regression one.
    ``existed`` is true when the folder was already there and is reused as it
    is (ADR-206): it is not read, so ``classes`` and ``counts`` come empty.
    """

    task: str = "classification"
    path: str
    classes: list[str]
    counts: dict[str, int]
    targets: list[str] = []
    existed: bool = False


__all__ = [
    "RunStatus",
    "RunWarning",
    "RunResponse",
    "RunResult",
    "RunSummary",
    "RunDetail",
    "RunTestRequest",
    "RunTestResponse",
    "ExportOnnxRequest",
    "ExportOnnxResponse",
    "BatchPredictRequest",
    "BatchPredictResponse",
    "DatasetDetectRequest",
    "DatasetDetectResponse",
    "DatasetPickResponse",
    "CheckpointPickResponse",
    "DatasetStatsRequest",
    "DatasetStatsResponse",
    "DetectionDatasetStatsRequest",
    "DetectionDatasetStatsResponse",
    "DetectionSplitStats",
    "DatasetSamplesRequest",
    "DatasetSamplesResponse",
    "PreprocessPreviewRequest",
    "PreprocessPreviewResponse",
    "AugmentPreviewRequest",
    "AugmentPreviewResponse",
    "PreprocessPreviewStep",
    "SplitStats",
    "GPUInfo",
    "DeviceInfoResponse",
    "SystemInfo",
    "DatasetDownloadRequest",
    "DatasetDownloadResponse",
    "SampleDatasetRequest",
    "SampleDatasetResponse",
]


class CredentialSaveRequest(BaseModel):
    """One provider's API key, on its way to the local store."""

    provider: Literal["roboflow", "kaggle", "huggingface"]
    value: SecretStr = Field(min_length=1)


class CredentialEntry(BaseModel):
    """Whether a provider has a stored key, and its masked form.

    Never carries the real value: the GUI only needs to show that a key exists
    and which one, and the download runs server-side where the value already
    is.
    """

    saved: bool
    masked: str


class CredentialsResponse(BaseModel):
    """Stored-credential status per provider, plus where the file lives."""

    providers: dict[str, CredentialEntry]
    config_dir: str


class CustomTaskActionResponse(BaseModel):
    """Outcome of hiding, unhiding or deleting a researcher-defined task."""

    key: str
    action: Literal["hidden", "unhidden", "deleted"]
    detail: str


class ColabStatus(BaseModel):
    """Where the Colab connection of one profile stands (ADR-163).

    ``account`` is the e-mail of the Google account; the token is never sent.
    """

    pinned_version: str
    installed_version: str | None
    install_state: Literal["idle", "installing", "failed"]
    install_error: str | None
    logged_in: bool
    account: str | None
    login_pending: bool


class ColabLoginStart(BaseModel):
    """The page to open in the browser; Google shows the code to paste back."""

    url: str


class ColabLoginFinishRequest(BaseModel):
    code: str = Field(min_length=1, max_length=512)


class ColabUrlSource(BaseModel):
    """A zip at a public http(s) URL, with the config's train/val/test folders inside."""

    kind: Literal["url"] = "url"
    url: str = Field(pattern=r"^https?://\S+$", max_length=2048)


class ColabProviderSource(BaseModel):
    """A public dataset the VM downloads itself; no credential leaves this machine."""

    kind: Literal["provider"] = "provider"
    provider: Literal["torchvision", "huggingface"]
    dataset: str = Field(min_length=1, max_length=200)
    limit: int | None = Field(default=None, ge=1)


class ColabDriveSource(BaseModel):
    """The form's own dataset folder, inside Google Drive for desktop (ADR-164).

    The server translates ``data.base_dir`` to the VM's
    ``/content/drive/MyDrive/...``; ``my_drive_root`` is this computer's "My
    Drive" folder when the automatic detection does not find it.
    """

    kind: Literal["drive"] = "drive"
    my_drive_root: str | None = Field(default=None, max_length=1024)
    # The folder picked in the panel's Drive browser; None keeps ``data.base_dir``.
    path: str | None = Field(default=None, max_length=1024)


class ColabRunRequest(BaseModel):
    """A classification experiment to train on Colab (ADR-163, phase 2).

    ``config`` is an ``ExperimentConfig`` as JSON. It stays a plain dict because
    the model checks that ``data.base_dir`` exists on this machine, and for a
    Colab run the dataset lives elsewhere; the route validates the rest.
    """

    config: dict[str, Any]
    source: ColabUrlSource | ColabProviderSource | ColabDriveSource = Field(
        discriminator="kind"
    )
    accelerator: Literal["T4", "L4", "A100", "H100", "G4"] = "T4"
    # Also save the run's bundle to MyDrive/VisionForge/runs/ (ADR-164).
    drive_export: bool = False


class ColabDriveContinueRequest(BaseModel):
    """The person says the Drive access was granted for this job's consent page."""

    run_id: str = Field(min_length=1, max_length=256)


class ColabDriveFolders(BaseModel):
    """One folder of this computer's "My Drive", to pick a Colab dataset (ADR-164).

    ``root`` is None when no "My Drive" folder was found here: the page then
    explains Google Drive for desktop instead of browsing. ``rel`` is the folder
    under the root, ``/``-separated; ``path`` is it on this machine and
    ``remote`` on the VM. ``folders`` holds names only, sorted, hidden ones left
    out, cut at a cap that ``truncated`` reports.
    """

    root: str | None = None
    rel: str = ""
    path: str | None = None
    remote: str | None = None
    folders: list[str] = Field(default_factory=list)
    truncated: bool = False
    # Whether "open in the file manager" works on this machine.
    can_open: bool = False


class ColabDriveOpenRequest(BaseModel):
    """A folder under "My Drive" to show in the file manager of this machine."""

    rel: str = Field(default="", max_length=1024)
    my_drive_root: str | None = Field(default=None, max_length=1024)


class ColabSessionInfo(BaseModel):
    """A runtime alive on the account; ``ours`` when VisionForge started it."""

    name: str
    hardware: str
    ours: bool


class ColabStopSessionRequest(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class ColabUsage(BaseModel):
    """The account's compute units, as ``colab usage`` reports them.

    ``hours_left`` is the balance over the current rate, so it is None while no
    runtime is allocated (the rate is then 0).
    """

    balance: float | None
    rate_per_hour: float | None
    active_assignments: int | None
    hours_left: float | None
