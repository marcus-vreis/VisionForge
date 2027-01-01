# Domain

## Core concepts

### Experiment

An experiment is a single training run defined entirely by a YAML config file.
It has a unique `name`, a `task` type, and fully specified `model`, `training`, `data`,
and `output` sections. Every experiment produces a reproducible set of outputs.

An experiment config is always validated before execution — invalid fields are rejected
by Pydantic before any GPU computation starts. The same config can be created via YAML
or via the GUI, which generates the same Pydantic object either way.

### Task

A task defines the problem type. Each task has its own config schema, trainer, metrics,
runner and GUI tab. Tasks are independent modules — adding a task does not modify existing
ones. Classification is an `ExperimentConfig` run through the `ExperimentBlock` registry;
the other four are standalone config/block/run paths (ADR-033/036/037/038, ADR-041) with
their own `/api/<task>/*` endpoints. All five write the `run.json` contract (ADR-013).

| Task | Status | Config (`utils/`) | Loss | Key metrics | Primary metric |
|---|---|---|---|---|---|
| `classification` | Implemented | `ExperimentConfig` (`config.py`) | `BCEWithLogitsLoss` / `CrossEntropyLoss` | Accuracy, F1, AUC-ROC | `accuracy` |
| `regression` | Implemented | `RegressionConfig` (`regression_config.py`) | `mse` / `mae` / `huber` | R², RMSE, MAE | `r2` |
| `detection` | Implemented | `DetectionConfig` (`detection_config.py`) | backend-owned (Ultralytics, torchvision) | mAP@50, mAP@50-95 | `map50_95` |
| `segmentation` | Implemented | `SegmentationConfig` (`segmentation_config.py`) | `cross_entropy` / `dice` / `combined` | mean IoU, Dice, pixel accuracy | `miou` |
| `anomaly` | Implemented | `AnomalyConfig` (`anomaly_config.py`) | autoencoder: reconstruction MSE; PatchCore: none (memory bank) | image AUROC, F1, threshold | `auroc` |

The task name is the URL segment (`/api/<task>/*`). In YAML, the `task` field is
`binary` or `multiclass` for classification (the subtype, below) and `detection`,
`regression`, `segmentation` or `anomaly` for the others; `visionforge run` dispatches
on it (`__main__.py`). The primary metric is what each `*Runner`
returns from `primary_metric()` (`blocks/<task>_runner.py`).

Strategies available per task (the Run column is in `gui/api/training_routes.py`, the others in `gui/api/strategy_routes.py`):

| Task | Run | K-fold | Sweep | Model comparison | Replicates | Replicated comparison |
|---|---|---|---|---|---|---|
| classification | `POST /api/experiment/run` | block `cross_validation` | blocks `grid_search`, `random_search` | block `model_comparison` | `/api/classification/replicates` | `/api/classification/replicated-comparison` |
| regression | `/api/regression/run` | `/api/regression/cv` | `/api/regression/sweep` | `/api/regression/compare` | `/api/regression/replicates` | `/api/regression/replicated-comparison` |
| segmentation | `/api/segmentation/run` | `/api/segmentation/cv` | `/api/segmentation/sweep` | `/api/segmentation/compare` | `/api/segmentation/replicates` | `/api/segmentation/replicated-comparison` |
| detection | `/api/detection/run` | `/api/detection/cv` | `/api/detection/sweep` | `/api/detection/compare` | `/api/detection/replicates` | `/api/detection/replicated-comparison` |
| anomaly | `/api/anomaly/run` | none | `/api/anomaly/sweep` | `/api/anomaly/compare` | `/api/anomaly/replicates` | `/api/anomaly/replicated-comparison` |

#### Strategy parity: GUI and `visionforge run`

Criterion 2 of `1.0.0` (`docs/ROADMAP.md`) asks for the five strategies in both the GUI
and `visionforge run` for the five tasks. Each cell below holds on both surfaces: the
HTTP route and the task panel, and the command, with a plain YAML (single run, the
classification blocks) or a `strategy:` envelope (ADR-184). `tests/test_strategy_parity.py`
asserts every cell on both surfaces without training, and fails when this table, a route,
a panel option or an envelope kind drifts from it.

<!-- strategy-parity:start -->
| Task | Single run | Replicates | Paired comparison | Sweep | K-fold |
|---|---|---|---|---|---|
| classification | yes | yes | yes | yes (blocks `grid_search`, `random_search`) | yes (block `cross_validation`) |
| regression | yes | yes | yes | yes | yes |
| segmentation | yes | yes | yes | yes | yes |
| anomaly | yes | yes | yes | refused, ADR-131: no labelled validation split to rank on (`sweep.anomaly_selection_unavailable`: 422, exit 2) | absent, out by ADR-269: training sees normal images only, so a fold measures nothing; no route, no panel option, exit 2 (`cli.cv_anomaly`) |
| detection | yes | yes | yes | yes | yes (ADR-270: folds divide the train images) |
<!-- strategy-parity:end -->

No cell differs between the two surfaces. Anomaly's K-fold is outside "where
statistically valid" (ADR-269): its training split holds normal images only and only
its test split is labelled, so a held-out fold of the training images has no anomaly
to score AUROC or F1 on; the spread between trainings comes from replicates.
Detection's K-fold, deferred by ADR-041, shipped with ADR-270. Outside the
five strategies, the single-seed model comparison (ADR-044) holds on both surfaces for
the five tasks: `/api/<task>/compare` and the envelope kind `model_comparison` for
regression, segmentation, detection and anomaly, block `model_comparison` for
classification (ADR-262); the same test file asserts it. Researcher-defined tasks have
no strategies on the command line (ADR-184).

Sweeps, comparisons and replicates are task-agnostic: they drive any task through the
`TaskRunner` Protocol (`core/task_runner.py`, ADR-041), so a new task gets them by
providing a runner.

Researcher-defined tasks (ADR-058) are a sixth, open-ended surface: a documented `.py` in
`user_tasks/` registered with `@register_task` gets a tab, `run.json` (stamped
`custom:<key>`), sweeps, replicates and replicated comparison via `CustomTaskRunner`, under
`/api/custom/{key}/*`. Config is a `BaseTaskConfig` subclass (`tasks/base.py`). Scaffold
with `visionforge new-task <key>`.

### Classification subtypes

| Subtype | `num_classes` | Loss | Output |
|---|---|---|---|
| `binary` | 1 | `BCEWithLogitsLoss` | Sigmoid |
| `multiclass` | N ≥ 2 | `CrossEntropyLoss` | Softmax |

The subtype is declared in the config and enforced at validation time.

### ExperimentBlock

A block is a self-contained unit of experimentation. It encapsulates a strategy
and exposes a standard three-method interface:

- `setup(config)` — receives the experiment config and prepares internal state
- `run()` — executes the experiment strategy
- `report()` — returns a dict of results for logging and GUI display

Blocks are composable and interchangeable. The same config can be passed to any block.

The active block is selected by the `block` field in `ExperimentConfig`
(classification only). `POST /api/experiment/run` (`_execute_experiment` in
`gui/api/execution.py`, ADR-026) instantiates the class for `classification`,
`cross_validation`, `transfer_learning`, `model_comparison`, `grid_search` or
`random_search`. `batch_prediction` and `export_onnx` are also valid `block` values
(YAML) but the GUI runs them through `POST /api/runs/{id}/batch_predict` and
`POST /api/runs/{id}/export_onnx`, which build a one-shot config for the block. The four
non-classification tasks do not use this registry: `DetectionBlock`, `RegressionBlock`,
`SegmentationBlock` and `AnomalyBlock` mirror `setup`/`run`/`report` without subclassing
`ExperimentBlock` (ADR-033/036/037/038).

### Preprocessing pipeline

A user-configurable ordered list of image filters applied **before** any
augmentation step. Each filter is one of:

- `gaussian_blur` (radius)
- `median_blur` (size, force-odd)
- `unsharp` (radius, percent, threshold)
- `edges` (Sobel via PIL FIND_EDGES)
- `emboss`
- `grayscale` (promoted back to RGB to preserve 3 channels)
- `equalize` (CLAHE approximation via `ImageOps.equalize`)
- `autocontrast` (cutoff)
- `wavelet` (1-level Haar, band ∈ {LL, LH, HL, HH})

The pipeline is part of `DataConfig.preprocessing.steps` and runs identically on
train/val/test splits. Because the schema's `PreprocessingStep` uses `extra="allow"`,
filter-specific parameters are spread flat on each step (`{kind: "gaussian_blur",
radius: 2.0}`) — the runtime extracts them as a dict and forwards to
`visionforge.core.preprocessing.apply_step`.

The pipeline is reproducible: it survives YAML export/import, appears in the
markdown model card, is shown in the run detail page, and is surfaced as a badge
(`⚗ N filtros`) in the run history list.

### Cross-validation

K-fold is available for classification (`CrossValidationBlock`, `block="cross_validation"`),
regression (`blocks/regression_cv.py`), segmentation (`blocks/segmentation_cv.py`) and
detection (`blocks/detection_cv.py`, ADR-270); anomaly has none by decision (ADR-269). It runs N independent trainings, one per fold. The
classification block produces folds with `KFold` or `StratifiedKFold` (sklearn) using only
the dataset's training split. Each fold:

1. Recomputes `normalize_mean`/`normalize_std` from the fold's training images
   only — preventing the classic data-leakage trap of computing dataset-wide
   statistics before the split.
2. Trains a fresh model with the same hyperparameters as the parent config.
3. Evaluates against the fold's validation images.

The classification report is `cv_summary.json` in `reports_dir/<experiment_name>/`,
with per-fold records (`fold`, `train_size`, `val_size`, `accuracy`, `f1`,
`best_val_loss`, `status`) and aggregate `mean_accuracy ± std_accuracy`,
`mean_f1 ± std_f1`. Regression, segmentation and detection write their own reports under
`reports_dir`.

Detection cannot select rows of an in-memory dataset: both backends read YOLO folders.
Each fold gets its own YOLO tree, hardlinks to the train split's images and labels, under
`<models_dir>/_kfold_data/`, removed when the fold ends; the fold trains like a single run
with `data.base_dir` pointed at it, so a config that reads its splits from `data.data_yaml`
is refused. The split is by image (`KFold` over the sorted paths, shuffled by `fold_seed`),
not stratified: an image holds boxes of several classes. A fold whose held-out images lack
a class is logged. Each fold's metrics are the validation row the trainer recorded for the
epoch `select_on` names (map50_95, map50, precision, recall; torchvision measures only
map50, its primary metric).

The hold-out test split is **not** consumed by CV — it stays reserved for a
final test of the chosen model.

### Run

A run is a single execution of a task (for classification, of an `ExperimentBlock`). It is fully described by a `run.json` file written by the trainer at completion (ADR-013). This file is the single source of truth for everything the GUI history tab displays. Layout for a classification run (the other tasks write their own artifacts next to `run.json`):

```
outputs/
  models/
    <experiment_name>/
      <timestamp>/            # e.g. 20260321_194000
        run.json              # full metadata (see schema below)
        best_model.pth        # best checkpoint by val metric
        loss.png  accuracy.png
        confusion_matrix.png  confusion_matrix_normalized.png
        roc_curve.png         precision_recall_curve.png
        tensorboard/          # per-epoch scalars (ADR-054)
```

The per-epoch history lives inside `run.json` (`history`); there is no separate `history.json`.

#### `run.json` schema

```json
{
  "id": "resnet50_binary_20260321_194000",
  "experiment": "resnet50_binary",
  "timestamp": "2026-03-21T19:40:00",
  "status": "completed",
  "stopped": false,
  "device_used": "cuda:0 (NVIDIA RTX 4090)",
  "environment": { "python": "...", "torch": "...", "cuda": "...", "gpu": "..." },
  "dataset_fingerprint": { "...": "..." },
  "run_dir": "outputs/models/resnet50_binary/20260321_194000",
  "class_names": ["healthy", "diseased"],
  "config": { "schema_version": 1, "data": { "preprocessing": { "steps": [...] } }, "...": "..." },
  "metrics": {
    "best_val_loss": 0.21,
    "best_epoch": 47,
    "total_epochs": 47,
    "test_accuracy": 0.92,
    "test_f1": 0.91
  },
  "history": [
    { "epoch": 1, "train_loss": 0.8, "train_accuracy": 0.65, "val_loss": 0.7, "val_accuracy": 0.71 }
  ],
  "artifacts": {
    "model": "outputs/.../best_model.pth",
    "graphics": [
      "outputs/.../loss.png",
      "outputs/.../accuracy.png",
      "outputs/.../confusion_matrix.png",
      "outputs/.../confusion_matrix_normalized.png",
      "outputs/.../roc_curve.png",
      "outputs/.../precision_recall_curve.png"
    ],
    "report": null
  },
  "warnings": [],
  "tests": [
    {
      "test_id": "test_20260522_103000_000000",
      "label": "holdout_2026",
      "base_dir": "C:/datasets/coffee_v2",
      "timestamp": "2026-05-22T10:30:00",
      "metrics": { "accuracy": 0.89, "f1": 0.88 },
      "artifacts": { "confusion_matrix": "outputs/.../tests/...png" }
    }
  ]
}
```

The GUI **Run History** tab scans `outputs/` for all `run.json` files via
`GET /api/runs` and displays them as a list of cards. Selecting a run shows
metrics, plots (with Lightbox click-to-zoom), the applied preprocessing/
augmentation pipeline, and per-model test history. A **+ testar** button calls
`POST /api/runs/{id}/test` to evaluate the saved checkpoint against a new
dataset path and append a record to `tests[]`. Continuing a stopped run keeps the
records it had and adds `before_resume: true` to each: the continuation may have
replaced the best checkpoint, so they describe the one of that moment.

`POST /api/runs/{id}/robustness` (classification only, no GUI button yet) scores
the run's own test split clean and under fixed corruptions (`core/corruptions`:
Gaussian noise, Gaussian blur, brightness, contrast and JPEG, severities 1-5,
seed 0, applied before `Normalize`). It appends one `tests[]` entry per pass, the
clean one first: the keys above plus `robustness` (`suite_id`, `perturbation`,
`severity`, `seed`, `metric`, `value`, `clean_value`, `relative_drop`) and, from
20 images on, `metric_cis` in the shape of the run-level block.

#### `run.json` contract inventory

Criterion 1 of `1.0.0` (`docs/ROADMAP.md`) asks for a stable `run.json`. This is the
inventory of what the code writes and reads today. `tests/core/test_run_json_contract.py`
holds the code to it, and `tests/core/run_json_spec.py` is the same inventory as data.
These fields are the stability guarantee (ADR-275, `docs/STABILITY.md`): a field is added
in a minor release, removed, renamed or retyped only in a major one. The record says
which version of this contract it follows in `record_version` (`core/run_record_version`):
a record without it is version 1, and a reader refuses one newer than its build.

Top-level fields of a run record and of a group record. "Present in" is what the tests
see on the records that a real one-epoch training writes (the five tasks, a
researcher-defined task, a run of a `user_models/` model and the four group kinds);
"optional" is a field that the test corpus cannot produce or that only some paths write.
"Read by" lists the consumers that the tests observe reading the field (history list and
detail, model card, the report behind the GitHub, DVC and Zenodo exports, the Hub
package, the tracker export, the bundle and `reproduce`), plus readers found by reading
the code and not asserted (evaluation routes, Grad-CAM, the MLflow, W&B and Comet
trackers, the resume check, the dataset badge, run lookup). The report, GitHub and Zenodo
consumers also copy the whole record into a public `run.json` (ADR-174), so they depend
on every field being plain JSON.

<!-- run-json-contract:start -->
| Field | Type | Present in | Written by | Read by | Since |
|---|---|---|---|---|---|
| `record_version` | integer | every run; group records | `core/run_record_version.version_header`, through `core/training_loop.run_json_header`, `tasks/engine` and `core/run_groups` | github, hub, zenodo, trackers, bundle and reproduce; also checked where the file is opened (history list and detail, model card route, resume, evaluation routes, label suspects, tracker retry, exporter plugins, dataset cleanup, group children) | unreleased (after v0.23.0) |
| `id` | string | every run; group records | `core/training_loop.run_json_header`; `tasks/engine` | run lookup | v0.1.0 |
| `experiment` | string | every run; group records | `core/training_loop.run_json_header`; `tasks/engine` | history list, history detail, model card, report, github, zenodo, bundle and reproduce, run download | v0.1.0 |
| `task` | string | runs of: custom | `tasks/engine` (`custom:<key>`) | history list, history detail, trackers, W&B, Comet, bundle and reproduce | v0.1.0 |
| `task_label` | string | runs of: custom | `tasks/engine` | history list, model card | v0.1.0 |
| `timestamp` | string | every run; group records | `core/training_loop.run_json_header`; `tasks/engine` | history list, history detail, model card, report, github | v0.1.0 |
| `status` | string | every run; group records | `core/training_loop.run_json_header`; `completed`, or `failed` through `record_fit_failure` | history list, history detail, model card, report, github, hub, trackers, job tracking | v0.1.0 |
| `stopped` | boolean | every run; group records | `core/training_loop.run_json_header`; `tasks/engine` | history list, history detail, model card, trackers, bundle and reproduce, MLflow, W&B, Comet | v0.13.0 |
| `device_used` | string | every run; group records | `core/training_loop.run_json_header`; `tasks/engine` | history detail, model card, reproduce (environment diff) | v0.1.0 |
| `environment` | object | every run; group records | `utils/environment.capture_environment` | history detail, reproduce (environment diff) | v0.1.0 |
| `runtime` | object | runs of: classification, regression, segmentation, anomaly, detection, custom_model | `core/training_loop.run_json_header` | none found | v0.18.0 |
| `dataset_fingerprint` | object | every run; group records | `core/dataset_fingerprint` | history list, history detail, resume, dataset badge, reproduce (dataset report) | v0.1.0 |
| `user_code` | object | optional | `core/user_code` (ADR-266): only a run that used a `user_tasks/` or `user_models/` file | reproduce (user-code report) | unreleased (after v0.23.0) |
| `run_dir` | string | every run; group records | `core/training_loop.run_json_header`; `tasks/engine` | history detail, model card, bundle and reproduce, job tracking | v0.1.0 |
| `class_names` | array | runs of: classification, custom_model | `core/trainer` | evaluation routes | v0.8.0 |
| `config` | object | every run; group records | the task config, `model_dump` | history list, history detail, model card, report, github, hub, trackers, bundle and reproduce, evaluation routes, Grad-CAM, detection export and test, MLflow, W&B, Comet, dataset badge | v0.1.0 |
| `metrics` | object | every run; group records | the task trainer | history list, history detail, model card, report, github, hub, reproduce (recorded values), W&B, Comet | v0.1.0 |
| `metric_cis` | object | optional | the task blocks, from per-sample test scores (absent on a tiny test split) | history detail, model card | v0.3.0 |
| `history` | array | every run; group records | the task trainer | history detail, model card, report, github, hub, trackers, MLflow, W&B, Comet | v0.1.0 |
| `artifacts` | object | every run; group records | the task trainer | history detail, model card, report, github, hub, zenodo, bundle and reproduce, evaluation routes, detection export and test | v0.1.0 |
| `tests` | array | every run; group records | the task trainer; appended by `POST /api/runs/<id>/test` and `POST /api/runs/<id>/robustness` | history detail, model card | v0.1.0 |
| `warnings` | array | every run | `run_json_tail`; `tasks/engine` | history detail | v0.9.0 |
| `block` | string | group records | `core/run_groups` (group record only) | history list, bundle and reproduce | v0.13.0 |
| `group` | object | group records | `core/run_groups` (group record only) | history list, history detail, bundle and reproduce, evaluation routes | v0.13.0 |
| `group_id` | string | optional | `core/run_groups`, on each child run of a group | history list, history detail, bundle and reproduce | v0.13.0 |
| `group_kind` | string | optional | `core/run_groups`, on each fold's run of a K-fold (`kfold`) | bundle and reproduce (refuses a fold alone) | unreleased (after v0.23.0) |
| `fold` | integer | optional | `core/run_groups`, on each fold's run of a K-fold | reproduce (the refusal of a fold) | unreleased (after v0.23.0) |
| `origin` | object | optional | `core/experiment_bundle.import_experiment_bundle` | history list | v0.21.0 |
| `error` | string | optional | `record_fit_failure`, next to `status: failed` | history detail | v0.22.0 |
| `transfer_learning` | object | optional | `blocks/transfer_learning` (that block only) | none found | v0.1.0 |
| `dataset_cleanup` | array | optional | `gui/api/upload_cleanup` (server mode, ADR-249) | history detail | unreleased (after v0.23.0) |
<!-- run-json-contract:end -->

*Since* is the first release tag whose source holds the line that writes the field,
found with `git grep` over the tags (the oldest tag is `v0.1.0`, 2026-07-29); a field no
tag holds yet is *unreleased* (after `v0.23.0`, 2026-11-24). It dates the writer, not
every task. The real records in git were written by `0.14.0`, `0.17.0`, `0.18.2` and
`0.23.0` only (`tests/core/fixtures/run_json_releases/README.md` lists them and says how
each was dated), so no record proves a field for any other release. The keys inside `environment` and the content of
`dataset_fingerprint` changed over time and are *undetermined* by release.

Inside the records, a reader depends on these names (the tests fail when one goes):

- `record_version` (the version of this contract, ADR-275), `config.schema_version`
  (the config version, ADR-039; it is not a version of `run.json`), `config.task`, `config.model.name`, `config.training.seed` and
  `config.training.epochs`. The seed of a run is `config.training.seed`; there is no
  top-level `seed`.
- `metrics.total_epochs` and `metrics.best_epoch`, and per task the names the History and
  the model card print: `test_accuracy`, `test_f1` (classification); `test_r2`,
  `test_rmse`, `test_mae` (regression); `test_miou`, `test_dice`, `test_pixel_acc`
  (segmentation); `test_auroc`, `test_image_f1` (anomaly); `map50_95`, `map50`
  (detection); the task's own names plus `test_<name>` (custom task). The full list per
  task is `METRICS_REQUIRED` in the spec.
- `history[].epoch` and the per-epoch names of each task (`HISTORY_REQUIRED`). An anomaly
  record older than ADR-241 says `val_auroc` where today it says `test_auroc`; the
  readers rename it (`core/history_keys`).
- `environment.python`, `torch`, `torchvision` and `visionforge` (compared by
  `reproduce`), `dataset_fingerprint.digest` and `method`, and `artifacts.model`,
  `graphics` and `report`.
- `user_code` is `{"hash": "sha256-lf", "files": [{"kind", "name", "file", "sha256"}]}`
  (ADR-266). `kind` is `task` or `model`, and `file` is relative to the working folder or
  a bare file name.
- `group_kind` and `fold` are on the own run.json of a K-fold's fold and of nothing else:
  `visionforge reproduce` exits 2 for such a record, because a plain training would read
  the whole train split. A fold recorded before them has only `group_id` and the
  `_fold<i>` of its name: it is reproduced with a warning and `possible_fold` in the report.

To list a record in the History, `status`, `timestamp`, `experiment`, `config` and
`metrics.total_epochs` are required: a record without one is skipped, not listed with a
made-up value.

The `group` section of a group record, by kind (`block` repeats the kind):

| Kind | Fields of `group` |
|---|---|
| `replicates` | `kind`, `metric`, `seeds`, `stopped`, `std_ddof`, `report_path`, `report_dir`, `n_requested`, `n_finished`, `seeds_finished`, `children`, `aggregates`, `metric_keys` |
| `kfold` | `kind`, `metric`, `seeds`, `stopped`, `std_ddof`, `report_path`, `report_dir`, `n_requested`, `n_finished`, `n_folds`, `children`, `aggregates`, `select_on`, `shuffle`, `fold_seed`, `metric_keys` |
| `replicated_comparison` | `kind`, `metric`, `seeds`, `stopped`, `std_ddof`, `report_path`, `report_dir`, `n_requested`, `n_finished`, `metric_direction`, `alpha`, `variants`, `comparisons`, `best_by_mean`, `ranked_by_mean`, `ranking_seeds`, `significant_pairs`, `skipped_variants`, `not_run`, `underpowered`, `power_note`, `non_finite_seeds` |
| `sweep` | `kind`, `metric`, `seeds`, `stopped`, `std_ddof`, `report_path`, `report_dir`, `n_requested`, `n_finished`, `mode`, `metric_direction`, `children`, `best_index` |

Each child in `children` has `seed`, `variant`, `status`, `run_id`, `run_dir`, `metrics`
and `error`; a K-fold child adds `fold`, `train_size` and `val_size`, and a sweep child
adds `trial_index` and `overrides`. `train_size` and `val_size` are the samples the fold
trained on and was scored on (images in detection), written for every fold that was
drawn, failed ones included, since the release after `0.24.0` (ADR-287); `visionforge
reproduce` reads the `n_te/n_tr` of its interval from them and approximates it by
`1/(K-1)` for a record without them. `select_on`, `shuffle` and `fold_seed` of a K-fold group are the ADR-268
fields: a K-fold record without one exits 2 in `visionforge reproduce`, instead of
re-running on other folds.

**What holds it.** The writers: a one-epoch CPU training of every task and group kind,
checked field by field (names, JSON types, no undeclared field). The readers: a spy
records the fields that each consumer reads and the test asserts the set, so a consumer
that starts depending on a new field, or a writer that drops a field a consumer reads,
fails. Old records: one real `0.14.0` record and one `0.23.0` record (classification,
public form), two `0.17.0` records (classification, one finished and one stopped) and
three `0.18.2` records (classification, segmentation, detection) go through every reader. A test keeps the
table above equal to the spec.

**What it does not hold.** No real record of regression or anomaly from an earlier
release is in git, and none of any task from `0.1.0` to `0.13.0`, from `0.15.0`, `0.16.0`,
`0.18.0` or `0.18.1`, or from `0.19.0` to `0.22.3`; no old group record (replicates,
K-fold, comparison, sweep) is in git either. `metric_cis` and `dataset_cleanup` are not
written on the test corpus (a tiny test split gives no interval; the cleanup is a
server-mode job); `tests/core/test_run_json_rare_fields.py` writes and reads them apart,
`metric_cis` for classification (a 20-image test split) and `dataset_cleanup`
through `upload_cleanup` and the run page, not a server job end to end;
`tests/core/test_run_json_gap_fields.py` does the same for `metric_cis` of regression,
segmentation and anomaly and holds the `tests[]` entries that `POST /api/runs/<id>/test`
appends (five tasks). `tests/core/test_run_json_yolo_and_trackers.py` trains the
Ultralytics detection backend for one epoch (from the architecture file, no download),
exports that run to ONNX, which is the only writer of `artifacts.onnx`, and sends the
record of every task through the MLflow, W&B and Comet trackers. The clients of those
three are in-memory stand-ins: the real SDKs are optional, not installed by the suite,
and not exercised. Pretrained Ultralytics weights (a download) and groups of Ultralytics
runs are not exercised either. The inventory is checked on the
platform the suite runs on.

A K-fold is a History group (ADR-123): one group `run.json` in
`<models_dir>/<name>_cv/<group_id>/`, with the folds as children (`fold`, `run_dir`) and
the mean ± std copied from the report. The same group mechanism (`core/run_groups.py`,
ADR-113, ADR-124) folds replicate sets and sweep/comparison trials. Fold metrics are
reported as `val_<name>`, never as test metrics.

Runs are stored under `output.models_dir` (default `outputs/models`) as `<experiment_name>/<timestamp>/`.

### Researcher code: `user_tasks/` and `user_models/`

What a researcher's own files can count on today, found in the code and held by tests
(`tests/tasks/test_task_api_contract.py` pins names and signatures, ADR-190;
`tests/tasks/test_user_surface_contract.py` trains what the current and earlier
templates generate). What these tests hold is the stability guarantee for researcher
code (ADR-275, `docs/STABILITY.md`); the rest of the engine is not part of it.

<!-- user-surface:start -->
**Tasks (`user_tasks/`, ADR-058).**

- *Files.* `user_tasks/<key>.py` or `user_tasks/<key>/task.py`, found by
  `load_user_tasks(directory=None)` (default `./user_tasks`). A file or a folder that
  starts with `_` is skipped, a missing folder is a no-op, and a file that fails to import
  is logged and skipped. A file is imported under `vf_user_tasks.<folder>_<name>`.
- *Registration.* `@register_task(*, key, label, accent, description="", metrics,
  primary_metric)` on a `TaskSpec[Config]` subclass. The loader refuses: a key that is not
  `[a-z][a-z0-9_]*`, a key of a built-in task (`classification`, `detection`,
  `regression`, `segmentation`, `anomaly`), an accent that is not `#rrggbb`, no metric, a
  direction other than `higher` or `lower`, and a `primary_metric` that is not one of
  `metrics`. `get_task(key, *, user_tasks_dir=None)` scans the folder on a miss.
- *Spec.* Class variable `Config` (a `BaseTaskConfig` subclass); four hooks:
  `build_model(cfg)`, `build_loaders(cfg)` returning `(train, val, test_or_None)`,
  `compute_loss(model, batch, cfg)` and `compute_metrics(model, loader, cfg)` returning
  `{name: value}`; optional Level 2 `run(cfg, ctx)` (`has_custom_run()`).
- *Config.* `BaseTaskConfig`: `schema_version`, `name`, `data` (`base_dir`, `image_size`,
  `num_workers`, `pin_memory`, `transforms`, `preprocessing`), `training` (`epochs`,
  `batch_size`, `learning_rate`, `optimizer`, `weight_decay`, `early_stopping_patience`,
  `seed`, `deterministic`, `mixed_precision`, `scheduler`), `output` and `device`.
- *Level 2 context.* `TaskRunContext`: `run_dir`, `device`, `device_label`, `emit` and
  `save_checkpoint(model, name="best_model.pth")`. The engine records the checkpoint it
  saved in `artifacts.model` (`best_model.pth` if saved, else the last one; `null` if none, ADR-276).
- *What `visionforge new-task <key> [--package] [--force]` writes.* One file, with the
  key checked against the same rules: a task `Config` with `n_samples` and
  `hidden_units`, a synthetic dataset, a small regression model and the four hooks, with
  `accent="#2dd4bf"`, `metrics={"mae": "lower"}` and `primary_metric="mae"`. It trains on
  synthetic data as written. It is written to `./user_tasks/`.
- *What a run leaves.* `run.json` with `task: "custom:<key>"`, `task_label`, the history
  rows `train_loss` and `val_<metric>`, the metrics of the validation split and, when
  `build_loaders` returns a test loader, `test_<metric>`; `best_model.pth`; the plots; and
  `user_code` with the hash of the task file (ADR-266).
- *Endpoints it gets.* `GET /api/custom/<key>/schema`, `POST /api/custom/<key>/run`,
  `/sweep` and `/replicates`.

**Models (`user_models/`, ADR-048).**

- *Files.* `user_models/*.py` (the folder only, not its subfolders), found by
  `load_user_models(directory=None)` (default `./user_models`); `_`-files are skipped, a
  missing folder is a no-op and a broken file is logged and skipped.
- *Registration.* `@register_model(name)` on `builder(num_outputs: int) -> nn.Module`;
  `name` must not be empty. `build_custom_model(name, *, num_outputs,
  user_models_dir=None)` scans the folder on a miss and raises `KeyError` listing what is
  registered. `registered_models()` and `custom_model_source(name)` read the registry.
- *Use.* `model.custom_model: <name>` in a classification, regression or segmentation
  config (detection and anomaly do not read it); the builder gets `num_classes` or
  `num_targets`. A segmentation builder must return dense logits.
- *Template.* No command writes one; the template is `user_models/example_custom_model.py`
  (`example_tiny_cnn`).
- *What a run leaves.* `config.model.custom_model`, `user_code` with `kind: "model"`, and
  the History shows `custom_model` as the architecture.
<!-- user-surface:end -->

Since: `user_tasks/`, `user_models/`, `new-task`, `--package`, `register_task`,
`TaskRunContext` and `build_custom_model` are in `v0.1.0`; `unregister_task` in `v0.16.0`;
`custom_model_source`, `import_task_file` and `user_code` are unreleased (after
`v0.23.0`). The text `new-task` writes has two generations in git: `v0.1.0` (the same
through `v0.8.0`) and `v0.9.0` (the same since); the shipped example task and model are
byte-identical since `v0.1.0`. A model of `user_models/` for segmentation and a Level 2 `run` are trained by
`tests/tasks/test_user_surface_gaps.py`; no template generates a Level 2 `run`.

### Device

VisionForge adapts to available hardware at runtime. The user installs the
correct PyTorch build for their hardware — the system never assumes GPU availability.

| Hardware | Behavior |
|---|---|
| CPU only | Full support, slower training |
| Single GPU | CUDA acceleration, automatic detection |
| Multi-GPU (single machine) | `multi_cuda`: `DataParallel` in the classification, regression and segmentation trainers (ADR-007); detection passes the GPU ids to Ultralytics. `DistributedDataParallel` is not implemented |

`DeviceConfig.kind` is `cpu`, `cuda` or `multi_cuda`; `gpu_ids` is optional. The device
actually used is recorded in `run.json` as `device_used`.

### Config and GUI relationship

Pydantic config models are the single source of truth for both YAML and GUI:

- **YAML** → `load_config(path)` (`utils/config.py`) parses, migrates `schema_version` (ADR-039) and validates the file. `visionforge run <config.yaml>` runs it; `configs/` holds one example per task.
- **Schema versions** → v1 (releases up to `0.19.x`; a file without the field is v1), v2 (`0.20.0` to `0.22.x`, ADR-158) and v3 (`0.23.0` on, ADR-242). Every step so far only moves the number: the fields it added have defaults that keep an older file running as written. `tests/utils/test_config_migration_from_releases.py` migrates the example configs of the five task families that every tag from `v0.1.0` to `v0.24.0` ships, one fixture per distinct content (v1 with and without the field, v2 and v3; only the classification example ever declared the field), plus three v1 configs that runs wrote (classification, segmentation, detection; one is the `config` of a `run.json`), and checks that every value the file wrote survives. A version bump fails that test until a real config of the version left behind is added to `tests/utils/fixtures/config_releases/`.
- **GUI** → each task panel reads its JSON Schema: `GET /api/schema` (classification), `GET /api/{detection,regression,segmentation,anomaly}/schema`, `GET /api/custom/{key}/schema` for researcher-defined tasks. Classification renders through `ParamPanel`; the other tabs through their own `*Panel` components.
- **API** → `POST /api/experiment/run` (classification) and `POST /api/<task>/run` accept JSON validated by the same Pydantic config.
- Every path produces the same config object, validated before any GPU work (ADR-002).

### Validation rules (Classification)

| Rule | Where enforced |
|---|---|
| `batch_size` must be a power of 2 | `TrainingConfig` field validator |
| `learning_rate` must be > 0 | `TrainingConfig` field validator |
| `base_dir` must exist and be a directory | `DataConfig` field validator |
| `binary` requires `num_classes=1` | `ExperimentConfig` model validator |
| `multiclass` requires `num_classes>=2` | `ExperimentConfig` model validator |
| YAML must be a mapping (not list or empty) | `load_config()` |
