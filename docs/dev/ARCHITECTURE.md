# Architecture

## Overview

VisionForge is a Python package (`src/visionforge/`) plus a React SPA served by it. Import direction is one-way; see [Boundaries](#boundaries) for the rule and its exceptions.

```
┌─────────────────────────────────────────────────────┐
│               React SPA (browser)                    │
│  TabBar · one panel per task · History · Queue       │
└─────────────────────┬───────────────────────────────┘
                      │ HTTP + SSE
┌─────────────────────▼───────────────────────────────┐
│     gui/  — FastAPI, same Python process             │
│  /api/schema · /api/experiment/* · /api/<task>/*     │
│  /api/runs/* · /api/dataset/* · /api/custom/{key}/*  │
└───────────┬─────────────────────────────┬───────────┘
            │ direct import               │ direct import
┌───────────▼───────────────┐   ┌─────────▼───────────┐
│ blocks/ — strategies      │   │ tasks/ — researcher │
│ ExperimentBlock subclasses│   │ tasks (user_tasks/) │
│ standalone task blocks    │   │ TaskSpec · engine   │
│ <task>_runner.py          │   │ CustomTaskRunner    │
└───────────┬───────────────┘   └─────────┬───────────┘
            │                             │
┌───────────▼─────────────────────────────▼───────────┐
│  core/ — trainers, data, evaluators, orchestrators   │
│  sweep · comparison · replicates · TaskRunner        │
└───────────┬─────────────────────────────────────────┘
            │
┌───────────▼───────────────┐
│ models/ — model factories │
└───────────┬───────────────┘
            │
┌───────────▼─────────────────────────────────────────┐
│ utils/ — config trees, logger, device, environment   │
└─────────────────────────────────────────────────────┘
        write-only:  outputs/models · logs · reports
```

## Modules

`__main__.py` is the `visionforge` command line entry point (`python -m visionforge`): argument parsing and dispatch to the commands described below.

### `utils/`

Foundational utilities. No module-level import of another VisionForge package; the lazy inward imports are listed under [Boundaries](#boundaries).

| Module | Responsibility |
|---|---|
| `logger.py` | Centralized loguru setup. Two sinks: colored terminal + rotating file. Call `setup_logger()` once from the entry point. |
| `config.py` | Pydantic v2 models for experiment configuration. `load_config(path)` reads a YAML file and validates all fields before any training starts. `model_json_schema()` drives the GUI config form. |
| `paths.py` | Portable run-name validation shared by all task configs and group identifiers. Names stay single directory components; configured output roots remain explicit paths. |
| `cuda.py` | Runtime device detection. `check_cuda()` returns a `CUDAInfo` snapshot including a `GPUDevice` per visible GPU. Adapts transparently to CPU, single GPU, or multi-GPU and logs device name + CUDA version on startup. |
| `<task>_config.py` | One standalone Pydantic config tree per non-classification task (`detection_config.py`, `regression_config.py`, `segmentation_config.py`, `anomaly_config.py`) per ADR-033/036/037/038, reusing the shared `OutputConfig`/`DeviceConfig`/`TransformConfig` blocks from `config.py`. |
| `environment.py` | The `run.json` environment block (ADR-057/135): library versions, CUDA/cuDNN, GPU model and the imported source checkout's Git revision/dirty flag. Unavailable source identity is explicit. |
| `doctor.py` | `visionforge doctor` — inspects the machine and prints the exact torch install line for it (torch is user-managed per ADR-005). |
| `cli_strategies.py` | `visionforge run` with a `strategy:` envelope — replicates, paired comparison, sweep, K-fold and the single-seed model comparison through the same `core/` orchestrators and `core/run_groups.py` `finish_*` functions as the GUI (ADR-184, ADR-262). |
| `cli_server.py` | `visionforge server` (`people`, `export`, `remove`): parses the operator's commands, prints the table or JSON and the exit status; the work is in `gui/server_admin.py` (ADR-257). |
| `messages.py` | Server-written texts in the language of the request (`tr(key, **params)`, ADR-116). |
| `workers.py` · `credentials.py` · `redact.py` | DataLoader worker budget; local store for dataset-provider API keys; masking of credentials before text is shown or logged. |
| `third_party_privacy.py` | Switches off the usage telemetry of the bundled third-party SDKs once, before any of them is imported; never overrides a value the user already set (ADR-120, ADR-170). |
| `wandb_names.py` | The W&B project and entity name check, kept out of `core/` so the profile settings validate names without importing torch (ADR-172). |
| `comet_names.py` | The Comet workspace and project name check (lower case only), kept out of `core/` for the same reason (ADR-200). |
| `selftest.py` · `selftest_data.py` | `visionforge selftest` (ADR-060) — builds tiny synthetic datasets in each task's real on-disk layout, starts the real API on an ephemeral socket, and trains every (task, strategy) pair through the same endpoints the browser uses, checking the report shape and the SSE contract. The answer to "does this install actually train?". |

### `models/`

Imports `utils/` only.

| Module | Responsibility |
|---|---|
| `factory.py` | `ModelFactory` and the shared helpers `build_backbone`, `replace_final_layer`, `final_linear`, `load_local_weights`. Instantiates classification CNNs from a `ModelConfig`; handles pretrained weights and the final layer. Routes to the custom registry when `model.custom_model` is set. |
| `regression_factory.py` · `segmentation_factory.py` · `anomaly_factory.py` · `detection_factory.py` | Per-task model builders: CNN + linear head; DeepLabV3/FCN/LR-ASPP/U-Net (`segmentation_logits` normalizes outputs); `ConvAutoencoder` and `PatchCore`; torchvision detectors with a resized head (the Ultralytics backend is built inside `DetectionTrainer`). |
| `registry.py` | Custom-model registry (ADR-048/049) — `@register_model` + `load_user_models()` discover user architectures dropped into `user_models/`; `build_custom_model(name, num_outputs=…)` instantiates them. Serves the classification, regression and segmentation factories. Local-first: imports the user's own Python, nothing networked. |
| `timm_source.py` | timm backbone source (ADR-051) — `build_timm_model(name, num_outputs=…, pretrained=…)` wraps `timm.create_model` with a lazy import. Selected via `model.timm_model` (classification + regression). timm is a base dependency (ADR-106); the `timm` extra in `pyproject.toml` is empty and kept only so old install lines resolve. |

### `core/`

Imports `utils/`, plus `models/` from the four non-classification trainers (see [Boundaries](#boundaries)).

| Module | Responsibility |
|---|---|
| `trainer.py` | Classification training loop with early stopping, best-model checkpointing, per-epoch history (incl. train+val accuracy) and DataParallel multi-GPU support. `resolve_device()` honours `DeviceConfig` and records the actual device used in `run.json` (`device_used` field), with a CPU fallback when CUDA is requested but unavailable. |
| `data.py` | `DataModule` — wraps `ImageFolder`, applies transforms and augmentation, returns train/val/test `DataLoader`s. The preprocessing pipeline is bound via a top-level `_PreprocessingTransform` class so it stays picklable for `spawn` DataLoader workers (ADR-030). |
| `evaluator.py` | Computes Accuracy, F1, AUC-ROC, Precision, Recall, confusion matrix, classification report, and preserves per-sample `y_true` / `y_score` / `y_proba_full` arrays for downstream ROC and PR plotting. |
| `plotter.py` | `MetricsPlotter` — generates loss, accuracy, raw confusion matrix, normalized confusion matrix, ROC curve, and precision-recall curve PNGs via matplotlib/seaborn (Agg backend, no display needed). |
| `mlflow_tracking.py` | Optional local SQLite exporter for GUI training runs (classification live, the other tasks from their finished `run.json`, ADR-197). Profile settings are captured on submission, epoch history is reconciled on retry, and the block exports the evaluated record (ADR-170). |
| `checkpoint_paths.py` | Local paths and address credentials out of a `.pt`/`.pth` copy before the Hub upload or the DVC export, rewritten in the pickle stream without unpickling (ADR-288). |
| `hub_export.py` | Local preview and explicit upload of a bounded package (checkpoint, sanitised metrics, model card, manifest) to a verified private Hugging Face Hub repository. The token comes only from the selected profile (ADR-171). |
| `github_export.py` | A run's record without weights (README report, public run.json, charts) committed in one commit to an existing private GitHub repository with the profile's token (ADR-175). |
| `zenodo_export.py` | An unpublished Zenodo draft of a run: previews the public bundle, creates an empty deposition and uploads the bundle to its bucket with the profile's token, never publishing; zenodo.org and the sandbox are separate sites (ADR-174). |
| `dvc_export.py` | A run versioned with DVC in a local git repository: the ADR-175 folder plus `params.yaml`, `metrics.json`, `history.csv` and a stage-less `dvc.yaml` in git, the weights through `dvc add`, one commit of that folder and `dvc push` to the default remote; runs the real git and DVC (ADR-176). |
| `run_report.py` | A run as a folder of text shared by the GitHub and DVC exporters: README report from run.json, public run.json, charts (ADR-175, ADR-176). |
| `public_run_record.py` | Reduces every local path in a run record to its final name and takes the user and password out of its addresses, for the public bundle and the GitHub and DVC packages; the Hub checkpoint and the trackers share its rules (ADR-174). |
| `wandb_tracking.py` | Optional Weights & Biases exporter of GUI training runs, every task (ADR-197). Confirms or creates a private project over GraphQL with the profile's key, then logs public parameters, epoch metrics and the final public metrics, with git, code, console and machine metadata off (ADR-172). |
| `comet_tracking.py` | Optional Comet exporter of GUI training runs, every task, on the W&B contract. Confirms or creates a private project with the profile's key, turns off the SDK's auto-logging, Sentry and internal reports before importing it, passes every collector as an explicit `False`, and records the last confirmed epoch so a retry adds only the rest (ADR-200). |
| `tracking_privacy.py` | The public projection every tracker shares: config parameters without secrets, paths or address credentials, and the known metric names (ADR-170, ADR-171, ADR-172). |
| `code_tour.py` | The "Code" tab of the training sheet: the source of the functions a classification training runs, read with `inspect`, with notes anchored on line text and marked by the run's settings (ADR-173). |
| `custom_code_tour.py` | The "Code" tab for a researcher's own task: the source of its registered `TaskSpec` hooks (loaders, model, loss, metrics, and its own `run` at Level 2), read with `inspect` without running them; on a server a job's child reads the language-free parts and the server words them (ADR-173, ADR-058, ADR-255). |
| `run_trackers.py` | `RunTracker` protocol and `TrackerFactory`: how the trainer and the classification block drive any number of exporters. |
| `tracking.py` | `TensorBoardLogger` (ADR-054) — best-effort per-epoch scalar logging to `<run_dir>/tensorboard/`. TensorBoard ships with the package (ADR-106); the logger degrades to a no-op if the import fails. Wired into all five trainers and `tasks/engine.py`. |
| `replicates.py` | Multi-seed replicates over the `TaskRunner` handle (ADR-056) — trains the same config once per seed and aggregates every metric into n/mean/std/min/max/95% CI (Student-t). Exposed as `POST /api/<task>/replicates` for all five tasks and `POST /api/custom/{key}/replicates`; report persisted to `outputs/reports`. |
| `task_runner.py` | The `TaskRunner` Protocol (ADR-041) — `config_type` / `run(cfg)` / `metrics(result)` / `primary_metric()`. Every generic orchestrator (comparison, sweep, replicates, replicated comparison) drives tasks through this handle alone, which is why adding a task costs no orchestrator code. |
| `comparison.py` | Model comparison (ADR-044) — trains N architectures on one dataset and ranks them through the runner handle. |
| `sweep.py` | Hyperparameter sweep (ADR-045/052) — grid, random or Optuna TPE over any config field by dot-path; emits `trial_start`/`trial_end` so the live monitor tracks real progress. |
| `replicated_comparison.py` | N seeds x M variants, then a paired test (ADR-061) — the honest form of "A beats B". Every variant trains on the *same* seed list; failed variants stay visible in the report instead of vanishing from the matrix. |
| `significance.py` | Paired significance testing (ADR-061) — paired t / Wilcoxon chosen and *justified* per comparison, Cohen's `d_z`, an interval of the difference that inverts the chosen test (Student t or Hodges-Lehmann, ADR-187), Holm-Bonferroni across the family, and `min_achievable_p` so an underpowered "not significant" is never read as "no effect". |
| `metric_vocabulary.py` | Which way a metric improves and whether it is non-negative, by name, for metrics no task declared: the tokens `infer_direction` and `metric_domain` read, mirrored by the GUI's `compare-metrics.ts` and compared to it by a test (#168). |
| `latex_export.py` | Paper-ready `booktabs` tables (ADR-061) for replicates / sweep / K-fold / paired comparison / single-seed model comparison reports, written beside the JSON and CSV. Table notes state what each interval covers and which correction was applied. |
| `dataset_fingerprint.py` | `dataset_fingerprint` in every `run.json` (ADR-061) — sha256 over the sorted path+size manifest of `data.base_dir`, so "same dataset" becomes checkable. Records the method used, because `manifest` cannot see a same-size edit and `content` can. |
| `dataset_audit.py` | Read-only cross-split SHA-256 duplicate checks and explicit group manifests (ADR-136), and on request visual near-duplicates (ADR-228). Classification CV consumes the same mapping with GroupKFold/StratifiedGroupKFold. |
| `dataset_audit_layouts.py` | Where each task keeps its split images for the audit (ADR-230): split folders, a YOLO root (`images/<split>` or `<split>/images`), or one regression CSV per split listing the images. |
| `label_suspects.py` | Suspicious labels by confident learning (ADR-237): per-class thresholds as mean self-confidence, the confident label of each image, the suspects ranked by the probability left to the given label, and the confident joint whose largest off-diagonal cells are the pairs of classes the model takes for each other. Reads batch-prediction CSVs over class folders. |
| `corruptions.py` · `robustness.py` | The robustness suite (ADR-286): five deterministic corruptions of a `[0, 1]` image (Gaussian noise, Gaussian blur, brightness, contrast, JPEG; severities 1-5, 0 is the identity; noise seeded per image position), and the loop that corrupts each batch before `Normalize` and scores it with `Evaluator` and `bootstrap_eval_cis`, clean pass first. |
| `mask_stats.py` | What the masks of a segmentation dataset hold (ADR-234): images and masks without a partner, size mismatches and color masks, the pixel share of each class id per split, ids outside the classes, the coverage of each mask and connected regions below 0.01% of their image. Runs as an explorer job and its last result is kept. |
| `anomaly_stats.py` | What an anomaly dataset holds (ADR-236): images per group (train normal, test normal, each defect kind), extra folders under train, sizes and color modes per group against training's, training images that look like a defect image and normal test images that look like a training image (dHash), and defect images without a ground-truth mask. Runs as an explorer job and its last result is kept. |
| `class_similarity.py` | Which classes of a classification dataset look alike before training (ADR-239): ImageNet resnet18 features of up to 200 images per class, each image's nearest other image, the share of each class whose nearest image is of another class, centroid cosine, and the images where two classes meet. Runs as an explorer job and its last result is kept. |
| `box_stats.py` | What the boxes of a YOLO dataset look like (ADR-233): boxes per image, images without a box, COCO small/medium/large on the pixel area, aspect ratio, a 10×10 heatmap of the centers, classes seen together and the rows training would not read as a box. Fed by the integrity scan, which already opens each image for its size. |
| `image_quality.py` | Brightness, contrast and sharpness of each image (ADR-238): grayscale at most 256 px, mean, standard deviation and Laplacian variance, and the images outside Tukey's fences over the dataset (too dark, too bright, flat, blurry). Fed by the integrity scan's first pass and by the mask, target and anomaly analyses (ADR-240). |
| `target_stats.py` | What the targets of a regression dataset look like (ADR-235): per target and split the count, blank or non-numeric cells, mean, std, quartiles and a histogram on shared bins; outliers by Tukey's rule on the training split; the shift of validation and test from training in training standard deviations; Pearson's r between targets; and listed images that do not exist. Runs as an explorer job and its last result is kept. |
| `split_balance.py` | Whether the splits share the class mix (ADR-232): per class the gap between its largest and smallest share, classes missing from a split, the imbalance ratio per split and Cramér's V of the split-by-class table, from the explorer's counts alone. |
| `scan_store.py` | The Laboratory's last finished integrity scan of each dataset, kept as JSON outside the dataset with a signature (path, labels, size, mtime of every image) that marks it stale when the dataset changes (ADR-231). |
| `pin_memory.py` | `effective_pin_memory` / `pin_memory_for`: the DataLoader sites pin host memory only when the run trains on CUDA, so a CPU run keeps `pin_memory: true` in its config without the PyTorch warning. |
| `history_keys.py` | Reads a saved run's per-epoch history under today's names: anomaly's old `val_auroc` becomes `test_auroc` (ADR-241). The one place the old name is known on the server. |
| `near_duplicates.py` | 64-bit difference hash and the band index that groups visual near-copies across splits for the audit (ADR-228). |
| `experiment_bundle.py` | Contained experiment records (ADR-135): allowlisted run artifacts in a ZIP with a SHA-256/size manifest, atomic export without overwrite, verification without extraction. CLI: `bundle` and `verify-bundle`. |
| `exporter_plugins.py` | Third-party run exporters (ADR-244): the `RunExporter` protocol, `ExportResult`, `discover_exporters()` over the `visionforge.exporters` entry-point group (a broken plugin is a warning, never fatal). CLI: `export`, in `cli_export.py`. |
| `reproduce.py` | Independent bundle reproduction (CLI `reproduce`): verifies a bundle, reads its run.json from the ZIP, picks the seed (single run or replicate group), points the config at a local dataset, trains through the `visionforge run` runner dispatcher it is handed, and compares the result with the recorded values; the verdict uses the 95% prediction interval of one seed (from the group's recorded n/mean/std), the recorded ci95 of the mean is shown for context. A researcher-defined task is planned as `custom:<key>` and trained from the local `user_tasks/` through `cli_strategies.reproduce_runner_for` (ADR-259). A paired comparison re-trains every variant (recorded overrides) on one seed they all finished and judges each pair's difference against the prediction interval of one paired difference, rebuilt from the group's children with a Bonferroni split over the pairs; each variant's own check is reported beside it (ADR-260). The report's `user_code` compares the hash of the task and custom-model files recorded in run.json with the ones the new runs wrote (`user_code.py`, ADR-266); it is information and never changes the verdict. A sweep (or a single-seed model comparison, recorded as one) re-trains its winner (`best_index`, recorded overrides) on the winner's seed and reports the delta of the metrics it was ranked by, with no verdict (ADR-267). A regression, segmentation or detection K-fold runs again on its recorded folds (`select_on`, `shuffle`, `fold_seed` from the group) through the K-fold runner it is handed (`cli_strategies.reproduce_kfold`), and each metric's new mean is judged by a Nadeau–Bengio corrected prediction interval of a K-fold mean, reported as provisional, with `n_te/n_tr` averaged over the `train_size`/`val_size` the group records per fold, or `1/(K-1)` when it records none (`test_train_ratio_source`, ADR-287); a group written without those keys is refused (ADR-268). A classification K-fold follows the same rule through its `cross_validation` block; its `stratified` and `group_manifest` come from the recorded config, which must agree with the group (`check_classification_kfold`, ADR-271). A classification sweep (`grid_search`, `random_search`, `model_comparison`) follows ADR-267's rule: its winner trains as a plain classification run, a grid or random search is compared on the `best_val_loss`, `test_accuracy` and `test_f1` its children record, and a record whose block, mode or winner do not agree is refused (`check_classification_sweep`, ADR-273). |
| `reproduce_dataset.py` | The record's dataset fingerprint against the new runs' in `reproduce`'s report (`dataset`: `same`, `different`, `unknown` with the reason); information only (ADR-210) |
| `user_code.py` | Hash of the researcher's own code in run.json (ADR-266): the SHA-256 (CRLF read as LF) of the `user_tasks/` task file and the `user_models/` custom-model file a run used, written by `run_json_header` and the custom-task engine, merged by `run_groups`, and compared by `reproduce` (report only). |
| `run_record_version.py` | The version of the `run.json` contract (ADR-275): `record_version`, stamped first by every writer; a record without it is 1, and every reader that opens a run.json refuses a newer one. |
| `run_record_file.py` | Writes `run.json` whole or not at all (`write_run_record`), and adds test entries to the record as it is on disk, so a test does not undo what another one recorded meanwhile (`append_run_tests`, ADR-286). |
| `resume_provenance.py` | Compare a resumed run's recorded dataset fingerprint before native training; reject confirmed changes and warn when legacy identity cannot be verified (ADR-134). |
| `preprocessing.py` | The filter pipeline (blur, edges, wavelet, CLAHE…) shared by every task, applied before augmentation and normalization. |
| `gradcam.py` · `onnx_export.py` · `batch_predict.py` | Post-training tooling: explainability heatmaps, ONNX export with a latency benchmark, and batch inference to CSV. |
| `<task>_data.py` · `<task>_trainer.py` | One pair per standalone task per ADR-033/036/037/038: `regression_data.py`, `segmentation_data.py` and `segmentation_trainer.py`, `anomaly_data.py` and `anomaly_trainer.py`, and for detection `detection_data.py` (Ultralytics `data.yaml`), `detection_dataset.py` (YOLO-format adapter for torchvision), `detection_images.py` (whether a split has an image the trainer reads), `detection_metrics.py` (mAP@0.5) and `detection_trainer.py`. A new task adds files here and never edits existing ones. |
| `run_groups.py` | Replicate sets, K-folds, sweeps and comparisons as History groups (ADR-113, ADR-123, ADR-124): one group `run.json` per job in `<models_dir>/<name>_<suffix>/<group_id>/`, children tagged with `group_id`. |
| `strict_json.py` | `json_safe` and `dumps_strict`: result files (comparison, K-fold and group summaries, group `run.json`) write NaN and infinity as `null`, so any JSON parser reads them (ADR-061). |
| `training_loop.py` · `trial_name.py` | Shared training lifecycle helpers with explicit task-specific inputs; per-trial experiment names for sweeps that carry the value each trial varies (for example `_lr0.002`). |
| `lone_batch.py` | `settle_lone_batch`: before the first epoch of a segmentation or regression training with one image over its batches, asks a CPU copy of the model whether it trains on one image, and drops that batch only if it does not (ADR-050). |
| `live_confusion.py` · `live_insights.py` | Live "Results" tab while a classifier trains: the validation confusion of each epoch (ADR-161) and Grad-CAM of a few fixed validation images that leaves the training history unchanged (ADR-162). |
| `cancellation.py` · `resume.py` · `loader_lifecycle.py` | Cooperative stop signal; epoch-boundary resume including RNG and loader generators (ADR-134). Explicit resume rejects unusable state before training setup (ADR-138); optional capability probes return `None`. Deterministic shutdown of DataLoader worker pools. Native runs record effective worker counts in `run.json.runtime`. |
| `training_health.py` · `metric_ci.py` · `image_size.py` · `learning_rate.py` · `materialized_dataset.py` | Warnings for runs that produced a number instead of a result; bootstrap CIs for one run's test metrics (ADR-074/076); suggested resolution and learning rate; filtered on-disk dataset copies for backends that own their pipeline (ADR-084, ADR-130). |

### `tasks/` — researcher-defined tasks (ADR-058)

Imports `core/` and `utils/`; used by `gui/` and lazily by `utils/selftest.py`. The "sixth task" surface: a researcher drops one documented `.py` into
`user_tasks/` and gets a real GUI tab, the live monitor, run history,
`run.json` provenance, sweeps and replicates — without writing React,
FastAPI or a training loop.

| Module | Responsibility |
|---|---|
| `base.py` | `BaseTaskConfig` (composes the shared training/data/output/device blocks) and the generic `TaskSpec[ConfigT]` ABC: four Level-1 hooks (`build_model`, `build_loaders`, `compute_loss`, `compute_metrics`) plus a `run(cfg, ctx)` escape hatch for training that is not epoch-shaped. Torch appears only under `TYPE_CHECKING`, so schema generation needs no hardware extra. |
| `registry.py` | `@register_task` (key, label, accent colour, metric names + directions) and `user_tasks/` discovery, mirroring the proven `user_models/` pattern. Built-in keys are reserved; a broken user file logs a warning and is skipped rather than crashing discovery. |
| `engine.py` | `GenericTaskEngine` — the loop VisionForge owns: seeding, device resolution, AMP, early stopping, direction-aware best checkpoint, SSE events, TensorBoard, metric curve and the `run.json` contract stamped `custom:<key>`. |
| `runner.py` | `CustomTaskRunner` — wraps the engine behind the `TaskRunner` handle so custom tasks get sweeps, replicates and replicated comparison from the same orchestrators the built-ins use. |
| `manage.py` | Hide, unhide and delete a `user_tasks/` file (`/api/custom/{key}/hide`, `/unhide`, `DELETE /api/custom/{key}`). |
| `scaffold.py` | `visionforge new-task <key>` — writes a commented template that **trains out of the box** on synthetic data, so the tab is live before the researcher writes anything. |

### `blocks/`

Imports `core/`, `models/` and `utils/`. Three kinds of module:

**Classification strategies** implement the `ExperimentBlock` ABC (`blocks/base.py`) over `ExperimentConfig`:

```python
class ExperimentBlock(ABC):
    def setup(self, config: ExperimentConfig) -> None: ...
    def run(self) -> None: ...
    def report(self) -> dict: ...
```

`BlockRegistry.discover()` lists the concrete `ExperimentBlock` subclasses. Dispatch is not by registry: `_execute_experiment` in `gui/api/execution.py` reads `config.block` (ADR-026).

| Block | `config.block` | Dispatched by | Description |
|---|---|---|---|
| `ClassificationBlock` | `classification` | `POST /api/experiment/run` | End-to-end classification: ModelFactory + DataModule + Trainer + Evaluator + Plotter. |
| `CrossValidationBlock` | `cross_validation` | `POST /api/experiment/run` | K-Fold and Stratified K-Fold with per-fold metrics. |
| `GridSearchBlock` | `grid_search` | `POST /api/experiment/run` | Exhaustive sweep over hyperparameter combinations (ADR-031). |
| `RandomSearchBlock` | `random_search` | `POST /api/experiment/run` | Random sampling: `uniform`/`log_uniform`/`choice` per param, `n_trials`, `seed`. |
| `TransferLearningBlock` | `transfer_learning` | `POST /api/experiment/run` | Feature extraction vs fine-tuning with frozen layers and a backbone LR multiplier. |
| `ModelComparisonBlock` | `model_comparison` | `POST /api/experiment/run` | Trains N architectures with identical config and ranks them by a chosen metric. |
| `BatchPredictionBlock` | `batch_prediction` | `POST /api/runs/{id}/batch_predict` | Inference on an image folder, CSV output. |
| `ExportONNXBlock` | `export_onnx` | `POST /api/runs/{id}/export_onnx` | ONNX export with optional inference validation and latency benchmark. |

Blocks that run N sub-trainings (`grid_search`, `random_search`, `model_comparison`, `cross_validation`) forward each inner epoch with trial context, bracketed by `trial_start`/`trial_end` events.

**Standalone task blocks** (ADR-033/036/037/038) mirror `setup`/`run`/`report` over their own config tree and do **not** subclass `ExperimentBlock`: `DetectionBlock`, `RegressionBlock`, `SegmentationBlock`, `AnomalyBlock`. Each is dispatched by its `/api/<task>/run` endpoint.

**Runners and K-fold helpers** (ADR-041): `classification_runner.py`, `detection_runner.py`, `regression_runner.py`, `segmentation_runner.py` and `anomaly_runner.py` each hold a `*Runner` that satisfies the `TaskRunner` Protocol (`core/task_runner.py`). Their `primary_metric()` is `accuracy`, `map50_95`, `r2`, `miou` and `auroc`. `regression_cv.py`, `segmentation_cv.py` and `detection_cv.py` provide `run_regression_cross_validation`, `run_segmentation_cross_validation` and `run_detection_cross_validation` (`/api/{regression,segmentation,detection}/cv`; detection builds one YOLO tree per fold, ADR-270); `_search_utils.py` is shared by the two search blocks and `_cv_common.py` holds the fold loaders, reporting and execution shared by the standalone task CV.

### Task support matrix

| Task | Config | Block | Runner | K-fold | Sweep / compare / replicates |
|---|---|---|---|---|---|
| classification | `utils/config.py` | `ClassificationBlock` + strategy blocks | `ClassificationRunner` | `CrossValidationBlock` | blocks `grid_search`, `random_search`, `model_comparison`; `/api/classification/{replicates,replicated-comparison}` |
| regression | `utils/regression_config.py` | `RegressionBlock` | `RegressionRunner` | `regression_cv.py` | `/api/regression/{sweep,compare,replicates,replicated-comparison}` |
| segmentation | `utils/segmentation_config.py` | `SegmentationBlock` | `SegmentationRunner` | `segmentation_cv.py` | `/api/segmentation/{sweep,compare,replicates,replicated-comparison}` |
| detection | `utils/detection_config.py` | `DetectionBlock` | `DetectionRunner` | none | `/api/detection/{sweep,compare,replicates,replicated-comparison}` |
| anomaly | `utils/anomaly_config.py` | `AnomalyBlock` | `AnomalyRunner` | none | `/api/anomaly/{sweep,compare,replicates,replicated-comparison}` |
| custom (`user_tasks/`) | `BaseTaskConfig` subclass | `GenericTaskEngine` | `CustomTaskRunner` | none | `/api/custom/{key}/{sweep,replicates,replicated-comparison}` |

### `gui/`

Imports `blocks/`, `tasks/`, `core/`, `models/` and `utils/`. React + shadcn/ui frontend served by FastAPI in the same Python process. Training runs off the event loop so the API stays responsive while PyTorch uses the GPU; jobs share a FIFO queue (ADR-075).

| Module | Responsibility |
|---|---|
| `server.py` | FastAPI application. Mounts `api/routes.py` and serves the pre-built SPA from `static/`, confined to the resolved SPA root (ADR-127). Also serves `GET /api/health` and applies `security.py`. Entry point behind `visionforge gui`. |
| `preflight.py` | `visionforge gui --check`: server import, SPA build, `/api/health` called in-process and port free, one `[OK]`/`[FAIL]` line each; never binds or serves. `--smoke` adds one line: the real app under uvicorn on an ephemeral 127.0.0.1 port, GET `/api/health`, clean shutdown (15 s bound), never the chosen port or a browser. |
| `api/routes.py` | REST router, prefix `/api`, which includes the routers split out of it in the order the routes were defined (ADR-132). Owns the profile lookup (`current_profile`, `_MODELS_DIR`, `_PROFILES_DIR`) and the run lookup (`_find_run_dir`) the routers receive. Still defines: `GET /api/schema`; per-run actions (`/api/runs/{id}/{reveal,mlflow/retry,resume,export_md}`); `GET /api/artifacts/{file_path}`. |
| `api/schemas.py` | Pydantic request/response models for the routes above. |
| `api/label_suspects_run.py` | Suspicious labels of a classification run (ADR-237): predicts each requested split with the run's checkpoint through the batch prediction block, finds the suspects and keeps the CSVs and the report in `<run_dir>/label_suspects/`. |
| `api/robustness_run.py` | Robustness suite of a classification run (ADR-286): scores the run's own test split clean and under each corruption and severity requested, and appends one `tests[]` entry per pass with `robustness` and `metric_cis`. |
| `api/evaluation_routes.py` | Per-run evaluation split out of `routes.py`: `POST /api/runs/{id}/test`, `/robustness`, `/gradcam`, `/batch_predict`, `/export_onnx`, with the run lookup and profile injected (#204). On a server each refuses a run whose recorded checkpoint is outside its owner's folder (ADR-218). |
| `api/error_messages.py` | The language frame of errors (ADR-191): `unexpected_error` words an unanticipated 500 as a catalog sentence ending in `Type: message`, and the app's `RequestValidationError` handler translates the `msg` of common Pydantic error types per `X-VF-Lang`. |
| `api/execution.py` | Sole owner of the run queue's lanes and of every started job's state (event log, stop token, run dict), and the classification executor `_execute_experiment`; no FastAPI import (ADR-185). |
| `api/job_process.py` · `api/job_worker.py` | A server job's block in a child Python: one training of each task, and every classification `block`, K-fold, searches and model comparison included (ADR-251). Scrubbed environment, temporary working folder, JSON-lines events and stop over pipes, kill past the grace (`job_process`, server side); the child's entry point, `python -m visionforge.gui.api.job_worker` (ADR-248). |
| `api/job_wrapper.py` | The operator's sandbox command in front of that child (ADR-254): `VISIONFORGE_JOB_WRAPPER` split into words and checked at start, and the three variables that tell it the job's working, runs and dataset folders (bound by `_submit_job`). `deploy/server/job-sandbox-bwrap.sh` is the Linux reference. |
| `api/job_call.py` · `api/job_wire.py` | A strategy's orchestrator call (`run_model_comparison`, `run_sweep`, a task's K-fold front, `run_replicates`, `run_replicated_comparison`) in the same child for a server job, in a worker thread otherwise (`call_in_job`); the arguments and the result cross as tagged JSON (`job_wire`: paths, tuples, int keys, a config pinned to the server's folder, a runner rebuilt from its class, the child's own token and event pump), never pickled. The report and the History group stay in the server (ADR-252). |
| `api/execution_routes.py` | Reads that state and commands the lanes: `GET /api/experiment/{status,events,result/{id}}`, `GET /api/queue`, `DELETE /api/queue/{id}` (ADR-185). |
| `api/submission.py` | `_submit_job`, the one way into the queue (GPU check, the page's language, the training stack loaded off the loop), and the `X-VF-Profile` dependency of the split-out routers; holds no state (ADR-196). |
| `api/training_routes.py` | Starting one run: `POST /api/experiment/run` and `/api/{detection,regression,segmentation,anomaly}/{schema,run}`, the dataset checks at submit time and the standalone tasks' executors (ADR-196). |
| `api/colab_run_routes.py` | `POST /api/colab/experiment/run` and `/api/colab/drive/continue`, the Colab executor, and the Colab objects that live as long as the server (CLI, logins, jobs, Drive consents) (ADR-196). |
| `api/custom_task_routes.py` | `GET /api/tasks` and `/api/custom/{key}` (hide, unhide, delete, schema, run), with the custom-task executor (ADR-196). |
| `api/strategy_routes.py` · `api/strategies.py` | The strategies: `POST /api/{detection,regression,segmentation,anomaly}/{compare,sweep,replicates,replicated-comparison}`, `/api/{regression,segmentation,detection}/cv`, `/api/classification/{replicates,replicated-comparison}` and `/api/custom/{key}/{sweep,replicates,replicated-comparison}`; `strategies.py` validates and queues each job and runs it (comparison, sweep, K-fold, replicates, paired comparison) through `job_call.call_in_job`, writing its History group under the config's or the profile's models folder; holds no state (#204). The regression and segmentation K-fold fronts live in `task_kfold.py`, light to import, and are looked up through `strategies`. |
| `api/update_routes.py` | `GET /api/update` and `POST /api/update/apply`, the HTTP side of `updates.py` (ADR-120). |
| `api/dataset_tools_routes.py` | `POST /api/dataset/preview_preprocess` (the preprocessing strip, PNGs under `outputs/preview_cache/`) and `POST /api/sample-dataset` (the guide's synthetic datasets) (ADR-115). |
| `api/own_datasets.py` | Server mode: the datasets in the signed-in person's own folder, listed with their sizes and deleted one at a time (ADR-227). Mounted by `dataset_tools_routes.py`. |
| `api/own_checkpoints.py` | Server mode: `GET /api/checkpoints/own?task=`, the checkpoint files the signed-in person may name as `model.weights_path`, from their server runs and (for the torch tasks) their datasets, by the rule `config_scope` applies (ADR-258). Mounted by `dataset_tools_routes.py`. |
| `api/user_task_store.py` | Server mode: a person's own task files (`<profile>/tasks/<name>.py`) and the index of what they register (code tour included), written from a child's report and validated as data, and the keys whose tab the person hid (`.hidden.json`) (ADR-255). The server never imports the files. |
| `api/user_task_child.py` | What a job's child runs with a person's task files (ADR-255): `describe_tasks` imports them and reports each task's descriptor and Config schema; `run_user_task` imports one, validates the config and trains it with the generic engine; `run_user_strategy` runs a sweep, replicate set or paired comparison of one whole, its summary files and History group included. |
| `api/user_task_runs.py` | Server mode: a run of a person's own task (`POST /api/custom/{key}/run` with `--allow-user-code`): queued like any job, trained by `user_task_child.run_user_task` in the job's child, its report checked as data. Such runs write under `models/own_code`, the only place their sandbox may write, and no checkpoint action is taken on them (ADR-255). |
| `api/user_task_strategies.py` | Server mode: the sweep, replicates and paired comparison of a person's own task (`POST /api/custom/{key}/{sweep,replicates,replicated-comparison}` with `--allow-user-code`): refuses what it can without the code (paths under `output`, repeated seeds, more than `MAX_OWN_STRATEGY_UNITS` trainings), runs the whole job in the child through `user_task_child.run_user_strategy`, and validates the report that comes back (Pydantic models per strategy, size bounded, every folder inside the person's own-code outputs) before storing it (ADR-255). |
| `api/user_task_routes.py` | `GET/PUT/DELETE /api/custom-sources`: keep, inspect (in a child, behind the operator's sandbox) and remove a person's task files; answers only with `--allow-user-code` (ADR-255). Mounted by `custom_task_routes.py`. |
| `api/upload_routes.py` | Server mode: a person's own dataset sent as a `.zip` in resumable 8 MiB parts, staged in the profile, checked and unpacked into their dataset folder (ADR-246). Mounted by `dataset_tools_routes.py`. |
| `api/upload_cleanup.py` | Server mode: a dataset sent with `delete_after_run` is marked in `<profile>/delete_after_run/`, outside the dataset folder; when a job that read it ends (completed, failed or stopped, a strategy as one job) and no other running or waiting job names it, `clean_after` deletes it and the entry goes to the run dict and the run's `run.json` (`dataset_cleanup`). Awaited by the queue's `on_end` step (`execution._end_job`); `clean_cancelled` does the same for a dataset left only for a waiting job that is then cancelled (ADR-249). |
| `api/profiles_routes.py` | Profile endpoints mounted by the shared router, with output directories resolved per request (ADR-132). On a server they list and change the signed-in person's profile only, and refuse local MLflow (ADR-223). |
| `security.py` | Refuses requests whose `Host` or `Origin` does not name this server (DNS rebinding and cross-site requests to the local server). |
| `api/config_scope.py` | What a training config may name on a server (ADR-215): `confine_config` walks the validated config of any task and refuses a path outside the person's folder and the shared ones, a dataset part that climbs, a model name that is a path, a custom model, and the two classification `block` values that are not training. `confine_axes` reads what a strategy rewrites per trial (a grid axis, a variant, the names of a comparison): only a field of numbers, switches or choices, and a model name that is a plain name (ADR-217). Both do nothing with no scope bound. |
| `api/dataset_scope.py` | The folders one request may read datasets from (server mode, ADR-214): the `DatasetScope` the gate binds per request, and the `DatasetDir` and `DatasetPart` field types that refuse a path outside it while the body is validated. `RunFolderFile` is an output path that must stay empty on a server, so the file lands in the run's folder (ADR-218). `preview_cache` is where a preview's images are written: the shared `outputs/preview_cache` on a local install, a folder inside the person's profile on a server (ADR-222). `OwnDatasetDir` is a folder a dataset is written into: on a server, a sub-folder of the person's own dataset folder (`DatasetScope.own`, ADR-219). The Laboratory's jobs (`explorer_jobs.py`, `derived_jobs.py`) carry the owner of the request that started them and answer nobody else; `derived_jobs.placement` says where a derived dataset is written: beside its source, or copied into the person's own folder when the source is a shared one (ADR-220). With no scope bound they accept what `str` accepts. |
| `server_mode.py` | `visionforge gui --server` (ADR-212, ADR-213): answers only the login proxy, turns the user it names into the profile of the request, and holds the server-mode class of every route (`ROUTE_CLASSES`); a route that is not ready for several people is 404. Off by default. |
| `action_limit.py` | The bound on heavy actions that run inside their request in server mode (`--max-actions`, ADR-226): the routes that count (`HEAVY_ROUTES`) and the slots. The gate answers 429 when all are taken. |
| `disk_quota.py` | The disk ceiling of server mode (`--quota-gb`, ADR-225): the size of a person's folder, remembered for a few seconds, and which routes write new data (`grows`). The gate refuses those with 507 once the folder is at the ceiling. |
| `server_admin.py` | Server mode, for the operator with the server stopped: what the data folders hold of each person (profile folder, W&B local folder, token files, Colab home), the `people` listing, the `.zip` export with `manifest.json` (tokens left out) and the erasure; links and junctions are never followed. CLI: `server` (`people`, `export`, `remove`), in `cli_server.py` (ADR-257). |
| `upload_archive.py` | Server mode: the checks on an uploaded `.zip` before and while it is unpacked (index size and entry count, unsafe names, links, encryption, compression ratio, unpacked total), and the unpacking itself (ADR-246). |
| `api/datasets_routes.py` | Dataset, picker and credential endpoints split out of `routes.py` (`/api/dataset/*`, `/api/<task>/dataset/*`, `/api/checkpoint/pick`, `/api/credentials`) (ADR-132). |
| `api/runs_routes.py` · `api/run_history.py` | Run list and delete endpoints; pure parsing of `run.json` for the list, the detail and the resume rules, with no FastAPI import (ADR-132). |
| `api/run_events.py` | The events of one run kept for its whole life so any reader, including a reloaded page, walks them from the start (ADR-159). |
| `api/http_responses.py` | OpenAPI text of the error status codes shared by the routers (ADR-132). |
| `api/attachment.py` | The `Content-Disposition` of a file the browser saves, for a run name in any alphabet. |
| `api/model_card.py` | Pure localized model-card sections read from the `run.json` contract. |
| `api/group_evidence.py` | Evidence report of a replicate group (`GET /api/runs/{run_id}/evidence_md`): mean ± 95% CI copied from the group's aggregates, seeds used, the Wilcoxon p floor for that many seeds, dataset fingerprint and environment per seed, and what was not measured. Pure over the group's and its seeds' `run.json`; only `read_group_children` reads the disk. |
| `api/code_tour_routes.py` | `GET /api/code-tour` and `/api/code-tour/{task}`: the real code of a training for the "Código" tab (ADR-173). |
| `api/custom_code_tour_routes.py` | `GET /api/custom/{key}/code-tour`: the code tour of a registered own task; on a server, the person's tour from their index (class `code`, ADR-173, ADR-255). |
| `api/tracker_exports.py` | The MLflow, W&B and Comet trackers a profile turned on, the export of a finished regression, segmentation, anomaly, detection or custom-task run from its `run.json` once its job ends (ADR-197), and the record a History retry sends (ADR-200). |
| `api/profile_tokens.py` | One private token per profile and service (Hugging Face Hub, Weights & Biases, Comet, Zenodo, GitHub), stored where only the server reads it and never sent back to the page. |
| `api/token_cipher.py` | Encryption at rest for those tokens (ADR-253): Fernet keys from `VISIONFORGE_TOKEN_KEY` (the first seals, all open), each file bound to its service and file name; `cryptography` comes with the `server` extra and is imported only when the variable is set. |
| `api/github_oauth.py` | "Conectar com GitHub" (ADR-250): the operator's GitHub OAuth App from the environment (`VISIONFORGE_GITHUB_CLIENT_ID`, `VISIONFORGE_GITHUB_CLIENT_SECRET`, optional `VISIONFORGE_PUBLIC_URL`), the single-use `state` and PKCE verifier bound to a profile for ten minutes, and the code exchange; the token lands in the profile's GitHub token file. Mounted on the GitHub router; absent (404) without the environment. |
| `api/hub_routes.py` · `api/wandb_routes.py` · `api/comet_routes.py` · `api/zenodo_routes.py` · `api/github_routes.py` · `api/dvc_routes.py` | History export endpoints for the selected profile: private Hugging Face Hub (ADR-171), Weights & Biases (ADR-172), Comet (ADR-200), Zenodo drafts (ADR-174), GitHub without weights (ADR-175) and a local DVC repository (ADR-176). On a server the Hub, Zenodo and GitHub ones answer the run's owner with the owner's own token, and DVC is off (ADR-221). |
| `api/evidence_routes.py` | Read-only dataset audits and profile-confined run bundle downloads (ADR-140). A source reservation excludes active/queued training and concurrent resume; cancellation waits for the archive writer before deleting temporary files. |
| `api/system_routes.py` · `api/system_service.py` | Host/device information, model defaults and the custom models `user_models/` registers (`GET /api/model/custom`, ADR-048); thin HTTP handlers delegate to a service with injected runtime probes (ADR-132). |
| `api/run_queue.py` · `api/profiles.py` · `api/gpu_health.py` | FIFO training queue (ADR-075), which takes turns between people in server mode, and each person's count for `--max-queued` (ADR-245); `RunLanes`: the local queue plus one per Google account, running side by side (ADR-163, phase 4); profiles as output folders (ADR-114); whether the CUDA context still works (ADR-122). |
| `api/dataset_download.py` · `api/sample_dataset.py` · `api/folder_opener.py` | Provider downloads (ADR-055); synthetic sample datasets for the first-run guides; open a folder in the OS file manager. |
| `api/checkpoint_config.py` | A run's stored config without what only the training read (the dataset folder, the initial weights, the ImageNet ones), for batch prediction, ONNX export and the robustness suite (ADR-053, ADR-286). |
| `api/torch_gradcam.py` · `api/torch_onnx_export.py` · `api/torch_batch_predict.py` · `api/detection_export.py` · `api/detection_testing.py` | Per-task post-training helpers over the `core/` tools. |
| `core/dataset_explorer.py` · `api/explorer_routes.py` · `api/explorer_jobs.py` | Read-only dataset explorer: an index that only lists directories (counts, gallery), server-side thumbnails, and a background integrity scan with progress and cancel (corrupted files, SHA-256 copies, leakage between splits, sizes) (ADR-165). |
| `core/dataset_incorporate.py` · `api/incorporate_routes.py` · `api/incorporate_jobs.py` | Adding new images to a dataset as a new sibling dataset: checks (format, unreadable, SHA-256 copies, new classes), a seeded split stratified by class, a hardlink-or-copy mirror written under a temporary name and renamed once, and `visionforge_dataset.json`; background preview and apply with progress and cancel (ADR-166). |
| `core/dataset_merge.py` · `core/dataset_derived.py` · `api/merge_routes.py` · `api/merge_jobs.py` · `api/derived_jobs.py` | Merging two datasets into a new sibling dataset with a class mapping (rename, merge, discard): SHA-256 duplicates across both, ids renumbered, each image keeping its split, `visionforge_dataset.json` with `kind: "merged"`; `dataset_derived` holds what it shares with incorporate (hardlink-or-copy, temporary folder plus one rename, registry, class files) (ADR-167). |
| `core/dataset_resplit.py` · `api/resplit_routes.py` · `api/resplit_jobs.py` | Re-splitting a dataset into a new sibling dataset: train and val pooled and redistributed by ratio (test locked by default), stratified by class and seeded, exact copies and optional `path,group` groups kept in one split, anything that would leak from the locked test dropped and reported, `visionforge_dataset.json` with `kind: "resplit"` (ADR-168). |
| `core/dataset_coco.py` · `core/dataset_coco_import.py` · `api/coco_routes.py` · `api/coco_jobs.py` | Converting detection datasets between YOLO and COCO into a new sibling dataset: export writes `images/<split>` + `annotations/instances_<split>.json`, import reads a COCO folder (splits from file names, ids remapped to 0..N-1, crowd and degenerate boxes reported), one job at a time, `visionforge_dataset.json` with `kind: "coco_export"` or `"coco_import"` (ADR-169). |
| `core/dataset_coco_masks.py` · `core/dataset_rgb_masks.py` | Converting segmentation annotations into the id masks the trainer reads, as a new sibling dataset (`<split>/images` + `<split>/masks`, 8-bit PNGs): COCO polygons read by `analyze_coco_import(masks=True)` and drawn by pixel centre (two categories on one pixel and crowd regions become `ignore_index`; RLE, missing or malformed polygons leave the image out, reported), and RGB/RGBA masks mapped by an explicit color → id map (no map, or a color off the map, is refused with the colors found and their pixel counts). `kind: "coco_mask_import"` or `"rgb_mask_import"`. Core only, no API or page yet (ADR-285). |
| `api/updates.py` · `updater.py` | Newer-release notice and install (ADR-120). |
| `api/colab_connection.py` · `api/colab_routes.py` | Google Colab through the pinned `google-colab-cli`, in a venv of its own: install, login per profile (`USERPROFILE`/`HOME` confined to `~/.visionforge/colab/<profile>/`), account and compute-unit balance (ADR-163). |
| `api/colab_jobs.py` · `api/colab_remote_runner.py` | One classification job on a Colab VM: `colab new`, `colab exec` of the runner (prefixed JSON events on stdout, a final `job_end`), `colab stop` in a `finally`; sessions left alive on the account (ADR-163, phase 2). Before the stop, `colab download` of the run's experiment bundle, which `core/experiment_bundle.import_experiment_bundle` unpacks into the profile's `models/` (phase 3). |
| `api/colab_drive.py` | Datasets in the user's Google Drive for Colab runs: the local Drive path is translated to the VM's `/content/drive/MyDrive/...`; none of it talks to Google (ADR-164). |
| `api/model_notes.py` | The sentence explaining why a model's default is flagged. |
| `static/` | Pre-built React SPA. Generated by `npm run build` in `frontend/`. Users never need Node.js. |

### `frontend/` (dev-time only)

React + Vite + TypeScript source (`frontend/src/`). Not part of the Python package; the build output lands in `src/visionforge/gui/static/`.

| Path | Responsibility |
|---|---|
| `src/App.tsx` | Top-level shell. Renders `TabBar` and the active task's panel: `ParamPanel` (classification), `DetectionPanel`, `RegressionPanel`, `SegmentationPanel`, `AnomalyPanel`, `CustomTaskPanel` (researcher tasks, form from `SchemaForm`). Hosts the History, Datasets and Queue overlays. |
| `src/types/tasks.ts` | The built-in task definitions (`classification`, `detection`, `regression`, `segmentation`, `anomaly`), merged with `GET /api/tasks`. |
| `src/components/ParamPanel.tsx` | Classification form: strategy selector, K-fold fields, model, training, dataset, preprocessing, augmentation. Grid-search axes via `src/lib/grid-axis.ts` (ADR-031). |
| `src/components/{Detection,Regression,Segmentation,Anomaly}Panel.tsx` | The same panel shape for the other four tasks, with their model lists in `src/lib/*-models.ts`. |
| `src/components/{PreprocessingPanel,DatasetPicker,DatasetStats,TaskDatasetStats,DatasetsOverlay}.tsx` | Preprocessing pipeline builder with live preview (`/api/dataset/preview_preprocess`), folder picking and split detection, dataset statistics, dataset download. |
| `src/components/{CvCard,SweepCard,ReplicatesCard}.tsx` | Strategy cards for K-fold, sweeps and replicates. |
| `src/components/TrainingOverlay.tsx` · `src/components/training-story/` | Modal during training: SSE-driven progress and live log. |
| `src/components/{HistoryOverlay,RunDetailPanel,RunGroupDetail,CompareRunsPanel,LeaderboardView}.tsx` | History over `/api/runs`, run drilldown, replicate/K-fold/sweep group detail, multi-run comparison, leaderboard. |
| `src/components/{ResultsView,Lightbox,QueueOverlay,DeviceSelector,BottomBar}.tsx` | Post-run summary, image zoom, queue view, device selector (from `/api/device/info`), fixed action bar. |
| `src/hooks/useExperiment.ts` | Lifecycle: submit config, open SSE, poll status, fetch results; translates Pydantic error paths. |
| `src/api/client.ts` | Typed fetch wrappers for the API. |
| `src/lib/` | Pure helpers with `*.test.ts` beside them (grid axes, sweep space, run groups, compare metrics, schema defaults, form import). |

## Device handling

`check_cuda()` in `utils/cuda.py` detects the device at runtime; `DeviceConfig.kind` is `cpu`, `cuda` or `multi_cuda`, with optional `gpu_ids`.

```
cpu         → torch.device("cpu")
cuda        → torch.device("cuda:<gpu_ids[0] or 0>")
multi_cuda  → torch.nn.DataParallel over gpu_ids (classification, regression, segmentation trainers);
              gpu_ids passed to Ultralytics (detection)
```

`DistributedDataParallel` is not implemented (ADR-007). The device actually used is recorded in `run.json` as `device_used`. PyTorch installation is the user's responsibility (ADR-005): `torch`/`torchvision` come from a hardware extra (`cpu`, `cu126`, `cu128`, `cu130`; one lock fork per extra, ADR-198; the CUDA 11 era extras left in ADR-209); everything else ships in the base install (ADR-106).

## Dependency policy

`pyproject.toml` is canonical. Base dependencies include `ultralytics` (AGPL-3.0, ADR-243), `timm`, `optuna`, `tensorboard`, `roboflow`, `kaggle` and `datasets` (ADR-106). The extras `detection`, `timm`, `optuna`, `tensorboard`, `roboflow`, `kaggle` and `huggingface` are empty and exist only so saved install lines keep resolving. The extras that install something are the hardware extras (`cpu`, `cu118`, `cu121`, `cu124`, `cu126`, `cu128`, `cu130`), the optional exporters `mlflow`, `wandb`, `comet`, `dvc` and `hub` (ADR-170, ADR-171, ADR-172, ADR-200, ADR-176), `server` (`cryptography`, for tokens encrypted at rest, ADR-253), and `dev`.

## Task expansion model

Two routes, by who adds the task.

**Built-in task** (ADR-033/036/037/038, skill `vf-new-task`). A new task adds new files and edits no existing task code:

```
src/visionforge/
├── utils/<task>_config.py       # standalone Pydantic config tree
├── core/<task>_data.py          # datasets / loaders
├── core/<task>_trainer.py       # training loop, writes run.json
├── models/<task>_factory.py     # model builder (if needed)
├── blocks/<task>.py             # standalone block (setup/run/report)
├── blocks/<task>_runner.py      # TaskRunner: sweeps, comparison, replicates
├── gui/api/training_routes.py   # /api/<task>/{schema,run} (shared module, extended)
└── gui/api/strategy_routes.py   # /api/<task>/{sweep,compare,cv,...} (shared module, extended)
frontend/src/components/<Task>Panel.tsx   # tab panel
```

The shared files (`training_routes.py`, `strategy_routes.py`, `App.tsx`, `types/tasks.ts`) are extended, not restructured.

**Researcher task** (ADR-058). One `.py` in `user_tasks/` registered with `@register_task`; no package edit, no React. See `tasks/` above and `docs/custom/TASKS.md`.

## Boundaries

Layer rule: `utils/` ← `core/` ← `blocks/` ← `gui/`. Imports point left only; `outputs/` is write-only.

- `utils/` imports no other VisionForge package at module level.
- `models/` imports `utils/` only.
- `core/` imports `utils/` and `models/`.
- `blocks/` imports `core/`, `models/` and `utils/`.
- `tasks/` imports `core/` and `utils/` (never `blocks/` or `gui/`).
- `gui/` imports `blocks/`, `tasks/`, `core/`, `models/` and `utils/`.
- `configs/` holds plain YAML examples (`baseline.yaml`, `detection.yaml`, `regression.yaml`, `segmentation.yaml`, `anomaly.yaml`, `synthetic_test.yaml`) — no Python imports.

Real exceptions to the strict order (verified by grepping `visionforge` imports per package):

| Exception | Where | Why |
|---|---|---|
| `core/` → `models/` | `core/{anomaly,detection,regression,segmentation}_trainer.py` import their factory (`regression_trainer` imports `final_linear` from `models/factory.py`) | Trainers build their own models; `models/` depends on `utils/` only, so there is no cycle. |
| `utils/` → `gui/`, `tasks/` | `utils/selftest.py` imports `visionforge.gui.server` and `visionforge.tasks.registry` inside functions | `visionforge selftest` drives the real API end to end. |
| `utils/` → package root | `utils/environment.py` reads `visionforge.__version__` inside a function | Records the version in `run.json`. |
