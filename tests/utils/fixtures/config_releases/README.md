# Configs from 0.x releases

Byte-for-byte copies, taken from git tags, of configs that a VisionForge release shipped
or that a run wrote. `tests/utils/test_config_migration_from_releases.py` migrates each
to the current `schema_version` (ADR-039) and checks that it validates and keeps every
value it wrote. The test also holds the git object id of each file, so
`git show <tag>:<path>` and the fixture cannot drift apart.

## The example configs of every tag

All 33 tags from `v0.1.0` to `v0.24.0` hold the same six files under `configs/`. Apart
from the research artifacts (next section) no tag holds another whole config: the YAML
in the docs is fragments. There is one fixture per distinct content, named after one of
its tags.

| Fixture | Path in the tag | Tags that ship this content | `schema_version` in the file |
|---|---|---|---|
| `v0.1.0_synthetic_test.yaml` | `configs/synthetic_test.yaml` | `v0.1.0` to `v0.6.0` (7) | none (v1) |
| `v0.19.0_synthetic_test.yaml` | `configs/synthetic_test.yaml` | `v0.7.0` to `v0.24.0` (26) | none (v1) |
| `v0.19.0_baseline.yaml` | `configs/baseline.yaml` | `v0.1.0` to `v0.21.0` (27) | 1 |
| `v0.22.3_baseline.yaml` | `configs/baseline.yaml` | `v0.22.0` to `v0.23.0` (5) | 2 |
| `v0.24.0_baseline.yaml` | `configs/baseline.yaml` | `v0.24.0` (1) | 3 |
| `v0.19.0_regression.yaml` | `configs/regression.yaml` | all 33 | none (v1) |
| `v0.19.0_segmentation.yaml` | `configs/segmentation.yaml` | all 33 | none (v1) |
| `v0.19.0_anomaly.yaml` | `configs/anomaly.yaml` | all 33 | none (v1) |
| `v0.19.0_detection.yaml` | `configs/detection.yaml` | all 33 | none (v1) |

`0.2.0` has a CHANGELOG entry and no tag; no commit between `v0.1.0` and `v0.3.0`
touches `configs/`.

## Configs a run wrote

A sample of the ones published with the research artifacts, one per task those cover; the
same in every tag from `v0.22.0` to `v0.24.0`. The name of each file is the tag that
published it, not the release that wrote it.

| Fixture | Written by | Source (`git show v0.22.0:<path>`) | `schema_version` in the file |
|---|---|---|---|
| `v0.22.0_seed_variance_run.json` | `0.14.0` (see `tests/core/fixtures/run_json_releases/README.md`) | `research/seed_variance/runs/seedvar_beans_convnext_tiny_baseline_s0.json` | 1 |
| `v0.22.0_workflow_benchmark_seg.yaml` | `0.18.2` | `research/workflow_benchmark/results/real-v1/seg/seed37/vf/config.yaml` | 1 |
| `v0.22.0_workflow_benchmark_det.yaml` | `0.18.2` | `research/workflow_benchmark/results/real-v1/det/seed37/vf/config.yaml` | 1 |

## Known limits

- **A field the file leaves out takes today's default, not the one of its release.** Every
  example but the detection one, up to `v0.7.0`, was read with
  `training.deterministic: false` and now gets `true`; those of regression, segmentation
  and anomaly, up to `v0.8.0`, were read with `data.num_workers: 4` and now get `-1`.
  Other defaults changed too (`training.epochs`, `training.early_stopping_patience`,
  `model.name`, the anomaly `model.coreset_ratio`).
  The file does not say which release it came from: `schema_version` 1, or none, covers
  `v0.1.0` to `v0.19.0`, on both sides of those changes, so no migration step can restore
  the old default. A `run.json` holds every field and is not affected.
- **Three kinds of value that older releases accepted are now refused at load**, with a
  message, and are not migrated because the file does not say what to use instead: a
  `name` that is not a valid folder name, such as `a/b` (since `v0.18.0`);
  `classification.mode: infer` (since `v0.24.0`, ADR-279); and `block: model_comparison`
  with `model.timm_model`, `model.custom_model`, `model.weights_path` or a
  `classification.mode` other than `train` (since `v0.24.0`, ADR-044). No shipped config
  uses any of them.
- No shipped example has a search, K-fold, comparison or transfer-learning section, so no
  real file of those is here.

Do not edit these files. When a release ships a changed file under `configs/`, add its
tag to the test and the new content here. When `CURRENT_SCHEMA_VERSION` goes up, a real
config of the version being left behind has to be here (the test of the version set fails
until one is).
