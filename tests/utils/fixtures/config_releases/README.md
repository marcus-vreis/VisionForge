# Configs from 0.x releases

Verbatim copies of configs that a VisionForge release shipped or that a run of
that release wrote, one per schema version and task family where the git
history has one. `tests/utils/test_config_migration_from_releases.py` migrates
each to the current `schema_version` (ADR-039). Each YAML starts with a comment
naming its source; the JSON cannot hold one, so the table lists all of them.

| Fixture | Source (`git show <tag>:<path>`) | `schema_version` in the file |
|---|---|---|
| `v0.19.0_synthetic_test.yaml` | `v0.19.0:configs/synthetic_test.yaml` | none (v1) |
| `v0.19.0_regression.yaml` | `v0.19.0:configs/regression.yaml` | none (v1) |
| `v0.19.0_segmentation.yaml` | `v0.19.0:configs/segmentation.yaml` | none (v1) |
| `v0.19.0_anomaly.yaml` | `v0.19.0:configs/anomaly.yaml` | none (v1) |
| `v0.19.0_detection.yaml` | `v0.19.0:configs/detection.yaml` | none (v1) |
| `v0.19.0_baseline.yaml` | `v0.19.0:configs/baseline.yaml` | 1 |
| `v0.22.0_seed_variance_run.json` | `v0.22.0:research/seed_variance/runs/seedvar_beans_convnext_tiny_baseline_s0.json` | 1 |
| `v0.22.0_workflow_benchmark_seg.yaml` | `v0.22.0:research/workflow_benchmark/results/real-v1/seg/seed37/vf/config.yaml` | 1 |
| `v0.22.0_workflow_benchmark_det.yaml` | `v0.22.0:research/workflow_benchmark/results/real-v1/det/seed37/vf/config.yaml` | 1 |
| `v0.22.3_baseline.yaml` | `v0.22.3:configs/baseline.yaml` | 2 |

Do not edit these files. When `CURRENT_SCHEMA_VERSION` goes up, add a real
config of the version being left behind (the test of the version set fails
until one is here).
