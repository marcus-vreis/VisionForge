# `run.json` from earlier releases

Real records that an earlier release wrote, kept byte for byte (JSON cannot hold a
comment, so the sources are listed here). `tests/core/test_run_json_contract.py` puts
each through every reader (History, run page, model card, report, exporters, trackers,
bundle, `reproduce`), so a change that stops reading an old record fails CI.

| Fixture | Written by | Source (`git show <tag>:<path>`) |
|---|---|---|
| `v0.18.2_classification.json` | `visionforge 0.18.2` (`environment.visionforge` in the file) | `v0.22.0:research/workflow_benchmark/results/real-v1/cls/seed37/vf/run.json` |
| `v0.18.2_segmentation.json` | `visionforge 0.18.2` | `v0.22.0:research/workflow_benchmark/results/real-v1/seg/seed37/vf/run.json` |
| `v0.18.2_detection.json` | `visionforge 0.18.2` (Ultralytics backend) | `v0.22.0:research/workflow_benchmark/results/real-v1/det/seed37/vf/run.json` |

The tag says where git has the file, not which release wrote it: the benchmark was run
with `0.18.2` and committed for `0.22.0`; the file names follow the writer.

The `0.22.0` record the test also uses is the public copy of a seed-variance trial
(`tests/utils/fixtures/config_releases/v0.22.0_seed_variance_run.json`, see the README
there). It went through `research/seed_variance/export_runs.py`, so `run_dir` is `.` and
whether anything else was dropped is not determined.

Git has no real record of regression or anomaly from an earlier release, none from
`0.1.0` to `0.18.1`, and no old group record. When one turns up, add it here with its
source.

Do not edit these files.
