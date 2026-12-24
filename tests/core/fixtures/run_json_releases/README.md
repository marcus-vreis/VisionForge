# `run.json` from earlier releases

Real records that an earlier release wrote, kept byte for byte (JSON cannot hold a
comment, so the sources are listed here). `tests/core/test_run_json_contract.py` puts
each through every reader (History, run page, model card, report, exporters, trackers,
bundle, `reproduce`), so a change that stops reading an old record fails CI.

| Fixture | Written by | Source (`git show <tag>:<path>`) |
|---|---|---|
| `v0.17.0_classification.json` | `visionforge 0.17.0`, a run that finished | `v0.18.2:tests/gui/fixtures/model_cards/classification_e2e.json` |
| `v0.17.0_classification_stopped.json` | `visionforge 0.17.0`, a run the user stopped | `v0.18.2:tests/gui/fixtures/model_cards/classification_stopped_e2e.json` |
| `v0.18.2_classification.json` | `visionforge 0.18.2` (`environment.visionforge` in the file) | `v0.22.0:research/workflow_benchmark/results/real-v1/cls/seed37/vf/run.json` |
| `v0.18.2_segmentation.json` | `visionforge 0.18.2` | `v0.22.0:research/workflow_benchmark/results/real-v1/seg/seed37/vf/run.json` |
| `v0.18.2_detection.json` | `visionforge 0.18.2` (Ultralytics backend) | `v0.22.0:research/workflow_benchmark/results/real-v1/det/seed37/vf/run.json` |

The tag says where git has the file, not which release wrote it: the benchmark was run
with `0.18.2` and committed for `0.22.0`; the file names follow the writer.

The two `0.17.0` records are trainings of the offline browser E2E on the sample dataset,
kept in git as inputs of the model-card golden tests (`README.md` of that folder names
the source runs). They were written by a checkout of commit `7c5b4438`, 20 commits after
the `v0.17.0` tag and with uncommitted changes (`git_revision` and `git_dirty` in the
file), not by the published package. Their absolute paths had been replaced with
`fixture/<name>` before they were committed; nothing else was changed, according to that
README. The other JSON files of that folder are synthetic and were left out.

The `0.22.0` record the test also uses is the public copy of a seed-variance trial
(`tests/utils/fixtures/config_releases/v0.22.0_seed_variance_run.json`, see the README
there). It went through `research/seed_variance/export_runs.py`, so `run_dir` is `.` and
whether anything else was dropped is not determined.

Every blob of every tag from `v0.1.0` to `v0.24.0` was searched for a run record. Git has
no real one of regression or anomaly from an earlier release, none from `0.1.0` to
`0.16.0`, none from `0.18.0` or `0.18.1`, and no old group record. When one turns up, add
it here with its source.

Do not edit these files.
