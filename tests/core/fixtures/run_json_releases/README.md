# `run.json` from earlier releases

Real records that an earlier release wrote, kept byte for byte (JSON cannot hold a
comment, so the sources are listed here). `tests/core/test_run_json_contract.py` puts
each through every reader (History, run page, model card, report, exporters, trackers,
bundle, `reproduce`), so a change that stops reading an old record fails CI.

| Fixture | Written by | Source (`git show <tag>:<path>`) |
|---|---|---|
| `v0.22.0_seed_variance_run.json`, in `tests/utils/fixtures/config_releases/` | `visionforge 0.14.0` (not in the file, see below) | `v0.22.0:research/seed_variance/runs/seedvar_beans_convnext_tiny_baseline_s0.json` |
| `v0.17.0_classification.json` | `visionforge 0.17.0`, a run that finished | `v0.18.2:tests/gui/fixtures/model_cards/classification_e2e.json` |
| `v0.17.0_classification_stopped.json` | `visionforge 0.17.0`, a run the user stopped | `v0.18.2:tests/gui/fixtures/model_cards/classification_stopped_e2e.json` |
| `v0.18.2_classification.json` | `visionforge 0.18.2` (`environment.visionforge` in the file) | `v0.22.0:research/workflow_benchmark/results/real-v1/cls/seed37/vf/run.json` |
| `v0.18.2_segmentation.json` | `visionforge 0.18.2` | `v0.22.0:research/workflow_benchmark/results/real-v1/seg/seed37/vf/run.json` |
| `v0.18.2_detection.json` | `visionforge 0.18.2` (Ultralytics backend) | `v0.22.0:research/workflow_benchmark/results/real-v1/det/seed37/vf/run.json` |
| `v0.23.0_classification.json` | `visionforge 0.23.0` | `v0.24.0:research/seed_variance/runs/seedvar_flowers102_convnext_tiny_baseline_s0.json` |

The tag says where git has the file, not which release wrote it: the benchmark was run
with `0.18.2` and committed for `0.22.0`. The file names here follow the writer; the
seed-variance file kept with the config fixtures is named after the tag.

The two `0.17.0` records are trainings of the offline browser E2E on the sample dataset,
kept in git as inputs of the model-card golden tests (`README.md` of that folder names
the source runs). They were written by a checkout of commit `7c5b4438`, 20 commits after
the `v0.17.0` tag and with uncommitted changes (`git_revision` and `git_dirty` in the
file), not by the published package. Their absolute paths had been replaced with
`fixture/<name>` before they were committed; nothing else was changed, according to that
README. The other JSON files of that folder are synthetic and were left out.

The seed-variance study (`research/seed_variance/`) published 450 records, all of
classification, in two batches:

- 270 in `v0.22.0`, written by `0.14.0`. Their `environment.visionforge` is `unknown` and
  they hold no commit. The version comes from the reports of the study
  (`results/<dataset>__<architecture>.json`), which name each of the 270 runs and say
  `visionforge_version: 0.14.0`. The timestamps (2026-10-15 18:00 to 2026-10-16 16:40)
  fall between the tags `v0.14.0` and `v0.15.0`, and `PROTOCOL.md` says the study runs on
  the fix of ADR-121 (`9a94c452`, seven commits after `v0.14.0`), so a development
  checkout wrote them; the exact commit is not recorded.
- 180 more in `v0.24.0`, written by `0.23.0` (`environment.visionforge`) from a checkout
  of commit `380c5a96`, 124 commits after the `v0.23.0` tag and with uncommitted changes.

One of each batch is read here. Both went through `research/seed_variance/export_runs.py`,
so `run_dir` is `.` and whether anything else was dropped is not determined.

Every blob of every tag from `v0.1.0` to `v0.24.0` was searched for a run record. The
real ones are the 450 above, 29 of the workflow benchmark (`0.18.2`: classification,
segmentation, detection) and the two of `0.17.0`. So git has none of regression or
anomaly from an earlier release, and none of any task from `0.1.0` to `0.13.0`, from
`0.15.0`, `0.16.0`, `0.18.0` or `0.18.1`, or from `0.19.0` to `0.22.3`. It has no old
group record either: the study reports hold the result of a paired comparison (`kind:
replicated_comparison`), but they are not the `run.json` of a group. When one turns up,
add it here with its source.

Do not edit these files.
