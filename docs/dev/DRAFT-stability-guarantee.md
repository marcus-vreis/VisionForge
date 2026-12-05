# DRAFT: stability guarantee for `run.json`, `user_tasks/` and `user_models/`

**Status: draft for the owner. Nothing here is a promise.** It is not linked from the
README, the ROADMAP or the site, and criterion 1 of `1.0.0` stays open until the owner
decides what to promise (the owner commits to it, not the tests). This page says what the
tests sustain today and what they leave open, so the decision rests on facts.

## What the tests sustain today

`run.json` (inventory in `docs/dev/DOMAIN.md`, tests in `tests/core/test_run_json_contract.py`):

- Every task, a researcher-defined task, a run of a `user_models/` model and the four
  group kinds write a record whose fields, JSON types, metric names, history names and
  group sections equal the inventory. A field that disappears, changes type or appears
  without being declared fails CI.
- The fields each reader depends on are asserted as observed sets (History list and
  detail, model card, report, GitHub/Hub/Zenodo packages, trackers, bundle,
  `reproduce`). A reader that starts depending on a new field fails CI.
- Four real records of earlier releases (`0.18.2` classification, segmentation and
  detection; `0.22.0` classification, public form) go through every reader.
- The ADR-266 `user_code` block and the ADR-268 K-fold group fields are held, including
  that a K-fold group without them is refused by `reproduce`.

`user_tasks/` and `user_models/` (inventory in `docs/dev/DOMAIN.md`, tests in
`tests/tasks/test_task_api_contract.py` and `tests/tasks/test_user_surface_contract.py`):

- Names, kinds and defaults of the hooks, `register_task`, `BaseTaskConfig`,
  `TaskRunContext`, `register_model` and `build_custom_model` are pinned (ADR-190).
- What `visionforge new-task` writes today, flat and `--package`, loads from the default
  folder and trains one epoch on the CPU. So do the two generations of that file in git
  (`v0.1.0`, `v0.9.0`), the example task and the example model shipped since `v0.1.0`.
- A model of `user_models/` trains classification and regression for one epoch.

## What they leave open (gaps to close or to state as outside the promise)

1. **`run.json` has no version of its own.** `config.schema_version` versions the config
   (ADR-039); the record has no field a reader can check. A guarantee that says "a 1.x
   reader reads every 1.x record" has nothing to test the record against except the
   release that wrote it (`environment.visionforge`, which an exported record can lack:
   the `0.22.0` fixture says `unknown`).
2. **Old records are thin.** Git holds real records only for `0.18.2` (three tasks) and
   `0.22.0` (classification). None for regression or anomaly, none from `0.1.0` to
   `0.18.1`, no old group record. "Reads every 0.x record" cannot be shown from git.
3. **Not exercised:** `metric_cis` and `dataset_cleanup` are read but never written on the
   test corpus; `tests[]` entries and `artifacts.onnx`; the Ultralytics detection
   backend; the MLflow, W&B and Comet trackers; a Level 2 `run`; a `user_models/` model
   for segmentation.
4. **Readers found by reading the code are not asserted** (evaluation routes, Grad-CAM,
   trackers, resume check): see the inventory.
5. **`TaskSpec.run`'s docstring lists a `write_run_json` that `TaskRunContext` lacks**
   (docs/custom/TASKS.md lists the real members). Found while writing the inventory; not
   fixed here.
6. **The guides already promise something.** `docs/custom/TASKS.md` and `MODELS.md` say the
   extension API changes only in a minor release before 1.0, with a CHANGELOG entry;
   `docs/custom/EXPORTERS.md` says the shape of `run.json` is not part of the exporter
   surface ("read the keys you need and tolerate the rest"). A `1.0.0` guarantee would
   have to replace or reconcile these.

## Decisions for the owner

- **Scope of "stable `run.json`".** Options: (a) every field of the inventory;
  (b) only the fields a documented reader needs (the observed sets); (c) the fields of
  (a) except `environment` keys and the inside of `group` sections. The tests hold (a)
  today, which is the strictest.
- **What a change may do within 1.x.** Suggested split: adding a field is allowed;
  removing, renaming or changing the type of one needs a major release; a new optional
  field a reader must tolerate is a minor release with a CHANGELOG entry.
- **A record version.** Add a top-level field (a name and a rule for when it moves) so a
  reader can tell which contract a record follows, or state that the release in
  `environment.visionforge` is the version.
- **Reading old records.** Promise to read all `0.x` records, only those since a given
  release, or only the ones with a fixture in git.
- **`user_tasks/` and `user_models/`.** Reuse the Stability sections of the two guides
  with "minor" replaced by "major", name the surface (the inventory is a starting point)
  and say that everything else, the engine internals included, may change.
- **Who the promise covers.** Researchers' files only; or also what `visionforge reproduce`
  needs to judge a record (the `user_code` hash, the K-fold fields).

## To close the gaps before promising (suggested, in order of cost)

1. Write one record per task at every release the project will promise to read (a script
   over the tags, run once, kept as fixtures with their source).
2. Exercise `metric_cis` (a test split large enough for an interval) and the `tests[]`
   writer in the contract corpus.
3. Decide the record version field and add it with a reader test.
4. Fix the `TaskSpec.run` docstring.
