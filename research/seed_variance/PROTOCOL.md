# Seed variance in small-data image classification — protocol

Registered by the commit that adds this file. Any change after it is recorded
under **Deviations**, with the date and the reason, and reported in the paper.

## Question

On small image-classification datasets, fine-tuning ImageNet-pretrained
networks, how does the variation between training seeds compare with the
effect of common ablations, and how many seeds does a paired comparison need
before its conclusion stops depending on which seeds were drawn, and does that
number differ between convolutional and attention architectures?

## Hypotheses

- **H1.** In at least half of the cells (dataset × architecture × ablation), the
  baseline's standard deviation across seeds is at least half the absolute mean
  ablation effect (noise/effect ≥ 0.5).
- **H2.** With a single seed (k = 1), the reversal rate exceeds 10% in at least
  one cell per dataset.
- **H3.** The seed SD is larger on the 10% subset than on the full USK-Coffee
  training split, for every architecture.

## Falsification

H1 is rejected if noise/effect < 0.5 in more than half of the cells; H2 if every
cell has a k = 1 reversal rate ≤ 10%; H3 if any architecture has SD(10%) ≤
SD(full). A rejected hypothesis is reported as the finding.

## Design

| Factor | Levels |
|---|---|
| Dataset | USK-Coffee full (4 classes; 4,800 / 1,600 / 1,600); USK-Coffee 10% (stratified 10% of train drawn once with seed 2026 by `make_subset.py`; val and test unchanged); Beans (3 classes; Hugging Face, published splits) |
| Architecture | resnet18 (Adam, 1e-3), a classic CNN; convnext_tiny (AdamW, 1e-4), a modern CNN; swin_t (AdamW, 1e-4), a transformer — VisionForge's measured defaults (ADR-099/100) |
| Variant | `baseline` (horizontal flip + 10° rotation, 224 px); `no_aug` (no flip, no rotation); `res160` (160 px) |
| Seed | 0–9, identical across variants (paired) |

Fixed: ImageNet weights; at most 20 epochs with early stopping (patience 5) on
validation loss; batch 32; weight decay 0; deterministic cuDNN; one GPU.
Primary metric: test accuracy. Secondary, reported without hypothesis: macro-F1.
Total: 3 × 3 × 3 × 10 = 270 training runs, through VisionForge's replicated
comparison (`run_study.py`). Each run's `run.json` records seeds, library
versions and GPU; each report records the VisionForge version.

## Analysis, per cell

1. Baseline mean ± SD across seeds.
2. Paired effect Δ = mean(variant − baseline) over seeds both finished, with
   VisionForge's paired test, bootstrap CI and Holm correction within each
   (dataset, architecture) family.
3. noise/effect = SD(baseline) / |Δ|.
4. Reversal rate for k = 1, 3, 5: the share of k-seed subsets whose mean
   difference has the opposite sign of (or equals zero against) the 10-seed Δ.
5. Seeds needed for 80% power at α = 0.05 (normal approximation, paired).
5a. The smallest k (of 1, 3, 5, 10) whose reversal rate is at most 10%, per cell;
   reported per architecture family (CNN: resnet18, convnext_tiny; transformer:
   swin_t) without a hypothesis test, since one transformer cannot carry one.
6. Evaluation noise: half-width of the 95% bootstrap CI of test accuracy for the
   baseline at seed 0, against the seed SD — "which test images" versus "which
   seed".

## Sanity check before the grid

The baseline at seed 0 is trained twice per dataset with resnet18; the two test
accuracies must be identical (deterministic mode). If they are not, the study
stops and the cause is recorded before anything else runs.

## Exclusions

A failed run is repeated once with the same seed. If it fails again, that seed
is dropped for that variant and reported; paired statistics use the seeds every
variant finished.

## Prior work

The literature notes behind this study are kept in the maintainers' private research repository; the verified references are in `paper/paper.bib`.
Seed variance swallowing small effects is established (Picard 2021; Bouthillier et
al. 2021; Summers & Dinneen 2021); what is not measured is the ratio of seed SD to
ablation effect and the reversal rate in small-data fine-tuning of ImageNet-pretrained
vision models under deterministic, paired seeds.

## Pilot

Run 2026-10-15 on one RTX 5060 Ti, with the fixes of Deviation 1
(`results/pilot.json`). The determinism check passed on every dataset: resnet18 at
seed 0, trained twice in one process, gave identical test accuracy (USK full 0.8150
and 0.8150; USK 10% 0.8169 and 0.8169; Beans 0.9219 and 0.9219). All twelve runs
succeeded.

Wall time of one seed, used to estimate the grid (× 3 variants × 10 seeds):

| Dataset | resnet18 | convnext_tiny | swin_t | Grid |
|---|---|---|---|---|
| USK full | 245 s | 608 s | 570 s | ≈ 11.9 h |
| USK 10% | 65 s | 146 s | 173 s | ≈ 3.2 h |
| Beans | 61 s | 367 s | 351 s | ≈ 6.5 h |

About 21.5 hours in total, an upper estimate: the `res160` variant trains faster,
and early stopping shortens runs unevenly. This section is information, not a
deviation from the protocol.

## Deviations

**1. The determinism check failed, and the cause was fixed before the grid
(2026-10-15).** The pre-registered sanity check trained resnet18 at seed 0 twice
per dataset in one process. The pairs disagreed: 0.7744 / 0.6813 (USK full),
0.7869 / 0.7925 (USK 10%), 0.9453 / 0.9531 (Beans), with training losses already
different at epoch 1. As the protocol requires, the grid did not start. Two causes
were found and removed, and nothing else in the design changed:

- *The new classifier head was not seeded.* VisionForge's blocks built the model
  before the trainer seeded the RNGs, so the head of a pretrained network was drawn
  from whatever state the RNG was in. Measured in isolation: built without seeding
  first, the head differed between builds; seeded first, it was identical; with
  identical weights and batch, two CUDA backward passes gave identical gradients
  (so the kernels were not the cause). VisionForge now seeds before building
  (ADR-121, with a regression test), which is the version the study runs on.
- *The worker count was automatic.* It follows the free memory of the moment, and
  the number of data-loading workers decides which random augmentation each image
  receives, so a seed's run could change between nights. `run_study.py` now fixes
  `num_workers` at 0.

The pilot is repeated with both fixes; its result replaces this one under
**Pilot**. The failed pilot's numbers are kept above as the record.

**2. Two standard benchmarks added after the registered grid (2026-11-30).** The
registered grid finished and was analysed before this deviation: 270 runs, H1 and
H2 supported, H3 rejected (`results/summary.json`). Its three datasets are two
independent ones (USK-Coffee and its own 10% subset, and Beans), both agricultural,
with three and four classes. To see whether the result holds outside that domain
and with more classes, two benchmarks of the transfer-learning literature are
added. Nothing registered is replaced, rerun or reanalysed.

| Dataset | Classes | Splits |
|---|---|---|
| Oxford-IIIT Pet (Parkhi et al., CVPR 2012; CC BY-SA 4.0) | 37 | The published `test` list whole (3,669 images). The published `trainval` list divided once, stratified by class with seed 2026, into train (2,944) and validation (736, 20% of each class), because the dataset publishes no validation split. |
| Oxford 102 Flowers (Nilsback & Zisserman, ICVGIP 2008; no licence stated on the dataset page) | 102 | The published `setid.mat`: train 1,020, validation 1,020, test 6,149. |

Both are downloaded from the Visual Geometry Group's pages and laid out by
`prepare_benchmarks.py`, which checks each file's MD5 and writes the counts above
to a `prepared.json` beside the splits. The images are not redistributed here.

Everything else is the registered design: the same three architectures with the
same optimizers and learning rates, the same three variants, seeds 0–9 paired,
the same fixed settings, the same primary metric. 2 × 3 × 3 × 10 = 180 more
training runs, through `run_study.py --datasets pets,flowers102`. The sanity
check runs first for each added dataset and stops the extension if resnet18 at
seed 0 does not repeat itself (`results/pilot_pets_flowers102.json`).

How the added cells are analysed, fixed by this commit before any of them is
trained:

- The verdicts on H1, H2 and H3 stay those of the registered 18 cells. The added
  cells never enter them.
- The 12 added cells get the same per-cell analysis (items 1–6). H1's and H2's
  criteria are applied to them alone, and to all 30 cells together, and both are
  reported as an extension, with whatever they show. H3 has no counterpart: no
  subset is drawn from the added datasets.
- The paper reports the extension in a section of its own, after the registered
  results, and says it was added after they were known.

The reason for the choice is recorded as it was: the datasets were picked for
being standard, small enough for one GPU, from a different domain and with many
more classes; no run on either was made or seen before this commit.

*Pilot of the extension, run 2026-11-30 on the same RTX 5060 Ti
(`results/pilot_pets_flowers102.json`).* The determinism check passed on both
datasets: resnet18 at seed 0, trained twice in one process, gave identical test
accuracy (Pet 0.7070 and 0.7070; Flowers 0.7614 and 0.7614). All eight runs
succeeded. Wall time of one seed (resnet18 is the mean of its two runs):

| Dataset | resnet18 | convnext_tiny | swin_t | Grid |
|---|---|---|---|---|
| Oxford-IIIT Pet | 287 s | 362 s | 305 s | ≈ 7.9 h |
| Oxford 102 Flowers | 141 s | 356 s | 313 s | ≈ 6.7 h |

About 14.7 hours in total, an upper estimate for the reasons given under
**Pilot**. The grid started after this check.

*Result of the extension, 2026-11-30 (`results/summary.json`, key `extension`).*
All 180 runs succeeded; no seed was dropped. 12.9 hours of training, a figure
that includes periods in which the same machine ran test suites and CPU jobs,
so it overstates the grid alone; no accuracy depends on it. Applied to the 12
added cells, H1's criterion is rejected (noise/effect at least 0.5 in 5 cells)
and H2's is supported (both datasets have a cell above 10% at k = 1). With the
registered cells, 30 in all, both are supported. 9 of the 12 effects survived
Holm correction at ten seeds, against 0 of 18 on the registered grid. The
registered verdicts are unchanged.
