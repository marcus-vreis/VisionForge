import type { CollapseFacts, Dict, LrPlanEvidence } from "./pt";

// Help texts shared by two field names; see the same pair in pt.ts.
const workersHelp =
  "DataLoader processes that load images in parallel. When set to automatic, VisionForge divides the machine's free memory by the cost of one worker. On Windows each worker reloads torch and the CUDA DLLs (~1 GB), so too high a value doesn't make training slow: it keeps training from starting (WinError 1455).";
const lrFinalHelp =
  "The learning rate at the end of training, as a fraction of the initial one.";

// What the collapse note says about the suggested setting (components/ModelAdvice). "Trains
// normally" is a claim, so it is only ever a number, and only for the model whose recovery was run
// on the same setup; everywhere else the setting is just suggested.
const suggestedRemedy = (
  recoveredAccuracy: number | null,
  optimizer: string,
  learningRate: number,
): string =>
  recoveredAccuracy === null
    ? `We suggest ${optimizer} at ${learningRate}.`
    : `With ${optimizer} at ${learningRate}, accuracy was ${recoveredAccuracy.toFixed(2)} under the same conditions.`;

// The measured part of the collapse note. Every number was measured on classification, so on any
// other form the note says "In classification" and nothing more about the task (a VGG regressor was
// run too, ADR-101, so "this task was not measured" would be false), and it never carries the
// recovery over: "under the same conditions" would not be true there.
const measuredNote = (facts: CollapseFacts, whatHappened: string): string => {
  const { architecture, measuredOn, accuracy, recoveredAccuracy, optimizer, learningRate } = facts;
  const result = `(accuracy ${accuracy.toFixed(2)} on 4 classes)`;
  const measuredItself = architecture.toLowerCase() === measuredOn;
  if (facts.task !== "classification") {
    const finding = measuredItself
      ? `In classification, ${measuredOn} ${whatHappened} with Adam at 1e-3 ${result}.`
      : `In classification, ${measuredOn}, from the same family as ${architecture}, ${whatHappened} with Adam at 1e-3 ${result}; ${architecture} was not measured.`;
    return `${finding} ${suggestedRemedy(null, optimizer, learningRate)}`;
  }
  const finding = measuredItself
    ? `${architecture} ${whatHappened} with Adam at 1e-3 ${result}.`
    : `${architecture}: ${measuredOn}, from the same family, ${whatHappened} with Adam at 1e-3 ${result}; this model was not measured.`;
  return `${finding} ${suggestedRemedy(measuredItself ? recoveredAccuracy : null, optimizer, learningRate)}`;
};

/** 1st, 2nd, 3rd, 4th…: a place in the run queue. */
const ordinal = (n: number): string => {
  const lastTwo = n % 100;
  if (lastTwo >= 11 && lastTwo <= 13) return `${n}th`;
  const suffixes: Record<number, string> = { 1: "st", 2: "nd", 3: "rd" };
  return `${n}${suffixes[n % 10] ?? "th"}`;
};

/** English. Typed as the Portuguese dictionary, so the two cannot drift. */
export const en: Dict = {
  classSimilarity: {
    title: "Similar classes",
    help: "Before training, describes each image with a model already trained on ImageNet and compares the classes: which ones have images that look more like another class than like their own. These are the pairs training will find hardest to tell apart, and sometimes an image filed in the wrong folder. Runs on the CPU and reads up to 200 images per class.",
    start: "Compare the classes",
    progress: (done: number, total: number) => `${done} of ${total} images described`,
    described: (n: number, perClass: number, model: string) =>
      `${n} images described, up to ${perClass} per class, with ${model}.`,
    sampled: "The larger classes were evenly sampled.",
    unreadable: (n: number) => `${n} did not open.`,
    found: (n: number, share: string) =>
      `${n} ${n === 1 ? "pair of similar classes" : "pairs of similar classes"}: in ${n === 1 ? "it" : "each"}, at least ${share} of one class's images look most like an image of the other.`,
    none: (share: string) => `No pair reaches ${share}: the classes separate well in this description.`,
    pairColumn: "Pair",
    aLooksLikeB: "1st looks like 2nd",
    bLooksLikeA: "2nd looks like 1st",
    centroid: "Centroid similarity",
    morePairs: (n: number) => `${n} more pairs with little mixing not shown.`,
    examplesTitle: (a: string, b: string) => `See where ${a} and ${b} meet`,
    examplesHelp:
      "On the left, the image; on the right, the image most like it, which belongs to the other class. Check whether the left one's label is right: even in a pair with little mixing, a single image may be in the wrong folder.",
    nearest: (cls: string, sim: number) => `most similar: ${cls} (${sim.toFixed(3)})`,
    purityTitle: "See how well each class separates",
    purityHelp: "Share of images whose most similar image is of the same class (in parentheses, how many were described).",
    howTitle: "How it is measured",
    how: "Each image goes through a resnet18 trained on ImageNet, without its last layer: 512 numbers that put images of the same kind of thing close together. For each image the most similar one is found (cosine similarity, in any split). A pair is flagged when 10% or more of one class's images have their most similar image in the other. Centroid similarity compares each class's mean (1 is identical). The description comes from ImageNet, not from your dataset: classes that differ by a detail ImageNet ignores can look alike here and still be told apart by training.",
  },
  imageQuality: {
    title: "Brightness, contrast and sharpness",
    intro: (n: number) =>
      `Measured on ${n} images. An image outside the dataset's own normal range is often a capture error (underexposed, blown out, out of focus) or comes from another source; check it before training.`,
    metric: "Measure",
    median: "Median",
    middleHalf: "Middle half",
    normalRange: "Normal range",
    medianIn: (split: string) => `Median in ${split}`,
    metrics: { brightness: "Brightness (0–255)", contrast: "Contrast", sharpness: "Sharpness" },
    range: (metric: "brightness" | "contrast" | "sharpness", lo: number, hi: number) =>
      metric === "brightness" ? `${lo.toFixed(0)}–${hi.toFixed(0)}` : `≥ ${lo >= 100 ? lo.toFixed(0) : lo.toFixed(1)}`,
    none: "No image outside the normal range.",
    found: (kinds: string) =>
      `Outside the normal range: ${kinds}. A dark or blown-out image often also shows as flat and blurry, since it loses its tones.`,
    kinds: { dark: "Too dark", bright: "Too bright", flat: "No contrast", blurry: "Blurry" },
    kindHelp: {
      dark: "Brightness below the normal range. The number is the mean brightness, from 0 (black) to 255 (white).",
      bright: "Brightness above the normal range: blown-out or nearly white images.",
      flat: "Spread of gray levels below the normal range: nearly single-color images, sometimes blank.",
      blurry: "Edges weaker than in the rest of the dataset: out of focus, shaken, or upscaled from a small image.",
    },
    more: (n: number) => `${n} more not shown.`,
    howTitle: "How it is measured",
    how: (side: number, k: number) =>
      `Each image is read in grayscale and shrunk to at most ${side} px on its longest side. Brightness is the mean gray level; contrast, the standard deviation; sharpness, the variance of the Laplacian, the usual focus measure. The normal range comes from the dataset's own quartiles (Tukey, ${k} times the distance between the first and third quartiles), so a dataset that is dark by nature does not get every image flagged. High contrast and sharpness are not defects and are not flagged.`,
  },
  labelSuspects: {
    open: "Suspicious labels",
    short: "Images whose label the model confidently disputes",
    hint: "Runs this run's model over the dataset's splits and points at the images where it is sure of another class (confident learning).",
    help:
      "Each class's threshold is the model's mean confidence on the images of that class, at most 95%. An image is suspect when another class passes its own threshold and beats the labeled class. Check each one: it may be a wrong label, an ambiguous image or a model error. The full CSVs stay in the run's folder, under label_suspects/.",
    start: "Find suspicious labels",
    running: "Running the model…",
    runningHint: "The model is going through every image of the chosen splits; on large datasets it takes a few minutes.",
    error: (e: string) => `Failed: ${e}`,
    computedAt: (when: string) => `Computed on ${when}.`,
    missing: (splits: string) => `No folder in the dataset: ${splits}.`,
    found: (n: number, images: number) =>
      n === 0
        ? `No suspect in ${images} images.`
        : `${n} ${n === 1 ? "suspect" : "suspects"} in ${images} images.`,
    failed: (n: number) => `${n} images did not open.`,
    inSample:
      "The model trained on these images and tends to agree with the labels it memorized; validation and test say more.",
    image: "Image",
    given: "Label",
    suspected: "Model says",
    pGiven: "p(label)",
    pSuspected: "p(model)",
    more: (n: number, split: string) => `${n} more in the CSV label_suspects/${split}.csv`,
    pairsTitle: "See the classes the model confuses",
    pair: (given: string, taken: string, n: number) => `${given} taken for ${taken}: ${n} ${n === 1 ? "image" : "images"}`,
    splitNames: { train: "Train", val: "Validation", test: "Test" },
  },
  anomalyAnalysis: {
    title: "What the anomaly dataset holds",
    help:
      "Opens every image and shows how many each group holds, the sizes and color modes per group, training images that look like a defect image and normal test images already seen in training, and defects without a reference mask. Runs in the background and the last result is kept.",
    start: "Analyze the dataset",
    progress: (done: number, total: number) => `${done} of ${total} images`,
    complete: (n: number) => `${n} images analyzed.`,
    sampled: (n: number, total: number) => `A sample of ${n} of the ${total} images, spaced to cover every group.`,
    cancelled: (n: number) => `Canceled after ${n} images; the result covers those only.`,
    totals: (train: number, normal: number, anomalous: number, kinds: number) =>
      `Train: ${train} normal. Test: ${normal} normal and ${anomalous} defective, in ${kinds} ${kinds === 1 ? "kind" : "kinds"}.`,
    noProblems: "No ignored folder, suspicious image, size or mode unlike training, or missing mask.",
    noTrain: "The training folder of normal images is missing: the model has nothing to learn from.",
    noDefects: "The test has no defect folder: without anomalies the metrics have nothing to measure.",
    extraTrain: (folders: string) =>
      `Training has folders besides the normal one (${folders}). Training reads only the normal one; those images are left out.`,
    few: (list: string, min: number) =>
      `Defect kinds with fewer than ${min} images: ${list}. With so few, one image moves that kind's metric by several points.`,
    trainLikeDefect: (n: number) =>
      `${n} training images look like a defect image. If they are defects, the model learns they are normal.`,
    testLikeTrain: (n: number) =>
      `${n} normal test images look like a training image. On them the test measures memory, not generalization.`,
    sizeMismatch: (groups: string) =>
      `Most common size unlike training in: ${groups}. The model is measured on images in a format it never saw.`,
    modeMismatch: (groups: string) => `Color mode unlike training in: ${groups} (gray against RGB, for example).`,
    missingMasks: (n: number) =>
      `${n} defect images have no mask in ground_truth. Pixel-level metrics cannot use them.`,
    unreadable: (n: number) => `${n} images did not open.`,
    lookHelp: (d: number) =>
      `"Looks like" is an image whose dHash differs in at most ${d} of 64 bits: the same photo re-encoded, resized or in gray. Check each pair; it is not a verdict.`,
    groupsTitle: "Groups",
    groupColumn: "Group",
    imagesColumn: "Images",
    sizeColumn: "Most common sizes",
    modeColumn: "Color mode",
    train: "Train (normal)",
    testNormal: "Test (normal)",
    defect: (kind: string) => `Defect: ${kind}`,
    trainLikeDefectList: "See the training images that look like defects",
    testLikeTrainList: "See the test images that look like training",
    missingMasksList: "See the defects without a mask",
  },
  targetAnalysis: {
    title: "What the targets look like",
    help:
      "Reads the CSVs in full and shows, per target and split, the distribution, the outliers and how far validation and test sit from training; the correlation between targets; and the rows with a missing image or a cell that is not a number. Runs in the background and the last result is kept.",
    tukeyHelp: (k: number) =>
      `Outlier: a value below Q1 − ${k}×IQR or above Q3 + ${k}×IQR of training (Tukey's rule). Shift: how far the split's mean sits from training's, in training standard deviations.`,
    start: "Analyze targets",
    progress: (done: number, total: number) => `${done} of ${total} CSVs`,
    complete: (rows: string) => `Rows read: ${rows}.`,
    cancelled: "Canceled; the result covers the CSVs read up to then.",
    noProblems: "Every column exists, every listed image exists and every target cell is a number.",
    missingColumns: (split: string, cols: string) => `${split}: the CSV lacks the columns ${cols}.`,
    missingImages: (split: string, n: number, rows: number) =>
      `${split}: ${n} of ${rows} rows point at an image that does not exist. Training stops on them.`,
    badCells: (n: number) =>
      `${n} target cells are blank or not a number. Training stops on them; the list with the line is below.`,
    splitColumn: "Split",
    n: "n",
    bad: "invalid",
    mean: "mean",
    std: "std",
    min: "min",
    median: "median",
    max: "max",
    outliers: "outliers",
    shift: "shift (sd)",
    histogramLabel: (name: string) => `Histogram of ${name} per split`,
    range: (lo: string, hi: string) => `from ${lo} to ${hi}`,
    strokes: { train: "solid line", val: "dashed", test: "dotted" } as Record<string, string>,
    shifted: (split: string, sd: string) =>
      `${split}: its mean sits ${sd} standard deviations from training. The split measures the model on another range than the one it learned.`,
    outliersList: (n: number, lo: string, hi: string) => `See the ${n} outliers (outside ${lo} to ${hi})`,
    line: (n: number) => `line ${n}`,
    noImage: (image: string) => (image ? `${image} does not exist` : "no image"),
    correlationTitle: "Correlation between targets",
    correlation: (a: string, b: string, r: string) => `${a} × ${b}: r = ${r}`,
    correlationHelp:
      "Pearson's r over the rows where both are numbers, all splits together. Near ±1, one target nearly decides the other.",
    rowsTitle: "See the rows with a problem",
  },
  analysisJob: {
    splitNames: { train: "Train", val: "Validation", test: "Test" } as Record<string, string>,
    cancel: "Cancel",
    cancelling: "Canceling…",
    failed: (error: string) => `The analysis failed: ${error}`,
    savedAt: (when: string) => `Last analysis kept: ${when}.`,
    savedStale: "The files changed since: the result may be out of date.",
  },
  maskAnalysis: {
    title: "What the masks hold",
    help:
      "Opens every image/mask pair and measures the share of pixels of each class, per split; the coverage of each mask; ids outside the classes; masks of another size than their image or in color; and tiny regions, which the resize for training can erase. Runs in the background and the last result is kept.",
    start: "Analyze masks",
    progress: (done: number, total: number) => `${done} of ${total} pairs`,
    complete: (n: number) => `${n} pairs analyzed.`,
    sampled: (n: number, total: number) =>
      `A sample of ${n} of the ${total} pairs, spaced to cover every split.`,
    cancelled: (n: number) => `Canceled after ${n} pairs; the result covers those only.`,
    unpaired: (split: string, noMask: number, noImage: number) =>
      `${split}: ${noMask} images without a mask and ${noImage} masks without an image (pairs match by file name, without extension). Training refuses an image without a mask.`,
    noProblems: "No id outside the classes, color mask, size mismatch or unreadable file.",
    outOfRange: (ids: string, pixels: number, last: number) =>
      `Ids outside the classes: ${ids} (${pixels} pixels). Classes run from 0 to ${last}; check the class count or the ignore_index.`,
    color: (n: number) =>
      `${n} color (RGB) masks. Training expects a single-channel mask with the class id in each pixel.`,
    sizeMismatch: (n: number) =>
      `${n} masks of another size than their image. Training resizes both, and the mask no longer lies on the object.`,
    unreadable: (n: number) => `${n} pairs did not open.`,
    absent: (ids: string) => `Classes with no pixel at all: ${ids}. The model has no way to learn them.`,
    classesTitle: "Share of pixels per class",
    classColumn: "Class (id)",
    allColumn: "All",
    ignoreId: (id: number) => `${id} (ignored)`,
    badId: (id: number) => `${id} (outside the classes)`,
    classesHelp:
      "As a percent of each split's pixels. A class with a very small share weighs little in the loss: class weights or another loss can help.",
    coverageTitle: "Coverage of each mask",
    coverageEmpty: "empty",
    coverageHelp:
      "The share of each mask that is neither background (class 0) nor ignored. Many empty masks teach the model to predict background only.",
    tinyTitle: "Tiny regions",
    tiny: (images: number, list: string, share: number) =>
      `${images} masks have regions smaller than ${share}% of the image: ${list}. Shrinking the image to the training size can erase them.`,
    tinyClass: (id: number, n: number) => `class ${id}: ${n}`,
    noTiny: (share: number) => `No region smaller than ${share}% of the image.`,
    examplesTitle: "See the files found",
    kinds: {
      out_of_range: "id outside the classes",
      color: "color mask",
      size_mismatch: "size differs from the image",
      unreadable: "did not open",
      tiny: "tiny region",
    },
    splitNames: { train: "Train", val: "Validation", test: "Test" },
  },
  evidence: {
    audit: "Audit images",
    auditing: "Auditing images…",
    title: "Split audit",
    scope: "Exact duplicates by SHA-256. Visual similarity is not checked.",
    clean: "No findings in the audited splits.",
    findings: "The audit found problems.",
    failed: "Failed to audit the images.",
    groupManifest: "Group CSV (optional)",
    groupHint: "Columns path,group; paths relative to the dataset root. In K-fold, whole groups stay in the same fold.",
    groupPlaceholder: "groups.csv",
    strictGroups: "Require a group for every image",
    strictHint: "Use with a group CSV to detect images without a group.",
    nearDuplicates: "Look for near-duplicates across splits",
    nearHint:
      "Opens every image and compares a 64-bit visual hash: finds the same photo re-encoded, resized or with its brightness changed in different splits, which leaks the test set into training. Slower than the exact-copy search. Single-colour images are left out.",
    scopeNear: (bits: number) =>
      `Exact duplicates by SHA-256 and visual near-duplicates across splits (dHash, up to ${bits} of 64 bits apart).`,
    nearCount: (n: number) => `Near-duplicate groups across splits: ${n}`,
    duplicateCount: (n: number) => `Exact duplicate groups: ${n}`,
    missingCount: (n: number) => `Missing splits: ${n}`,
    optionalAbsent: (split: string) => `${split}: absent (optional, training runs without it)`,
    emptyCount: (n: number) => `Empty splits: ${n}`,
    unreadableCount: (n: number) => `Unreadable images: ${n}`,
    groupCount: (n: number) => `Groups crossing splits: ${n}`,
    imageCount: (split: string, n: number) => `${split}: ${n} images`,
    details: "Details (up to 5 findings per category, 5 paths per group)",
    bundle: "Download experiment bundle",
    bundling: "Preparing bundle…",
    bundleFailed: "Failed to download the bundle.",
    notes: {
      yolo: "Reads images/<split> or <split>/images; labels are left out.",
      masks: "Reads only each split's image folder; masks are left out.",
      csv: "Reads the images each CSV lists: the same image in two CSVs is a duplicate across splits.",
      anomaly: "Compares training with the whole test set, normal and defective: a test image copied into training shows up here.",
    },
  },
  common: {
    back: "Back",
    skip: "Skip",
    close: "Close",
    cancel: "Cancel",
    loading: "Loading…",
  },
  // The five task families by name: the history tabs and the queue rows.
  taskNames: {
    classification: "Classification",
    detection: "Detection",
    regression: "Regression",
    segmentation: "Segmentation",
    anomaly: "Anomaly",
  },
  // The button that downloads a run's model card, in the run detail and in the
  // results view.
  modelCard: {
    button: "↓ markdown",
    title: "Download this run's model card (markdown)",
  },
  // The confidence interval a metric's tooltip explains (the run detail and the
  // results view show the same one).
  metrics: {
    ciTooltip: (percent: number, resamples: number, samples: number) =>
      `${percent}% CI (percentile bootstrap): ` +
      `${resamples} resamples of the ${samples} test ${samples === 1 ? "image" : "images"}. ` +
      `Captures the sampling uncertainty of the test split with this model ` +
      `held fixed — not the variation between training runs, which multi-seed ` +
      `replicates measure.`,
  },
  // The Colab corner of the header (ADR-163): CLI install, login per profile, balance.
  colab: {
    dialogLabel: "Google Colab",
    chipRuntimes: (n: number) => (n === 1 ? "1 runtime alive" : `${n} runtimes alive`),
    chip: {
      not_installed: "colab · off",
      installing: "colab · installing…",
      install_failed: "colab · failed",
      logged_out: "colab · sign in",
      login_pending: "colab · waiting for code",
      connected: "colab · connected",
    },
    intro: "Train on your Google account's GPU.",
    introMore:
      "VisionForge talks to Colab through the official CLI, installed in an environment of its own. The run joins the same queue as local ones and comes back to the History when it ends.",
    howItWorks: "how it works",
    learnMore: "learn more",
    sectionConnect: "Connection",
    sectionAccount: "Account and usage",
    install: (version: string) => `install the Colab CLI (v${version})`,
    installing: "Installing the Colab CLI… this takes a minute or two.",
    installFailed: "The install failed:",
    retry: "try again",
    login: "sign in with Google",
    loginStep1: "1. Open this page, sign in with your account and authorize.",
    openPage: "open Google's page",
    loginStep2: "2. Google shows a code. Paste it here:",
    codePlaceholder: "authorization code",
    badCode: "Paste the whole code, without spaces.",
    confirm: "confirm",
    cancel: "cancel",
    account: (email: string) => `Account: ${email}`,
    accountUnknown: "Account connected (no e-mail was reported).",
    perProfile: "The sign-in applies to this profile only.",
    switchAccount: "switch account",
    balance: (units: string) => `Balance: ${units} compute units`,
    hoursLeft: (hours: number, rate: string) => `≈ ${hours} h at the current rate (${rate}/h)`,
    noRate: "No runtime is active now; the hours left depend on the GPU you pick.",
    usageFailed: "Failed to read the balance.",
    loadFailed: "Failed to reach the server.",
    driveRoot: "This computer's \"My Drive\" folder",
    driveRootPlaceholder: "G:\\My Drive",
    driveRootOther: "use another \"My Drive\" folder",
    driveExport: "Also save the run to Drive",
    driveChecking: "Looking for Google Drive for desktop…",
    driveFolder: "Dataset folder",
    driveFolderPlaceholder: "empty = the form's folder",
    drivePick: "choose folder in Drive",
    driveRemote: (path: string) => `On Colab: ${path}`,
    driveBrowserLabel: "My Drive folders",
    driveHome: "My Drive",
    driveLoading: "Reading folders…",
    driveEmpty: "No sub-folders here.",
    driveTruncated: (n: number) => `Showing only the first ${n} folders.`,
    driveUse: "use this folder",
    driveOpen: "open Drive folder",
    driveRetry: "look again",
    driveMissingTitle: "Google Drive for desktop not found",
    driveStep1: "Install and open Google Drive for desktop.",
    driveStep2: "Put the dataset inside \"My Drive\".",
    driveStep3: "Come back here and choose the folder.",
    sourcePlaceholder: "https://…/dataset.zip",
    badSource: "Use an http(s) URL of a zip, torchvision:<name> or hf:<owner/name>.",
    // The strategy step has Replicates on (ADR-056): Colab trains one run.
    replicatesBlocked:
      "Replicates run on this computer only: Colab trains one run at a time. Set the strategy back to Single run to train on Colab.",
    comparisonBlocked:
      "The replicated comparison runs on this computer only: Colab trains one run at a time. Set the strategy back to Single run to train on Colab.",
    // Colab as a place to train, in the device selector (ADR-211).
    target: {
      menuTitle: "google colab",
      option: (gpu: string) => `Colab · ${gpu}`,
      optionSubtitle: "Your Google account's GPU",
      pill: (gpu: string) => `COLAB · ${gpu}`,
      account: (email: string) => `account ${email}`,
      balance: (units: string) => `${units} CU`,
      balanceTitle: (units: string) => `Balance: ${units} compute units`,
      runtimes: (n: number) => (n === 1 ? "1 active runtime" : `${n} active runtimes`),
      allocated: (hardware: string) => `allocated: ${hardware}`,
      notConnected: "To use it: install the CLI and sign in with Google from the colab button in the header.",
      onlyClassification: "Colab trains classification only, for now.",
      train: "▶ Train on Colab",
      lockedData: "Say where Colab takes the dataset from, on the Data step, to unlock Train",
      panelHint:
        "To train: pick Colab in the device selector, beside the Train button. The dataset is asked on the Data step.",
      dataKicker: "// dataset for colab",
      dataIntro:
        "The training will run on Colab, and its machine cannot read this computer's folders. Say where it takes the dataset from.",
      kind: "Dataset origin",
      kindDrive: "My Drive folder",
      kindLink: "Link or catalog",
      linkLabel: "Zip URL, torchvision:name or hf:owner/name",
      backupNote:
        "A PC folder that Drive for desktop only mirrors as a backup lives under \"Computers\", not \"My Drive\", and Colab cannot reach it. Copy the dataset into \"My Drive\".",
      linkClasses:
        "A link's dataset is not read on this computer: check the Task type and the number of classes right below.",
      reviewOrigin: "Dataset on Colab",
      noFolder: "Pick the dataset folder in My Drive.",
      formFolder: (path: string) => `With no folder picked, the form's own is used: ${path}`,
    },
    sessionsTitle: "Active runtimes",
    sessionsNone: "No runtime is alive.",
    stopSession: "stop",
    sessionNotOurs: "started elsewhere; stop it at colab.research.google.com",
  },
  update: {
    available: (version: string) => `update available · v${version}`,
    apply: "update and reopen",
    retry: "try again",
    confirm: (version: string) =>
      `Install v${version}? The GUI closes, installs and reopens by itself; this page reloads when it is back. No training is running.`,
    confirmYes: "update now",
    confirmNo: "not now",
    skip: "skip this version",
    whatsNew: "what changed",
    updating: (version: string) => `installing v${version}… the page reloads by itself`,
    timeout:
      "The GUI is not back yet. It may be installing dependencies; reload the page in a few minutes.",
    failed: (version: string) =>
      `The update to v${version} failed and the previous version is still running.`,
    logAt: (path: string) => `Details in ${path}`,
    copy: "copy",
    copied: "copied",
    blocked: {
      source: "You are running from a source checkout. To update:",
      no_installer: "This environment has neither pip nor uv. To update:",
      remote: "Only someone at the server's own machine can update it. There, run:",
      busy: "A training is running or queued. Update once the queue is empty, or run:",
    },
  },
  header: {
    guide: "guide",
    guideTitle: "Open the guides: interface tour and first training",
    changeName: "Change name",
  },
  language: {
    label: "Language",
    switchTo: "Switch to Portuguese",
    names: { pt: "Português", en: "English" },
  },
  taskColor: {
    label: (task: string) => `${task} color`,
    title: "Task color",
    other: "Other color",
    reset: "Back to the original color",
  },
  a11y: {
    skipToContent: "Skip to content",
  },
  theme: {
    label: "Theme",
    names: { system: "Automatic (follows the system)", light: "Light", dark: "Dark" },
  },
  errors: {
    cannotConnect: "Couldn't reach the server. Check that the backend is running.",
    validation: "There are validation errors in the form.",
    markdownExport: (status: number) => `Failed to export Markdown (HTTP ${status}).`,
    deviceInfo: "Failed to load devices.",
    // The preprocessing and augmentation previews fail with the same sentence.
    previewFailed: "Failed to generate the preview.",
  },
  app: {
    // The browser tab title while no run has just ended (the static one in
    // index.html is only what shows before the page loads).
    pageTitle: "VisionForge — Local AI Training",
    pageTitleServer: "VisionForge — AI Training on a Shared Server",
    train: {
      simple: "▶ Train",
      cv: "▶ Run K-fold",
      sweep: "▶ Run sweep",
      replicates: "▶ Run replicates",
      compare: "▶ Compare architectures",
      replicatedComparison: "▶ Run comparison",
    },
    error: "Error",
    unnamedRun: "unnamed run",
  },
  errorBoundary: {
    title: "Something went wrong on this screen",
    body: "An unexpected error interrupted this part of the interface. Reload the page to continue.",
    reload: "Reload page",
  },
  bottomBar: {
    enqueue: "Add to queue",
    enqueued: "Queued: it starts when its turn comes. Follow it from the queue button.",
    trainLockedReview: "Open the Review step to enable Train",
    trainLockedData: "Choose the dataset in the Data step to enable Train",
    history: "history",
    datasets: "datasets",
    datasetsTitle: "Download a dataset to your datasets folder",
    queue: "queue",
    queueTitle:
      "Open the run in progress and see the ones waiting for the GPU — you can stop one or remove another",
  },
  deviceSelector: {
    using: "using",
    loadingTitle: "Loading devices…",
    cudaUnavailableTitle: "CUDA unavailable — CPU only",
    cudaTitle: (version: string, gpus: number) =>
      `CUDA ${version} · ${gpus} ${gpus === 1 ? "GPU" : "GPUs"}`,
    cudaSummary: (version: string, gpus: number) =>
      `cuda ${version} · ${gpus} ${gpus === 1 ? "gpu" : "gpus"}`,
    gpuName: (index: number, name: string) => `GPU ${index} · ${name}`,
    multiGpu: (gpus: number) => `Multi-GPU (${gpus} GPUs)`,
    loadingShort: "loading…",
    errorPrefix: (message: string) => `error: ${message}`,
    cudaNotDetected: "cuda not detected",
    cpuSubtitle: "Train on the CPU",
    // Apple's GPU is experimental until it is checked on a real Mac (ADR-192).
    mpsTitle: "Apple GPU (MPS) · experimental",
    mpsSummary: "apple gpu (mps)",
    mpsOption: "Apple GPU (MPS)",
    mpsSubtitle: "Train on the Mac's GPU · experimental",
  },
  welcome: {
    askName: "What's your name?",
    placeholder: "type here",
    nameLabel: "Your name",
    enter: "Enter ↵",
    // How the welcome and the header greet, by pronoun (ADR-126).
    greet: { ele: "Welcome", ela: "Welcome", neutro: "Welcome" },
    pronounLabel: "Your pronouns",
    pronounNames: { ele: "he/him", ela: "she/her", neutro: "they/them" },
  },
  // Profiles on a shared server (ADR-114): one output folder per person.
  mlflow: {
    label: "Export training runs to local MLflow",
    hint: "Written on this machine only. Requires the mlflow extra.",
    saveFailed: "Failed to save MLflow setting.",
    warning: "MLflow export incomplete",
    notInstalled: "MLflow is not installed on this computer. Install the VisionForge mlflow extra and retry the export.",
    schemaMismatch: "Another MLflow version wrote the MLflow database, and the installed one cannot open it. If the installed one is newer, copy outputs/mlflow/mlflow.db, run mlflow db upgrade sqlite:///outputs/mlflow/mlflow.db in the VisionForge folder and retry the export. If it is older, update MLflow.",
    retry: "Retry export",
    retrying: "Exporting…",
    retryFailed: "Failed to retry export.",
  },
  wandb: {
    label: "Send training runs to Weights & Biases",
    hint: "Private project in your account: config and metrics. Dataset, paths and code stay here.",
    project: "Project",
    entity: "User or team (optional)",
    entityHint: "Empty uses the key owner's user.",
    saveTarget: "Save destination",
    saveFailed: "Failed to save the W&B setting.",
    token: "W&B API key",
    tokenHint: "Create the key in your W&B account settings. It is saved on the VisionForge server, for this profile only, and never comes back to the page.",
    configured: "Key saved in this profile.",
    saveToken: "Save key",
    removeToken: "Forget key",
    shared: "This server accepts connections from other machines: whoever picks this profile can upload with the saved key.",
    tokenFailed: "Failed to save the W&B key.",
    open: "Open in W&B",
    warning: "W&B upload incomplete",
    notInstalled: "W&B is not installed on this computer. Install the VisionForge wandb extra and retry the upload.",
    tokenMissing: "This profile has no W&B key. Save one in the profile settings and retry the upload.",
    notPrivate: "The project already exists on W&B and is not private. Pick another project name or make it private on W&B.",
    retry: "Retry W&B upload",
    retrying: "Uploading…",
    retryFailed: "Failed to retry the W&B upload.",
  },
  comet: {
    label: "Send training runs to Comet",
    hint: "Private project in your account: config and metrics. Dataset, paths and code stay here.",
    project: "Project",
    workspace: "Workspace (optional)",
    workspaceHint: "Empty uses the key's default workspace.",
    saveTarget: "Save destination",
    saveFailed: "Failed to save the Comet setting.",
    token: "Comet API key",
    tokenHint: "Create the key in your Comet account settings. It is saved on the VisionForge server, for this profile only, and never comes back to the page.",
    configured: "Key saved in this profile.",
    saveToken: "Save key",
    removeToken: "Forget key",
    shared: "This server accepts connections from other machines: whoever picks this profile can upload with the saved key.",
    tokenFailed: "Failed to save the Comet key.",
    open: "Open in Comet",
    warning: "Comet upload incomplete",
    notInstalled: "Comet is not installed on this computer. Install the VisionForge comet extra and retry the upload.",
    tokenMissing: "This profile has no Comet key. Save one in the profile settings and retry the upload.",
    notPrivate: "The project already exists on Comet and is public. Pick another project name or make it private on Comet.",
    busy: "Another Comet upload was open on this server. Retry once it ends.",
    retry: "Retry Comet upload",
    retrying: "Uploading…",
    retryFailed: "Failed to retry the Comet upload.",
  },
  codeTour: {
    stepsLabel: "Training steps",
    steps: {
      data: { title: "Data", text: "Reads the images and prepares them for the network." },
      model: { title: "Model", text: "Builds the network that will learn." },
      loss: { title: "Loss", text: "Defines how the error of each prediction is measured." },
      train: { title: "Training epoch", text: "Goes through every batch and adjusts the weights." },
      validate: { title: "Validation", text: "Measures the model on images it did not train on." },
      test: { title: "Test and report", text: "Measures the best model on the test set and writes the report." },
    },
    patchcoreSteps: {
      train: { title: "Memory bank", text: "Extracts features of the normal images and keeps the typical ones." },
      validate: { title: "Scoring", text: "Measures how far each image is from the bank." },
    },
    live: "running now",
    liveGroup: (steps: string[]) =>
      `running: ${steps.length > 1 ? `${steps.slice(0, -1).join(", ")} or ${steps[steps.length - 1]}` : steps[0]} (the log does not say which)`,
    resume: "back to what is running",
    functionsLabel: "Functions of this step",
    granularity: "It marks the step that is running, not the line: training reports per epoch and per batch.",
    noteToggle: (lines: string) => `Note (${lines})`,
    library: (name: string, version: string, license: string) =>
      `${name} ${version} code, as installed in your environment, licensed ${license}: it is not VisionForge's code, only shown here.`,
    notesResolved: (resolved: number, total: number) =>
      `${resolved} of ${total} notes found their line in this version.`,
    where: (file: string, name: string, line: number) => `${file} · ${name} · line ${line}`,
    lines: (first: number, last: number) => (first === last ? `line ${first}` : `lines ${first}–${last}`),
    active: "this run's path",
    inactive: "not used in this run",
    loading: "Loading the code…",
    failed: "Failed to load the code.",
    missing: "There is no annotated code for this task yet.",
  },
  zenodo: {
    title: "Zenodo draft",
    open: "Create a Zenodo draft",
    // The service's name on its closed button, beside its mark.
    service: "Zenodo",
    intro: "Zenodo archives the experiment and, when you publish, mints a DOI to cite in the paper. Only a draft leaves from here: title, authors, license and publishing stay with you, on the Zenodo site.",
    site: "Where to create it",
    production: "Zenodo (zenodo.org)",
    sandbox: "Test sandbox (sandbox.zenodo.org)",
    sandboxHint: "The Sandbox is a test Zenodo with its own account and token: its DOIs are not real and its records may be deleted. Use it to check first.",
    token: "Zenodo token",
    tokenHint: "Create it under Account → Applications → Personal access tokens, with the deposit:write scope only. Without deposit:actions, the token cannot publish. It is saved on the server for this profile and never shown again.",
    configured: "Token configured for this profile.",
    saveToken: "Save token",
    removeToken: "Remove token",
    shared: "Shared server: profiles are not access control. Other people who reach this server can use this profile's token.",
    loading: "Building the package…",
    preview: "What goes into the draft",
    file: (name: string, size: string) => `${name} · ${size}`,
    pathsNote: "In run.json, this machine's paths keep only their final name (the dataset folder becomes just its name), without your user name; addresses go without user or password.",
    leftOut: (n: number) => (n === 1 ? "1 item was left out" : `${n} items were left out`),
    checkpointWarning: "The checkpoint goes as it was saved and may contain internal metadata, paths and labels. Review where the file came from before uploading.",
    confirm: "Nothing is published: the draft is not public until you publish it on Zenodo.",
    send: "Create draft",
    busy: "Uploading…",
    failed: "Failed to complete the Zenodo operation.",
    success: "Open the draft on Zenodo",
    next: "There, fill in title, authors and license. Publishing mints a permanent DOI, and a published record cannot be deleted.",
    close: "Close",
  },
  github: {
    title: "Send to GitHub",
    open: "Send the report to GitHub",
    // The service's name on its closed button, beside its mark.
    service: "GitHub",
    intro: "Keeps this run in a private experiments repository, in a folder of its own: a README with the metrics, the per-epoch table and the charts, plus run.json. The weights do not go: they belong on the Hugging Face Hub or Zenodo.",
    loading: "Building the files…",
    token: "GitHub token",
    tokenHint: "Create it under Settings → Developer settings → Fine-grained tokens, for the experiments repository only, with the Contents: read and write permission. It is saved on the server for this profile and never shown again.",
    configured: "Token configured for this profile.",
    oauthConnect: "Connect with GitHub",
    oauthHint: "Opens GitHub so you authorize this server; when you come back the token is saved in this profile, like one pasted below. GitHub asks for write access to all your repositories (the repo scope); to limit it to one repository, paste a fine-grained token.",
    oauthConnected: "GitHub connected: publishing a run uses this account.",
    oauthDenied: "GitHub not connected: the authorization was refused on GitHub.",
    oauthFailed: "GitHub not connected: GitHub returned no token. Try again or paste a token.",
    saveToken: "Save token",
    removeToken: "Remove token",
    shared: "Shared server: profiles are not access control. Other people who reach this server can use this profile's token.",
    preview: "Files in the commit",
    folder: (folder: string) => `Folder in the repository: ${folder}`,
    noWeights: "No weights. In run.json, this machine's paths keep only their final name, and addresses go without user or password.",
    readme: "README preview",
    repo: "Private repository (user/repository)",
    repoPlaceholder: "user/experiments",
    confirm: "The repository must exist and be private; a public one is refused. Everything goes in one commit, on the default branch.",
    send: "Send to the repository",
    busy: "Uploading…",
    failed: "Failed to complete the GitHub operation.",
    success: "Open the folder on GitHub",
    close: "Close",
  },
  dvc: {
    title: "Version with DVC",
    open: "Version with DVC",
    // The service's name on its closed button, beside its mark.
    service: "DVC",
    intro: "Keeps this run in a git repository with DVC on this computer, in a folder of its own. README, run.json, charts and the files DVC compares (params.yaml, metrics.json, history.csv and dvc.yaml) go to git; the weights go to DVC. Then dvc metrics show, dvc params diff and dvc plots show compare the runs.",
    repo: "Repository folder (full path)",
    repoPlaceholder: "C:\\research\\experiments",
    check: "Preview",
    loading: "Building the files…",
    state: {
      missing: "The folder does not exist yet.",
      not_dir: "This path is a file, not a folder.",
      not_git: "The folder is not a git repository.",
      no_dvc: "The folder is a git repository without DVC.",
    },
    prepareHint: "Prepare folder creates the folder if needed, runs git init and dvc init and commits only DVC's own files.",
    prepare: "Prepare folder",
    noGit: "git was not found on this computer.",
    noDvc: "DVC was not found. Install the visionforge-studio[dvc] extra, or DVC on the PATH, and reopen VisionForge.",
    preview: "Files",
    folder: (folder: string) => `Folder in the repository: ${folder}`,
    storageGit: "git",
    storageDvc: "DVC",
    remote: (name: string) => `The weights go to DVC's default remote, "${name}" (dvc push).`,
    noRemote: "No default DVC remote: the weights stay in the local cache until you configure one.",
    readme: "README preview",
    confirm: "The commit takes only this folder; whatever you had staged in git stays as it was. Nothing goes to the git remote (no git push).",
    send: "Version",
    busy: "Versioning…",
    failed: "Failed to complete the DVC operation.",
    committed: (commit: string) => `Commit ${commit} made.`,
    unchanged: "Nothing changed since the last export: no new commit.",
    savedAt: (path: string) => `Files in ${path}`,
    pushed: "Weights pushed to the DVC remote.",
    pushFailed: "The commit was made, but dvc push failed. Check the remote and version again to retry.",
    close: "Close",
  },
  hub: {
    checkpointAsSaved: "The checkpoint goes as it was saved and may contain internal metadata, paths and labels. Review where the file came from before uploading.",
    checkpointWarning: "Local paths recognized in the checkpoint keep only their final name, and recognized addresses go without user or password; it may still contain internal metadata and labels. Review the file’s origin before uploading.",
    title: "Send to Hugging Face Hub",
    open: "Review the upload to the Hugging Face Hub",
    // The service's name on its closed button, beside its mark.
    service: "Hugging Face Hub",
    loading: "Loading preview…",
    preview: "Files to upload",
    card: "Model card preview",
    token: "Hugging Face token",
    tokenHint: "The token is saved on the server for this profile and is never displayed again.",
    configured: "Token configured for this profile.",
    saveToken: "Save token",
    removeToken: "Remove token",
    shared: "Shared server: profiles do not provide access control. Other people with access to this server can use this profile’s token.",
    repo: "Destination repository (user/model)",
    confirm: "Review the files and destination. Uploading publishes these files to the specified repository; visibility follows the repository settings.",
    send: "Upload reviewed files",
    busy: "Processing…",
    failed: "Failed to complete the Hub operation.",
    success: "Open repository on the Hub",
    close: "Close preview",
  },
  profile: {
    who: "Who are you?",
    unnamed: "Unnamed",
    listLabel: "Profiles",
    create: "create new profile",
    createTitle: "New profile",
    nameLabel: "Profile name",
    namePlaceholder: "e.g. Ana Souza",
    folder: (slug: string) => `folder: outputs/profiles/${slug}`,
    folderNone: "Use at least one letter (a-z) or a digit.",
    submit: "Create ↵",
    creating: "Creating…",
    back: "← back",
    notice: "Profiles organise history; they do not restrict access.",
    menuTitle: "Profile and integrations",
    integrations: "Integrations",
    integrationsNote: "apply to future runs",
    switchProfile: "Switch profile",
    exists: "A profile with that name already exists.",
    invalid:
      "That name cannot become a folder. Use at least one letter (a-z) or a digit.",
    failed: "Couldn't create the profile.",
    queueOwner: (name: string) => `profile ${name}`,
  },
  server: {
    account: (user: string) => `account: ${user}`,
    quota: (used: string, limit: string) => `disk: ${used} of ${limit}`,
    quotaFull:
      "Your folder is full. Delete runs in the History to train or download datasets again.",
    menuNote:
      "Shared server. What does not work on a server yet is hidden.",
    foldersTitle: "On this server, the dataset has to be in one of these folders:",
    foldersTitleRun: "On this server, the images have to be in one of these folders:",
    folderOwn: "your folder",
    tokensEncrypted: "This server keeps the token encrypted on disk.",
    tokensPlain:
      "This server keeps the token as plain text in its config folder; whoever runs the server can read it.",
    keyOnce: "Used for this download only; the server does not keep the key.",
    downloadFolder: "Folder name",
    downloadTarget: "It goes into your dataset folder:",
    destHint:
      "On this server it goes into your dataset folder; a copy, when the original is a shared one.",
    folderShared: "shared",
    foldersHint: "Paste the full path into the field above.",
    foldersLabel: "The server's dataset folders",
  },
  datasetsOverlay: {
    kicker: "// datasets",
    title: "Training data",
    description:
      "Download a dataset once, then point any task's dataset field at its folder.",
    tabGet: "Download",
    tabExplore: "Explore",
    tabMine: "My datasets",
    tabTasks: "My tasks",
    tabsLabel: "Dataset tools",
  },
  ownTaskFiles: {
    title: "My tasks on this server",
    intro:
      "Send a task file (.py) with your own task. The file is imported only in an isolated process on the server.",
    loading: "loading…",
    loadFailed: "Failed to list your task files.",
    filesHeading: "Task files",
    tasksOf: (file: string) => `Tasks registered by ${file}`,
    empty: "You have not sent any task file yet.",
    send: "Send .py",
    sendLabel: "Task file (.py)",
    sending: "Inspecting…",
    sendingNote: "The server imports the file in an isolated process. It takes a few seconds.",
    sent: (name: string) => `The file ${name}.py was accepted.`,
    invalidExtension: (file: string) => `${file}: a task file must end in .py.`,
    invalidName: (name: string) =>
      `The name "${name}" will not do. Use lowercase letters, digits and _, starting with a letter, up to 40 characters.`,
    invalidEmpty: (file: string) => `${file} is empty.`,
    invalidSize: (file: string, limit: string) => `${file} is over ${limit}.`,
    rejected: "The server did not accept the file:",
    quotaFull: "No room left in your folder:",
    busy: "The server is busy, try again shortly:",
    failed: "Failed to send the file:",
    delete: "Delete",
    deleteLabel: (name: string) => `Delete the task file ${name}`,
    confirm: (name: string) => `Delete ${name}.py and its tasks? This cannot be undone.`,
    confirmYes: "Yes, delete",
    confirmNo: "Cancel",
    deleting: "deleting…",
    deleted: (name: string) => `The file ${name}.py was deleted.`,
    deleteFailed: "Failed to delete the file:",
    hiddenTag: "tab hidden",
    restore: "Restore tab",
    restoreLabel: (label: string) => `Restore the tab of task ${label}`,
    restoring: "restoring…",
    restored: (label: string) => `The tab of ${label} is back.`,
    restoreFailed: "Failed to restore the tab:",
  },
  ownDatasets: {
    title: "My datasets on this server",
    intro:
      "The datasets you downloaded or created on this server live in your folder and count against your disk space. Delete the ones you no longer use to free space.",
    loading: "loading…",
    loadFailed: "Your datasets could not be listed.",
    empty: "Your dataset folder is empty.",
    delete: "Delete",
    deleteLabel: (name: string) => `Delete the dataset ${name}`,
    confirm: "Delete for good? This cannot be undone.",
    confirmYes: "Yes, delete",
    confirmNo: "Cancel",
    deleting: "deleting…",
    deleted: (name: string) => `The dataset ${name} was deleted.`,
    failed: "The dataset could not be deleted.",
    uploadIntro:
      "Send a dataset from your computer as a .zip: it becomes a folder among your datasets. If the connection drops, resume: only what is missing is sent again.",
    uploadName: "New folder name",
    uploadNameHint: "Empty: the file's name, without .zip.",
    upload: "Send .zip",
    uploadProgress: (percent: number, sent: string, total: string) =>
      `sending… ${percent}% (${sent} of ${total})`,
    uploadFinishing: "checking and unpacking on the server…",
    uploadResume: "Resume upload",
    uploadCancel: "Cancel upload",
    uploaded: (name: string) => `The dataset ${name} arrived and is in your folder.`,
    uploadFailed: "The upload stopped. Resume it to send only what is missing.",
    deleteAfterRun: "Delete after the next training",
    deleteAfterRunHint:
      "Once the next training that uses this dataset ends, finished, failed or stopped, the server deletes it to free your space. A training still waiting for it keeps it until it ends too.",
    deleteAfterRunBadge: "deleted after the next training",
  },
  datasetCleanup: {
    deleted: (name: string, size: string) =>
      `The dataset ${name} (${size}) was deleted after this training, as asked when it was sent.`,
    failed: (name: string, reason: string) =>
      `The dataset ${name} could not be deleted after this training: ${reason}. See your datasets to delete it.`,
  },
  datasetLab: {
    kicker: "// dataset lab",
    dialogLabel: (name: string) => `Dataset lab: ${name}`,
    back: "Back",
    backTitle: "Closes the lab and goes back to choosing the dataset (Esc)",
    sectionsLabel: "Lab tools",
    sections: {
      overview: "Overview",
      resplit: "Re-split",
      incorporate: "Add images",
      merge: "Merge datasets",
      coco: "COCO",
    },
    typeClassification: "Classification",
    typeDetection: "Detection (YOLO)",
    noDataset: "COCO conversion",
    noDatasetHint: "No dataset open: only converting a COCO folder is available here.",
    images: (n: number) => `${n} ${n === 1 ? "image" : "images"}`,
    classes: (n: number) => `${n} ${n === 1 ? "class" : "classes"}`,
    boxes: (n: number) => `${n} ${n === 1 ? "box" : "boxes"}`,
    openLab: "Open lab",
    openLabHint: "Opens this dataset's overview and tools full screen.",
    cocoEntry: "Convert a COCO folder",
    cocoEntryHint: "Creates a YOLO dataset from COCO annotations, without opening a dataset first.",
    summaryLabel: "Chosen dataset",
    noteMissing: (split: string) => `${split} folder not found.`,
    noteUnlabeled: (n: number) =>
      n === 1 ? "1 image without boxes." : `${n} images without boxes.`,
    // `where` is the count per split, e.g. "Train: 2, Validation: 1".
    noteSubfolders: (n: number, where: string) =>
      `Training with Ultralytics will read ${n} more ${n === 1 ? "image" : "images"} than the ones counted here (${where}), in subfolders of images/<split>, which the explorer, the merge and the COCO export do not read. To include ${n === 1 ? "it, move it, with its label," : "them, move them, with their labels,"} to the folder of the split.`,
    cardTotal: "Images",
    cardClasses: "Classes",
    cardBoxes: "Boxes",
    cardMissing: "folder not found",
    cardUnlabeled: (n: number) => `${n} without boxes`,
    perClassTitle: "Images per class",
    balanceTitle: "Do the splits share the class mix?",
    balanceVerdict: {
      stratified: (gap: number, limit: number) =>
        `Yes: every class has nearly the same share in every split (largest gap ${gap.toFixed(1)} points; up to ${limit} counts as stratified).`,
      close: (gap: number, _limit: number, close: number) =>
        `Nearly: a class's share moves up to ${gap.toFixed(1)} points between splits (up to ${close} counts as close).`,
      uneven: (gap: number) =>
        `No: a class's share moves up to ${gap.toFixed(1)} points between splits. Validation measures a different mix than training; Re-split redistributes stratified by class.`,
      missing_class: () =>
        "No: a class is missing from some split, so performance on it is never measured there. Re-split redistributes stratified by class.",
      one_split: () => "",
    },
    balanceMissing: (name: string, splits: string) => `${name} is missing from: ${splits}.`,
    balanceCramer: (v: number) =>
      `Cramér's V between split and class: ${v.toFixed(3)} (0 = same mix everywhere, 1 = the split decides the class).`,
    balanceImbalance: (split: string, ratio: number | null) =>
      ratio === null ? `${split}: a single class` : `${split}: largest class / smallest = ${ratio.toFixed(1)}×`,
    balanceTable: "See each class's share per split",
    balanceGap: "Gap (points)",
    balanceTop: (list: string) => `Largest gaps, in points: ${list}.`,
    balanceHelp:
      "Uses only the labels the summary already counts, without opening images. In detection an image counts once for each class it holds.",
    boxesPerClassTitle: "Boxes per class",
    perClassHelp: "Each bar adds up the splits; the number at its end is the class total.",
    tableToggle: "Show the class by split table",
    segmentTitle: (split: string, n: number) => `${split}: ${n}`,
    learnMore: "Learn more",
    leadResplit:
      "Pools train and validation and redistributes them by the ratio you choose; the test split stays as it is by default. Writes a new dataset and the original does not change.",
    leadIncorporate:
      "Adds a folder of new images to the dataset and writes the result as a new dataset; the original does not change.",
    leadMerge:
      "Merges the opened dataset (A) with another of the same type (B) into a new dataset; neither changes.",
    leadCocoExport:
      "Writes the opened dataset in COCO format, to a new folder next to it; the original does not change.",
    leadCocoImport:
      "Converts a COCO folder into a YOLO detection dataset, in a new folder next to it. Only boxes are imported.",
    cocoMode: "What to do",
    cocoExportOnlyDetection: "Export to COCO only applies to detection datasets.",
    groupLead:
      "Images from the same source (same patient, slide or video) must land in the same split: give a CSV with the columns path,group.",
    groupMore: "How to build the CSV",
    mappingMore: "How the mapping works",
    resultTitle: "Result",
  },
  datasetExplorer: {
    intro:
      "Read-only: look at a dataset before training. Nothing in the folder is changed.",
    task: "Dataset type",
    taskClassification: "Classification (class folders)",
    taskDetection: "Detection (YOLO)",
    baseDir: "Dataset folder",
    baseDirPlaceholder: "e.g. C:/datasets/coffee  or  /home/user/data",
    browse: "Browse",
    browseTitle: "Open the system's native folder picker",
    pickCancelled: "Selection canceled.",
    pickFailed: "Failed to open the folder picker.",
    open: "Open",
    refresh: "Refresh",
    loading: "Reading the folder…",
    loadFailed: (reason: string) => `Could not read the dataset: ${reason}`,
    empty: "This folder has no images in the expected layout.",
    totalImages: (n: number) => `Images: ${n}`,
    splitNames: { train: "Train", val: "Validation", test: "Test" },
    splitMissing: "folder not found",
    unlabeled: (n: number) => `without boxes: ${n}`,
    distributionTitle: "Distribution",
    imagesPerClass: "Images per class",
    boxesPerClass: "Boxes per class",
    classColumn: "Class",
    totalColumn: "Total",
    galleryTitle: "Gallery",
    filterSplit: "Split",
    filterClass: "Class",
    all: "All",
    range: (from: number, to: number, total: number) =>
      `${from}-${to} of ${total}`,
    previous: "Previous",
    next: "Next",
    noMatch: "No image matches these filters.",
    thumbBroken: "cannot open",
    boxesOnImage: (n: number) => `boxes: ${n}`,
    scanTitle: "Integrity scan",
    scanHelp:
      "Opens every image once: finds files that do not open, exact copies (same SHA-256) and the same image in different splits, and measures sizes.",
    scanLimit: "Image limit",
    scanLimitHint: "Above this, the scan reads an evenly spaced sample.",
    scanStart: "Scan",
    scanCancel: "Cancel scan",
    scanCancelling: "Canceling…",
    scanProgress: (done: number, total: number) =>
      `Scanning: ${done} of ${total}`,
    scanFailed: (reason: string) => `The scan failed: ${reason}`,
    scanBusy: "Another scan is already running.",
    scanComplete: (n: number) => `Scanned all images: ${n}`,
    scanSampled: (scanned: number, total: number) =>
      `Sample of ${scanned} out of ${total} images. A copy or leak found is real; not finding one proves nothing. Raise the limit to scan everything.`,
    scanCancelled: (scanned: number) =>
      `Canceled after ${scanned} images. The results below are partial.`,
    noProblems: "No corrupted file, copy or leak found.",
    problemsTitle: "Problems",
    corruptedTitle: "Images that do not open",
    duplicatesTitle: "Exact copies (same content)",
    leakageTitle: "Leakage between splits",
    leakageHelp:
      "The same image in more than one split makes the validation metric look better than it is.",
    groupFiles: (n: number) => `files: ${n}`,
    labelConflict: "same image, different classes",
    moreNotShown: (n: number) => `${n} more not shown`,
    scanNear: "Look for near-duplicates across splits",
    scanNearHint:
      "A second pass opens each image and compares a 64-bit visual hash: it finds the same photo re-encoded, resized or brightened in different splits. The scan takes about twice as long.",
    nearTitle: "Near-duplicates across splits",
    nearHelp: (bits: number) =>
      `Similar images (up to ${bits} of 64 bits apart in the visual hash) in different splits. Check each group: video frames or photos from a fixed camera also look alike.`,
    nearNotChecked: "Near-duplicates were not looked for.",
    savedAt: (when: string) => `Last kept scan: ${when}.`,
    savedStale:
      "The dataset changed since (images added, removed, renamed, edited or relabeled): scan again for a current result.",
    sizesTitle: "Image sizes",
    longestSide: "Longest side (px)",
    aspectRatio: "Aspect ratio (width / height)",
    boxesTitle: "Boxes",
    boxTotals: (boxes: number, images: number, mean: number, max: number) =>
      `${boxes} boxes in ${images} images: ${mean.toFixed(2)} per image, at most ${max} in one.`,
    boxEmpty: (n: number, noFile: number, emptyFile: number) =>
      `${n} images without a box (${noFile} with no label file, ${emptyFile} with an empty label or only invalid rows). To training, an image without a box says there is no object there: check that this is intended.`,
    boxInvalid: (n: number, list: string) =>
      `${n} label rows that training does not read as a box: ${list}. The list with file and line is below.`,
    boxProblems: {
      malformed: "not five numbers",
      class_out_of_range: "class outside data.yaml",
      zero_area: "zero width or height",
      outside_image: "runs past the image edge",
    },
    boxSizesTitle: "Box size (area in pixels)",
    boxSmall: (side: number) => `small (< ${side}²)`,
    boxMedium: (lo: number, hi: number) => `medium (${lo}²–${hi}²)`,
    boxLarge: (side: number) => `large (≥ ${side}²)`,
    boxSizesHelp:
      "COCO's rule, the same as small, medium and large mAP: with few boxes in a group, its metric swings a lot.",
    boxUnsized: (n: number) => `${n} boxes of images that did not open are left out of the sizes.`,
    boxPerImage: "Boxes per image",
    boxAspect: "Box aspect ratio (width / height, in pixels)",
    boxHeatmapTitle: "Where the box centers sit",
    boxHeatmapHelp:
      "The image split 10 × 10; the stronger the cell, the more box centers fall in it. Objects always in the middle teach the model to look only there.",
    boxPairsTitle: "Classes seen together",
    boxPair: (a: string, b: string, n: number) => `${a} + ${b}: ${n} ${n === 1 ? "image" : "images"}`,
    boxClassTable: "See the sizes per class",
    boxInvalidList: "See the invalid rows",
    boxLine: (n: number) => `label line ${n}`,
    widthStats: (min: number, median: number, max: number) =>
      `width min ${min} · median ${median} · max ${max}`,
    heightStats: (min: number, median: number, max: number) =>
      `height min ${min} · median ${median} · max ${max}`,
    distinctSizes: (n: number) => `Distinct sizes: ${n}`,
    topSizes: "Most common sizes",
    sizeCount: (w: number, h: number, n: number) => `${w}×${h}: ${n}`,
  },
  datasetIncorporate: {
    open: "Add new images",
    close: "Close",
    intro:
      "Creates a new dataset next to the original, which does not change. Images already there stay where they are; the new ones are distributed among the splits.",
    sourceTitle: "1. Folder with the new images",
    sourceClassification: "One subfolder per class, with the images inside.",
    sourceDetection:
      "Each image with its .txt (YOLO). If the folder has classes.txt or data.yaml, classes are matched by name.",
    sourceDir: "Folder",
    sourcePlaceholder: "e.g. C:/new-images",
    browse: "Browse",
    pickCancelled: "Selection canceled.",
    pickFailed: "Failed to open the folder picker.",
    analyze: "Analyze",
    analyzing: (done: number, total: number) =>
      `Reading and comparing: ${done} of ${total}`,
    cancel: "Cancel",
    cancelling: "Canceling…",
    cancelled: "Canceled. No folder was created.",
    failed: (reason: string) => `It did not work: ${reason}`,
    previewTitle: "2. Preview",
    found: (n: number) => `Images in the folder: ${n}`,
    willAdd: (n: number) => `Will be added: ${n}`,
    willSkip: (n: number) => `Left out: ${n}`,
    nothingToAdd: "No new image passed the checks.",
    addedPerClass: "Added, per class and split",
    newClassesTitle: "New classes",
    newClassesHelp:
      "The dataset does not have these classes. They are added only if you tick them. They go at the end of the list, without renumbering the existing ones.",
    newClassItem: (name: string, n: number) => `${name} (${n} images)`,
    ratioTitle: "Proportion of the new images",
    ratioSame: (label: string) => `The dataset's own (${label})`,
    ratioCustom: "Choose",
    ratioPercent: (split: string) => `${split} (%)`,
    ratioInvalid: "Use numbers that are zero or more, with at least one above zero.",
    noSplit: (split: string) => `The dataset has no ${split}; that split will not be created.`,
    seed: "Seed",
    seedHint: "Same seed, same split. It is recorded in the new dataset.",
    seedInvalid: "Use an integer that is zero or more.",
    excludedTitle: (n: number) => `Left out (${n})`,
    reasons: {
      unreadable: "does not open",
      duplicate_existing: "exact copy of an image in the dataset",
      duplicate_new: "exact copy of another new image",
      no_label: "no .txt file",
      bad_label: "invalid .txt file",
      no_class_folder: "outside a class folder",
      unknown_class: "new class not ticked",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    moreNotShown: (n: number) => `${n} more not shown`,
    destTitle: "3. Destination folder",
    destName: "Name of the new folder",
    destHint: "It is created next to the original dataset.",
    destInvalid: "Invalid folder name.",
    apply: "Create new dataset",
    applying: (done: number, total: number) => `Writing: ${done} of ${total}`,
    doneTitle: "Dataset created",
    done: (n: number, path: string) => `${n} new images in ${path}`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} files hardlinked, ${copied} copied`,
    openResult: "Open in the lab",
  },
  datasetMerge: {
    open: "Merge with another dataset",
    close: "Close",
    intro:
      "Creates a new dataset next to the opened one (A), merging it with another (B). Neither changes. Every image stays in the split it was in.",
    sourceTitle: "1. The other dataset (B)",
    sourceHelp: "Same type and same folder layout as the opened dataset.",
    sourceDir: "Folder",
    sourcePlaceholder: "e.g. C:/datasets/other",
    browse: "Browse",
    pickCancelled: "Selection canceled.",
    pickFailed: "Failed to open the folder picker.",
    analyze: "Analyze",
    analyzing: (done: number, total: number) =>
      `Reading and comparing: ${done} of ${total}`,
    cancel: "Cancel",
    cancelling: "Canceling…",
    cancelled: "Canceled. No folder was created.",
    failed: (reason: string) => `It did not work: ${reason}`,
    found: (a: number, b: number) => `Images: A ${a} · B ${b}`,
    repeatedWithin: (a: number, b: number) =>
      `Exact copies inside one dataset (kept as they are): A ${a} · B ${b}`,
    mappingTitle: "2. Classes",
    mappingHelp:
      "Each class keeps its own name, so classes with the same name merge. Change the target to rename; two equal targets merge; tick discard to remove a class.",
    sideA: "A (opened)",
    sideB: "B (other)",
    colOrigin: "From",
    colClass: "Class",
    colImages: "Images",
    colTarget: "Becomes",
    colDiscard: "Discard",
    targetLabel: (name: string) => `Target of class ${name}`,
    discardLabel: (name: string) => `Discard class ${name}`,
    merged: "merged",
    problems: {
      empty: "Give it a name or discard the class.",
      invalid: "Invalid name for a class.",
      case: "Differs from another target only by letter case; use the same name to merge.",
    } as Record<string, string>,
    similarHint: (names: string) =>
      `Similar names that were not merged: ${names}. If they are the same class, give both the same target.`,
    resultTitle: "3. Result",
    classesTitle: "Classes of the result, in order",
    boxesColumn: "Boxes",
    splitsTitle: "Splits",
    splitCounts: (a: number, b: number) => `A ${a} · B ${b}`,
    splitOnlyIn: (split: string, side: string) =>
      `${split} exists only in ${side}: all its images come from there.`,
    totalImages: (n: number) => `Images in the result: ${n}`,
    background: (n: number) => `Images without boxes, kept: ${n}`,
    nothingLeft: "With this mapping no image is left.",
    droppedTitle: (n: number) => `Left out (${n})`,
    reasons: {
      discarded_class: "discarded class",
      all_boxes_discarded: "lost all its boxes",
      bad_label: "label unreadable, or with a line that is neither a box nor a polygon",
      in_subfolder: "in a subfolder of the split, which the merge does not read",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    droppedItem: (side: string, path: string, reason: string) =>
      `${side}: ${path} — ${reason}`,
    moreNotShown: (n: number) => `${n} more not shown`,
    duplicatesTitle: (n: number) => `Exact copies of A found in B, taken out of B (${n})`,
    duplicatesHelp: "A's copy stays. If A's copy does not survive, B's is kept.",
    leakTitle: (n: number) =>
      `${n} of them sat in different splits in the two datasets: leakage avoided.`,
    duplicateItem: (b: string, a: string) => `${b} = ${a}`,
    destTitle: "4. Destination folder",
    destName: "Name of the new folder",
    destHint: "It is created next to the opened dataset (A).",
    destInvalid: "Invalid folder name.",
    apply: "Create new dataset",
    applying: (done: number, total: number) => `Writing: ${done} of ${total}`,
    doneTitle: "Dataset created",
    done: (n: number, path: string) => `${n} images in ${path}`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} files hardlinked, ${copied} copied`,
    openResult: "Open in the lab",
  },
  datasetResplit: {
    open: "Re-split",
    close: "Close",
    intro:
      "Creates a new dataset next to the original, which does not change. The train and validation images are pooled and redistributed by the chosen ratio; the test split stays as it is, so results remain comparable with earlier ones.",
    groupTitle: "1. Groups (optional)",
    groupHelp:
      "A CSV with the columns path,group, with path relative to the dataset folder. Images of the same group always go to the same split. Images the file does not list are a group each.",
    groupFile: "Group file",
    groupPlaceholder: "e.g. C:/data/groups.csv (empty: no groups)",
    analyze: "Analyze",
    analyzing: (done: number, total: number) => `Reading and computing: ${done} of ${total}`,
    cancel: "Cancel",
    cancelling: "Canceling…",
    cancelled: "Canceled. No folder was created.",
    failed: (reason: string) => `It did not work: ${reason}`,
    previewTitle: "2. Options and preview",
    found: (n: number) => `Images: ${n}`,
    groupsInfo: (groups: number, ungrouped: number) =>
      `${groups} ${groups === 1 ? "group" : "groups"}; ${ungrouped} ${ungrouped === 1 ? "image" : "images"} not in the file`,
    unknownEntries: (n: number) =>
      n === 1
        ? "1 row of the file is not an image of the dataset (ignored)"
        : `${n} rows of the file are not images of the dataset (ignored)`,
    lockTest: "Keep the test split as it is",
    lockNoTest: "The dataset has no test split",
    lockOnHelp: "The test split does not change; only train and validation are redistributed.",
    lockOffHelp:
      "Every split is pooled and redistributed. Results will not be comparable with runs that used the current test split.",
    byGroup: "Split by group",
    ratioCustom: "Choose the ratio",
    ratioSame: "Keeps the current proportion of the splits being redistributed.",
    ratioPercent: (split: string) => `${split} (%)`,
    ratioHelp:
      "Zero removes the split from the result. A split the dataset lacks is only created if you give it a value above zero.",
    ratioInvalid: "Use numbers greater than or equal to zero, with at least one above zero.",
    seed: "Seed",
    seedHint: "Same seed, same split. It is recorded in the new dataset.",
    seedInvalid: "Use an integer greater than or equal to zero.",
    keptLine: (n: number) => `In the result: ${n} ${n === 1 ? "image" : "images"}`,
    movedLine: (n: number) => `Change split: ${n}`,
    droppedLine: (n: number) => `Left out: ${n}`,
    tableTitle: "Images per class and split (before → after)",
    lockedMark: "(locked)",
    ratiosTitle: "Requested and achieved ratio",
    ratioLine: (split: string, requested: string, achieved: string) =>
      `${split}: requested ${requested}%, achieved ${achieved}%`,
    duplicatesLine: (sets: number, extras: number) =>
      `Exact copies kept together: ${sets} ${sets === 1 ? "set" : "sets"} (${extras} extra ${extras === 1 ? "copy" : "copies"}).`,
    duplicatesLeak: (n: number) =>
      n === 1
        ? "One of them sat in different splits: leakage avoided."
        : `${n} of them sat in different splits: leakage avoided.`,
    warnNewSplit: (split: string) => `${split} did not exist and will be created.`,
    warnEmptySplit: (split: string) => `${split} would get no images.`,
    warnSplitRemoved: (split: string) => `${split} no longer exists in the result.`,
    warnSplitEmptyResult: (split: string) => `Warning: ${split} ends up with no images.`,
    warnClassMissing: (cls: string, split: string) =>
      `Class ${cls} has no images in ${split}.`,
    droppedTitle: (n: number) => `Left out (${n})`,
    droppedHelp:
      "They would leak into training: they are copies of locked test images or belong to a group that has an image in the test split.",
    reasons: {
      duplicate_of_test: "exact copy of a test image",
      group_in_test: "group with an image in the test split",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    moreNotShown: (n: number) => `${n} more not shown`,
    destTitle: "3. Destination folder",
    destName: "Name of the new folder",
    destHint: "It is created next to the original dataset.",
    destInvalid: "Invalid folder name.",
    apply: "Create new dataset",
    applying: (done: number, total: number) => `Writing: ${done} of ${total}`,
    doneTitle: "Dataset created",
    done: (n: number, moved: number, path: string) =>
      `${n} ${n === 1 ? "image" : "images"} in ${path}; ${moved} changed split`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} ${linked === 1 ? "file" : "files"} hardlinked, ${copied} copied`,
    openResult: "Open in the lab",
  },
  datasetCoco: {
    exportOpen: "Export to COCO",
    importOpen: "Import COCO",
    close: "Close",
    exportIntro:
      "Creates a new COCO dataset next to the original, which does not change: images in images/<split> and one annotations/instances_<split>.json per split. The explorer does not read COCO, so the result is not opened here.",
    importIntro:
      "Reads a COCO folder (annotation .json files and their images) and creates a new YOLO dataset next to it. The folder is only read. Only the boxes are imported; segmentation polygons are ignored.",
    analyze: "Analyze",
    analyzingExport: (done: number, total: number) =>
      `Reading labels and image sizes: ${done} of ${total}`,
    analyzingImport: (done: number, total: number) =>
      `Reading images and converting boxes: ${done} of ${total}`,
    applying: (done: number, total: number) => `Writing: ${done} of ${total}`,
    cancel: "Cancel",
    cancelling: "Canceling…",
    cancelled: "Canceled. No folder was created.",
    failed: (reason: string) => `It did not work: ${reason}`,
    folder: "COCO folder",
    folderPlaceholder: "e.g. C:/datasets/coco-mini",
    browse: "Browse",
    browseTitle: "Open the system's native folder picker",
    pickCancelled: "Selection canceled.",
    pickFailed: "Failed to open the folder picker.",
    previewTitle: "2. Preview",
    exportTitle: "1. Analyze the opened dataset",
    importTitle: "1. COCO folder",
    imagesLine: (n: number) => `Images: ${n}`,
    boxesLine: (n: number) => `Boxes: ${n}`,
    categoriesLine: (n: number) => `${n} ${n === 1 ? "category" : "categories"}`,
    splitColumn: "Split",
    imagesColumn: "Images",
    boxesColumn: "Boxes",
    excludedTitle: (n: number) => `Left out (${n})`,
    excludedHelp:
      "These images are not in the result. An image is never half-converted: it is either complete or left out.",
    exportReasons: {
      unreadable_image: "the image does not open",
      malformed_label: "malformed line in the label file",
      in_subfolder: "in a subfolder of the split, which the export does not read",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    moreNotShown: (n: number) => `${n} more not shown`,
    jsonFile: (name: string) => `File ${name}`,
    splitFor: (name: string) => `Split of ${name}`,
    splitUnset: "Choose…",
    splitSkip: "Skip this file",
    splitNames: { train: "Train", val: "Validation", test: "Test" } as Record<string, string>,
    detectedHint: (split: string) => `Detected from the file name: ${split}`,
    undetectedHint: "The file name does not say the split: choose one or skip the file.",
    imagesFolder: (dir: string) => `Images in: ${dir === "." ? "the folder itself" : dir}`,
    imagesFolderMissing: "No folder with the images was found.",
    sourceCounts: (listed: number, kept: number, annotations: number, boxes: number) =>
      `${listed} ${listed === 1 ? "image" : "images"} listed, ${kept} kept; ${annotations} ${annotations === 1 ? "annotation" : "annotations"}, ${boxes} ${boxes === 1 ? "box" : "boxes"}`,
    skippedTitle: "Left out",
    adjustedTitle: "Kept, but changed",
    // Photos shown on their side by EXIF; the counts are in `importReasons`.
    orientationTitle: "Photos to check",
    orientationHelp:
      "These photos are stored on their side, with an EXIF tag that says to turn them. Their boxes may be in the wrong frame: before training, open a few with the boxes drawn and check that they fall on the objects.",
    importReasons: {
      missing_image: "image not found on disk",
      unreadable_image: "the image does not open",
      unsafe_path: "file_name points outside the folder",
      bad_image_entry: "malformed image entry",
      duplicate_image_id: "repeated image id",
      crowd: "iscrowd box (skipped)",
      bad_bbox: "malformed bbox",
      degenerate_box: "no area left after clipping to the image",
      unknown_image_id: "annotation of an image that is not listed",
      unknown_category: "annotation of a category that is not listed",
      bad_category: "malformed category entry",
      size_mismatch: "the real image size differs from the JSON (the real one is used)",
      clipped_box: "box clipped to the image",
      ambiguous_orientation: "the JSON does not tell which orientation of the photo the boxes were drawn on",
      orientation_mismatch: "the boxes follow one orientation and the YOLO training opens the photo in the other",
    } as Record<string, string>,
    ignoredTitle: "JSON files that are not COCO annotations (ignored)",
    ignoredReasons: {
      unreadable: "cannot be read",
      not_json: "not valid JSON",
      not_coco: "no images, annotations and categories lists",
    } as Record<string, string>,
    splitConflict: (split: string) =>
      `More than one file is assigned to ${split}. Change one of them or skip it.`,
    unassigned: (n: number) =>
      n === 1
        ? "1 file still needs a split (or to be skipped)."
        : `${n} files still need a split (or to be skipped).`,
    planTitle: "3. Result",
    planLine: (images: number, boxes: number) =>
      `In the result: ${images} ${images === 1 ? "image" : "images"}, ${boxes} ${boxes === 1 ? "box" : "boxes"}`,
    mappingTitle: "Classes (COCO id → YOLO id)",
    mappingLine: (cocoId: number, yoloId: number, name: string) =>
      `${cocoId} → ${yoloId}  ${name}`,
    renamedMark: (original: string) => `(was "${original}"; the name was already taken)`,
    destTitle: "Destination folder",
    destName: "Name of the new folder",
    destHint: "It is created next to the original folder.",
    destInvalid: "Invalid folder name.",
    applyExport: "Create COCO dataset",
    applyImport: "Create YOLO dataset",
    doneTitle: "Dataset created",
    doneExport: (images: number, boxes: number, excluded: number, path: string) =>
      `${images} ${images === 1 ? "image" : "images"} and ${boxes} ${boxes === 1 ? "box" : "boxes"} in ${path}; ${excluded} left out`,
    doneImport: (images: number, boxes: number, classes: number, path: string) =>
      `${images} ${images === 1 ? "image" : "images"}, ${boxes} ${boxes === 1 ? "box" : "boxes"} and ${classes} ${classes === 1 ? "class" : "classes"} in ${path}`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} ${linked === 1 ? "file" : "files"} hardlinked, ${copied} copied`,
    openResult: "Open in the lab",
  },
  lightbox: {
    closeTitle: "Close (Esc)",
  },
  taskHero: {
    kicker: (short: string) => `// task / ${short}`,
    dataset: "Dataset",
    task: "Task",
  },
  experimentRunner: {
    inProgress: "Training in progress…",
    runId: "Run ID:",
  },
  advancedFields: {
    advanced: "advanced",
    changed: "values changed",
  },
  modelAdvice: {
    suggested: (architecture: string, optimizer: string, learningRate: number) =>
      `For ${architecture}, we suggest ${optimizer} at ${learningRate}.`,
    apply: (optimizer: string, learningRate: number) =>
      `use ${optimizer} · ${learningRate}`,
    // Only what was measured is said (ADR-099/100): one model per family, on 4
    // classes. When `measuredOn` is not `architecture`, the note says so rather
    // than letting a sibling borrow the number.
    collapseMeasured: (facts: CollapseFacts) => measuredNote(facts, "predicted a single class"),
    failsToLearnMeasured: (facts: CollapseFacts) => measuredNote(facts, "learned little"),
    unmeasured: (architecture: string, optimizer: string, learningRate: number) =>
      `${architecture}: Adam at 1e-3 was not measured for this family; we suggest ${optimizer} at ${learningRate}, the same as the measured attention families.`,
    upscaling: (medianSide: number) =>
      `The images are about ${medianSide}px on a side; training above that upsizes the image without adding detail.`,
  },
  infoDot: {
    label: "Explanation",
  },
  textField: {
    showSecret: "Show what you typed",
    hideSecret: "Hide what you typed",
  },
  workersField: {
    label: "Workers",
    setManually: "Set the number manually",
    backToAuto: "Go back to automatic, based on the machine's free memory",
    automatic: "automatic",
    suggestedNow: (n: number) => `≈ ${n} now`,
  },
  paramHelp: {
    // ── basic ─────────────────────────────────────────────────────────────────
    epochs:
      "How many times the model sees the whole dataset. More epochs mean more learning, until the model starts memorizing the data.",
    batch_size:
      "How many images per step. A larger batch gives steadier gradients and uses more VRAM; if you run out of memory, lower this one first.",
    learning_rate:
      "The size of each update step. Too high and it diverges, too low and it never gets there.",
    seed:
      "Pins down the random draws (initial weights, data order). The same seed on the same data gives the same result.",

    // ── advanced: optimization ────────────────────────────────────────────────
    optimizer:
      "The algorithm that turns gradients into weight updates. Adam converges fast with little tuning; SGD usually generalizes better if you give it time.",
    momentum:
      "How much the previous step carries into the current one. Smooths the trajectory and helps cross plateaus.",
    weight_decay:
      "Pulls the weights toward zero. Fights overfitting; too high and the model can't learn.",
    learning_rate_final: lrFinalHelp,
    lrf: lrFinalHelp,

    // ── advanced: scheduling ──────────────────────────────────────────────────
    scheduler:
      "How the learning rate decreases during training. Letting it decay almost always helps.",
    step_size: "How many epochs between learning rate reductions.",
    gamma: "The factor the learning rate is multiplied by at each reduction.",
    cos_lr: "Makes the learning rate follow a cosine curve instead of decaying linearly.",
    warmup_epochs:
      "Epochs at the start during which the learning rate ramps up gradually, so early training stays stable.",

    // ── advanced: stopping and regularization ─────────────────────────────────
    early_stopping_patience:
      "Consecutive epochs without improvement before training stops. Set to 0 (or leave empty) to run every configured epoch.",
    patience: "Epochs without improvement before training stops early.",
    // The scheduler's own `patience` (reduce on plateau) is a different knob from
    // early stopping; ParamPanel looks the dot-path up before the leaf name.
    "training.scheduler.patience":
      "Epochs without improvement before the learning rate is reduced.",
    label_smoothing: "Softens the labels so the model doesn't become overconfident.",
    dropout:
      "Randomly switches off neurons during training, so the model can't rely on just a few.",
    freeze: "Freezes the first N layers. Useful for transfer learning with little data.",

    // ── advanced: mechanics ───────────────────────────────────────────────────
    amp:
      "Mixed precision: computes in 16-bit where it can. Trains faster and uses less VRAM, with a low risk of instability.",
    mixed_precision:
      "Runs part of the math in 16-bit precision. Speeds up training and uses less VRAM on recent GPUs; on sensitive models it can cost numerical precision.",
    live_gradcam_per_class:
      "How many images of each class go into the live Grad-CAM, up to 48 in total (with many classes, each shows at least once before any repeats). 0 shows 6 images, taking the classes in turn. Each image costs one forward and one backward pass on the epochs that write the gallery; the training does not change.",
    live_gradcam_every:
      "How often, in epochs, to show in the Results tab where the model looks on a few fixed validation images (Grad-CAM). Also shown on the last epoch and on every new best. 0 turns it off. It does not change the training: with the same seed, the numbers come out the same.",
    deterministic:
      "Makes the same config with the same seed return exactly the same numbers. On by default: we measured the cost, and it is zero, or even negative, on short runs.",
    base_dir:
      "Root folder of the dataset. Inside it are the train, validation and test subfolders — VisionForge looks for the usual names (train/val/test, treino/validacao/teste) and fills them in automatically when it finds them. What each subfolder holds depends on the task: one folder per class for classification, images and labels for detection, images and masks for segmentation.",
    train_dir:
      "Subfolder used to fit the weights. It's the only one the model learns from.",
    val_dir:
      "Subfolder used every epoch to measure progress and pick the best checkpoint. It plays no part in fitting the weights.",
    test_dir:
      "Subfolder evaluated only once, at the end, so the result you report hasn't influenced any decision.",
    coreset_ratio:
      "How much of the \"normal\" data PatchCore keeps to compare against later. It cuts the training images into small patches and keeps a sample of them, as varied as possible; a new image is anomalous when one of its patches looks unlike anything kept. 1% is the value from the original paper. Raising it makes the memory bank more complete, but build time grows proportionally: 10% takes ten times as long.",
    num_workers: workersHelp,
    workers: workersHelp,
    pin_memory: "Speeds up copying the images to the GPU. Leave it on unless you're short on RAM.",
    image_size:
      "Training resolution. Larger captures more detail, but VRAM and time grow with the square of the size.",
    nbs: "Nominal batch size used to normalize weight decay when the actual batch is smaller.",
    single_cls:
      "Treats all classes as one. Use it to measure only how well the boxes are localized.",
    rect:
      "Groups images with similar aspect ratios instead of forcing squares. Faster, less uniform.",
    multi_scale:
      "Varies the resolution between steps, so the model copes with objects of different sizes.",
    close_mosaic:
      "Turns off mosaic augmentation for the last N epochs, so the model finishes training on regular, unstitched images.",
    box: "Weight of the box localization loss.",
    cls: "Weight of the classification loss.",
    dfl: "Weight of the distribution focal loss (DFL), which refines the box edges.",
    select_on:
      "Which epoch scores each fold. best keeps the epoch with the lowest validation loss on the fold itself, which then scores it: an optimistic estimate. last scores the final epoch, with no choice made on the fold.",
  },
  paramPanel: {
    // A model of the researcher's own comes from the Model step's selector or an
    // imported YAML; a timm one only from the YAML. See pt.ts.
    otherModel: {
      label: { custom_model: "Your own model", timm_model: "timm model" },
      note: {
        custom_model: (name: string) =>
          `This config uses your model **${name}**, from user_models/. It is the one that will train: the Architecture below is ignored, and pretrained weights do not apply.`,
        timm_model: (name: string) =>
          `The imported YAML uses the timm model **${name}**. It is the one that will train: the Architecture below is ignored.`,
      },
      useBuiltin: "Use the architecture below",
    },
    // The Model step's selector for `model.custom_model` (CustomModelField).
    customModel: {
      builtin: "None",
      builtinSub: "trains the chosen Architecture",
      missing: "not registered in user_models/",
      help: "A model of your own, registered with @register_model in a .py file under user_models/. It replaces the Architecture, and pretrained weights do not apply.",
      empty:
        "None yet. Register one with `@register_model` in a `.py` file under `user_models/`; the steps are in `docs/custom/MODELS.md`.",
    },
    sectionLabels: {
      model: "Model",
      training: "Training",
      data: "Dataset",
      output: "Output",
      classification: "Classification",
      transforms: "Transforms",
    },
    fieldLabels: {
      "model.name": "Architecture",
      name: "Experiment name",
      task: "Task type",
      block: "Block",
      num_classes: "Number of classes",
      pretrained: "Pretrained weights",
      weights_path: "Custom checkpoint (.pth)",
      learning_rate: "Learning rate",
      epochs: "Epochs",
      batch_size: "Batch size",
      early_stopping_patience: "Early stop (patience)",
      optimizer: "Optimizer",
      weight_decay: "Weight decay",
      seed: "Seed",
      deterministic: "Deterministic",
      mixed_precision: "Mixed precision (AMP)",
      live_gradcam_every: "Live Grad-CAM (every N epochs)",
      live_gradcam_per_class: "Live Grad-CAM: images per class",
      kind: "Type",
      step_size: "Step size",
      gamma: "Gamma",
      patience: "Patience",
      factor: "Factor",
      min_lr: "Min LR",
      base_dir: "Base folder",
      train_dir: "Train subfolder",
      val_dir: "Validation subfolder",
      test_dir: "Test subfolder",
      num_workers: "Workers",
      pin_memory: "Pin memory",
      image_size: "Image size",
      horizontal_flip: "Horizontal flip",
      rotation_degrees: "Rotation (degrees)",
      color_jitter: "Color jitter",
      normalize_mean: "Normalization (mean)",
      normalize_std: "Normalization (std)",
      n_folds: "Folds",
      stratified: "Stratified",
      shuffle: "Shuffle",
      fold_seed: "Fold seed",
      select_on: "Epoch per fold",
      mode: "Mode",
      unfreeze_from_layer: "Unfreeze from layer",
      backbone_lr_multiplier: "Backbone LR (×)",
      model_names: "Architectures",
      metric: "Ranking metric",
      lr_policy: "Learning rate per model",
    },
    kickers: {
      strategy: "// experiment strategy",
      scheduler: "// learning rate scheduler",
      crossValidation: "// k-fold cross-validation",
      transferLearning: "// transfer learning",
      model: "// model",
      training: "// training",
      dataset: "// dataset",
      classes: "// classes",
      image: "// image",
      augmentation: "// data augmentation",
      comingSoon: "// coming soon",
    },
    blocks: {
      simple: "Single run",
      crossValidation: "K-fold (CV)",
      transferLearning: "Transfer learning",
      gridSearch: "Grid search",
      randomSearch: "Random search",
    },
    blockHints: {
      crossValidation:
        "Trains N models, one per fold of the training folder, each validated on its own held-out fold. `normalize_mean/std` are recomputed per fold to avoid data leakage. The test split is not used; results are aggregated in `cv_summary.json`.",
      transferLearning:
        "Feature extraction (trains only the head) or fine-tuning (head + part of the backbone with a smaller LR). Useful for small datasets, since it keeps the pretrained features intact. In feature extraction the backbone weights don't move, but the BatchNorm statistics recalibrate to your dataset — the backbone is frozen, but not untouched.",
      gridSearch:
        'Trains **once per combination** of the Cartesian product of the space defined below. Each key is a dot-path (e.g. `training.learning_rate`); the value is a list. Careful: 3×3×2 is already 18 trials. To **compare architectures**, add values to the "Architecture" field ("+ add to grid" button) — a single-axis grid — then compare the runs in history.',
      randomSearch:
        "Samples `n_trials` independent configurations from the space below. Each parameter has a type: `uniform`, `log_uniform` (learning rate, weight decay) or `choice` (discrete lists).",
    },
    weights: {
      label: "Custom checkpoint (.pth)",
      clearTitle: "Remove the custom checkpoint (falls back to pretrained / random weights)",
      clear: "clear",
      placeholder: "optional — replaces the ImageNet weights",
      browse: "Browse",
      cancelled: "Canceled.",
      pickFailed: "Failed to open the file picker.",
      own: {
        label: "My checkpoints",
        choose: "Choose a checkpoint…",
        loading: "Loading…",
        failed: "Failed to list the checkpoints.",
        empty:
          "No checkpoints here yet. They come from your own runs or from a dataset you sent.",
        run: "run",
        dataset: "dataset",
        truncated: "Only the newest are shown; type the path to use another.",
      },
    },
    grid: {
      addValue: "+ add to grid",
      addAnother: "+ add value",
      removeValue: "Remove value",
      axisTag: (values: number) => `grid · ${values} ${values === 1 ? "value" : "values"}`,
      banner:
        "**Grid search is on.** Click `+ add to grid` on any __Model__ or __Training__ hyperparameter to sweep several values.",
      lrMultiplier: "Read the learning rate axis as a multiplier of each model's suggested rate",
      lrMultiplierHint:
        "(the axis values become factors, such as 0.3, 1 and 3; the Review shows each trial's rate)",
      trials: (n: number) =>
        `// ${n} trial${n === 1 ? "" : "s"}${n > 12 ? " ⚠️ high" : ""}`,
    },
    randomSearch: {
      kicker: (trials: number) =>
        `// random search · ${trials} trial${trials === 1 ? "" : "s"}`,
      add: "+ add",
      trialsLabel: "n_trials",
      seedLabel: "seed",
      empty: 'Search space is empty — click "+ add".',
      example: "Example: `training.learning_rate` = log_uniform(1e-5, 1e-2).",
      keyPlaceholder: "dot-path (e.g. training.learning_rate)",
      choicesPlaceholder: "csv: resnet18, resnet50",
      low: "low",
      high: "high",
      removeRow: "Remove row",
    },
    modelComparison: {
      kicker: (selected: number) => `// model comparison · ${selected} selected`,
      needTwo: "Select at least 2 architectures to start the comparison.",
    },
    lockedClasses: {
      title: "Binary task — fixed at 1",
      badge: "🔒 binary",
    },
    normalizePlaceholder: "e.g. 0.485, 0.456, 0.406",
    importWarnings: (count: number, summary: string, extra: number) =>
      `YAML imported with ${count} structural ${count === 1 ? "warning" : "warnings"}:\n${summary}${extra > 0 ? `\n…(+${extra} more)` : ""}`,
    importDropped: (count: number) =>
      count === 1
        ? "1 value of the wrong type was ignored; the field uses its default."
        : `${count} values of the wrong type were ignored; the fields use their defaults.`,
    importMissing: (count: number) =>
      count === 1
        ? "1 required field has no value: fill it in before training, or the backend will reject the config."
        : `${count} required fields have no value: fill them in before training, or the backend will reject the config.`,
    unavailable: (task: string) => `${task} is not available yet`,
    unavailableBody: "This task will be implemented in an upcoming phase of VisionForge.",
    loadingSchema: "loading schema…",
    hiddenParams: (n: number) =>
      `${n} hidden ${n === 1 ? "parameter" : "parameters"} — turn on to adjust ${n === 1 ? "it" : "them"}`,
    fieldErrors: (n: number) => `${n} ${n === 1 ? "field" : "fields"} with errors:`,
  },
  runDetail: {
    back: "← history",
    loading: "loading…",
    loadFailed: "Failed to load run details.",
    browse: "📁 Browse",
    copy: "copy",
    copyPath: "Copy path",
    reveal: {
      button: "Open folder",
      title: "Open the run's folder in the file manager",
      opened: "Folder opened in the file manager.",
      forbidden:
        "The folder only opens from the machine running the server. Copy the path.",
      notFound: "This run no longer exists on disk.",
      failed: "Failed to open the folder. Copy the path.",
    },
    imageFolder: "Image folder",
    resume: {
      button: "▶ resume",
      title: (done: number, total: number) =>
        `Resume from epoch ${done} up to ${total} in the same folder`,
      titleNoTotal: "Resume this run in the same folder",
      queuing: "Queuing the run to resume…",
      running: "Resuming this run — follow it in the training panel.",
      queued: "Queued: starts when the current run finishes.",
      failed: "Failed to resume.",
    },
    rerun: {
      load: "Load into the form",
      loadTitle:
        "Opens the task's tab with this run's configuration, the same way Import YAML does",
      replicates: (n: number) => `Repeat with ${n} seeds`,
      replicatesTitle: (seeds: string) =>
        `Opens the Replicates strategy with seeds ${seeds}, none of which this run used`,
      customRemoved: (key: string) =>
        `The task "${key}" is no longer registered: register it again to load this run into the form.`,
      noTab: (task: string) => `This version has no ${task} tab.`,
      noConfig: "This run's run.json did not keep its configuration.",
    },
    picker: {
      opening: "Opening the folder picker…",
      cancelled: "Canceled.",
      picked: (path: string) => `Folder: ${path}`,
      failed: "Failed to open the folder picker.",
    },
    dataset: {
      title: "Dataset",
      name: "Name",
      path: "Path",
      contents: "Contents",
      files: (n: number | null | undefined, size: string) =>
        `${n ?? "—"} ${n === 1 ? "file" : "files"} · ${size}`,
      fingerprint: "Fingerprint",
      noFingerprint: "no fingerprint — run predates 2026-07-26",
    },
    // The run detail's action groups and their buttons.
    actions: {
      reuse: "Reuse",
      download: "Download",
      publish: "Publish",
      useModel: "Use the model",
      bundle: "Experiment bundle",
      markdown: "Markdown",
    },
    environment: {
      title: "Environment",
    },
    // Beside the status of a run a user stop cut short (ADR-111).
    stoppedTag: "stopped",
    runStatus: { completed: "completed", running: "running", failed: "failed" } as Record<string, string>,
    location: {
      title: "Location on disk",
      runFolder: "Run folder",
      checkpoint: "Checkpoint",
      deviceUsed: "Device used",
      env: (key: string) => `env · ${key}`,
    },
    training: {
      title: "Training configuration",
      transferLearning: "transfer learning",
    },
    pipeline: {
      title: "Applied pipeline (preprocessing + augmentation)",
      preprocessing: "// preprocessing (in order)",
      augmentation: "// augmentation & normalization",
    },
    onnx: {
      title: "Export to ONNX",
      open: "Export ONNX",
      short: "Converts the checkpoint, checks it against PyTorch and times it.",
      hint: "Converts the checkpoint to ONNX, checks its outputs against PyTorch for numerical differences and measures inference latency. The file is saved next to the checkpoint as",
      file: "best_model.onnx",
      opsetVersion: "opset_version",
      benchmarkRuns: "benchmark_runs",
      dynamicAxes: "dynamic_axes",
      validate: "validate",
      benchmark: "benchmark",
      run: "▶ Run export",
      running: "Exporting…",
      exporting: "Exporting to ONNX…",
      saved: (path: string) => `ONNX saved to ${path}`,
      failed: "Failed to export ONNX.",
      stats: {
        fileSize: "file_size",
        maxDiff: "max_diff",
        onnxLatency: "onnx latency μ",
        onnxP95: "onnx p95",
        torchLatency: "torch latency μ",
        speedup: "speedup (torch/onnx)",
        runs: "n_runs",
      },
    },
    batch: {
      title: "Batch inference (CSV)",
      open: "Batch inference",
      short: "Runs the model over a folder of images and writes a CSV.",
      folderPlaceholder: "e.g. C:/datasets/inbox",
      recursive: "recursive (subfolders)",
      run: "▶ Run inference",
      running: "Processing…",
      hint: "Runs the checkpoint over a folder of images and writes a CSV with one row per image and the model's output for the task (class and probabilities, predicted values or anomaly score and flag). Useful for processing batches of new data without retraining.",
      needFolder: "Enter the image folder for inference.",
      starting: "Running batch inference…",
      done: (ok: number, csv: string) =>
        `${ok} ${ok === 1 ? "image" : "images"} processed · CSV at ${csv}`,
      doneWithFailures: (ok: number, failed: number, csv: string) =>
        `${ok} ok · ${failed} failed · CSV at ${csv}`,
      failed: "Failed to run batch inference.",
      processed: "processed",
      failedCount: "failed",
      csv: "csv",
      failedFiles: (n: number) =>
        `${n} ${n === 1 ? "file" : "files"} failed (click to see up to 5)`,
      more: (n: number) => `…+${n} more`,
    },
    gradcam: {
      title: "Grad-CAM (explainability)",
      open: "Grad-CAM",
      short: "Heat maps of the regions that weighed most on the output.",
      folderPlaceholder: "e.g. C:/datasets/samples",
      samples: "Number of samples (1–64)",
      run: "▶ Generate Grad-CAM",
      running: "Generating…",
      hint: "Generates Grad-CAM heatmaps over sample images, highlighting the regions that most influenced the model's output: the predicted class for classification, the first target for regression and class 0 for segmentation. Useful for interpreting what the model learned.",
      needFolder: "Enter the image folder.",
      starting: "Generating Grad-CAM maps…",
      done: (count: number, layer: string) =>
        `${count} ${count === 1 ? "map" : "maps"} generated · target layer: ${layer}`,
      failed: "Failed to generate Grad-CAM.",
      classNumber: (n: number) => `class ${n}`,
      predictedIs: (label: string) => `predicted: ${label}`,
      actual: "actual",
      predicted: "predicted",
    },
    // Above the message a failed run recorded in `error` (components/RunFailure.tsx).
    failureCause: "Cause of the failure",
    // What the run recorded in `warnings` (components/RunWarnings.tsx). Keys are
    // the backend's codes (core/training_health.py, core/lone_batch.py); the
    // recorded message, with the run's own numbers, is shown under the heading.
    warnings: {
      title: "Warnings",
      byCode: {
        collapsed_predictions: "The model predicted the same class for every image",
        stagnant_loss: "The training loss barely moved",
        constant_predictions: "The model predicted almost the same value for every image",
        collapsed_segmentation: "The segmentation predicted a single class on every pixel",
        frozen_random_backbone: "Weights that were never trained were frozen",
        no_detections: "The detector did not hit a single box",
        non_finite_metric: "A metric became non-finite and training stopped",
        mps_not_deterministic: "The numbers may not repeat on Apple's GPU (MPS)",
        single_class_test_split: "The test split has a single class, so AUROC is undefined",
        lone_batch_dropped: "One image per epoch was left out of training",
      },
    },
    metrics: {
      title: "Metrics",
      none: "No metrics recorded.",
      labels: {
        accuracy: "Accuracy",
        precision: "Precision",
        best_val_loss: "Best val loss",
        best_epoch: "Best epoch",
        total_epochs: "Epochs trained",
      },
      onTestSet: (name: string) => `${name} (test)`,
    },
    graphs: {
      title: "Plots (click to expand)",
      curves: "Curves per epoch",
      curvesHint: "hover to read the value",
    },
    tests: {
      title: "Tests on this model",
      open: "Test on another dataset",
      empty: "No tests run on this model yet.",
      folder: "Test folder",
      manifest: "Test manifest (.csv)",
      folderPlaceholder: "e.g. C:/datasets/coffee_v2/test",
      manifestPlaceholder: "e.g. C:/datasets/age/test.csv",
      folderHint: {
        detection: "A folder in YOLO layout: images and their matching .txt label files.",
        segmentation:
          "A folder with an images subfolder and a masks subfolder, paired by file name.",
        anomaly:
          "A folder with the normal-images subfolder plus one or more defect subfolders, as in training.",
        regression:
          "The .csv with the image column and the target column(s). Image paths are resolved against the images subfolder next to the .csv, as in training.",
        classification: "A folder with one subfolder per class — the same convention as training.",
      },
      label: "Name (optional)",
      labelPlaceholder: "e.g. holdout_2026",
      run: "▶ Run test",
      running: "Evaluating…",
      needFolder: "Enter the test folder or .csv manifest.",
      starting: "Evaluating the model on the new dataset…",
      recorded: (id: string) => `Test recorded: ${id}`,
      beforeResume: "before the resume",
      beforeResumeTitle:
        "Test recorded before the training was resumed: the checkpoint may have changed since.",
      failed: "Failed to run the test.",
    },
    cv: {
      title: (ok: number, total: number, failed: number, stopped: number) =>
        `Cross-validation · ${ok}/${total} folds ok${failed > 0 ? ` · ${failed} failed` : ""}${stopped > 0 ? ` · ${stopped} stopped` : ""}`,
      stdNote: (ddof: 0 | 1): string =>
        ddof === 1
          ? "sample std (divides by n−1)"
          : "population std (divides by n) — older runs; newer ones use n−1, and the two are not comparable",
      meanAccuracy: "Mean accuracy ± std",
      meanF1: "Mean F1 ± std",
      fold: "Fold",
      train: "train",
      val: "val",
      valLoss: "val_loss",
      accuracy: "accuracy",
      status: "status",
    },
  },
  nextSteps: {
    title: "What next?",
    unfinished: "This training did not finish; the numbers above may be incomplete.",
    unfinishedResume: "This training did not finish. Resume it where it stopped.",
    stillImproving:
      "The best epoch was the last one: the model was still improving. Train for more epochs.",
    untested: "There is no result on the test split yet. Evaluate on it before reporting a number.",
    singleRun:
      "One training does not show how much the result varies. Run replicates with other seeds before comparing.",
    resume: "Resume",
  },
  detectionPanel: {
    namePlaceholder: "detection_001",
    model: {
      title: "Model · detection",
      backend: "Backend",
      backendHint: "where the model comes from",
      noAgplBadge: "no AGPL",
      architecture: "Architecture",
      architectureHint: "detector",
      pretrained: "Pretrained weights",
      pretrainedHint: "COCO",
    },
    training: {
      title: "Training",
      epochs: "Epochs",
      batchSize: "Batch size",
      batchSizeHint: "any integer",
      learningRate: "Learning rate",
      learningRateHint: "lr0",
      seed: "Seed",
      patience: "Patience",
      patienceHint: "early stop",
      deterministic: "Deterministic",
      deterministicHint: "reproducible",
      optimizer: "Optimizer",
      optimizerHint: "auto = Ultralytics picks",
      momentum: "Momentum",
      momentumHint: "SGD momentum / Adam β1",
      weightDecay: "Weight decay",
      weightDecayHint: "L2",
    },
    schedule: {
      title: "LR schedule & loss weights",
      lrf: "lrf",
      lrfHint: "final LR = lr0 × lrf",
      cosLr: "Cosine LR",
      cosLrHint: "cosine schedule",
      warmupEpochs: "Warmup epochs",
      warmupMomentum: "Warmup momentum",
      warmupBiasLr: "Warmup bias LR",
      boxGain: "Box loss gain",
      boxHint: "box",
      clsGain: "Cls loss gain",
      clsHint: "cls",
      dflGain: "DFL loss gain",
      dflHint: "dfl",
    },
    mechanics: {
      title: "Regularization & mechanics",
      labelSmoothing: "Label smoothing",
      dropout: "Dropout",
      nbs: "Nominal batch size (nbs)",
      freeze: "Freeze layers",
      freezeHint: "0 = none",
      closeMosaic: "Close mosaic",
      closeMosaicHint: "turns off mosaic for the last N epochs",
      amp: "AMP",
      ampHint: "mixed precision",
      singleCls: "Single class",
      singleClsHint: "treats all classes as one",
      rect: "Rect",
      rectHint: "rectangular batches",
      multiScale: "Multi-scale",
      multiScaleHint: "varies imgsz by ±50%",
    },
    dataset: {
      title: "Dataset",
      source: "Dataset source",
      folderOption: "YOLO folder",
      yamlOption: "data.yaml",
      folderHint: "builds the data.yaml from the folder",
      yamlHint: "uses an existing data.yaml",
      baseDir: "Base folder",
      baseDirPlaceholder: "…/dataset (images/train, images/val)",
      baseDirHint: "YOLO dataset root",
      browseFolder: "📁 Browse",
      yamlFile: "data.yaml file",
      yamlPlaceholder: "…/dataset/data.yaml",
      yamlFileHint: "Ultralytics / Roboflow",
      browseYaml: "📄 Browse",
      imageSize: "Image size",
      imageSizeHint: "imgsz",
      numClasses: "Number of classes",
      numClassesHint: "filled in from the dataset below; editable",
      yamlNote:
        "The data.yaml defines the splits and class names. Check that `nc` matches the number of classes above.",
      kfoldNeedsFolder:
        "K-Fold is unavailable with a data.yaml: the folds are drawn from the training images of a YOLO folder, and a data.yaml may point its splits elsewhere. In the Data step, choose YOLO folder.",
      filtersNeedFolder:
        "Filters are unavailable with a data.yaml: they are applied to a copy of the dataset folder, and a data.yaml may point its splits elsewhere. To use them, in the Data step, choose YOLO folder and point it at the dataset folder.",
      preprocessingNote:
        "Filters are applied once and saved to a temporary copy of the dataset, used only during training and deleted afterwards. Labels are carried over unchanged.",
    },
    augmentation: {
      title: "Data augmentation",
      toggle: "Augmentation",
      toggleHint: "when off, the values below are saved for later",
      hsvHue: "HSV — hue",
      hsvSaturation: "HSV — saturation",
      hsvValue: "HSV — value",
      degrees: "Degrees",
      translate: "Translate",
      scale: "Scale",
      shear: "Shear",
      perspective: "Perspective",
      flipUpDown: "Flip up-down",
      flipLeftRight: "Flip left-right",
      bgrSwap: "BGR swap",
      mosaic: "Mosaic",
      mixup: "Mixup",
      copyPaste: "Copy-paste",
      autoAugment: "Auto augment",
      randomErasing: "Random erasing",
      probability: "probability",
      disabled: "Disabled",
    },
  },
  plots: {
    labels: {
      "loss.png": "Loss (train + val)",
      "accuracy.png": "Accuracy (train + val)",
      "confusion_matrix.png": "Confusion matrix",
      "confusion_matrix_normalized.png": "Confusion matrix (normalized)",
      "roc_curve.png": "ROC curve",
      "precision_recall_curve.png": "Precision-Recall curve",
      "results.png": "Training curves (loss + mAP)",
      "BoxPR_curve.png": "Precision-Recall curve (box)",
      "BoxF1_curve.png": "F1 curve (box)",
      "auroc.png": "AUROC over epochs",
      "BoxP_curve.png": "Precision curve (box)",
      "BoxR_curve.png": "Recall curve (box)",
      "val_batch0_pred.jpg": "Validation batch predictions",
      "pred_vs_true.png": "Predicted vs actual",
      "residuals.png": "Residual distribution",
      "iou_per_class.png": "IoU per class",
      "score_histogram.png": "Scores: normal vs defect",
    },
  },
  resultsView: {
    title: "// results",
    openGroupInHistory: "open the group in History",
    metricLabels: {
      best_val_loss: "Best val loss",
      best_epoch: "Best epoch",
      total_epochs: "Epochs trained",
      test_accuracy: "Accuracy",
      test_f1: "F1",
      test_precision: "Precision",
      test_recall: "Recall",
      test_auc_roc: "AUC-ROC",
      map50: "mAP@50",
      map50_95: "mAP@50-95",
      precision: "Precision (box)",
      recall: "Recall (box)",
      box_loss: "Box loss (val)",
    },
    graphsTitle: "// plots · click to expand",
    reportTitle: "// report",
    cols: {
      rank: "Rank",
      architecture: "Architecture",
      time: "time (s)",
      status: "status",
      seed: "seed",
      overrides: "overrides",
    },
    notRun: (n: number): string => ` · ${n} not run`,
    outcome: {
      ok: "ok",
      failed: (error: string) => `failed · ${error}`,
      stopped: "stopped · left out of the aggregate",
    },
    cv: {
      title: (ok: number, total: number, failed: number, stopped: number) =>
        `// k-fold cross-validation · ${ok}/${total} folds ok${failed > 0 ? ` · ${failed} failed` : ""}${stopped > 0 ? ` · ${stopped} stopped` : ""}`,
      accuracyMeanStd: "Accuracy (mean ± std)",
      f1MeanStd: "F1 (mean ± std)",
      fold: "Fold",
      trainSize: "train_size",
      valSize: "val_size",
      valLoss: "val_loss",
      accuracy: "accuracy",
    },
    taskCv: {
      title: (ok: number, total: number, metric: string, stopped: number) =>
        `// k-fold · ${ok}/${total} folds ok${stopped > 0 ? ` · ${stopped} stopped` : ""} · headline metric: ${metric}`,
      meanStd: "mean ± std across folds",
      sample: (n: number) => `n=${n}`,
      fold: "fold",
      trainVal: "train/val",
    },
    replicates: {
      title: (ok: number, total: number, metric: string, stopped: number) =>
        `// multi-seed replicates · ${ok}/${total} seeds ok${stopped > 0 ? ` · ${stopped} stopped` : ""} · headline metric: ${metric}`,
      citable: "🎯 citable result",
      headlineMeta: (hasCi: boolean, n: number) => `${hasCi ? "95% CI · " : ""}n=${n}`,
      metric: "metric",
      n: "n",
      mean: "mean",
      std: "std",
      min: "min",
      max: "max",
      ci: "95% CI",
    },
    comparison: {
      title: (ok: number, total: number, failed: number, stopped: number, metric: string) =>
        `// architecture comparison · ${ok}/${total} ok${failed > 0 ? ` · ${failed} failed` : ""}${stopped > 0 ? ` · ${stopped} stopped` : ""} · ranked by ${metric}`,
      testSetNote: "Test-set metrics. A comparison report, not a model selection.",
    },
    sweep: {
      title: (mode: string, ok: number, total: number, stopped: number, metric: string) =>
        `// ${mode} sweep · ${ok}/${total} trials ok${stopped > 0 ? ` · ${stopped} stopped` : ""} · ranked by validation ${metric}`,
      best: (metric: string) => `👑 best trial · validation ${metric}=`,
    },
    modelComparison: {
      title: (ok: number, total: number, failed: number, stopped: number) =>
        `// model comparison · ${ok}/${total} ok${failed > 0 ? ` · ${failed} failed` : ""}${stopped > 0 ? ` · ${stopped} stopped` : ""}`,
      learningRate: "Effective LR",
      accuracy: "Accuracy",
      aucRoc: "AUC-ROC",
      footer: "Top 3 above. The full ranking is in `outputs/reports/<experiment>/ranking.csv`.",
    },
    gridSearch: {
      title: (ok: number, total: number, index: string) =>
        `// grid search · ${ok}/${total} trials ok · 👑 best trial #${index}`,
      overrides: "// winning trial's overrides",
      footer:
        "Full table in `outputs/reports/<experiment>/grid_search_summary.csv` · winning config in `best_config.yaml`.",
    },
  },
  history: {
    eyebrow: "// training history",
    title: "Recent runs",
    select: "✓ Select",
    cancelSelect: "Cancel selection",
    compare: (n: number) => `↔ Compare ${n}`,
    deleteSelected: (n: number) => `🗑 Delete ${n}`,
    deleteSelectedTitle: (n: number) =>
      `Permanently delete ${n} ${n === 1 ? "run" : "runs"}`,
    loading: "loading history…",
    errorTitle: "Error",
    loadFailed: "Failed to load run history.",
    emptyTitle: "No runs yet",
    emptyHint:
      "Every run that finishes shows up here, with its metrics, its curves and the model to download or reuse.",
    emptyGuide: "Do the first training with the guide",
    selectModeTip: "Selection mode — select the runs you want to delete or compare.",
    selectedTip: (n: number) =>
      `${n} selected — 🗑 deletes; ↔ compares (needs at least 2).`,
    searchPlaceholder: "🔍 search by name, architecture or run_id…",
    clearSearch: "Clear search",
    noMatch: "No runs match the current filter.",
    allTab: "All",
    allChip: "all",
    filterType: "type",
    filterBlock: "block",
    filterStatus: "status",
    sortLabel: "sort by",
    sort: {
      recent: "newest",
      oldest: "oldest",
      epochs: "most epochs",
    },
    card: {
      deleteTitle: "Permanently delete this run",
      preprocessing: (n: number) => `⚗ ${n} ${n === 1 ? "filter" : "filters"}`,
      preprocessingTitle: (n: number) =>
        `${n} preprocessing ${n === 1 ? "filter" : "filters"} applied to training`,
      resumeTitle: (done: number, total: number) =>
        `Stopped at epoch ${done} of ${total} — can be resumed`,
      resumeTitleNoTotal: "Stopped before the end — can be resumed",
      blockTitle: (block: string) => `Experiment block: ${block}`,
      originColab: "Colab",
      originColabTitle: "Trained on Google Colab and imported into this profile",
      epochs: (n: number) => `${n} epoch${n !== 1 ? "s" : ""}`,
      inProgress: "in progress",
    },
    confirm: {
      title: (n: number) => `// permanently delete ${n === 1 ? "1 run" : `${n} runs`}`,
      body: (n: number) =>
        `${n === 1 ? "The run's folder" : "The runs' folders"}, checkpoints and all plots/reports will be removed from disk. This can't be undone.`,
      failed: (failed: number, total: number) =>
        `${failed} of ${total} ${total === 1 ? "run" : "runs"} couldn't be deleted:`,
      unknownError: "unknown error",
      deleting: "Deleting…",
      submit: (n: number) => `🗑 Delete${n > 1 ? ` ${n}` : ""}`,
    },
  },
  leaderboard: {
    viewList: "☰ List",
    viewRanking: "⇅ Ranking",
    viewRankingTitle: "Order each dataset's runs by a metric",
    intro:
      "Each board gathers the runs of one task on the same dataset and orders them by a metric. It is the order of the numbers, not a verdict: with a single seed, the gap between two runs may be seed variance. Tick runs of a board to compare them.",
    runs: (n: number) => `${n} ${n === 1 ? "run" : "runs"}`,
    metricLabel: "metric",
    legend: (metric: string, direction: string) =>
      `Ordered by ${metric} (${direction}). Replicates enter by their mean; a lone run, by its value.`,
    unnamedDataset: "unnamed dataset",
    basis: {
      fingerprint: "same fingerprint",
      path: "by path only",
    },
    basisTitle: {
      fingerprint: (method: string, digest: string) =>
        `Fingerprint ${method} ${digest}: the runs saw the same files, within the limits of that method.`,
      path: "No fingerprint (a run from before the feature, or an unreachable folder): the path is the same, but nothing proves the files did not change between one run and another.",
    },
    unknownTitle: "Unknown dataset",
    unknownBody:
      "Runs with no fingerprint and no dataset path: there is no way to know whether they saw the same data, so they are not ordered.",
    rank: (n: number) => `#${n}`,
    topTag: (mean: boolean) => `1st by ${mean ? "mean" : "value"}`,
    valueNote: {
      mean: (seeds: number) => `mean of ${seeds} seeds`,
      value: "value · 1 seed",
    },
    ciTitle: (low: string, high: string) => `95% CI: [${low}, ${high}]`,
    tickTitle: "Tick to compare",
    openTitle: "Open this run",
    unrankedTitle: "Not ranked",
    reason: {
      "not-finished": "not finished",
      stopped: "cut by a stop",
      comparison: "replicated comparison: no single value (open the group)",
      "no-metric": "did not measure this metric",
    },
    caution: {
      "single-seed":
        "The top two are single-seed runs: the gap between them may be seed variance. To claim a difference, run replicates with several seeds.",
      "single-seed-mixed":
        "One of the top two is a single-seed run with no interval: the gap between them may be seed variance. To claim a difference, run replicates with several seeds.",
      "no-interval":
        "One of the top two carries no confidence interval: it cannot be said whether the gap between them exceeds the variation between seeds.",
      overlap:
        "The 95% intervals of the top two overlap: on this data, their order could flip.",
    },
  },
  runGroup: {
    kind: {
      replicates: "Replicates",
      replicated_comparison: "Replicated comparison",
      kfold: "K-fold",
      sweep: "Sweep",
    },
    card: {
      seeds: (finished: number, requested: number) => `${finished}/${requested} seeds`,
      folds: (finished: number, requested: number) => `${finished}/${requested} folds`,
      trials: (finished: number, requested: number) => `${finished}/${requested} trials`,
      trainings: (finished: number, requested: number) =>
        `${finished}/${requested} trainings`,
      variants: (n: number) => `${n} ${n === 1 ? "variant" : "variants"}`,
      best: (label: string) => `best mean: ${label}`,
      noBest: "no best mean",
      bestTrial: (label: string) => `best trial: ${label}`,
      noBestTrial: "no finished trial",
      stopped: "stopped",
      stoppedTitle: "Stopped on request: the aggregate uses only what finished.",
      showRuns: (n: number) => `▸ ${n} ${n === 1 ? "run in the group" : "runs in the group"}`,
      hideRuns: (n: number) => `▾ ${n} ${n === 1 ? "run in the group" : "runs in the group"}`,
      meanTitle: (n: number, low: string | null, high: string | null) =>
        low !== null && high !== null
          ? `mean of ${n} seeds · 95% CI: [${low}, ${high}]`
          : `mean of ${n} ${n === 1 ? "seed" : "seeds"} · no CI (a single seed)`,
      foldMeanTitle: (n: number, std: string | null) =>
        std !== null
          ? `mean of ${n} folds (validation) · std ${std}`
          : `mean of ${n} ${n === 1 ? "fold" : "folds"} (validation)`,
      deleteTitle: "Delete this group (its seeds stay in the history)",
    },
    deleteNote:
      "Deleting a group removes only its summary: the seeds' runs stay in the history, as ordinary runs.",
    member: {
      title: "Part of a group",
      body: (id: string) => `This seed belongs to the group ${id}.`,
      open: "open the group",
    },
    detail: {
      eyebrow: {
        replicates: "// replicate set",
        replicated_comparison: "// replicated comparison",
        kfold: "// cross-validation (K-fold)",
        sweep: "// hyperparameter sweep",
      },
      metric: "metric",
      seedsAsked: "seeds asked",
      foldsAsked: "folds",
      trainingsDone: "trainings finished",
      alpha: "alpha",
      direction: {
        higher: "higher is better",
        lower: "lower is better",
      },
      report: "report",
      stopped:
        "Stopped on request: the aggregate uses only the trainings that finished; whatever was cut is left out.",
      aggregateTitle: "Aggregate per metric",
      cols: {
        metric: "metric",
        n: "n",
        meanCi: "mean ± 95% CI",
        interval: "95% CI",
        std: "std",
        range: "min – max",
        seed: "seed",
        fold: "fold",
        trial: "trial",
        params: "hyperparameters",
        status: "status",
        run: "run",
        variant: "variant",
        overrides: "overrides",
        seeds: "seeds",
        pair: "pair",
        pairs: "pairs",
        diff: "Δ mean (a−b)",
        ci: "95% CI of Δ",
        test: "test",
        p: "p (raw)",
        holm: "significant after Holm",
        effect: "effect (d)",
      },
      noInterval: "—",
      fewSeeds: (n: number) =>
        `With ${n} ${n === 1 ? "seed" : "seeds"} the 95% CI is wide and fragile: below 5 seeds it does not measure precision.`,
      seedsTitle: "Seeds",
      foldsTitle: "Folds",
      trialsTitle: "Trials",
      mode: "search",
      modes: { grid: "grid", random: "random", optuna: "Optuna", models: "model comparison" } as Record<string, string>,
      best: "best",
      open: "open",
      removed: "removed from the history",
      noRun: "no run",
      status: {
        ok: "finished",
        stopped: "stopped · left out of the aggregate",
        failed: "failed",
      },
      variantsTitle: "Variants",
      bestByMean: "best mean",
      bestNote:
        "It describes the means on the shared seeds; whether the gap exceeds seed variation is what the paired tests below say.",
      noBest: {
        stopped: "the stop left variants unrun",
        "too-few-seeds": "fewer than 2 seeds finished in common by the variants",
      },
      rankingSeeds: (seeds: string) => `ranked on seeds ${seeds}`,
      notRun: (labels: string) => `Not run (stopped): ${labels}`,
      skipped: (labels: string) => `Too few seeds to test: ${labels}`,
      testsTitle: "Paired tests",
      noTests: "No pair of variants could be tested.",
      yes: "yes",
      no: "no",
      tests: {
        paired_t: "paired t",
        wilcoxon: "Wilcoxon",
      },
      effects: {
        negligible: "negligible",
        small: "small",
        medium: "medium",
        large: "large",
        undefined: "undefined",
      },
      ciMethods: {
        t: "Student t",
        hodges_lehmann: "Hodges-Lehmann",
      },
      ciTitle: (method: string, coverage: string, estimate: string) =>
        `${method} interval of the a−b difference, around ${estimate}; actual coverage ${coverage}. An "open" end is one the data cannot bound (below 6 pairs the Hodges-Lehmann interval cannot reach 95%).`,
      ciOpen: "open",
      pairsTested: (tested: number, pairs: number, tied: number) =>
        `${tested} of ${pairs} pairs tested (${tied} tied)`,
      nonFiniteSeeds: (variant: string, seeds: string) =>
        `${variant}: ${seeds.includes(",") ? "seeds" : "seed"} ${seeds}`,
      nonFiniteCount: (variant: string, n: number) =>
        `${variant}: ${n} ${n === 1 ? "seed" : "seeds"}`,
      nonFiniteWarning: (entries: string) =>
        `Left out for a non-finite metric (NaN or infinite), from the means, the ranking and the tests: ${entries}.`,
      underpowered: "few seeds",
      underpoweredTitle: (pairs: number, floor: string) =>
        `With ${pairs} pairs the smallest possible p is ${floor}, above alpha: no result, however consistent, could be significant.`,
      testsNote:
        "p is the raw test value. The \"significant after Holm\" column is already corrected for the set of comparisons; it is the one that counts.",
    },
  },
  taskPanel: {
    sweep: "Sweep",
    replicates: "Replicates",
    pretrained: "Pretrained weights",
    replicatedComparison: "Replicated comparison",
    backbone: "Backbone",
    imageNet: "ImageNet",
    // The hint under "pretrained weights" in the segmentation and regression forms.
    transferHint: "pretrained backbone (torchvision)",
    training: {
      title: "Training",
      epochs: "Epochs",
      batchSize: "Batch size",
      batchSizeHint: "any integer",
      learningRate: "Learning rate",
      loss: "Loss",
      seed: "Seed",
      optimizer: "Optimizer",
      earlyStop: "Early stop",
      earlyStopHint: "patience",
      deterministic: "Deterministic",
      deterministicHint: "reproducible",
    },
    transfer: {
      title: "Transfer learning",
      mode: "Mode",
      full: "Full",
      featureExtraction: "Feature extr.",
      fineTuning: "Fine-tuning",
      backboneLr: "Backbone LR ×",
      backboneLrHint: "backbone LR = base LR × this",
    },
    dataset: {
      baseDir: "Base folder",
      baseDirHint: "dataset root",
      browse: "📁 Browse",
      imageSize: "Image size",
      trainSplit: "Train subfolder",
      valSplit: "Validation subfolder",
      testSplit: "Test subfolder",
      optional: "optional",
      imagesSubdir: "Image subfolder",
    },
  },
  segmentationPanel: {
    namePlaceholder: "segmentation_001",
    pixelAcc: "Pixel accuracy",
    ignoreIndexCollision: (index: number, maxClass: number) =>
      `ignore_index (${index}) collides with a real class index (0…${maxClass}). Use a value outside that range (e.g. 255 or -1).`,
    model: {
      title: "Model · segmentation",
      architecture: "Architecture",
      architectureHint: "dense head",
      numClasses: "Number of classes",
      numClassesHint: "includes background",
      pretrainedHint: "ImageNet backbone",
    },
    lossHint: "per-pixel (CE) or overlap (Dice)",
    dataset: {
      title: "Dataset (images + masks)",
      baseDirPlaceholder: "…/dataset (train/{images,masks}, val/…)",
      imagesSubdirHint: "per split",
      masksSubdir: "Mask subfolder",
      masksSubdirHint: "PNG · class index per pixel",
      ignoreIndex: "ignore_index",
      ignoreIndexHint: "void pixels",
    },
  },
  regressionPanel: {
    namePlaceholder: "regression_001",
    model: {
      title: "Model · regression",
      backboneHint: "CNN or transformer",
      numTargets: "Number of targets",
      numTargetsHint: "derived from the target columns",
    },
    lossHint: "criterion",
    dataset: {
      title: "Dataset (CSV manifest)",
      baseDirPlaceholder: "…/dataset (train.csv, val.csv, images/)",
      imagesDirHint: "relative to the base folder",
      imageColumn: "Image column",
      imageColumnHint: "column name in the CSV",
      targetColumns: "Target columns",
      targetColumnsPlaceholder: "target  or  x,y,z",
      targetColumnsHint: "comma-separated",
      trainCsv: "Train CSV",
      valCsv: "Validation CSV",
      testCsv: "Test CSV",
    },
  },
  anomalyPanel: {
    namePlaceholder: "anomaly_001",
    imageF1: "F1 (image-level)",
    compareLabel: "Compare architectures",
    compareNote:
      "Trains each architecture with the same config and measures all of them on the test set. It is a comparison report, not a selection: anomaly has no labelled validation split, and picking the model by the test set would make its number optimistic. To claim one is better, run replicates of each.",
    model: {
      title: "Model · anomaly",
      method: "Method",
      methodHint: "reconstruction or memory bank",
      backboneHint: "frozen feature extractor",
      coresetRatio: "Coreset ratio",
      coresetRatioHint: "memory bank subsample",
      pretrainedBackbone: "Pretrained backbone",
      latentDim: "Latent dim",
      latentDimHint: "autoencoder bottleneck",
    },
    epochsHint: "ignored by PatchCore",
    threshold: "Threshold percentile",
    thresholdHint: "percentile of normal-image scores",
    dataset: {
      title: "Dataset (MVTec layout · trains on normal images only)",
      baseDirPlaceholder: "…/category (train/good, test/good, test/<defect>)",
      normalDir: "Normal subfolder",
      normalDirHint: "label 0 (e.g. good)",
    },
  },
  datasetDownload: {
    title: "Download a dataset (online → your datasets folder)",
    cancel: "cancel",
    open: "+ download dataset",
    provider: "Provider",
    torchvision: {
      dataset: "Dataset",
      datasetHint: "built-in",
      limit: "Max images per class",
      limitPlaceholder: "blank = all",
      limitHint: "optional",
    },
    roboflow: {
      dataset: "Dataset or URL",
      datasetPlaceholder: "workspace/project — or paste the URL",
      version: "Version",
      apiKey: "API key",
      apiKeyHint: "app.roboflow.com → Settings → API Keys",
      format: "Format",
      formatPlaceholder: "folder",
      formatHint: "folder for classification",
    },
    kaggle: {
      dataset: "Dataset (owner/slug)",
      datasetPlaceholder: "zalando-research/fashionmnist",
      token: "API token",
      tokenPlaceholder: "KGAT_…",
      tokenHint: "kaggle.com → Settings → API → Create New Token",
    },
    huggingface: {
      dataset: "Dataset (HF Hub ID)",
      datasetPlaceholder: "owner/dataset",
      token: "Access token",
      tokenHint: "optional — only for private datasets",
    },
    outDir: "Output folder",
    outDirPlaceholder: "…/datasets/downloaded",
    outDirHint: "where to save",
    browse: "📁 Browse",
    download: "▶ Download",
    downloading: "Downloading…",
    needDatasetAndFolder: "Enter the dataset and the output folder.",
    downloadingWait: "Downloading… (this may take a while)",
    done: (images: number, dir: string) => `${images} ${images === 1 ? "image" : "images"} in ${dir}`,
    failed: "Failed to download the dataset.",
    classes: (n: number) => ` · ${n} ${n === 1 ? "class" : "classes"}`,
  },
  credentialField: {
    typeFirst: "Enter a key before saving.",
    saved: "Saved — no need to type it again.",
    saveFailed: "Failed to save.",
    removed: "Key removed from this computer.",
    removeFailed: "Failed to remove.",
    savedPlaceholder: (masked: string) => `saved: ${masked}`,
    savedHint: "leave blank to use the saved one",
    replace: "↻ Replace",
    save: "💾 Save",
    forget: "Forget",
  },
  datasetPicker: {
    analyzing: "Scanning subfolders…",
    detectFailed: "Failed to detect the dataset splits.",
    opening: "Opening the system folder picker…",
    cancelled: "Selection canceled.",
    picked: (path: string) => `Selected folder: ${path}`,
    pickFailed: "Failed to open the folder picker.",
    baseDir: "Dataset base folder",
    baseDirPlaceholder: "e.g. C:/datasets/coffee  or  /home/user/data",
    baseDirHint: "Root folder that holds the train, validation and test sets.",
    browseTitle: "Open the system's native folder picker (returns the absolute path)",
    browse: "📁 Browse",
    trainSubdir: "Train subfolder",
    valSubdir: "Validation subfolder",
    testSubdir: "Test subfolder",
    manual: (value: string) => `${value} (manual)`,
  },
  sampleDataset: {
    button: "use the sample dataset",
    title: "Creates the exemplo-<task> folder in your datasets folder (or reuses it) and fills the base folder",
    failed: (reason: string) => `Could not create the sample dataset: ${reason}`,
  },

  datasetStats: {
    splits: {
      train: "train",
      val: "validation",
      test: "test",
    },
    missing: "missing",
    imbalanced: "⚠ imbalanced",
    samples: (split: string) => `// samples (split: ${split}) — label sanity check`,
    analyzing: "Analyzing dataset…",
    noClasses: "No classes found.",
    classMap: "class mapping (ImageFolder):",
    appliedBinaryTitle: "Detected and applied to the config: task=binary, num_classes=1",
    appliedMulticlassTitle: (classes: number) =>
      `Detected and applied to the config: task=multiclass, num_classes=${classes}`,
    appliedBinary: "binary applied",
    appliedMulticlass: (classes: number) => `multiclass · ${classes} applied`,
    distribution: "// dataset distribution",
    sampleAlt: (className: string) => `${className} sample`,
    noImages: "no images",
  },
  detectionDatasetStats: {
    noSplits: "No YOLO splits found (images/<split>).",
    classMap: "class mapping (YOLO):",
    appliedTitle: (classes: number) => `Detected and applied to the config: num_classes=${classes}`,
    applied: (classes: number) => `${classes} ${classes === 1 ? "class" : "classes"} applied`,
    exampleAlt: (className: string, n: number) => `${className} — example ${n}`,
    distribution: "// annotation distribution (instances)",
    layoutTitle: "YOLO layout detected in this split",
    images: (n: number) => `${n} img`,
    boxes: (n: number) => `${n} ${n === 1 ? "box" : "boxes"}`,
    unlabeled: (n: number) => `${n} unlabeled`,
  },
  taskDatasetStats: {
    interpolated: (ids: number) =>
      `⚠ ${ids} distinct values in the sampled masks — they look interpolated (anti-aliased). Use masks with one class index per pixel (NEAREST resampling).`,
    maskIds: "mask values (sample):",
    voidTitle: "likely ignore_index (void)",
    applyClasses: (n: number) => `🎯 apply ${n} ${n === 1 ? "class" : "classes"}`,
    pairing: "// image ↔ mask pairing",
    pairs: (n: number) => `${n} ${n === 1 ? "pair" : "pairs"}`,
    pairCounts: (images: number, masks: number) =>
      `${images} img · ${masks} ${masks === 1 ? "mask" : "masks"}`,
    unpaired: (images: number, masks: number) =>
      `⚠ ${images} img without mask · ${masks} ${masks === 1 ? "mask" : "masks"} without img`,
    anomalyKicker: "// normal vs. anomalous distribution",
    trainNormal: "train (normal)",
    testNormal: "test · normal",
    testAnomalous: "test · anomalous",
    images: (n: number) => `${n} img`,
    missingTestDir: "test folder missing",
    regressionKicker: "// manifest & target distribution",
    rows: (n: number) => `${n} ${n === 1 ? "row" : "rows"}`,
    missingColumns: (columns: string) => `⚠ missing columns: ${columns}`,
    missingImages: (missing: number, checked: number) =>
      `⚠ ${missing}/${checked} ${missing === 1 ? "image" : "images"} not found`,
    target: (column: string, mean: string, min: string, max: string, n: number) =>
      `${column}: μ ${mean} · [${min}, ${max}] · n=${n}`,
  },
  preprocessing: {
    needBaseDir: "Set the dataset base folder before generating a preview.",
    kicker: "// preprocessing (filters)",
    active: (n: number) => `${n} ${n === 1 ? "filter" : "filters"} active in training`,
    kept: (n: number) =>
      n === 1
        ? "The filter you chose does not apply to this training; it is kept and comes back when the section is available."
        : `The ${n} filters you chose do not apply to this training; they are kept and come back when the section is available.`,
    activeTitle:
      "These filters are applied during training, before augmentation and normalization",
    clearTitle: "Remove all filters from the pipeline",
    clear: "clear",
    addFilter: "+ add filter",
    generating: "Generating…",
    preview: "▶ Preview",
    empty: 'Pipeline is empty — click "+ add filter".',
    emptyNote:
      "The pipeline configured here runs **before** augmentation and normalization, on every split (train / val / test).",
    original: "Original",
    final: "Final",
    moveUp: "Move up",
    moveDown: "Move down",
    remove: "Remove",
  },
  augmentPreview: {
    needBaseDir: "Set the dataset base folder first.",
    generating: "Generating…",
    button: "🎲 augmentation preview",
    active: "active:",
    noneActive: "no augmentation active — resize only",
    original: "original",
    variant: (n: number) => `variant ${n}`,
  },
  transforms: {
    image: "Image",
    normalizeHint: "R, G, B — applied to train, validation and test",
    augmentation: "Data augmentation",
    augmentToggle: "Augmentation",
    augmentHint: "training only; when off, the values below are saved for later",
    flipHint: "training only",
    rotationHint: "0 = off",
  },
  toggle: {
    on: "ON",
    off: "OFF",
  },
  tasks: {
    classification: {
      label: "Classification",
      description: "Sort images into discrete classes",
    },
    detection: {
      label: "Object detection",
      description: "Locate and classify objects with bounding boxes",
    },
    regression: {
      label: "Regression",
      description: "Estimate continuous values from the inputs",
    },
    segmentation: {
      label: "Segmentation",
      description: "Pixel-level masks for each category",
    },
    anomaly: {
      label: "Anomaly",
      description: "Detect defects by training on normal images only",
    },
  },
  regressionModels: {
    resnet18: "light · 11.7M",
    resnet34: "21.8M",
    resnet50: "imagenet · 25.6M",
    resnet101: "deep · 44.5M",
    efficientnet_b1: "efficient · 7.8M",
    efficientnet_b7: "large · 66M",
    vgg16: "classic · 138M",
    vgg19: "144M",
    alexnet: "baseline · 61M",
    vit_b_16: "transformer · 86M",
    swin_t: "transformer · 28M",
    convnext_tiny: "modern · 28M",
  },
  segmentationModels: {
    deeplabv3_resnet50: "imagenet · 42M",
    deeplabv3_resnet101: "deep · 61M",
    deeplabv3_mobilenet_v3_large: "light · 11M",
    fcn_resnet50: "32.9M",
    fcn_resnet101: "51.9M",
    lraspp_mobilenet_v3_large: "mobile · 3.2M",
    unet: "classic · 31M",
  },
  anomalyModels: {
    autoencoder: "reconstruction · trainable",
    patchcore: "memory bank · backbone",
    backbones: {
      resnet18: "light",
      wide_resnet50_2: "patchcore default",
    },
  },
  queueFormat: {
    strategies: {
      simple: "single run",
      kfold: "K-fold",
      transferLearning: "transfer learning",
      gridSearch: "grid search",
      randomSearch: "random search",
      sweep: "sweep",
      replicates: "replicates",
      comparison: "comparison",
      replicatedComparison: "replicated comparison",
    },
  },
  gridAxis: {
    notAnOption: "not one of the options",
    invalidValue: "invalid value",
    mustBeInteger: "must be an integer",
    mustBeAbove: (min: number) => `must be > ${min}`,
    mustBeAtLeast: (min: number) => `must be ≥ ${min}`,
    mustBePowerOfTwo: "must be a power of 2",
  },
  runNotify: {
    completedTitle: (label: string) => `Training finished — ${label}`,
    completedBody: "Open VisionForge to see the results.",
    failedTitle: (label: string) => `Training failed — ${label}`,
    failedBody: "Open VisionForge to see the error.",
  },
  yamlConfig: {
    cannotRead: (reason: string) => `Failed to read the YAML file: ${reason}`,
    invalidFile: (reason: string) => `Invalid YAML file: ${reason}`,
    notMapping:
      "the content must be a mapping (key: value), not a single value or a list.",
    expectedObject: "Expected an object.",
    expectedArray: "Expected a list.",
    requiredMissing: "Required field is missing.",
    mustBeOneOf: (options: string) => `Must be one of: ${options}.`,
    expectedBoolean: "Expected a boolean.",
    expectedInteger: "Expected an integer.",
    expectedNumber: "Expected a number.",
    expectedString: "Expected a string.",
  },
  datasetIdentity: {
    noFingerprint: "one of the runs has no fingerprint (it predates 2026-07-26)",
    differentMethod: "the two runs were fingerprinted with different methods",
  },
  customTasks: {
    fallbackDescription: "Researcher-defined task",
  },
  replicatesForm: {
    needTwoSeeds: "enter at least 2 seeds",
    duplicateSeeds: "duplicate seeds",
  },
  replicatedComparisonForm: {
    needPath: "enter the field the variants change",
    outputPath: "output.* fields cannot vary: every variant would write to the same place",
    needValue: "enter at least 1 value besides the form (2 variants)",
    tooManyValues: "at most 3 values besides the form (4 variants)",
    duplicateValues: "repeated values",
    tooManySeeds: (max: number) => `at most ${max} seeds`,
  },
  experiment: {
    failedNoDetail: "The experiment failed without an error message.",
    connectionLost: "Lost connection to the server while polling.",
    validationFailed: (n: number) =>
      `${n} ${n === 1 ? "field has a validation error" : "fields have validation errors"}. Check the highlighted ${n === 1 ? "field" : "fields"} in the form.`,
    unexpected: (message: string) => `Unexpected error: ${message}`,
    unknown: "Unknown error while starting the experiment.",
    sections: {
      preprocessing: "Preprocessing",
      steps: "Filter",
      scheduler: "Scheduler",
      device: "Device",
    },
  },
  // The six-step configuration (components/StepShell.tsx, ADR-156).
  stepShell: {
    steps: {
      data: "Data",
      strategy: "Strategy",
      model: "Model",
      training: "Training",
      image: "Image & augmentation",
      review: "Review",
    },
    leads: {
      data: "Where the images come from and what was found in them.",
      strategy: "How many runs and how to compare them.",
      model: "What trains and where it starts from.",
      training: "How long and how to train; the rest is under Advanced.",
      image: "How each image reaches the model, with a preview.",
      review: "Check it, name it and train from the bar below.",
    },
    status: {
      default: "default",
      changes: (n: number) => `${n} ${n === 1 ? "change" : "changes"}`,
      missing: "missing",
      errors: (n: number) => `${n} ${n === 1 ? "error" : "errors"}`,
    },
    stepLabel: (i: number, n: number) => `step ${i} of ${n}`,
    navLabel: "Configuration steps",
    prev: "← Back",
    next: "Next →",
    goReview: "Review →",
    groups: {
      mechanics: "// mechanics",
      schedule: "LR schedule",
      loss: "Loss weights",
      color: "Color",
      geometry: "Geometry",
      composition: "Composition",
      other: "Other",
    },
    transferLocked:
      "Transfer learning is a single run: the backend runs one block at a time. Set the strategy back to Single run to turn it on.",
    review: {
      nameTitle: "Experiment name",
      nameHint: "suggested from dataset, model and epochs; edit freely",
      useSuggestion: "use suggestion",
      trialNote: (keys: string) => `each trial gets the value of ${keys} in its name`,
      edit: "edit",
      ready: "All set. The Train button in the bar below is enabled.",
      blocked: "Choose the dataset in the Data step to enable Train.",
      errorsTitle: "Problems in the last attempt",
      noChanges: "default values",
      lrPlan: {
        title: "Learning rate of each trial",
        model: "model",
        optimizer: "optimizer",
        multiplier: "multiplier",
        effectiveRate: "effective LR",
        perModel: "per model, see below",
        unavailable: "Failed to work out the learning rate of each trial.",
        combination: (architecture: string, optimizer: string, rate: number) =>
          `${architecture} with ${optimizer} at ${rate}: flagged combination.`,
        measured: (facts: LrPlanEvidence) =>
          `Measured: ${facts.measuredOn} with Adam at 1e-3 ${
            facts.outcome === "collapse" ? "predicted a single class" : "learned little"
          } (accuracy ${facts.accuracy.toFixed(2)} on 4 classes).`,
        siblingNotMeasured: (architecture: string) => `${architecture} was not measured.`,
        notMeasured: "This family was not measured.",
      },
    },
  },
  experimentHeader: {
    title: "Experiment",
    nameLabel: "Experiment name",
    nameHint: "names the output folder and the history entry",
    exportTitle: "Export the current configuration as a .yaml file",
    exportYaml: "↓ Export YAML",
    importTitle: "Import a configuration from a .yaml file",
    importYaml: "↑ Import YAML",
    imported: (file: string) => `✓ ${file} imported`,
    strategyTitle: "Experiment strategy",
    mode: "Mode",
    hints: {
      simple: "one run with the config below (Train button)",
      cv: "K folds over the training set → per-fold metrics + mean ± std",
      sweep: "grid / random / optuna over the config below",
      replicates: "same config, N seeds → mean ± 95% CI",
      compare: "one run per architecture, same config → comparison table",
      replicatedComparison: "2 to 4 variants of one field, same seeds → paired test",
    },
  },
  whenToUse: {
    label: "When to use",
    strategies: {
      simple:
        "For the first training on a dataset, or to get the config right before spending more time.",
      cv: "With a small dataset, where a single validation split would give an unstable number.",
      sweep:
        "When you do not know yet which hyperparameters to use and want the search to try them for you.",
      grid: "When there are few values to try and you want to see every combination.",
      random:
        "When the space is too large to try everything: it draws a fixed number of configurations.",
      replicates:
        "When the number goes into a report or a paper: it gives a mean and an interval, not a single run.",
      compare: "When the question is which architecture suits this dataset best.",
      replicatedComparison:
        "When you want to state, with a statistical test, that one variant is better than another.",
    },
  },
  cvCard: {
    title: "Cross-validation (K-fold)",
    description:
      "Splits the training set into K folds: each fold trains a fresh model on the other K−1 folds and evaluates it on the held-out one (never augmented). The test split is not used.",
    folds: "Folds",
    shuffle: "Shuffle",
    shuffleHint: "before splitting",
    foldSeed: "Fold seed",
    epochRule: "Epoch per fold",
    epochRuleHelp:
      "Which epoch scores each fold. best keeps the epoch with the lowest validation loss on the fold itself, which then scores it: an optimistic estimate. last scores the final epoch, with no choice made on the fold.",
    summary: (folds: number) => `${folds} folds · run it with the button below`,
    unavailable: "K-Fold unavailable",
  },
  compareModelsCard: {
    title: "Architecture comparison · report",
    metric: "Order by",
    summary: (n: number) =>
      `${n} architecture${n === 1 ? "" : "s"} · run it with the button below`,
    blocked: "Select at least 2 architectures to compare.",
  },
  replicatedComparisonCard: {
    title: "Replicated comparison · paired test",
    description: (paths: string) =>
      `The form is the baseline. Pick a field (e.g. ${paths}) and 1 to 3 other values for it: every variant trains on the same seeds and each pair goes through a paired test (t or Wilcoxon) with Holm correction. The same seed on both variants separates the effect of the change from seed noise.`,
    parameter: "Field (dot-path)",
    values: "Other values (comma-separated)",
    valuesPlaceholder: "0.0001, 0.01",
    valuesHint: "1 to 3",
    count: "Seeds per variant",
    cost: (variants: number, seeds: number, trainings: number) =>
      `Cost: ${variants} variant${variants === 1 ? "" : "s"} × ${seeds} seed${seeds === 1 ? "" : "s"} = ${trainings} training run${trainings === 1 ? "" : "s"}`,
    power: (seeds: number, floor: string, alpha: string) =>
      `With ${seeds} seeds Wilcoxon cannot return a p below ${floor}, above alpha = ${alpha}: no difference, however large and consistent, will come out significant. Use 6 seeds or more.`,
    summary: (trainings: number) =>
      `${trainings} training run${trainings === 1 ? "" : "s"} · run it with the button below`,
  },
  replicatesCard: {
    title: "Multi-seed replicates · statistical rigor",
    description:
      "Trains the same config N times with different seeds and aggregates each metric as mean ± 95% CI (Student's t). A single run is one sample from a distribution — replicates make the number defensible.",
    seeds: "Seeds",
    automatic: "Automatic",
    explicit: "Explicit",
    automaticHint: "consecutive, starting from training.seed",
    explicitHint: "exact list, reproducible",
    count: "Replicates",
    seedList: "Seeds (comma-separated)",
    seedCount: (n: number) => `${n} seeds`,
    headlineMetric: "Headline metric",
    summary: (seeds: number) =>
      `${seeds} seed${seeds === 1 ? "" : "s"} · run it with the button below`,
    blocked: "Needs at least 2 valid seeds to run.",
  },
  sweepCard: {
    title: "Hyperparameter sweep · advanced mode",
    description: (paths: string) =>
      `Sweeps hyperparameters by dot-path (e.g. ${paths}) and ranks the trials by the chosen metric. Grid = Cartesian product; Random = random sampling; Optuna = adaptive TPE search.`,
    strategy: "Strategy",
    presetTitle: "preset · architectures → model.name axis",
    compareArchitectures: (n: number) => `⇒ compare ${n} architecture${n === 1 ? "" : "s"}`,
    parameter: "Parameter (dot-path)",
    values: "Values (comma-separated)",
    distribution: "Distribution",
    kinds: {
      uniform: "Uniform",
      logUniform: "Log-uniform",
      choice: "Choice",
    },
    options: "Options (comma-separated)",
    low: "low",
    high: "high",
    removeParameter: "Remove parameter",
    addParameter: "+ add parameter",
    rankingMetric: "Ranking metric",
    trials: "Trials",
    seed: "Seed",
    summary: (trials: number) =>
      `${trials} trial${trials === 1 ? "" : "s"} · run it with the button below`,
    blocked: "Add a parameter with values to sweep.",
  },
  schemaForm: {
    sections: {
      training: "Training",
      data: "Dataset",
      transforms: "Augmentation & normalization",
      preprocessing: "Preprocessing (filters)",
      scheduler: "Learning rate scheduler",
      output: "Output",
      model: "Model",
    },
    taskParameters: "Task parameters",
    listHint: "comma-separated values",
  },
  customTaskPanel: {
    schemaLoadFailed: "Failed to load the schema for",
    schemaLoadHint:
      "Check the file in `user_tasks/` — an import error is logged by the server and the task is left without a form.",
    loadingForm: (task: string) => `Loading the form for ${task}…`,
  },
  customTaskManage: {
    heading: "// manage this task",
    close: "close",
    options: "⚙ options",
    hideTitle: "Hides the tab; the file stays in user_tasks/",
    hideTitleServer: "Hides the tab; the file stays in My tasks, where the tab can be restored",
    hide: "👁 Hide tab",
    hideNote: "reversible — the file stays",
    hideFailed: "Failed to hide the task.",
    delete: "🗑 Delete from disk",
    deleteNote: "deletes the .py file you wrote — can't be undone",
    confirmBefore: "This deletes the .py file that defines",
    confirmAfter: "from disk; this can't be undone. To confirm, type the task key:",
    typeKeyTitle: "Type the task key exactly to enable this button",
    confirmLabel: "Task key to confirm",
    deleting: "Deleting…",
    deleteForever: "Delete permanently",
    deleteFailed: "Failed to delete the task.",
  },
  queueOverlay: {
    readFailed: "Failed to read the queue.",
    cancelFailed: "Failed to cancel that run.",
    kicker: "// queue",
    title: "Run queue",
    description:
      "One run at a time in each queue: this machine's and each Colab account's, which run side by side. Submit as many as you like — they run on their own, in the order they were submitted.",
    emptyTitle: "The GPU is free and nothing is waiting.",
    emptyHint: "Runs you submit while another is training wait here.",
    position: (n: number) => ordinal(n),
    laneLocal: "Local · this machine",
    laneColab: (account: string) => `Colab · ${account}`,
    laneEmpty: "nothing here",
    originLocal: "local",
    originColab: "Colab",
    running: "running",
    waiting: (waited: string) => `waiting ${waited}`,
    watch: "🔬 view training",
    removeTitle: "Remove from the queue (does not affect runs already started)",
    // After `removeTitle`, on a shared server only (ADR-249).
    removeDeletesDataset:
      "A dataset marked to be deleted, already used by another run and kept only for this one, is deleted at once.",
    stopTitle: "Stop this run (the work done so far is kept)",
    stopUnavailable:
      "This run does not accept a stop request (a custom task that owns its training loop, for example): it goes on to the end.",
    stopRefused:
      "The server refused the request: this run does not accept a stop and goes on to the end.",
    stop: "■ stop",
    remove: "🗑 remove",
  },
  trainingOverlay: {
    blocks: {
      modelComparison: "Model comparison",
      crossValidation: "K-fold CV",
      replicates: "Multi-seed replicates",
      replicatedComparison: "Replicated comparison",
    },
    phases: {
      extractingFeatures: "extracting features",
      buildingBank: "building the memory bank",
      scoring: "scoring",
    },
    remoteStages: {
      allocated: (gpu: string) => `Colab VM allocated (${gpu})`,
      kernelReady: "VM ready for the job",
      driveMount: "mounting Google Drive on the VM",
      driveConsentSent: "Drive permission sent",
      driveMounted: "Google Drive mounted",
      driveCopy: (files: string, seconds: string) =>
        `dataset copied from Drive: ${files} files in ${seconds} s`,
      retry: "the job did not start on the VM; trying again",
      install: (version: string) => `installing VisionForge ${version} on the VM`,
      dataset: "preparing the dataset on the VM",
      numClasses: (old: string, next: string) =>
        `num_classes changed from ${old} to ${next} by the dataset's folders`,
      train: (device: string) => `training (${device})`,
      pack: "packing the run",
      driveExport: "run saved to Drive",
      driveExportFailed: (error: string) => `could not save the run to Drive: ${error}`,
      download: "downloading the run's bundle",
      released: "Colab VM released",
    },
    initializing: (runId: string) => `> initializing runtime · ${runId}`,
    loadingDataset: "> loading dataset…",
    trainingFailed: "training failed",
    trainingComplete: "training complete",
    queued: (task: string) => `queued · ${task}`,
    training: (task: string) => `training · ${task}`,
    starting: "starting…",
    queuedNote: (position: number | undefined, queued: number | undefined) =>
      `${position ? `waiting for the GPU — ${ordinal(position)} in line` : "waiting for the GPU"}${
        typeof queued === "number" && queued > 1 ? ` · ${queued} runs waiting` : ""
      }. The run starts automatically when its turn comes.`,
    queuedColabNote: (account: string, position: number | undefined) =>
      `${position ? `waiting for ${account}'s Colab — ${ordinal(position)} in line` : `waiting for ${account}'s Colab`}. The run starts automatically when that account's previous run ends.`,
    driveConsentTitle: "Colab asks for access to your Google Drive",
    driveConsentBody: (attempt: number, attempts: number) =>
      `Allow it in a new tab and come back to this window; the run goes on by itself. Attempt ${attempt} of ${attempts}.`,
    driveConsentOpen: "Allow Drive access",
    driveConsentDone: "I already allowed",
    driveConsentSending: "Checking the permission…",
    driveConsentError: "The server did not get the answer. Try \"I already allowed\" again.",
    // The status poll is not reaching the server; the run goes on there (ADR-133).
    reconnecting: "reconnecting…",
    reconnectingNote: "The server did not answer. Trying again — the training goes on on the server.",
    connectionLost: "no connection to the server",
    connectionLostNote:
      "No answer for over 30 s. The training may still be going on the server; this panel picks it up again by itself once the server answers, and the History shows the result.",
    errorDetail: "Error details",
    unknownError: "Unknown error — check the server logs.",
    logUnknownError: "unknown error",
    queueBanner: (block: string, runs: number | undefined) =>
      `⛓ multi-run block · ${block}${runs && runs > 1 ? ` · ${runs} runs` : ""}`,
    queueBannerBody:
      'This block trains several models one after another. The progress bar tracks the current trial; the combined result appears under "View results" when it finishes.',
    pipeline: (n: number) => `⚗ active pipeline · ${n} filter${n === 1 ? "" : "s"}`,
    minimize: "Minimize",
    viewResults: "↗ View results",
    stop: "■ Stop",
    stopTitle: "Stop the run at the end of the epoch in progress",
    stopTitlePhase:
      "Stop PatchCore (building the memory bank is not interrupted part-way)",
    stopUnavailable:
      "This run does not accept a stop request (a custom task that owns its training loop, for example): it goes on to the end.",
    stopConfirm: {
      epoch:
        "Stop this run? It finishes the epoch in progress and keeps the best checkpoint and the history so far. If it stops before the last epoch, you can resume it from the History.",
      trial:
        "Stop this search? The trial in progress finishes its current epoch and no other starts. That cut trial stays out of the ranking, and the finished ones are kept. A stopped search cannot be resumed.",
      fold:
        "Stop the cross-validation? The fold in progress finishes its current epoch and no other starts. The mean and standard deviation use only the finished folds; the cut fold is left out. A stopped cross-validation cannot be resumed.",
      model:
        "Stop the comparison? The model in progress finishes its current epoch and no other starts. The ranking uses only the finished models; the cut model is left out. A stopped comparison cannot be resumed.",
      replicate:
        "Stop the replicates? The replicate in progress finishes its current epoch and no other starts. The mean and interval use only the finished replicates; the cut replicate is left out. A stopped set cannot be resumed.",
      phase:
        "Stop PatchCore? During feature extraction nothing is kept. If it is already building the memory bank, that finishes and is saved, and scoring is skipped — you can score it later with “Test on another dataset” in the History.",
      vm: "Stop the training on Colab? The VM is released right away: the epoch in progress is lost, and nothing trained there comes back to this machine yet.",
    },
    stopConfirmCustom: {
      epoch:
        "Stop this task? It finishes the epoch in progress and keeps what has been trained so far. A custom task cannot be resumed from the History.",
      trial:
        "Stop this search? No new trial starts. The trial in progress finishes its current epoch — or runs to the end, if the task owns its training loop. A cut trial stays out of the ranking, and the finished ones are kept. A stopped search cannot be resumed.",
      replicate:
        "Stop the replicates? No new replicate starts. The replicate in progress finishes its current epoch — or runs to the end, if the task owns its training loop. A cut replicate stays out of the mean and the interval, which use only the finished ones. A stopped set cannot be resumed.",
    },
    stopConfirmYes: "Stop the run",
    stopConfirmNo: "Keep training",
    stopSending: "Stopping…",
    stopRequested:
      "Stop requested: the run finishes the epoch in progress and nothing new starts.",
    stopRequestedPhase:
      "Stop requested: PatchCore stops between phases (a memory bank being built finishes first).",
    stopFailed: "Failed to stop the run.",
    stopAlreadyEnded: "The run had already ended when the request arrived.",
    stopRefused:
      "The server refused the request: this run does not accept a stop and goes on to the end.",
    stopUnconfirmed:
      "The Stop button unlocks once it is known where this run can stop.",
    stopped: "Training stopped",
    stoppedLog: (epoch: number | null, total: number | null) =>
      epoch === 0
        ? "stopped before the first epoch"
        : `stopped${epoch !== null && total !== null ? ` at epoch ${epoch}/${total}` : ""} · best checkpoint kept`,
    stoppedUnitsLog: (
      unit: "trial" | "fold" | "model" | "replicate",
      finished: number,
      planned: number | null,
      stopped: number | null,
    ) => {
      const label = {
        trial: "trials finished",
        fold: "folds finished",
        model: "models finished",
        replicate: "replicates finished",
      }[unit];
      return `stopped · ${label}: ${finished}${planned !== null ? `/${planned}` : ""}${stopped !== null && stopped > 0 ? ` · left out: ${stopped}` : ""}`;
    },
    stoppedPhaseLog: (bankKept: boolean): string =>
      bankKept
        ? "stopped · memory bank saved, not scored (score it later with “Test on another dataset”)"
        : "stopped during extraction · nothing was kept",
    stopTooLate: "> the stop cut nothing: the run finished normally",
    historyNotWritten: (reason: string) =>
      `> training complete, but the History entry was not written: ${reason}`,
  },
  chart: {
    epoch: (n: number) => `Epoch ${n}`,
    noValue: "—",
    best: "best",
    keyboardHint:
      "Use the left and right arrow keys to read each epoch's value; Home and End jump to the first and last; Esc clears.",
  },
  liveResults: {
    tab: "Results",
    empty: "The curves appear once the first epoch ends.",
    noEpochsPatchcore:
      "PatchCore does not train in epochs: it builds its memory bank in a single pass. The result comes at the end.",
    best: (epoch: number, metric: string, value: string) =>
      `Best epoch: ${epoch} (${metric} ${value})`,
    bestShort: (epoch: number, metric: string, value: string) =>
      `epoch ${epoch} · ${metric} ${value}`,
    bestNote: "the saved checkpoint is from this epoch",
    lossChart: "Loss",
    gradcamTitle: (epoch: number, best: boolean) =>
      `Validation Grad-CAM · epoch ${epoch}${best ? " · best so far" : ""}`,
    gradcamNote: "where the model looked to decide; the same images every time",
    gradcamClass: (name: string, n: number) => `${name} · ${n} ${n === 1 ? "image" : "images"}`,
    gradcamCaption: (actual: string, predicted: string) =>
      actual === predicted ? `${actual} ✓` : `${actual} → read as ${predicted}`,
    lrChart: "Learning rate",
    confusionTitle: (epoch: number) => `Validation confusion matrix · epoch ${epoch}`,
    confusionBestTitle: (epoch: number) =>
      `Validation confusion matrix · best epoch (${epoch})`,
    confusionLatestIsBest: (epoch: number) =>
      `Validation confusion matrix · epoch ${epoch} · the best so far`,
    f1Chart: "Validation macro F1",
    recallChart: "Validation recall per class",
    recallOmitted: (shown: number, omitted: number) =>
      `The ${shown} classes with the lowest recall now; ${omitted} ${omitted === 1 ? "other is" : "others are"} left out.`,
    confusionAxes: "rows: true class · columns: predicted class",
    topTitle: (epoch: number) => `Most frequent validation confusions · epoch ${epoch}`,
    topRow: (actual: string, predicted: string) => `${actual} read as ${predicted}`,
    unitsTitle: "Finished trainings",
    changesCol: "What changes",
    epochsCol: "Epochs",
    bestCol: "Best",
  },
  trainingStory: {
    tab: "Live code",
    logTab: "Log",
    tabsLabel: "Training sheet content",
    caption: "illustrative animation, slowed down: only the stage and the numbers are real",
    figure: (family: string) => `Illustrative drawing of a network: ${family}`,
    overfitting: (since: number) =>
      `Sign of overfitting: since epoch ${since}, the validation loss rises every epoch while the training loss falls. The model may be memorising the training set instead of learning what holds for new images.`,
    families: {
      cnn: "convolutional network (CNN)",
      transformer: "transformer: patches that attend to one another",
      encoderDecoder: "encoder–decoder, like the U-Net",
      detector: "detector: backbone, neck and heads that give boxes",
      autoencoder: "autoencoder: compresses and rebuilds",
      patchcore: "PatchCore: extractor, memory bank and scoring",
    },
    numbers: {
      epoch: "epoch",
      epochOf: (epoch: number, total: number | null) =>
        total === null ? `${epoch}` : `${epoch}/${total}`,
      trainLoss: "train loss",
      valLoss: "validation loss",
      phase: "phase",
      metrics: {
        accuracy: "accuracy",
        map50: "mAP50",
        r2: "R²",
        miou: "mIoU",
        auroc: "AUROC",
        primary: "main metric",
      },
    },
    units: {
      trial: (index: number, total: number) => `trial ${index}/${total}`,
      fold: (index: number, total: number) => `fold ${index}/${total}`,
      model: (index: number, total: number) => `model ${index}/${total}`,
      replicate: (index: number, total: number) => `replicate ${index}/${total}`,
    },
  },
  compareRuns: {
    back: "← history",
    comparing: (n: number) => `Comparing ${n} runs`,
    loading: "loading runs…",
    loadFailed: "Failed to load runs.",
    verdict: {
      same: "same data",
      different: "different data",
      unknown: "can't be verified",
    },
    metric: "Metric",
    device: "Device",
    field: "Field",
    metrics: {
      best_val_loss: "Best val loss",
      best_epoch: "Best epoch",
      total_epochs: "Epochs trained",
      test_accuracy: "Accuracy (test)",
      test_f1: "F1 (test)",
      test_precision: "Precision (test)",
      test_recall: "Recall (test)",
      test_auc_roc: "AUC-ROC (test)",
      map50_95: "mAP@50-95 (val)",
      map50: "mAP@50 (val)",
      precision: "Precision (val)",
      recall: "Recall (val)",
      test_r2: "R² (test)",
      test_rmse: "RMSE (test)",
      test_mae: "MAE (test)",
      r2: "R² (val)",
      rmse: "RMSE (val)",
      mae: "MAE (val)",
      test_miou: "mIoU (test)",
      test_dice: "Dice (test)",
      test_pixel_acc: "Pixel accuracy (test)",
      val_miou: "mIoU (val)",
      val_dice: "Dice (val)",
      val_pixel_acc: "Pixel accuracy (val)",
      miou: "mIoU (val)",
      dice: "Dice (val)",
      pixel_acc: "Pixel accuracy (val)",
      test_auroc: "AUROC (test)",
      test_image_f1: "Image F1 (test)",
      test_threshold: "Decision threshold (test)",
      // Anomaly has no validation split; see the same lines in pt.ts.
      auroc: "AUROC (best epoch)",
      image_f1: "Image F1 (best epoch)",
      threshold: "Decision threshold (best epoch)",
      best_auroc: "Best AUROC",
      mse: "MSE (val)",
      test_mse: "MSE (test)",
      best_val_miou: "Best mIoU (val)",
    },
    direction: {
      higher: "higher is better",
      lower: "lower is better",
    },
    extreme: {
      highest: "highest value",
      lowest: "lowest value",
    },
    seedNote: {
      "single-seed":
        "Each run has a single seed: the gap between them can be seed variation. To claim a difference, run replicates with several seeds.",
      "single-seed-mixed":
        "The runs that are not replicate means have a single seed: a gap involving them can be seed variation. To claim a difference, run replicates with several seeds.",
    },
    group: {
      tag: (n: number) => `mean of ${n} ${n === 1 ? "seed" : "seeds"}`,
      cellTitle: (n: number, low: string | null, high: string | null) =>
        low !== null && high !== null
          ? `mean of ${n} seeds · 95% CI: [${low}, ${high}]`
          : `mean of ${n} ${n === 1 ? "seed" : "seeds"} · no CI (a single seed)`,
      noCell:
        "A replicated comparison has no single value for this row: open the group to see each variant and the paired tests.",
    },
    mixedTasks: {
      title: "Different tasks in one comparison",
      body: "Metrics of different tasks can't be compared: a detection's mAP and a regression's R² don't measure the same thing or share a scale. Go back to the history and select runs of the same task.",
    },
    configDiffTitle: "// config diff (highlighted cells differ from the first run)",
    config: {
      architecture: "Architecture",
      numClasses: "Number of classes",
      pretrained: "Pretrained",
      task: "Task",
      learningRate: "Learning rate",
      optimizer: "Optimizer",
      batchSize: "Batch size",
      epochsMax: "Epochs (max)",
      weightDecay: "Weight decay",
      seed: "Seed",
      mixedPrecision: "Mixed precision",
      scheduler: "Scheduler",
      imageSize: "Image size",
      horizontalFlip: "Horizontal flip",
      rotation: "Rotation (°)",
      colorJitter: "Color jitter",
      preprocessing: "Preprocessing",
    },
    preprocessingTitle: "// preprocessing pipelines",
    noPreprocessing: "no preprocessing",
    curvePicker: "Curves",
    curveTitle: (label: string) => `${label} × epoch`,
    noCurves: (names: string, replicates: boolean) =>
      `No per-epoch curve, left out of the chart: ${names}.` +
      (replicates
        ? " A replicate set keeps the mean over its seeds, not each epoch's history: open one of its seeds to see the curve."
        : ""),
    curves: {
      train_loss: "Train loss",
      train_accuracy: "Train accuracy",
      val_loss: "Val loss",
      val_accuracy: "Val accuracy",
      map50_95: "Val mAP@50-95",
      map50: "Val mAP@50",
      precision: "Val precision",
      recall: "Val recall",
      box_loss: "Val box loss",
      val_box_loss: "Val box loss",
      train_box_loss: "Train box loss",
      train_cls_loss: "Train cls loss",
      train_dfl_loss: "Train DFL loss",
      val_cls_loss: "Val cls loss",
      val_dfl_loss: "Val DFL loss",
      val_r2: "Val R²",
      val_rmse: "Val RMSE",
      val_mae: "Val MAE",
      val_mse: "Val MSE",
      val_miou: "Val mIoU",
      val_dice: "Val Dice",
      val_pixel_acc: "Val pixel accuracy",
      test_auroc: "AUROC (test)",
      val_image_f1: "Image F1 (test)",
      val_threshold: "Decision threshold",
    },
  },
  // The "Starting from zero" screen (ADR-207); see the same block in pt.ts.
  learn: {
    menuTitle: "Starting from zero",
    menuSummary:
      "For someone who has never trained a model: the concepts with figures and a real run to watch.",
    inviteLink: "I have never trained a model: start from zero",
    eyebrow: "guide · starting from zero",
    title: "Training a model, from zero",
    lead: "You do not need to code or know the field to reach the end of this page. It explains what training does, what each screen asks for and what the numbers in the result mean. It takes about ten minutes to read.",
    close: "Close",
    closeTitle: "Close the guide (Esc)",
    railLabel: "Chapters",
    chapterOf: (n: number, total: number) => `${n} of ${total}`,
    termsLabel: "in one line",
    illustrative: "Illustrative figure: the numbers do not come from a run.",
    opensOutside: "opens in the browser",
    chapters: {
      idea: {
        title: "What training a model is",
        body: [
          "A computer vision model is a program that takes an image and gives back an answer: which class it is, where the objects are, how much a measurement is worth. Nobody writes the rules for that answer. The model starts with millions of adjustable numbers, the weights, and learns the rules from examples.",
          "Training repeats three steps. The model sees a few images and guesses an answer. A calculation, the loss function, measures how wrong the guess was. The error travels back through the model and corrects each weight a little. After thousands of repetitions, the answers get better.",
        ],
        figureLabel: "Drawing of a network: images go in, the answer comes out and the correction travels back",
        legend: { data: "images going forward", gradient: "correction coming back", validation: "validation" },
        caption:
          "It is the same drawing the Live code tab shows during a run. The filled dot is the images going forward, the ring is the correction coming back and the diamond is validation.",
        terms: [
          ["weight", "one of the numbers training adjusts; a model has millions."],
          ["loss", "how wrong the model was on a batch of images; training tries to lower it."],
          ["gradient", "the direction each weight should move in for the error to fall."],
        ],
      },
      data: {
        title: "The data: examples with the right answer",
        body: [
          "For classification, the dataset is a folder with one subfolder per class: the images of each class sit in the subfolder that carries its name. That is how VisionForge knows the right answer for each image.",
          "The images are divided into three parts that never mix. Training is what the model studies. Validation is a quiz at the end of each epoch, to see whether it is learning. Test is the final exam, on images it has never seen, taken only once.",
          "In the Data step you point at the folder, and VisionForge shows the splits and the classes it found. If you have no images yet, the “use the sample dataset” button creates a small set for the first run.",
        ],
        figureLabel: "Forty images divided into training, validation and test",
        parts: { train: "training", val: "validation", test: "test" },
        partNotes: {
          train: "the model studies",
          val: "quiz every epoch",
          test: "final exam",
        },
        caption: "A common division: 70% for training, 15% for validation and 15% for test.",
        screenAlt: "The Data step of classification with the sample dataset loaded",
        screenCaption: "The Data step with the sample dataset: three splits and two classes found. The screenshots are from the interface in Portuguese.",
        terms: [
          ["dataset", "the set of images, with the right answer for each one."],
          ["class", "one of the possible answers, such as “cat” or “defect”."],
          ["split", "each of the parts: training, validation and test."],
        ],
      },
      loop: {
        title: "Epochs, batches and learning rate",
        body: [
          "The model does not see every image at once. It takes one batch at a time, for example 32 images, corrects the weights and moves on to the next batch. When every training batch has gone through, one epoch is over. A run has several epochs: the model sees the same images again and gets fewer wrong each time.",
          "The learning rate is the size of each correction, and it is the number that changes the result the most. Too small, and training crawls. Too large, and the corrections overshoot and the error never settles.",
          "In the Training step these fields come first: epochs, batch size and learning rate. The others already carry values that work and stay folded under “advanced”.",
        ],
        figureLabel: "One epoch: the batches of images go through the model, one at a time",
        batch: (n: number) => `batch ${n}`,
        epochDone: "all through: 1 epoch",
        caption: "Each batch corrects the weights once. An epoch is one pass over every batch.",
        terms: [
          ["batch", "the images the model sees before each correction."],
          ["epoch", "one full pass over the training images."],
          ["learning rate", "the size of each correction to the weights."],
        ],
      },
      curves: {
        title: "Reading the curves: learning or memorizing",
        body: [
          "During a run VisionForge draws the loss of each epoch as two curves: training and validation. Both should fall. Change the learning rate in the figure and see what happens.",
          "This is what validation is for: it shows the moment when studying more stops helping. VisionForge keeps the weights of the best epoch on validation, not those of the last one.",
        ],
        figureLabel: "Training and validation loss curves per epoch",
        rateLabel: "learning rate",
        rates: { low: "low", good: "right", high: "high" },
        train: "training",
        val: "validation",
        epochAxis: "epoch",
        lossAxis: "loss",
        best: (epoch: number) => `best epoch: ${epoch}`,
        notes: {
          low: "Low rate: both curves fall, but slowly. Thirty epochs were not enough.",
          good: (epoch: number) =>
            `Right rate: the error falls fast. After epoch ${epoch} validation turns upwards while training keeps falling. The model has started to memorize the training images, which is called overfitting. The weights kept are those of epoch ${epoch}.`,
          high: "High rate: the error jumps around and never settles.",
        },
        terms: [
          ["overfitting", "the model memorizes training and gets worse on images it has not seen."],
          ["best epoch", "the one with the lowest validation loss; its weights are the ones kept."],
        ],
      },
      result: {
        title: "The result: how often the model is right",
        body: [
          "When training ends, the model is measured on the test split. Accuracy is the fraction of images it got right. The confusion matrix opens that number up: each row is the true class and each column is the class the model answered. The diagonal holds the correct answers; off it, each cell says which class was mistaken for which.",
          "One number alone can be luck. Training starts from randomly drawn weights, and the seed fixes that draw. Changing the seed changes the result a little. To find out how much, the Replicates strategy repeats the run with several seeds and gives the mean with a confidence interval.",
          "Each task has its own metric: accuracy for classification, mAP for detection, mIoU for segmentation, R² for regression and AUROC for anomaly. The idea is always the same: measure on images the model has not seen.",
        ],
        figureLabel: "Confusion matrix of three classes over 60 test images",
        trueAxis: "true class",
        predictedAxis: "predicted class",
        classes: ["A", "B", "C"],
        accuracy: (correct: number, total: number, percent: string) =>
          `${correct} correct out of ${total} images: ${percent} accuracy`,
        caption: "The diagonal holds the correct answers. Class B was mistaken for C twice and for A twice.",
        screenAlt: "The result of a run in History, with metrics and per-epoch curves",
        screenCaption: "The result of a run in History: metrics at the top and the curves per epoch.",
        terms: [
          ["accuracy", "the fraction of images the model got right."],
          ["seed", "the number that fixes the random draws of a run, so it can be repeated."],
          ["metric", "the calculation that sums up the result; each task has its own."],
        ],
      },
      watch: {
        title: "Watch a run happen",
        body: [
          "The recording shows a real run of eight epochs on the sample dataset, on the CPU, from the Review step to the result. The bar advances with each epoch, the log shows the loss falling, and at the end the result opens in History.",
          "The next step is to do your own. The First training guide follows every click on the screen itself, with the sample dataset, and takes a few minutes.",
        ],
        filmAlt: "Recording of an eight-epoch run, from the click on Train to the result",
        filmCaption: "A real run, recorded in this interface in Portuguese. The recording skips the gaps between frames.",
        start: "Do the guided first training",
      },
      stack: {
        title: "What runs underneath",
        body: [
          "VisionForge has no hidden training of its own: it organizes open libraries the whole field uses, and the Live code tab shows the code that is running. Each one is worth knowing by name.",
        ],
        items: {
          pytorch: "The neural network library every model here is trained with.",
          torchvision: "Ready-made architectures, pretrained weights and image transforms.",
          timm: "Hundreds of extra architectures, picked by name.",
          ultralytics: "YOLO and RT-DETR for object detection. Installed with VisionForge (AGPL-3.0).",
          sklearn: "The metrics of the result and the K-fold division.",
          optuna: "The guided search for hyperparameters.",
          onnx: "Runs the model exported to ONNX, outside PyTorch.",
          fastapi: "The local server this interface talks to.",
          react: "The interface you are using.",
          pydantic: "Checks the configuration before training starts.",
        },
      },
      more: {
        title: "Where to learn more",
        body: [
          "This page gives you the vocabulary. To really understand the field, these materials are free and widely used in courses.",
        ],
        resourcesTitle: "Courses and books",
        resources: {
          d2lPt: "An open book with theory and code side by side. In Portuguese; the English edition is at d2l.ai.",
          crashCourse: "Google's introductory course, with exercises.",
          threeBlue: "Videos that animate how a neural network learns.",
          fastai: "A hands-on course: you train a model in the first lesson.",
          cs231n: "Stanford's course on neural networks for computer vision.",
          pytorchTutorials: "The official PyTorch tutorials.",
          deepLearningBook: "The field's textbook, with the mathematics behind it.",
        },
        docsTitle: "The VisionForge documentation",
        docs: {
          firstTraining: "First training, step by step (in Portuguese)",
          strategies: "When to use K-fold, search, replicates and comparison (in Portuguese)",
          afterTraining: "What to do with the result (in Portuguese)",
          datasets: "Exploring, auditing and resplitting a dataset (in Portuguese)",
          features: "Everything VisionForge does (in Portuguese)",
          allGuides: "All guides",
        },
        footnote: "The links open in the browser and need an internet connection.",
      },
    },
  },
  guidedTour: {
    dialogLabel: "VisionForge guide",
    closeLabel: "Close the guide",
    eyebrow: "First time here",
    inviteTitle: "Want a guide?",
    inviteBody:
      "There are two. The interface tour makes seven quick stops at the main spots: where to pick a task, how to point to your dataset, what's already set up for you and where your results are saved. The first training takes you through a real run on a sample dataset that VisionForge creates, and waits for you to do each step. You can leave at any time — both stay in the header's “guide” menu.",
    inviteBodyTourOnly:
      "The interface tour makes quick stops at the main spots: where to pick a task, how to point to your dataset, what's already set up for you and where your results are saved. You can leave at any time — it stays in the header's “guide” menu.",
    notNow: "Not now",
    next: "Next →",
    finish: "Done",
    // Under a step that waits for the researcher: what is still missing, and then that it is done.
    gateDone: "Done — you can continue.",
  },
  tour: {
    tabs: {
      title: "Pick a task",
      body: "Each tab is a complete task: classification, detection, regression, segmentation or anomaly detection. Switching tabs swaps the whole form, the metrics and the accent color — nothing carries over between tasks by accident.",
    },
    dataset: {
      title: "Point to your dataset",
      body: "Pick the root folder and VisionForge finds the train, validation and test subfolders by their usual names. If yours are named differently, the selectors next to it let you map them without renaming anything on disk.",
    },
    parameters: {
      title: "The parameters that matter come first",
      body: "Each panel shows the essentials first — epochs, batch size, learning rate — and tucks the rest under “Advanced”. The defaults were tuned for each task, so starting without changing anything is a perfectly good choice. The “i” next to each label explains what the field does.",
    },
    device: {
      title: "GPU or CPU",
      body: "VisionForge detects your hardware and uses the GPU when one is available. You can force the CPU here: it's slower, but it runs anywhere, and it helps tell whether an error comes from the code or from the GPU.",
    },
    train: {
      title: "Train",
      body: "This button runs whatever is selected — a single run, a grid search, cross-validation or replicates. While it runs, a live view shows the progress and each epoch's metrics; you can minimize it and come back to it later. It also has a Stop button: the run finishes the epoch in progress, starts nothing new and keeps what it has done so far — an interrupted fold, model, replicate or trial stays out of the mean and the ranking.",
    },
    history: {
      title: "Everything is saved",
      body: "Every run saves its configuration, per-epoch metrics, plots and weights to disk. From the history you can reopen a run, compare runs side by side, resume an interrupted run and test the model on new images.",
    },
    datasets: {
      title: "Your datasets",
      body: "Here you download a dataset (torchvision, Roboflow, Kaggle or Hugging Face) to your datasets folder and point any task at it. Once the folder is set, the task's panel shows the class distribution — worth a look before your first run: most odd results trace back to an imbalanced dataset.",
    },
  },
  // The guide menu and the guides' own texts (lib/guides/, ADR-115). The tour's
  // stops are `tour`; "First training" is `guides.firstTraining`.
  guides: {
    menuLabel: "Guides",
    tour: {
      title: "Interface tour",
      summary: "Seven stops through the main parts of the screen.",
    },
    firstTraining: {
      title: "First training",
      summary:
        "A real run, step by step, on a sample dataset of the task on the active tab.",
      action: "Create sample dataset",
      created: (path: string) => `Done, created at ${path}.`,
      existed: (path: string) =>
        `That folder already existed, so I will use it: ${path}.`,
      failed: (message: string) => `Could not create the dataset: ${message}`,
      datasetWaiting: "Fill in the dataset field to continue.",
      trainWaiting: "Click Train to continue.",
      resultWaiting: "Waiting for the training to finish…",
      history: {
        title: "Everything was saved",
        body: "The run is already in the History, under outputs/models/<name>/<date> (in your profile's folder, if you use one). The run.json holds the configuration and the metrics of every epoch; to see the effect of chance, pick Replicates as the strategy: the same configuration trains under several seeds and the report gives each metric's mean ± 95% CI.",
      },
      // Each task's script (ADR-117): what the data is, the parameters that
      // matter, what to watch while it trains and the result metric.
      tasks: {
        classification: {
          sample: {
            title: "Create a sample dataset",
            body: "You do not need images of your own for a first run: the button below creates a synthetic two-class dataset. It comes split into train, validation and test because each part has a job: the model learns on train, validation shows during training whether it is generalising, and test is used only at the end, on images the model has never seen.",
          },
          dataset: {
            title: "Point at the dataset",
            body: "The dataset field now points at the sample folder, and VisionForge has already found the train, val and test subfolders and the two classes (class_a and class_b), setting the model up for them. With a dataset of your own, this is where you pick the folder.",
          },
          parameters: {
            title: "The few parameters that matter",
            body: "Set epochs to 3: an epoch is one full pass over the training images, and three are enough for this dataset. Batch size (images per step) and learning rate (the size of each step) can stay as they are, and so can the rest. The first time, the model downloads the pretrained ResNet-18 weights (about 45 MB), which are cached afterwards.",
          },
          train: {
            title: "Train",
            body: "Click Train. If the machine has no GPU, pick CPU in the selector beside it: with this dataset the run takes a few seconds.",
          },
          watching: {
            title: "What is happening now",
            body: "The training sheet shows the current epoch and, after each one, the training loss and the validation loss. Loss is the model's error, and both should fall. The training one is measured during the epoch, while the model is still changing; the validation one at its end, on images the model did not learn from. The “Live code” tab, open next to the log, shows the step training is in and the real code of that step, with the live numbers.",
          },
          result: {
            title: "The result",
            body: "When it finishes, open “View results” and compare the two losses: if the training loss keeps falling while the validation loss stalls or rises, the model is memorising the training set (overfitting). Accuracy near 100% here is on purpose, because this data is easy: it teaches the mechanics, not what to expect with real images.",
          },
          others: {
            title: "What about the other tasks?",
            body: "Detection: YOLO-format boxes, measured by mAP.\nSegmentation: per-pixel masks, measured by mIoU.\nRegression: a CSV with the value to predict, measured by R² and RMSE.\nAnomaly: only normal images in training, measured by AUROC.\nSynthetic data is easy on purpose: to know what to expect, download a real dataset from the download card in Datasets. To do the same on another task, open this guide with its tab active.",
          },
        },
        detection: {
          sample: {
            title: "Create a sample dataset",
            body: "Detection needs images and boxes. The button below creates eight synthetic 128 px images, each with a bright square in the middle, and a .txt file with the same name holding the box in YOLO format: class, centre x, centre y, width and height, all between 0 and 1. The images/ and labels/ folders have train and val; mAP is measured on validation.",
          },
          dataset: {
            title: "Point at the dataset",
            body: "The field now points at the sample folder, and VisionForge set the image size to 128 px and the number of classes to 1, the object class that the folder's classes.txt declares. The highlighted card counts images and boxes per split: four and four, one box per image. There is no test folder, and that is fine.",
          },
          parameters: {
            title: "The few parameters that matter",
            body: "Here, leave everything as it is. With few epochs YOLO barely leaves its warm-up and mAP stays near zero: the default 100 are what it needs, and on this dataset they take about a minute on CPU. The model is the pretrained YOLO11n, and the first time Ultralytics downloads its weights (about 5 MB).",
          },
          train: {
            title: "Train",
            body: "Click Train. If the machine has no GPU, pick CPU in the selector beside it: with this dataset the 100 epochs take about a minute.",
          },
          watching: {
            title: "What is happening now",
            body: "The training sheet shows the current epoch and, after each one, the validation mAP, precision, recall and losses. The box loss measures where the model puts the box; the class loss (cls), whether it gets right what is in it. In the first epochs mAP stays near zero and only rises after the warm-up: that is expected. The “Live code” tab, open next to the log, shows the step training is in and the real code of that step, with the live numbers.",
          },
          result: {
            title: "The result",
            body: "When it finishes, open “View results”. mAP50-95 is the average precision of the detections over IoU thresholds (the overlap between the predicted and the true box) from 0.5 to 0.95. Near 1 here is on purpose, because the square is easy: it teaches the mechanics, not what to expect with real photos, where much lower values are normal.",
          },
          others: {
            title: "And with your own data?",
            body: "With a dataset of your own, the folder needs images/ and labels/ with train and val (or a data.yaml, like the ones Roboflow exports) and a classes.txt with the names. Synthetic data is easy on purpose: to know what to expect, download a real dataset from the download card in Datasets. To do the same on another task, open this guide with its tab active.",
          },
        },
        regression: {
          sample: {
            title: "Create a sample dataset",
            body: "Regression predicts a number from the image. The button below creates plain-colour synthetic images and one CSV manifest per split (train.csv, val.csv and test.csv) with two columns: image, the file name, and target, the value to predict, which here grows with the image's red. There are 12 training rows, 6 validation and 4 test.",
          },
          dataset: {
            title: "Point at the dataset",
            body: "The field now points at the sample folder, and VisionForge set the image size to 64 px. The CSV and column names (image and target) are already the form's defaults. The highlighted card checks the manifests: the rows of each split, whether the columns exist and whether the images are in the images/ folder.",
          },
          parameters: {
            title: "The few parameters that matter",
            body: "Set epochs to 30 and batch size to 4. With 12 training images, the default batch of 32 is a single step per epoch, and 30 epochs would be 30 steps, too few to learn from; with 4 there are 90. The loss (MSE) is the usual one for regression. The first time, the model downloads the pretrained ResNet-18 weights (about 45 MB), which are cached afterwards.",
          },
          train: {
            title: "Train",
            body: "Click Train. If the machine has no GPU, pick CPU in the selector beside it: with this dataset the run takes about a minute.",
          },
          watching: {
            title: "What is happening now",
            body: "The training sheet shows the current epoch and, after each one, the training loss and the validation metrics: RMSE and MAE, the typical error in the target's unit (lower is better), and R², which is 1 for a perfect model and 0 for one that always predicts the mean. R² swings from one epoch to the next and the result keeps the best of them; in the first ones it can be negative, because the model is still worse than the mean. The “Live code” tab, open next to the log, shows the step training is in and the real code of that step, with the live numbers.",
          },
          result: {
            title: "The result",
            body: "When it finishes, open “View results”. Look at the validation R² and RMSE (6 images): an R² near 0.9 is a good fit, and this data is easy on purpose. The test R² rests on only 4 images and swings a lot from one run to the next: a low value there is largely small-sample noise, not necessarily a fault in the model.",
          },
          others: {
            title: "And with your own data?",
            body: "With your own data you need a folder with the images and one CSV per split, with the file-name column and one or more target columns (the names are in the Dataset card). Synthetic data is easy on purpose: to know what to expect, download a real dataset from the download card in Datasets. To do the same on another task, open this guide with its tab active.",
          },
        },
        segmentation: {
          sample: {
            title: "Create a sample dataset",
            body: "Segmentation classifies every pixel. The button below creates image and mask pairs: each split folder has images/ and masks/, with files of the same name. A mask is a grey-scale image whose pixels hold the class number: 0 is the background, and 1 and 2 are the two classes of a coloured rectangle. There are 6 training pairs, 3 validation and 2 test.",
          },
          dataset: {
            title: "Point at the dataset",
            body: "The field now points at the sample folder, and VisionForge set the image size to 64 px and the model's number of classes to 3: the values 0, 1 and 2 that the highlighted card found in the masks. That number has to cover every value in the masks, or the run stops. The card also checks that each image has its mask.",
          },
          parameters: {
            title: "The few parameters that matter",
            body: "Set epochs to 8 and batch size to 2: with 6 training images, the default batch of 8 is a single step per epoch, and a few epochs are not enough. The loss is cross-entropy, the usual one for segmentation, and the U-Net is trained from scratch, with no weights to download.",
          },
          train: {
            title: "Train",
            body: "Click Train. If the machine has no GPU, pick CPU in the selector beside it: with this dataset the run takes about a minute.",
          },
          watching: {
            title: "What is happening now",
            body: "The training sheet shows the current epoch and, after each one, the loss and the validation metrics: mIoU (the average overlap between the predicted and the true mask, per class), Dice (similar, more generous) and pixel accuracy. Since the background fills almost everything, pixel accuracy is the most optimistic of the three: trust mIoU. The “Live code” tab, open next to the log, shows the step training is in and the real code of that step, with the live numbers.",
          },
          result: {
            title: "The result",
            body: "When it finishes, open “View results”: the validation and test mIoU and Dice. Near 1 here is on purpose, because the rectangles are easy: the result teaches the mechanics, not what to expect with real images, where much lower values are normal.",
          },
          others: {
            title: "And with your own data?",
            body: "With your own data, each split needs images/ and masks/ with files of the same name, and the mask holds the class number at every pixel (a value such as 255 can mark pixels to ignore). Synthetic data is easy on purpose: to know what to expect, download a real dataset from the download card in Datasets. To do the same on another task, open this guide with its tab active.",
          },
        },
        anomaly: {
          sample: {
            title: "Create a sample dataset",
            body: "Anomaly detection learns from normal images only. The button below creates 8 synthetic plain-texture images in train/good and, in test/, 4 normal ones (good) and 4 with a defect (defect), a white square the normal ones never have. The model never sees a defect during training: it is only tested on them.",
          },
          dataset: {
            title: "Point at the dataset",
            body: "The field now points at the sample folder, and VisionForge set the image size to 64 px. The folder names (train, test and good) are already the defaults. The highlighted card counts the normal training images and the test ones, telling the normal apart from the defective.",
          },
          parameters: {
            title: "The few parameters that matter",
            body: "Set epochs to 3. The method is the autoencoder: it learns to rebuild normal images, and an image with a defect is rebuilt badly, which gives it away. PatchCore, the other option, does not train in epochs: it stores features of the normal images and compares each new image with them. The rest can stay as it is.",
          },
          train: {
            title: "Train",
            body: "Click Train. If the machine has no GPU, pick CPU in the selector beside it: with this dataset the run takes about a minute.",
          },
          watching: {
            title: "What is happening now",
            body: "The training sheet shows the current epoch and, after each one, the reconstruction loss (the error when rebuilding a normal image, which should fall) and, measured on the test images, the AUROC and the image F1. PatchCore has no epochs: the sheet shows phases (extracting features, building the memory bank and scoring), each with its own progress. The “Live code” tab, open next to the log, shows the step training is in and the real code of that step, with the live numbers.",
          },
          result: {
            title: "The result",
            body: "When it finishes, open “View results”. AUROC measures whether the model scores defective images higher than normal ones: 1 is perfect, 0.5 is luck. The image F1 also depends on the threshold, the score cut-off, computed on the training normals: it can be below 1 even with an AUROC of 1. Here the defects are easy on purpose.",
          },
          others: {
            title: "And with your own data?",
            body: "With your own data, the folder needs train/good, with normal images only, and test/ with a good subfolder and one per defect type (the names are in the Dataset card). Synthetic data is easy on purpose: to know what to expect, download a real dataset from the download card in Datasets. To do the same on another task, open this guide with its tab active.",
          },
        },
      },
    },
  },
};
