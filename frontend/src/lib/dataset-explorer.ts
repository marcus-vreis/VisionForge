/** Pure helpers of the dataset explorer (ADR-165): request shaping, paging,
 *  distribution bars and scan progress. Kept out of the component so they are
 *  unit-testable without a DOM. */

export type ExplorerTask = "classification" | "detection";
export type SplitName = "train" | "val" | "test";
export const SPLITS: SplitName[] = ["train", "val", "test"];

export interface ExplorerForm {
  task: ExplorerTask;
  base_dir: string;
  train_dir: string;
  val_dir: string;
  test_dir: string;
}

export function makeDefaultExplorerForm(): ExplorerForm {
  return {
    task: "classification",
    base_dir: "",
    train_dir: "train",
    val_dir: "val",
    test_dir: "test",
  };
}

/** The body every explorer call shares. The split folders only matter for an
 *  ImageFolder, so a detection request leaves them out. */
export function explorerBody(form: ExplorerForm): Record<string, string> {
  const body: Record<string, string> = {
    base_dir: form.base_dir.trim(),
    task: form.task,
  };
  if (form.task === "classification") {
    body.train_dir = form.train_dir || "train";
    body.val_dir = form.val_dir || "val";
    body.test_dir = form.test_dir || "test";
  }
  return body;
}

export const GALLERY_PAGE_SIZE = 48;

export interface Paging {
  page: number; // 0-based
  pages: number;
  from: number; // 1-based first item shown, 0 when empty
  to: number;
}

export function pagingOf(total: number, pageSize: number, offset: number): Paging {
  if (total <= 0) return { page: 0, pages: 0, from: 0, to: 0 };
  const page = Math.floor(offset / pageSize);
  return {
    page,
    pages: Math.ceil(total / pageSize),
    from: offset + 1,
    to: Math.min(total, offset + pageSize),
  };
}

/** Offset of the page `delta` away, clamped to the existing pages. */
export function stepOffset(
  total: number,
  pageSize: number,
  offset: number,
  delta: number,
): number {
  const last = Math.max(0, Math.ceil(total / pageSize) - 1);
  const page = Math.min(last, Math.max(0, Math.floor(offset / pageSize) + delta));
  return page * pageSize;
}

export interface SplitSummary {
  present: boolean;
  images: number;
  per_class: Record<string, number>;
  boxes: Record<string, number>;
  unlabeled: number;
  /** Detection: images below the split's folder, which the counts leave out
   *  (ADR-165). Absent from older servers, as `left_out` and `warnings` are. */
  in_subfolders?: number;
}

/** The images the training reads and the explorer does not count (ADR-165). */
export interface ExplorerLeftOut {
  count: number;
  by_reason: Record<string, number>;
  /** The first ones only. */
  listed: { path: string; split: SplitName; reason: string }[];
}

export interface ExplorerSummary {
  base_dir: string;
  task: ExplorerTask;
  class_names: string[];
  total_images: number;
  splits: Record<SplitName, SplitSummary>;
  /** Whether the splits share the class mix (ADR-232); absent from older servers. */
  balance?: SplitBalance;
  left_out?: ExplorerLeftOut;
  /** `message` is the server's, in the language of the page. */
  warnings?: { code: string; message: string }[];
}

export type BalanceVerdict = "stratified" | "close" | "uneven" | "missing_class" | "one_split";

export interface ClassBalance {
  name: string;
  counts: Partial<Record<SplitName, number>>;
  /** Percent of the split's labels, 0-100. */
  shares: Partial<Record<SplitName, number>>;
  /** Largest minus smallest share, in percentage points. */
  gap_pp: number;
  missing_in: SplitName[];
}

export interface SplitBalance {
  splits: SplitName[];
  /** Largest gap first. */
  classes: ClassBalance[];
  max_gap_pp: number;
  cramers_v: number | null;
  imbalance: Partial<Record<SplitName, number | null>>;
  verdict: BalanceVerdict;
  thresholds_pp: [number, number];
}

export interface Bar {
  label: string;
  value: number;
  /** 0-100, relative to the largest bar of the same chart. */
  pct: number;
}

/** Bars for a count map, largest first, widths relative to the largest. */
export function barsOf(counts: Record<string, number>): Bar[] {
  const entries = Object.entries(counts).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
  );
  const max = entries.reduce((m, [, v]) => Math.max(m, v), 0);
  return entries.map(([label, value]) => ({
    label,
    value,
    pct: max > 0 ? (value / max) * 100 : 0,
  }));
}

/** Class x split table rows: one row per class, one count per split. */
export function classSplitRows(
  summary: ExplorerSummary,
  source: "per_class" | "boxes",
): { name: string; counts: Record<SplitName, number>; total: number }[] {
  return summary.class_names.map((name) => {
    const counts = { train: 0, val: 0, test: 0 } as Record<SplitName, number>;
    for (const s of SPLITS) counts[s] = summary.splits[s][source][name] ?? 0;
    return { name, counts, total: counts.train + counts.val + counts.test };
  });
}

export interface ScanFile {
  split: string;
  path: string;
}

export interface DuplicateGroup {
  hash: string;
  splits: string[];
  classes: string[];
  files: ScanFile[];
  label_conflict: boolean;
}

export interface Bin {
  lo: number;
  hi: number | null;
  count: number;
}

export interface SizeReport {
  count: number;
  width?: { min: number; max: number; mean: number; median: number };
  height?: { min: number; max: number; mean: number; median: number };
  distinct_sizes?: number;
  top_sizes?: { width: number; height: number; count: number }[];
  side_bins?: Bin[];
  aspect_bins?: Bin[];
}

export interface ScanReport {
  total_images: number;
  scanned: number;
  limit: number;
  sampled: boolean;
  sample_step: number;
  cancelled: boolean;
  complete: boolean;
  corrupted_count: number;
  corrupted: { split: string; path: string; reason: string }[];
  duplicate_group_count: number;
  duplicate_file_count: number;
  duplicate_groups: DuplicateGroup[];
  leakage_group_count: number;
  leakage_groups: DuplicateGroup[];
  /** The optional second pass (ADR-231); absent from scans kept before it. */
  near_checked?: boolean;
  near_max_distance?: number;
  near_group_count?: number;
  near_groups?: NearGroup[];
  sizes: SizeReport;
  /** Detection only (ADR-233); null for classification, absent from older scans. */
  boxes?: BoxReport | null;
  /** Brightness, contrast and sharpness (ADR-238); absent from older scans. */
  quality?: QualityReport;
}

export type QualityMetric = "brightness" | "contrast" | "sharpness";
export type QualityKind = "dark" | "bright" | "flat" | "blurry";

export interface QualityMetricReport {
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  /** Tukey's fences, in the metric's own units. */
  fences: [number, number];
  median_by_split: Record<string, number>;
}

export interface QualityOutlier {
  split: string;
  path: string;
  value: number;
}

/** Brightness, contrast and sharpness of the scanned images (ADR-238). */
export interface QualityReport {
  count: number;
  tukey_k?: number;
  measure_side?: number;
  metrics?: Record<QualityMetric, QualityMetricReport>;
  outlier_count?: Record<QualityKind, number>;
  outliers?: Record<QualityKind, QualityOutlier[]>;
}

export type BoxSize = "small" | "medium" | "large";
export type BoxProblem = "malformed" | "class_out_of_range" | "zero_area" | "outside_image";

/** What the boxes of the scanned images look like (ADR-233). */
export interface BoxReport {
  images: number;
  boxes: number;
  mean_per_image: number;
  max_per_image: number;
  per_image_bins: Bin[];
  no_label_file: number;
  empty_label: number;
  /** COCO's area limits in px², small below the first, large above the second. */
  size_thresholds: [number, number];
  sizes: Record<BoxSize, number>;
  class_sizes: ({ name: string } & Record<BoxSize, number>)[];
  /** Boxes of images that did not open: counted, but with no pixel size. */
  unsized: number;
  aspect_bins: Bin[];
  /** Box centers on a 10x10 grid, row by row from the top. */
  heatmap: number[][];
  pairs: { a: string; b: string; images: number }[];
  invalid_count: number;
  invalid: Partial<Record<BoxProblem, number>>;
  invalid_examples: { split: string; path: string; line: number; reason: BoxProblem }[];
}

/** Visually near images in more than one split, not byte copies (ADR-228). */
export interface NearGroup {
  splits: string[];
  paths: string[];
}

/** The last finished scan of a dataset, kept by the server (ADR-231). */
export interface SavedScan {
  report: ScanReport | null;
  saved_at: string | null;
  /** The dataset changed since: what the report found may be gone. */
  stale: boolean;
}

export type ScanState = "running" | "done" | "cancelled" | "failed";

export interface ScanJob {
  job_id: string;
  state: ScanState;
  done: number;
  total: number;
  result: ScanReport | null;
  error: string | null;
}

export function isScanFinished(state: ScanState): boolean {
  return state !== "running";
}

/** Whole-number percentage of a scan, 0 until the total is known. */
export function scanPercent(done: number, total: number): number {
  if (total <= 0) return 0;
  return Math.min(100, Math.floor((done / total) * 100));
}

export type ProblemKind = "corrupted" | "duplicates" | "leakage" | "near";

/** How many findings of each kind, in the order the list shows them. */
export function problemCounts(report: ScanReport): Record<ProblemKind, number> {
  return {
    corrupted: report.corrupted_count,
    duplicates: report.duplicate_group_count,
    leakage: report.leakage_group_count,
    near: report.near_group_count ?? 0,
  };
}

export function hasProblems(report: ScanReport): boolean {
  const c = problemCounts(report);
  return c.corrupted + c.duplicates + c.leakage + c.near > 0;
}

/** "64-128", "2048+" for a half-open bin. */
export function binLabel(bin: Bin, digits = 0): string {
  const fmt = (v: number) => (digits > 0 ? v.toFixed(digits) : String(v));
  return bin.hi === null ? `${fmt(bin.lo)}+` : `${fmt(bin.lo)}-${fmt(bin.hi)}`;
}

export function binBars(bins: Bin[], digits = 0): Bar[] {
  const max = bins.reduce((m, b) => Math.max(m, b.count), 0);
  return bins.map((b) => ({
    label: binLabel(b, digits),
    value: b.count,
    pct: max > 0 ? (b.count / max) * 100 : 0,
  }));
}

/** URL of a server-resized thumbnail. `root` and `path` are encoded, so a
 *  folder with `&` or `#` in its name still reaches the server intact. */
export function thumbUrl(
  root: string,
  path: string,
  size: number,
  labelPath: string | null,
): string {
  const q = new URLSearchParams({ root, path, size: String(size) });
  if (labelPath) q.set("label_path", labelPath);
  return `/api/explorer/thumb?${q.toString()}`;
}
