/** The Laboratory tools that write a new dataset, when what was analyzed is no
 *  longer what the form says. */
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, propsOf, wait, type FakeNode, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { CocoImportPanel } from "./CocoImportPanel";
import { IncorporatePanel } from "./IncorporatePanel";
import { MergePanel } from "./MergePanel";
import { ResplitPanel } from "./ResplitPanel";

const form = {
  task: "classification" as const, base_dir: "C:/d", train_dir: "train", val_dir: "val", test_dir: "test",
};
const present = { train: true, val: true, test: false };
const n = { train: 8, val: 2, test: 0 };

const resplit = {
  suggested_name: "d-resplit", task: "classification", base_dir: "C:/d", classes: ["a"], present,
  images: 10, per_split: n, group_csv: null, group_count: null, ungrouped: 10, unknown_entries: 0,
};
const perClass = { train: { a: 8 }, val: { a: 2 }, test: { a: 0 } };
const resplitPlan = {
  seed: 0, ratios: { train: 0.8, val: 0.2, test: 0 }, achieved: {}, locked_splits: [], by_group: false,
  before: perClass, after: perClass, before_totals: n, after_totals: n, kept: 10, moved: 2,
  dropped_count: 0, dropped_by_reason: {}, dropped: [], duplicate_sets: 0, duplicate_extras: 0,
  duplicate_sets_split_before: 0, warnings: [],
};
const incorporate = {
  suggested_name: "d-novo", task: "classification", base_dir: "C:/d", source_dir: "C:/s",
  base_classes: ["a"], base_counts: n, present, source_images: 1, new_classes: [],
};
const merge = {
  suggested_name: "d-uniao", task: "classification", a_dir: "C:/d", b_dir: "C:/s",
  classes: { a: [], b: [] }, present: { a: present, b: present }, found: { a: 1, b: 1 },
  repeated_within: { a: 0, b: 0 }, similar_names: [],
};
const coco = { suggested_name: "d-yolo", base_dir: "C:/s", sources: [], ignored: [] };

type Tool = {
  panel: ReactNode;
  words: { analyze: string; apply: string };
  source: string;
  result: object;
};
const noop = () => {};
const tools: [string, Tool][] = [
  ["Refazer divisão", {
    panel: <ResplitPanel form={form} onOpenResult={noop} />,
    words: pt.datasetResplit, source: pt.datasetResplit.groupFile, result: resplit,
  }],
  ["Incorporar", {
    panel: <IncorporatePanel form={form} onOpenResult={noop} />,
    words: pt.datasetIncorporate, source: pt.datasetIncorporate.sourceDir, result: incorporate,
  }],
  ["Unir", {
    panel: <MergePanel form={form} onOpenResult={noop} />,
    words: pt.datasetMerge, source: pt.datasetMerge.sourceDir, result: merge,
  }],
  ["COCO", {
    panel: <CocoImportPanel onOpenResult={noop} />,
    words: { analyze: pt.datasetCoco.analyze, apply: pt.datasetCoco.applyImport },
    source: pt.datasetCoco.folder, result: coco,
  }],
];

let page: Screen;
let job: object;
let plan: () => Response | Promise<Response>;
let applied: string[];

beforeEach(() => {
  applied = [];
  plan = () => new Promise(() => {});
  vi.stubGlobal("fetch", async (url: string) => {
    if (url.endsWith("/apply")) applied.push(url);
    if (url.endsWith("/plan")) return plan();
    const start = { job_id: "p1", kind: "preview", state: "running", done: 0, total: 1, result: null, error: null };
    return json(url.endsWith("/preview") ? start : { ...start, ...job });
  });
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

const has = (label: string) => page.all("button").some((b) => b.textContent === label);
const off = (node: FakeNode) => Boolean(propsOf(node).disabled);

describe.each(tools)("%s", (_, { panel, words, source, result }) => {
  async function analyze() {
    page = await mount(panel);
    await page.fill(page.field(source), "C:/s");
    await page.click(page.button(words.analyze));
  }

  it("asks for a new analysis when the source changes after one", async () => {
    job = { state: "done", done: 1, result };
    await analyze();
    await wait(600);
    expect(has(words.apply)).toBe(true);
    await page.fill(page.field(source), "C:/outra");
    expect(has(words.apply)).toBe(false);
    expect(off(page.button(words.analyze))).toBe(false);
  });

  it("does not take another source while one is being read", async () => {
    job = {};
    await analyze();
    expect(off(page.field(source))).toBe(true);
    await wait(600);
    expect(off(page.field(source))).toBe(true);
  });
});

it("never writes the split planned for the previous group file", async () => {
  job = { state: "done", done: 1, result: resplit };
  plan = () => json(resplitPlan);
  page = await mount(tools[0][1].panel);
  await page.click(page.button(pt.datasetResplit.analyze));
  await wait(600);
  await wait(300);
  expect(off(page.button(pt.datasetResplit.apply))).toBe(false);
  await page.fill(page.field(pt.datasetResplit.groupFile), "C:/d/pacientes.csv");
  if (has(pt.datasetResplit.apply)) await page.click(page.button(pt.datasetResplit.apply));
  expect(applied).toEqual([]);
});
