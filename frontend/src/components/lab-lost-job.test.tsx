/** The Laboratory's background jobs when a poll fails, once or for good. */
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, propsOf, wait, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import type { ExplorerSummary, SplitSummary } from "../lib/dataset-explorer";
import { ClassSimilarity } from "./ClassSimilarity";
import { CocoImportPanel } from "./CocoImportPanel";
import { DatasetOverview } from "./DatasetOverview";

const form = {
  task: "classification" as const, base_dir: "C:/d", train_dir: "train", val_dir: "val", test_dir: "test",
};
const split = (images: number): SplitSummary =>
  ({ present: images > 0, images, per_class: { a: images }, boxes: {}, unlabeled: 0 });
const summary: ExplorerSummary = {
  base_dir: "C:/d", task: "classification", class_names: ["a"], total_images: 1,
  splits: { train: split(1), val: split(0), test: split(0) },
};
const running = { job_id: "j1", kind: "preview", state: "running", done: 0, total: 1, result: null, error: null };
const coco = { suggested_name: "d-yolo", base_dir: "C:/s", sources: [], ignored: [] };

/** Each tool, the button that starts its job and the words of a failure. */
const tools: [string, { panel: ReactNode; start: string; failed: (why: string) => string; result: object | null }][] = [
  ["COCO import", {
    panel: <CocoImportPanel onOpenResult={() => {}} />,
    start: pt.datasetCoco.analyze, failed: pt.datasetCoco.failed, result: coco,
  }],
  ["integrity scan", {
    panel: <DatasetOverview form={form} summary={summary} />,
    start: pt.datasetExplorer.scanStart, failed: pt.datasetExplorer.scanFailed, result: null,
  }],
  ["class similarity", {
    panel: <ClassSimilarity form={form} />,
    start: pt.classSimilarity.start, failed: pt.analysisJob.failed, result: null,
  }],
];

let page: Screen;
/** What each poll of the job answers, in order; the last one repeats. */
let polls: (() => Response | Promise<Response>)[];
let asked: number;

beforeEach(() => {
  asked = 0;
  vi.stubGlobal("fetch", async (url: string) => {
    if (/\/(preview|scan|classes)$/.test(url)) return json(running);
    if (url.endsWith("/j1")) {
      const answer = polls[Math.min(asked, polls.length - 1)];
      asked += 1;
      return answer();
    }
    return json({}, 503);
  });
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

describe.each(tools)("%s", (_, { panel, start, failed, result }) => {
  async function run() {
    page = await mount(panel);
    const folder = page.all("label").find((l) => l.textContent.startsWith(pt.datasetCoco.folder));
    if (folder) await page.fill(page.field(pt.datasetCoco.folder), "C:/s");
    await page.click(page.button(start));
  }

  it("ends when the server no longer knows the job, and can start again", async () => {
    const why = "Análise não encontrada";
    polls = [() => json({ detail: why }, 404)];
    await run();
    await wait(700);
    expect(page.text()).toContain(failed(why));
    expect(propsOf(page.button(start)).disabled).toBeFalsy();
    await wait(1300);
    expect(asked).toBe(1);
  });

  it("drops the message of a poll that failed once the next one answers", async () => {
    polls = [
      () => Promise.reject(new TypeError("Failed to fetch")),
      () => json({ ...running, state: "done", done: 1, result }),
    ];
    await run();
    await wait(700);
    expect(page.text()).toContain(failed(pt.errors.cannotConnect));
    await wait(700);
    expect(page.text()).not.toContain(failed(pt.errors.cannotConnect));
  });
});
