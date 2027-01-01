/** Why the merge and the COCO export leave an image out, in words. */
import { afterEach, describe, expect, it, vi } from "vitest";

import { json, mount, until, type Screen } from "../test/dom";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { CocoExportPanel } from "./CocoExportPanel";
import { MergePanel } from "./MergePanel";

const form = {
  task: "detection" as const, base_dir: "C:/d", train_dir: "train", val_dir: "val", test_dir: "test",
};
const present = { train: true, val: false, test: false };
const none = { train: 0, val: 0, test: 0 };
const started = { job_id: "p1", kind: "preview", state: "running", done: 0, total: 1, result: null, error: null };

const merge = {
  suggested_name: "d-uniao", task: "detection", a_dir: "C:/d", b_dir: "C:/s",
  classes: { a: [{ name: "cat", images: 1 }], b: [] }, present: { a: present, b: present },
  found: { a: 4, b: 0 }, repeated_within: { a: 0, b: 0 }, similar_names: [],
};
const split = { present: true, images: 1, from_a: 1, from_b: 0 };
const mergePlan = {
  classes: [{ name: "cat", images: { ...none, train: 1, total: 1 }, boxes: 1 }], background: none,
  splits: { train: split, val: { ...split, present: false }, test: { ...split, present: false } },
  only_in: { a: [], b: [] }, images_total: 1, dropped_count: 3,
  dropped_by_reason: { bad_label: 1, in_subfolder: 1, from_the_future: 1 },
  dropped: [
    { side: "a", path: "images/train/bad.jpg", reason: "bad_label" },
    { side: "a", path: "images/train/cam1/x.jpg", reason: "in_subfolder" },
    { side: "a", path: "images/train/new.jpg", reason: "from_the_future" },
  ],
  duplicates_dropped: 0, duplicates_cross_split: 0, duplicates: [],
};
const cocoExport = {
  suggested_name: "d-coco", base_dir: "C:/d", classes: ["cat"], categories: 1, present, images: 1, boxes: 1,
  per_split: { train: { images: 1, boxes: 1 }, val: { images: 0, boxes: 0 }, test: { images: 0, boxes: 0 } },
  excluded: 2, excluded_by_reason: { in_subfolder: 1, from_the_future: 1 },
  excluded_listed: [
    { path: "images/train/cam1/x.jpg", split: "train", reason: "in_subfolder" },
    { path: "images/train/new.jpg", split: "train", reason: "from_the_future" },
  ],
};

let page: Screen;
function serve(preview: object, plan: object) {
  vi.stubGlobal("fetch", async (url: string) => {
    if (url.endsWith("/plan")) return json(plan);
    return json(url.endsWith("/preview") ? started : { ...started, state: "done", done: 1, result: preview });
  });
}
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

describe("images left out", () => {
  it("the merge words an unreadable label and an image in a subfolder", async () => {
    serve(merge, mergePlan);
    page = await mount(<MergePanel form={form} onOpenResult={() => {}} />);
    await page.fill(page.field(pt.datasetMerge.sourceDir), "C:/s");
    await page.click(page.button(pt.datasetMerge.analyze));
    await until(() => page.text().includes(pt.datasetMerge.droppedTitle(3)));
    const { reasons, reasonCount, droppedItem, sideA } = pt.datasetMerge;
    for (const [code, path] of [["bad_label", "images/train/bad.jpg"], ["in_subfolder", "images/train/cam1/x.jpg"]]) {
      expect(page.text()).not.toContain(code);
      expect(page.text()).toContain(reasonCount(reasons[code], 1));
      expect(page.text()).toContain(droppedItem(sideA, path, reasons[code]));
      expect(en.datasetMerge.reasons[code]).toBeTruthy();
    }
    // A reason this page does not know yet keeps its code.
    expect(page.text()).toContain(reasonCount("from_the_future", 1));
  });

  it("the COCO export words an image in a subfolder", async () => {
    serve(cocoExport, {});
    page = await mount(<CocoExportPanel form={form} />);
    await page.click(page.button(pt.datasetCoco.analyze));
    await until(() => page.text().includes(pt.datasetCoco.excludedTitle(2)));
    const { exportReasons, reasonCount } = pt.datasetCoco;
    expect(page.text()).not.toContain("in_subfolder");
    expect(page.text()).toContain(reasonCount(exportReasons.in_subfolder, 1));
    expect(en.datasetCoco.exportReasons.in_subfolder).toBeTruthy();
    expect(page.text()).toContain(`images/train/cam1/x.jpg — ${exportReasons.in_subfolder}`);
    expect(page.text()).toContain(reasonCount("from_the_future", 1));
  });
});
