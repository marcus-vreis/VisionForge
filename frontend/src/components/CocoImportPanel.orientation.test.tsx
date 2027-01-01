/** The photos whose boxes may be in the wrong frame, in the preview of the COCO import. */
import { afterEach, describe, expect, it, vi } from "vitest";

import { json, mount, until, type Screen } from "../test/dom";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { CocoImportPanel } from "./CocoImportPanel";

const t = pt.datasetCoco;
const started = { job_id: "p1", kind: "preview", state: "running", done: 0, total: 1, result: null, error: null };
const source = {
  name: "instances_train.json", detected_split: "train", images_dir: "images", images_listed: 4, images_kept: 4,
  annotations: 4, boxes: 4, categories: 1, skipped_by_reason: {},
};

let page: Screen;
async function preview(adjusted_by_reason: Record<string, number>, listed: object[] = []) {
  const result = {
    suggested_name: "d-yolo", base_dir: "C:/s", ignored: [], sources: [{ ...source, adjusted_by_reason, listed }],
  };
  vi.stubGlobal("fetch", async (url: string) => {
    if (url.endsWith("/plan")) return new Promise(() => {});
    return json(url.endsWith("/preview") ? started : { ...started, state: "done", done: 1, result });
  });
  page = await mount(<CocoImportPanel onOpenResult={() => {}} />);
  await page.fill(page.field(t.folder), "C:/s");
  await page.click(page.button(t.analyze));
  await until(() => page.text().includes(t.jsonFile(source.name)));
}
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

describe("photos stored on their side", () => {
  it("are counted and explained, apart from what was changed", async () => {
    await preview({ ambiguous_orientation: 2, orientation_mismatch: 1 }, [
      { json: source.name, item: "phone.jpg", reason: "orientation_mismatch" },
    ]);
    expect(page.text()).toContain(t.orientationTitle);
    expect(page.text()).toContain(t.orientationHelp);
    expect(page.text()).toContain(t.reasonCount(t.importReasons.ambiguous_orientation, 2));
    expect(page.text()).toContain(t.reasonCount(t.importReasons.orientation_mismatch, 1));
    expect(page.text()).toContain(`phone.jpg — ${t.importReasons.orientation_mismatch}`);
    expect(page.text()).not.toMatch(/ambiguous_orientation|orientation_mismatch/);
    // Nothing of these photos was changed.
    expect(page.text()).not.toContain(t.adjustedTitle);
    for (const code of ["ambiguous_orientation", "orientation_mismatch"]) {
      expect(en.datasetCoco.importReasons[code]).toBeTruthy();
    }
  });

  it.each([{ clipped_box: 1 }, { clipped_box: 1, ambiguous_orientation: 0, orientation_mismatch: 0 }])(
    "are not mentioned when there is none: %o",
    async (counts) => {
      await preview(counts);
      expect(page.text()).toContain(t.adjustedTitle);
      expect(page.text()).toContain(t.reasonCount(t.importReasons.clipped_box, 1));
      expect(page.text()).not.toContain(t.orientationTitle);
      expect(page.text()).not.toContain(t.orientationHelp);
    },
  );
});
