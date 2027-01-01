/** The photos whose boxes may be in the wrong frame, in the preview of the COCO import. */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import type { CocoImportSource } from "../lib/dataset-coco";
import { SourceCard } from "./CocoImportPanel";

const source: CocoImportSource = {
  name: "instances_train.json", detected_split: "train", images_dir: "images", images_listed: 4, images_kept: 4,
  annotations: 4, boxes: 4, categories: 1, skipped_by_reason: {}, adjusted_by_reason: {}, listed: [],
};

function card(lang: "pt" | "en", over: Partial<CocoImportSource>) {
  const t = lang === "pt" ? pt : en;
  return renderToStaticMarkup(
    <LanguageContext.Provider value={{ lang, t, locale: lang, setLang: () => {} }}>
      <SourceCard source={{ ...source, ...over }} choice="train" onChoice={() => {}} />
    </LanguageContext.Provider>,
  );
}

describe("photos stored on their side", () => {
  it.each(["pt", "en"] as const)("are counted and explained, apart from what was changed (%s)", (lang) => {
    const t = (lang === "pt" ? pt : en).datasetCoco;
    const html = card(lang, {
      adjusted_by_reason: { ambiguous_orientation: 2, orientation_mismatch: 1 },
      listed: [{ json: source.name, item: "phone.jpg", reason: "orientation_mismatch" }],
    });
    expect(html).toContain(t.orientationTitle);
    expect(html).toContain(t.orientationHelp);
    expect(html).toContain(t.reasonCount(t.importReasons.ambiguous_orientation, 2));
    expect(html).toContain(t.reasonCount(t.importReasons.orientation_mismatch, 1));
    expect(html).toContain(`phone.jpg — ${t.importReasons.orientation_mismatch}`);
    expect(html).not.toMatch(/ambiguous_orientation|orientation_mismatch/);
    // Nothing of these photos was changed.
    expect(html).not.toContain(t.adjustedTitle);
  });

  it.each<[string, Record<string, number>]>([
    ["absent", { clipped_box: 1 }],
    ["zero", { clipped_box: 1, ambiguous_orientation: 0, orientation_mismatch: 0 }],
  ])("are not mentioned when the counts are %s", (_, adjusted_by_reason) => {
    const t = pt.datasetCoco;
    const html = card("pt", { adjusted_by_reason });
    expect(html).toContain(t.adjustedTitle);
    expect(html).toContain(t.reasonCount(t.importReasons.clipped_box, 1));
    expect(html).not.toContain(t.orientationTitle);
    expect(html).not.toContain(t.orientationHelp);
  });
});
