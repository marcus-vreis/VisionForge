/** A 422 that names no field, in the review of each panel: the message alone. */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { LanguageContext } from "../i18n/context";
import { pt } from "../i18n/pt";
import { makeDefaultAnomalyForm } from "../lib/anomaly-models";
import { makeDefaultDetectionForm } from "../lib/detection-models";
import { makeDefaultRegressionForm } from "../lib/regression-models";
import { makeDefaultSegmentationForm } from "../lib/segmentation-models";
import { AnomalyPanel } from "./AnomalyPanel";
import { DetectionPanel } from "./DetectionPanel";
import { RegressionPanel } from "./RegressionPanel";
import { SegmentationPanel } from "./SegmentationPanel";

const lang = { lang: "pt" as const, t: pt, locale: "pt-BR", setLang: () => {} };
const shared = {
  setFormData: () => {}, accent: "#abc",
  validationErrors: [{ field: [], message: "escolha um modelo" }],
};

describe("an error of the whole config", () => {
  it.each([
    ["regression", <RegressionPanel formData={makeDefaultRegressionForm()} {...shared} />],
    ["segmentation", <SegmentationPanel formData={makeDefaultSegmentationForm()} {...shared} />],
    ["detection", <DetectionPanel formData={makeDefaultDetectionForm()} {...shared} />],
    ["anomaly", <AnomalyPanel formData={makeDefaultAnomalyForm()} {...shared} />],
  ])("has no separator in front of it: %s", (_, panel) => {
    const html = renderToStaticMarkup(
      <LanguageContext.Provider value={lang}>{panel}</LanguageContext.Provider>,
    );
    expect(html).toContain("escolha um modelo");
    expect(html).not.toContain(": escolha um modelo");
  });
});
