/** The preprocessing filters of the detection panel over a data.yaml, which the
 *  server refuses (ADR-084): disabled with the reason, kept, and not sent. */
import { act, useState } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, type Screen } from "../test/dom";
import { useExperiment } from "../hooks/useExperiment";
import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import {
  buildDetectionPayload,
  makeDefaultDetectionForm,
  type DetectionBackend,
  type DetectionDataSource,
  type DetectionForm,
} from "../lib/detection-models";
import { DetectionPanel } from "./DetectionPanel";

function formWith(
  source: DetectionDataSource,
  filters = 1,
  backend: DetectionBackend = "ultralytics",
): DetectionForm {
  const form = makeDefaultDetectionForm();
  form.model.backend = backend;
  if (backend === "torchvision") form.model.name = "ssd300_vgg16";
  form.data = {
    ...form.data, source, base_dir: "C:/ds", data_yaml: "C:/ds/data.yaml",
    preprocessing: Array.from({ length: filters }, () => ({ kind: "gaussian_blur", params: { radius: 2 } })),
  };
  return form;
}

/** The image step, as static markup. */
function imageStep(form: DetectionForm, t = pt): string {
  const lang = { lang: t === pt ? ("pt" as const) : ("en" as const), t, locale: "pt-BR", setLang: () => {} };
  const html = renderToStaticMarkup(
    <LanguageContext.Provider value={lang}>
      <DetectionPanel formData={form} setFormData={() => {}} accent="#abc" validationErrors={[]} />
    </LanguageContext.Provider>,
  );
  return /<section data-step="image"[^>]*>([\s\S]*?)<\/section>/.exec(html)![1];
}
/** A text as the markup writes it: quotes and the like come out escaped. */
const inMarkup = (text: string) => renderToStaticMarkup(<>{text}</>);
const note = (html: string) => /<p role="note" data-filters-blocked=""[^>]*>([^<]*)<\/p>/.exec(html)?.[1];
/** What the disabled fieldset holds; undefined when nothing is disabled by one. */
const disabledPart = (html: string) => /<fieldset disabled=""[^>]*>([\s\S]*?)<\/fieldset>/.exec(html)?.[1];

describe("the filters section of the detection panel", () => {
  it.each(["ultralytics", "torchvision"] as const)("is open over a folder: %s", (backend) => {
    const html = imageStep(formWith("folder", 1, backend));
    expect(note(html)).toBeUndefined();
    expect(disabledPart(html)).toBeUndefined();
    expect(html).toContain(pt.preprocessing.active(1));
    expect(html).toContain(pt.detectionPanel.dataset.preprocessingNote);
  });

  it.each([["pt", pt], ["en", en]] as const)("asks for the first filter over a folder without any: %s", (_, t) => {
    expect(imageStep(formWith("folder", 0), t)).toContain(inMarkup(t.preprocessing.empty));
  });

  it.each([
    ["ultralytics", pt], ["ultralytics", en], ["torchvision", pt], ["torchvision", en],
  ] as const)("stays on screen over a data.yaml, disabled, and says why: %s", (backend, t) => {
    const html = imageStep(formWith("yaml", 0, backend), t);
    expect(note(html)).toBe(t.detectionPanel.dataset.filtersNeedFolder);
    expect(disabledPart(html)).toContain(t.preprocessing.kicker);
    expect(disabledPart(html)).toContain(t.preprocessing.addFilter);
    // The empty state asks for a click the section does not take.
    expect(html).not.toContain(inMarkup(t.preprocessing.empty));
  });

  it.each([[1, pt], [2, pt], [1, en], [2, en]] as const)(
    "says that the %i filters chosen before do not apply, and does not call them active",
    (filters, t) => {
      const html = imageStep(formWith("yaml", filters), t);
      expect(note(html)).toBe(`${t.detectionPanel.dataset.filtersNeedFolder} ${t.preprocessing.kept(filters)}`);
      expect(disabledPart(html)).toContain("Gaussian blur");
      expect(html).not.toContain(t.preprocessing.active(filters));
      expect(html).not.toContain(t.detectionPanel.dataset.preprocessingNote);
    },
  );
});

describe("the same panel in use", () => {
  /** `DetectionConfig`'s answer, from `config.detection_filters_need_base_dir`. */
  const refusal =
    "Na detecção, os filtros de pré-processamento (data.preprocessing) são aplicados a uma cópia da pasta " +
    "do dataset (data.base_dir, layout YOLO) e não alcançam as imagens de um data.yaml. Tire 'data.data_yaml' " +
    "da config e aponte 'data.base_dir' para a pasta do dataset, ou remova os filtros.";
  let page: Screen;
  let form: DetectionForm;
  let submit: ReturnType<typeof useExperiment>["submit"];

  function Panel({ start }: { start: DetectionForm }) {
    const [data, setData] = useState(start);
    const experiment = useExperiment();
    form = data;
    submit = experiment.submit;
    return (
      <DetectionPanel formData={data} setFormData={setData} accent="#abc" validationErrors={experiment.validationErrors} />
    );
  }

  beforeEach(() => {
    vi.stubGlobal("fetch", async (url: string) =>
      url === "/api/detection/run"
        ? json({ detail: [{ type: "value_error", loc: ["body"], msg: `Value error, ${refusal}` }] }, 422)
        : json({}),
    );
  });
  afterEach(async () => {
    await page.unmount();
    vi.unstubAllGlobals();
  });

  it("brings the filters back when the source is a folder again", async () => {
    page = await mount(<Panel start={formWith("folder")} />);
    const chosen = form.data.preprocessing;
    const sent = buildDetectionPayload(form);

    await page.click(page.button(pt.detectionPanel.dataset.yamlOption));
    expect(page.text()).toContain(pt.preprocessing.kept(1));
    expect(buildDetectionPayload(form).data).toMatchObject({ preprocessing: { steps: [] } });

    await page.click(page.button(pt.detectionPanel.dataset.folderOption));
    expect(page.text()).not.toContain(pt.preprocessing.kept(1));
    expect(page.text()).toContain(pt.preprocessing.active(1));
    expect(form.data.preprocessing).toEqual(chosen);
    expect(buildDetectionPayload(form)).toEqual(sent);
  });

  it("shows the server's whole message when a config gets there with both", async () => {
    page = await mount(<Panel start={formWith("yaml")} />);
    expect(page.text()).not.toContain(refusal);
    await act(async () => submit({}, { detection: true }));
    expect(page.text()).toContain(refusal);
    expect(page.text()).not.toContain("Value error");
  });
});
