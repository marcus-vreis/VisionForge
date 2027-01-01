/** A regression or segmentation YAML that names another model: what the Model
 *  step and the review say trains, and how the screen takes it back (ADR-208). */
import { useEffect, useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { json, mount, type FakeNode, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import {
  buildRegressionPayload,
  makeDefaultRegressionForm,
  regressionFormFromPayload,
  type RegressionForm,
} from "../lib/regression-models";
import {
  buildSegmentationPayload,
  makeDefaultSegmentationForm,
  segmentationFormFromPayload,
  type SegmentationForm,
} from "../lib/segmentation-models";
import { RegressionPanel } from "./RegressionPanel";
import { SegmentationPanel } from "./SegmentationPanel";

type Config = Record<string, unknown>;

/** The `model` section the form would train. */
let trained: () => Config;
let page: Screen;
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

function Regression({ start }: { start: RegressionForm }) {
  const [form, setForm] = useState(start);
  useEffect(() => { trained = () => buildRegressionPayload(form).model as Config; }, [form]);
  return <RegressionPanel formData={form} setFormData={setForm} accent="#fff" validationErrors={[]} />;
}

function Segmentation({ start }: { start: SegmentationForm }) {
  const [form, setForm] = useState(start);
  useEffect(() => { trained = () => buildSegmentationPayload(form).model as Config; }, [form]);
  return <SegmentationPanel formData={form} setFormData={setForm} accent="#fff" validationErrors={[]} />;
}

const panels = {
  regression: (model: Config) => (
    <Regression start={regressionFormFromPayload({ ...buildRegressionPayload(makeDefaultRegressionForm()), model })} />
  ),
  segmentation: (model: Config) => (
    <Segmentation start={segmentationFormFromPayload({ ...buildSegmentationPayload(makeDefaultSegmentationForm()), model })} />
  ),
};

async function open(task: keyof typeof panels, model: Config) {
  vi.stubGlobal("fetch", async () => json({}, 503));
  page = await mount(panels[task](model));
}

const step = (id: string): FakeNode =>
  page.all("section").find((n) => n.getAttribute("data-step") === id)!;
const notes = () => page.all().filter((n) => n.hasAttribute("data-other-model"));
const words = pt.paramPanel.otherModel;

describe.each([
  ["regression", "timm_model", { name: "resnet18", num_targets: 1, pretrained: true }],
  ["regression", "custom_model", { name: "resnet18", num_targets: 1, pretrained: true }],
  ["segmentation", "custom_model", { name: "unet", num_classes: 2, pretrained: true }],
] as const)("an imported %s config with %s", (task, source, model) => {
  it("names the model that trains in the Model step and in the review", async () => {
    await open(task, { ...model, [source]: "my_net" });
    expect(trained()).toMatchObject({ [source]: "my_net" });
    expect(notes().map((n) => n.getAttribute("data-other-model"))).toEqual([source]);
    expect(step("model").contains(notes()[0])).toBe(true);
    expect(notes()[0].textContent).toContain("my_net");
    expect(step("review").textContent).toContain(`${words.label[source]}`);
    expect(step("review").textContent).toContain("my_net");
    expect(step("review").textContent).not.toContain(model.name);
  });

  it("trains the model on screen once the button clears the field", async () => {
    await open(task, { ...model, [source]: "my_net" });
    await page.click(page.button(words.useBuiltin));
    expect(trained()[source]).toBeNull();
    expect(trained().name).toBe(model.name);
    expect(notes()).toEqual([]);
    expect(step("review").textContent).not.toContain("my_net");
    expect(step("review").textContent).toContain(model.name);
  });

  it("offers the pretrained weights only when the model takes them", async () => {
    await open(task, { ...model, [source]: "my_net" });
    const shown = step("model").textContent.includes(pt.taskPanel.pretrained);
    expect(shown).toBe(source === "timm_model");
  });
});

describe("a config that names no other model", () => {
  it.each(["regression", "segmentation"] as const)("shows no note: %s", async (task) => {
    const name = task === "regression" ? "resnet18" : "unet";
    await open(task, { name, pretrained: true, custom_model: null, weights_path: null });
    expect(notes()).toEqual([]);
    expect(step("review").textContent).toContain(name);
  });

  it("does not take a timm name for segmentation, which has no such field", async () => {
    await open("segmentation", { name: "unet", timm_model: "convnext_tiny" });
    expect(notes()).toEqual([]);
    expect(step("review").textContent).toContain("unet");
  });
});
