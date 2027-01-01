import { useEffect, useState } from "react";
import { afterEach, describe, expect, it } from "vitest";
import { mount, press, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { taskDefinitions } from "../types/tasks";
import type { JsonSchema } from "../types/schema";
import { ParamPanel } from "./ParamPanel";
import { SchemaForm } from "./SchemaForm";

type Form = Record<string, unknown>;

const schema: JsonSchema = {
  type: "object",
  properties: {
    block: { type: "string" },
    training: { $ref: "#/$defs/Training" },
    data: { $ref: "#/$defs/Data" },
  },
  $defs: {
    Training: {
      type: "object",
      properties: { learning_rate: { type: "number", exclusiveMinimum: 0, default: 0.001 } },
    },
    Data: {
      type: "object",
      properties: { base_dir: { type: "string" }, transforms: { $ref: "#/$defs/Transforms" } },
    },
    Transforms: {
      type: "object",
      properties: { normalize_mean: { type: "array", items: { type: "number" } } },
    },
  },
};

let page: Screen;
let form: Form;
afterEach(() => page.unmount());

function Panel({ start }: { start: Form }) {
  const [data, setData] = useState(start);
  useEffect(() => { form = data; }, [data]);
  return (
    <ParamPanel task={taskDefinitions(pt)[0]} schema={schema} formData={data}
      setFormData={setData} validationErrors={[]} />
  );
}

/** The values a list or an axis holds are typed one key at a time and kept on leaving the field. */
describe("fields whose text is read as numbers or a list", () => {
  it("grid search: 0.01 as the second learning rate", async () => {
    page = await mount(<Panel start={{
      block: "grid_search",
      training: { learning_rate: 0.001 },
      grid_search: { hyperparameters: { "training.learning_rate": [0.001, 0.0005] } },
    }} />);
    const field = page.all("input").find((n) => n.value === "0.0005")!;
    await page.fill(field, "");
    await page.type(() => field, "0.01");
    await page.blur(field);
    expect(form.grid_search).toEqual({ hyperparameters: { "training.learning_rate": [0.001, 0.01] } });
  });

  it("grid search: the decimal comma", async () => {
    page = await mount(<Panel start={{
      block: "grid_search",
      training: { learning_rate: 0.001 },
      grid_search: { hyperparameters: { "training.learning_rate": [0.001, 0.0005] } },
    }} />);
    const field = page.all("input").find((n) => n.value === "0.0005")!;
    await page.fill(field, "");
    await page.type(() => field, "0,5");
    await page.blur(field);
    expect(form.grid_search).toEqual({ hyperparameters: { "training.learning_rate": [0.001, 0.5] } });
    expect(page.text()).not.toContain(pt.gridAxis.invalidValue);
  });

  it("random search: the options of a choice", async () => {
    page = await mount(<Panel start={{
      block: "random_search",
      random_search: { n_trials: 5, seed: 1, search_space: { "model.name": { type: "choice", options: [] } } },
    }} />);
    const options = () => page.all("input").find(
      (n) => n.getAttribute("placeholder") === pt.paramPanel.randomSearch.choicesPlaceholder)!;
    await page.type(options, "resnet18, resnet50");
    await page.blur(options());
    expect(form.random_search).toMatchObject({
      search_space: { "model.name": { options: ["resnet18", "resnet50"] } },
    });
  });

  it("normalize_mean: three means, kept with Enter", async () => {
    page = await mount(<Panel start={{
      block: "classification",
      data: { transforms: { normalize_mean: [0.485, 0.456, 0.406] } },
    }} />);
    const mean = () => page.field(pt.paramPanel.fieldLabels.normalize_mean);
    await page.fill(mean(), "");
    await page.type(mean, "0.5, 0.5, 0.25");
    expect(mean().value).toBe("0.5, 0.5, 0.25");
    mean().focus();
    await press("Enter");
    expect(form.data).toEqual({ transforms: { normalize_mean: [0.5, 0.5, 0.25] } });
  });

  it("a list of numbers of a researcher's task", async () => {
    const custom: JsonSchema = {
      type: "object",
      properties: { scales: { type: "array", items: { type: "number" }, title: "Escalas" } },
    };
    function Custom() {
      const [data, setData] = useState<Form>({ scales: [] });
      useEffect(() => { form = data; }, [data]);
      return <SchemaForm schema={custom} value={data} onChange={setData} validationErrors={[]} />;
    }
    page = await mount(<Custom />);
    const scales = () => page.field("Escalas");
    await page.type(scales, "0.5, 1.5");
    await page.blur(scales());
    expect(form).toEqual({ scales: [0.5, 1.5] });
  });

  it("leaving a field that was not edited changes nothing", async () => {
    const start = { block: "classification", data: { transforms: { normalize_mean: [0.485, 0.456, 0.406] } } };
    page = await mount(<Panel start={start} />);
    const before = form;
    await page.blur(page.field(pt.paramPanel.fieldLabels.normalize_mean));
    expect(form).toBe(before);
  });
});
