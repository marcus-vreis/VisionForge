import { useEffect, useState } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { json, mount, settle, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import type { JsonSchema } from "../types/schema";
import { taskDefinitions } from "../types/tasks";
import { ParamPanel } from "./ParamPanel";

type Form = Record<string, unknown>;

const schema: JsonSchema = {
  type: "object",
  properties: {
    block: { type: "string" },
    model: { $ref: "#/$defs/Model" },
    training: { $ref: "#/$defs/Training" },
  },
  $defs: {
    Model: { type: "object", properties: { name: { type: "string" } } },
    Training: {
      type: "object",
      properties: {
        learning_rate: { type: "number", exclusiveMinimum: 0, default: 0.001 },
        optimizer: { type: "string", enum: ["adam", "adamw", "sgd"], default: "adam" },
      },
    },
  },
};

let page: Screen;
let form: Form;
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

/** The grid section after the advice (adamw, 0.0001) is applied over `grid`. */
async function applyAdvice(grid: Form) {
  vi.stubGlobal("fetch", async (url: string) =>
    url.includes("defaults")
      ? json({ architecture: "swin_t", family: "swin", optimizer: "adamw", learning_rate: 0.0001, note: "" })
      : json({}, 503));
  function Panel() {
    const [data, setData] = useState<Form>({
      block: "grid_search",
      model: { name: "swin_t" },
      training: { learning_rate: 0.001, optimizer: "adam" },
      grid_search: grid,
    });
    useEffect(() => { form = data; }, [data]);
    return (
      <ParamPanel task={taskDefinitions(pt)[0]} schema={schema} formData={data} setFormData={setData}
        validationErrors={[]} />
    );
  }
  page = await mount(<Panel />);
  await settle();
  await page.click(page.button(pt.modelAdvice.apply("adamw", 0.0001)));
  expect(form.training).toEqual({ learning_rate: 0.0001, optimizer: "adamw" });
  return form.grid_search as Form;
}

it("the advice also changes the first value of the axes it touches", async () => {
  const grid = await applyAdvice({
    hyperparameters: {
      "training.learning_rate": [0.001, 0.0005],
      "training.optimizer": ["adam", "sgd"],
      "training.epochs": [1, 2],
    },
  });
  expect(grid.hyperparameters).toEqual({
    "training.learning_rate": [0.0001, 0.0005],
    "training.optimizer": ["adamw", "sgd"],
    "training.epochs": [1, 2],
  });
});

it("creates no axis, and leaves the factors of a multiplier alone", async () => {
  const grid = {
    lr_mode: "suggested_multiplier",
    hyperparameters: { "model.name": ["swin_t", "vit_b_16"], "training.learning_rate": [0.3, 1, 3] },
  };
  expect(await applyAdvice(grid)).toEqual(grid);
});
