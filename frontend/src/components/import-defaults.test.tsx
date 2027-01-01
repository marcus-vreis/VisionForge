import { readFileSync } from "node:fs";
import { useEffect, useState } from "react";
import { afterEach, describe, expect, it } from "vitest";
import { mount, propsOf, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import type { CustomTaskDefinition } from "../lib/custom-tasks";
import type { PendingImport } from "../lib/history-rerun";
import { fillDefaults } from "../lib/schema-defaults";
import { parseYamlToConfig } from "../lib/yaml-config";
import type { JsonSchema } from "../types/schema";
import { taskDefinitions } from "../types/tasks";
import { CustomTaskSteps } from "./CustomTaskPanel";
import { ParamPanel } from "./ParamPanel";

type Form = Record<string, unknown>;

// The same defaults as src/visionforge/utils/config.py.
const schema: JsonSchema = {
  type: "object",
  properties: {
    name: { type: "string", default: "experiment_001" },
    model: { $ref: "#/$defs/Model" },
    training: { $ref: "#/$defs/Training" },
    data: { $ref: "#/$defs/Data" },
    cross_validation: { anyOf: [{ $ref: "#/$defs/Cv" }, { type: "null" }], default: null },
  },
  required: ["data"],
  $defs: {
    Model: { type: "object", properties: { pretrained: { type: "boolean", default: true } } },
    Training: {
      type: "object",
      properties: {
        epochs: { type: "integer", minimum: 1, default: 20 },
        deterministic: { type: "boolean", default: true },
      },
    },
    Data: {
      type: "object",
      properties: { base_dir: { type: "string" }, transforms: { $ref: "#/$defs/Transforms" } },
      required: ["base_dir"],
    },
    Transforms: { type: "object", properties: { augment: { type: "boolean", default: true } } },
    Cv: {
      type: "object",
      properties: { n_folds: { type: "integer", default: 5 }, shuffle: { type: "boolean", default: true } },
    },
  },
};
const minimal = "name: x\ndata:\n  base_dir: d\n";
const labels = pt.paramPanel.fieldLabels;

let page: Screen | undefined;
let form: Form;
afterEach(async () => {
  await page?.unmount();
  page = undefined;
});

/** Imports `yaml` as the file button of the Revisão step does. */
async function importYaml(yaml: string) {
  function Panel() {
    const [data, setData] = useState<Form>({});
    useEffect(() => { form = data; }, [data]);
    return (
      <ParamPanel task={taskDefinitions(pt)[0]} schema={schema} formData={data} setFormData={setData}
        validationErrors={[]} pendingImport={sent} />
    );
  }
  const sent: PendingImport = {
    id: 1, config: parseYamlToConfig(yaml), source: "x.yaml", mode: "load", seeds: [],
  };
  page = await mount(<Panel />);
  return page;
}

describe("a YAML that leaves fields out", () => {
  it("shows the epochs that will train, and passing by the field keeps them", async () => {
    await importYaml(minimal);
    const epochs = page!.field(labels.epochs);
    expect(epochs.value || String(propsOf(epochs).defaultValue)).toBe("20");
    await page!.blur(epochs, String(propsOf(epochs).defaultValue));
    expect(form.training).toMatchObject({ epochs: 20 });
  });

  it("takes the schema default for every field configs/baseline.yaml omits", async () => {
    await importYaml(readFileSync("../configs/baseline.yaml", "utf8"));
    expect(form).toMatchObject({
      training: { epochs: 100, deterministic: true },
      data: { transforms: { augment: true, horizontal_flip: true } },
    });
    expect(page!.field("augment").getAttribute("aria-checked")).toBe("true");
  });

  it("does the same for a researcher's task", async () => {
    const task: CustomTaskDefinition = {
      key: "t", label: "T", short: "t", description: "", accent: "#fff", custom: true,
      metrics: { acc: "higher" }, primaryMetric: "acc",
    };
    const sent: PendingImport = {
      id: 1, config: { data: { base_dir: "d" } }, source: "x.yaml", mode: "load", seeds: [],
    };
    function Panel() {
      const [data, setData] = useState<Form>({ name: "meu nome" });
      useEffect(() => { form = data; }, [data]);
      return (
        <CustomTaskSteps task={task} schema={schema} formData={data} setFormData={setData}
          validationErrors={[]} onSweep={() => {}} onReplicates={() => {}} pendingImport={sent} />
      );
    }
    page = await mount(<Panel />);
    expect(form).toMatchObject({ training: { epochs: 20 }, data: { base_dir: "d" } });
  });
});

describe("fillDefaults", () => {
  const fill = (data: Form) => fillDefaults(data, schema, schema.$defs);

  it("never touches what the file wrote, nor keys the schema does not know", () => {
    const data = { training: { epochs: 3, deterministic: false }, data: { base_dir: "d" }, extra: 1 };
    expect(fill(data)).toMatchObject(data);
  });

  it("leaves a required field out, so the server names it", () => {
    expect(fill({}).data).toEqual({ transforms: { augment: true } });
  });

  it("leaves out what only the server can fill", () => {
    const a: JsonSchema = { type: "object", properties: { k: { type: "integer", default: 1 } } };
    const b: JsonSchema = { ...a, required: ["q"] };
    const factory: JsonSchema = {
      type: "object",
      properties: {
        mean: { type: "array", items: { type: "number" } },
        seed: { type: "integer" },
        axes: { type: "object", additionalProperties: true },
        block: b,
        either: { anyOf: [a, b] },
      },
    };
    expect(fillDefaults({}, factory)).toEqual({});
    expect(fillDefaults({ either: { q: 2 } }, factory)).toEqual({ either: { q: 2 } });
  });

  it("completes an optional block the file opened, and keeps null as null", () => {
    expect(fill({ cross_validation: { n_folds: 3 } }).cross_validation).toEqual({ n_folds: 3, shuffle: true });
    expect(fill({ cross_validation: null }).cross_validation).toBeNull();
    expect(fill({}).cross_validation).toBeNull();
  });
});
