/** Editing the parameter names of the random search. */
import { useEffect, useState } from "react";
import { afterEach, describe, expect, it } from "vitest";

import { mount, press, type FakeNode, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import type { JsonSchema } from "../types/schema";
import { taskDefinitions } from "../types/tasks";
import { ParamPanel } from "./ParamPanel";

type Form = Record<string, unknown>;
type Space = Record<string, unknown>;

const schema: JsonSchema = { type: "object", properties: { block: { type: "string" } } };
const words = pt.paramPanel.randomSearch;
const uniform = (low: number, high: number) => ({ type: "uniform", low, high });

let page: Screen;
let form: Form;
let load: (next: Form) => void;
afterEach(() => page.unmount());

const start = (search_space: Space): Form => ({
  block: "random_search", random_search: { n_trials: 5, seed: 1, search_space },
});
async function open(search_space: Space) {
  function Panel() {
    const [data, setData] = useState(start(search_space));
    useEffect(() => { form = data; load = setData; }, [data]);
    return (
      <ParamPanel task={taskDefinitions(pt)[0]} schema={schema} formData={data}
        setFormData={setData} validationErrors={[]} />
    );
  }
  page = await mount(<Panel />);
}
const inputs = (placeholder: string) =>
  page.all("input").filter((n) => n.getAttribute("placeholder") === placeholder);
const names = () => inputs(words.keyPlaceholder);
const space = () => (form.random_search as { search_space: Space }).search_space;
const rename = async (field: FakeNode, text: string) => {
  await page.fill(field, "");
  await page.type(() => field, text);
  field.focus();
  await press("Enter");
};

describe("renaming a parameter of the random search", () => {
  it("keeps the row, so the field typed into and the next one stay on the page", async () => {
    await open({ param_1: uniform(0, 1) });
    const [name] = names();
    const [low] = inputs(words.low);
    await rename(name, "training.dropout");
    expect(name.isConnected).toBe(true);
    expect(low.isConnected).toBe(true);
    expect(space()).toEqual({ "training.dropout": uniform(0, 1) });
  });

  it("keeps each row through the keys typed", async () => {
    await open({ param_1: uniform(0, 1) });
    const [name] = names();
    await page.type(() => name, "23");
    expect(name.isConnected).toBe(true);
    expect(name.value).toBe("param_123");
  });

  it("takes a name that starts with the name of another row", async () => {
    await open({ "training.lr": uniform(0, 1), param_2: uniform(2, 3) });
    await rename(names()[1], "training.lr_min");
    expect(Object.entries(space())).toEqual([
      ["training.lr", uniform(0, 1)], ["training.lr_min", uniform(2, 3)],
    ]);
  });

  it("does not let one row take the name of another, nor lose either", async () => {
    await open({ a: uniform(0, 1), b: uniform(2, 3) });
    await rename(names()[1], "a");
    expect(space()).toEqual({ a: uniform(0, 1), b: uniform(2, 3) });
    expect(names().map((n) => n.value)).toEqual(["a", "b"]);
  });

  it("tells a new row from a renamed one that had its name", async () => {
    await open({ param_1: uniform(0, 1), param_2: uniform(2, 3) });
    const [, second] = names();
    await rename(second, "x");
    await page.click(page.all("button").filter((b) => b.getAttribute("title") === words.removeRow)[0]);
    await page.click(page.button(words.add));
    expect(Object.keys(space())).toEqual(["x", "param_2"]);
    expect(names().map((n) => n.value)).toEqual(["x", "param_2"]);
    expect(names()[0]).toBe(second);
  });

  it("shows the parameters of another config loaded over it", async () => {
    await open({ a: uniform(0, 1) });
    await rename(names()[0], "b");
    const { act } = await import("react");
    await act(async () => load(start({ a: uniform(4, 5), b: uniform(6, 7) })));
    expect(names().map((n) => n.value)).toEqual(["a", "b"]);
  });
});
