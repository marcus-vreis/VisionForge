import { afterEach, expect, it } from "vitest";
import { useState } from "react";
import { mount, type Screen } from "../../test/dom";
import { NumberField } from "./NumberField";

let page: Screen;
let sent: number;
afterEach(() => page.unmount());

function Form({ start, min }: { start: number; min?: number }) {
  const [value, setValue] = useState(start);
  return <NumberField label="x" value={value} min={min} onChange={(v) => { sent = v; setValue(v); }} />;
}

/** What the form holds after `text` is typed over `start` and the field is left. */
async function leave(text: string, start = 0.01, min?: number) {
  sent = start;
  page = await mount(<Form start={start} min={min} />);
  await page.blur(page.field("x"), text);
  return { sent, shown: page.field("x").value };
}

it.each([
  ["0.0005", 0.0005],
  ["0,0005", 0.0005],
  ["2,5", 2.5],
  ["1e-3", 0.001],
  ["-3", -3],
])("reads %s", async (text, number) => {
  expect((await leave(text)).sent).toBe(number);
});

it.each(["1.000,5", "2.5x", "abc", "Infinity"])(
  "keeps the previous number, and shows it, when %s is not one",
  async (text) => {
    expect(await leave(text)).toEqual({ sent: 0.01, shown: "0.01" });
  },
);

it("still clamps to the minimum", async () => {
  expect((await leave("-2,5", 1, 0)).sent).toBe(0);
});
