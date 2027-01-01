/** Réplicas and the replicated comparison of a classification form with transfer
 *  learning on: what reaches the server, and what it says when it refuses. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { json, mount, propsOf, settle, type FakeNode, type Screen } from "./test/dom";
import App from "./App";
import { pt } from "./i18n/pt";
import type { JsonSchema } from "./types/schema";
import { taskDefinitions } from "./types/tasks";

const schema: JsonSchema = {
  type: "object",
  properties: {
    block: { type: "string", default: "classification" },
    model: { $ref: "#/$defs/Model" },
    training: { $ref: "#/$defs/Training" },
    data: { $ref: "#/$defs/Data" },
  },
  $defs: {
    Model: { type: "object", properties: { name: { type: "string", default: "resnet18" } } },
    Training: { type: "object", properties: { learning_rate: { type: "number", default: 0.001 } } },
    Data: { type: "object", properties: { base_dir: { type: "string", default: "C:/dados" } } },
  },
};
const refusal = "A variante 'b' muda transfer_learning.mode, que o bloco não lê.";

interface Sent { url: string; config: Record<string, unknown> }
let sent: Sent[];
let page: Screen;
beforeEach(() => {
  sent = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (url === "/api/schema") return json(schema);
    if (/\/api\/classification\/replicat/.test(url)) {
      sent.push({ url, config: (JSON.parse(String(init?.body)) as Sent).config });
      return json({ detail: refusal }, 422);
    }
    return json({}, 503);
  });
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

const transferSwitch = () =>
  page.all().find((n) => n.getAttribute("data-testid") === "classification-transfer-learning")!
    .descendants().find((n) => n.getAttribute("role") === "switch")!;
const isOn = () => transferSwitch().getAttribute("aria-checked");
const trainButton = (): FakeNode =>
  page.all().find((n) => n.getAttribute("class") === "vf-bottom-bar")!
    .descendants().find((n) => n.nodeName === "BUTTON" && n.textContent.startsWith("▶"))!;

async function open() {
  page = await mount(<App />);
  await page.click(page.button(taskDefinitions(pt).find((task) => task.key === "classification")!.label));
  await vi.waitFor(async () => {
    await settle(2);
    transferSwitch();
  }, 30_000);
}
async function train() {
  const steps = page.all("button").filter((n) => n.getAttribute("class") === "vf-step-tab");
  await page.click(steps.at(-1)!);
  expect(propsOf(trainButton()).disabled).toBe(false);
  await page.click(trainButton());
  await settle();
}

describe("Réplicas with transfer learning", () => {
  it("keeps the block chosen in Modelo and shows why the server refused", async () => {
    await open();
    await page.click(transferSwitch());
    expect(isOn()).toBe("true");
    await page.click(page.button(pt.taskPanel.replicates));
    expect(isOn()).toBe("true");
    await train();
    expect(sent.map(({ url, config }) => [url, config["block"]])).toEqual([
      ["/api/classification/replicates", "transfer_learning"],
    ]);
    expect(sent[0].config["transfer_learning"]).toMatchObject({ mode: "feature_extraction" });
    expect(page.text()).toContain(refusal);
  }, 60_000);

  it("can be switched on and off while Réplicas is picked", async () => {
    await open();
    await page.click(page.button(pt.taskPanel.replicates));
    expect(isOn()).toBe("false");
    await page.click(transferSwitch());
    expect(isOn()).toBe("true");
    await page.click(transferSwitch());
    await train();
    expect(sent.map(({ config }) => config["block"])).toEqual(["classification"]);
  }, 60_000);

  it("still leaves a K-fold behind when Réplicas is picked", async () => {
    await open();
    await page.click(page.button(pt.paramPanel.blocks.crossValidation));
    await page.click(page.button(pt.taskPanel.replicates));
    await train();
    expect(sent.map(({ config }) => config["block"])).toEqual(["classification"]);
  }, 60_000);

  it("reaches the replicated comparison too", async () => {
    await open();
    await page.click(transferSwitch());
    await page.click(page.button(pt.taskPanel.replicatedComparison));
    await page.fill(page.field(pt.replicatedComparisonCard.parameter), "training.learning_rate");
    await page.fill(page.field(pt.replicatedComparisonCard.values), "0.01");
    await train();
    expect(sent.map(({ url, config }) => [url, config["block"]])).toEqual([
      ["/api/classification/replicated-comparison", "transfer_learning"],
    ]);
    expect(page.text()).toContain(refusal);
  }, 60_000);
});
