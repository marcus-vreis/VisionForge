import { afterEach, describe, expect, it, vi } from "vitest";
import { mount, propsOf, settle, type FakeNode, type Screen } from "./test/dom";
import App from "./App";
import { pt } from "./i18n/pt";
import { taskDefinitions } from "./types/tasks";

const posts: string[] = [];
vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
  if (init?.method === "POST") posts.push(url);
  return new Response("{}", { status: 503 });
});

let page: Screen;
afterEach(async () => {
  await page.unmount();
  posts.length = 0;
});

const tab = (key: string) => page.button(taskDefinitions(pt).find((task) => task.key === key)!.label);
const chosen = () => page.all("button").filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.textContent);
const trainButton = (): FakeNode => {
  const bar = page.all().find((n) => n.getAttribute("class") === "vf-bottom-bar")!;
  return bar.descendants().find((n) => n.nodeName === "BUTTON" && n.textContent.startsWith("▶"))!;
};

/** Opens the task, picks the strategy, and comes back from another tab. */
async function chooseAndComeBack(key: string, strategy: string) {
  page = await mount(<App />);
  await settle(10);
  await page.click(tab(key));
  await page.click(page.button(strategy));
  await page.click(tab(key === "regression" ? "detection" : "regression"));
  await page.click(tab(key));
}

describe("the strategy of a task survives a visit to another tab", () => {
  it.each([
    ["regression", pt.taskPanel.sweep, pt.app.train.sweep],
    ["detection", pt.taskPanel.sweep, pt.app.train.sweep],
    ["segmentation", pt.taskPanel.sweep, pt.app.train.sweep],
    ["anomaly", pt.taskPanel.replicates, pt.app.train.replicates],
  ])("%s", async (key, strategy, label) => {
    await chooseAndComeBack(key, strategy);
    expect(chosen()).toContain(strategy);
    expect(chosen()).not.toContain(pt.paramPanel.blocks.simple);
    expect(trainButton().textContent).toBe(label);
  }, 60_000);

  it("and Treinar runs it", async () => {
    await chooseAndComeBack("regression", pt.taskPanel.replicates);
    const folder = page.all("input").find(
      (n) => n.getAttribute("placeholder") === pt.regressionPanel.dataset.baseDirPlaceholder,
    )!;
    await page.fill(folder, "C:/dados");
    const steps = page.all("button").filter((n) => n.getAttribute("class") === "vf-step-tab");
    await page.click(steps.at(-1)!);
    expect(propsOf(trainButton()).disabled).toBe(false);
    // The folder just typed also asks for the dataset's numbers, after a pause
    // that may or may not have ended by now; only the training calls are counted.
    const trainings = () => posts.filter((url) => url.includes("/regression/") && !url.includes("/dataset/"));
    expect(trainings()).toEqual([]);
    await page.click(trainButton());
    expect(trainings()).toEqual(["/api/regression/replicates"]);
  }, 60_000);
});
