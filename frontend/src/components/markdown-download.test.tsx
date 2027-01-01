/** The model card button when the server does not hand the file over. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, settle, type Screen } from "../test/dom";
import { downloadRunMarkdown } from "../api/client";
import { pt } from "../i18n/pt";
import type { RunResult } from "../types/run";
import { ResultsView } from "./ResultsView";
import { RunDetailPanel } from "./RunDetailPanel";

const reason = "Run 'A' não encontrado.";
const detail = {
  run_id: "A", experiment_name: "exp_A", status: "completed", task: "classification",
  started_at: "2026-12-01T10:00:00", finished_at: "2026-12-01T11:00:00", device_used: "cpu",
  run_dir: "C:/m/A", config: { name: "exp_A", task: "binary" }, metrics: {}, history: [], tests: [],
  artifacts: { model: null, graphics: [] },
};
const result = { run_id: "A", report: {}, metrics: {}, artifacts: {} } as unknown as RunResult;

let page: Screen | undefined;
let markdown: () => Response | Promise<Response>;
const unhandled = vi.fn();

beforeEach(() => {
  unhandled.mockClear();
  process.on("unhandledRejection", unhandled);
  markdown = () => json({ detail: reason }, 404);
  vi.stubGlobal("fetch", async (url: string) => {
    if (url.endsWith("/export_md")) return markdown();
    return url === "/api/runs/A" ? json(detail) : json({}, 503);
  });
});
afterEach(async () => {
  await page?.unmount();
  page = undefined;
  process.off("unhandledRejection", unhandled);
  vi.unstubAllGlobals();
});

const alerts = () =>
  page!.all().filter((n) => n.getAttribute("role") === "alert").map((n) => n.textContent);
const cardButton = () =>
  page!.all("button").find((b) => b.getAttribute("title") === pt.modelCard.title)!;

describe("a model card that cannot be downloaded", () => {
  it.each([
    ["results view", <ResultsView result={result} onClose={() => {}} taskAccent="#abc" />],
    ["run detail", <RunDetailPanel runId="A" onBack={() => {}} />],
  ])("says why in the %s", async (_, view) => {
    page = await mount(view);
    await settle();
    expect(alerts()).toEqual([]);
    await page.click(cardButton());
    await settle();
    expect(alerts()).toEqual([reason]);
    expect(unhandled).not.toHaveBeenCalled();
  });

  it("leaves the reason behind when another run is shown, and does not bring it back", async () => {
    const view = (run_id: string) =>
      <ResultsView result={{ ...result, run_id }} onClose={() => {}} taskAccent="#abc" />;
    page = await mount(view("A"));
    await page.click(cardButton());
    await settle();
    expect(alerts()).toEqual([reason]);
    await page.rerender(view("B"));
    expect(alerts()).toEqual([]);
    await page.rerender(view("A"));
    expect(alerts()).toEqual([]);
  });

  it("does not show on a run the failure of a download asked from the one before", async () => {
    let fail: (answer: Response) => void = () => {};
    markdown = () => new Promise((resolve) => { fail = resolve; });
    const view = (run_id: string) =>
      <ResultsView result={{ ...result, run_id }} onClose={() => {}} taskAccent="#abc" />;
    page = await mount(view("A"));
    await page.click(cardButton());
    await page.rerender(view("B"));
    fail(json({ detail: reason }, 404));
    await settle();
    expect(alerts()).toEqual([]);
  });

  it("falls back to the status when the server gives no reason", async () => {
    markdown = () => new Response("Bad Gateway", { status: 502 });
    await expect(downloadRunMarkdown("A")).rejects.toMatchObject({
      status: 502, message: pt.errors.markdownExport(502),
    });
  });

  it("says the server cannot be reached when the request never gets there", async () => {
    markdown = () => Promise.reject(new TypeError("Failed to fetch"));
    await expect(downloadRunMarkdown("A")).rejects.toMatchObject({
      status: 0, message: pt.errors.cannotConnect,
    });
  });
});
