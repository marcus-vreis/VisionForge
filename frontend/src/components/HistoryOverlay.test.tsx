import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { json, mount, settle, type FakeNode, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { HistoryOverlay } from "./HistoryOverlay";

type Reply = (url: string, method: string) => Response | Promise<Response>;

const summary = (run_id: string, over = {}) => ({
  run_id, experiment_name: `exp_${run_id}`, model_arch: "resnet18", task: "binary", status: "completed",
  started_at: "2026-12-01T10:00:00", finished_at: "2026-12-01T11:00:00", epochs_completed: 3,
  final_metrics: {}, block: "classification", ...over,
});
const detail = (run_id: string, over = {}) => ({
  run_id, experiment_name: `exp_${run_id}`, status: "completed", task: "classification",
  started_at: "2026-12-01T10:00:00", finished_at: "2026-12-01T11:00:00", device_used: "cpu",
  run_dir: `C:/m/${run_id}`, config: { task: "binary", block: "classification" },
  metrics: { test_accuracy: run_id === "A" ? 0.1111 : 0.9999, best_epoch: 1, total_epochs: 3 },
  history: [], artifacts: { model: "m.pth", graphics: [] }, tests: [], ...over,
});
const child = (seed: number, run_id: string) => ({
  seed, variant: null, status: "success", run_id, run_dir: null, metrics: { accuracy: 0.5 }, error: "",
});
const group = {
  kind: "replicates", metric: "accuracy", seeds: [1, 2], n_requested: 2, n_finished: 2, stopped: false,
  std_ddof: 1, report_path: null, report_dir: null, aggregates: {}, children: [child(1, "A"), child(2, "B")],
};
const brief = { ...group, child_ids: ["A", "B"], final_aggregates: {}, variants: [], best_by_mean: null };

let page: Screen;
let runs: object[];
/** Answers a request the test cares about; `undefined` falls back to the lists. */
let reply: (url: string, method: string) => ReturnType<Reply> | undefined;

beforeEach(() => {
  reply = () => undefined;
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const own = await reply(url, init?.method ?? "GET");
    if (own) return own;
    const id = /^\/api\/runs\/(\w+)$/.exec(url)?.[1];
    if (id) return json(id === "G" ? detail("G", { group, artifacts: {} }) : detail(id));
    if (/^\/api\/runs(\?|$)/.test(url)) return json(runs);
    return json({}, 503);
  });
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

const open = async () => {
  page = await mount(<HistoryOverlay onClose={() => {}} />);
  await settle();
};
const buttonWith = (text: string): FakeNode => page.all("button").find((b) => b.textContent.includes(text))!;
const title = () => page.all("h2")[0].textContent;

describe("a filter whose last run is deleted", () => {
  const remaining = async (chip: string) => {
    reply = (_, method) => (method === "DELETE" ? json({}) : undefined);
    await page.click(page.button(chip));
    expect(page.text()).not.toContain("exp_A");
    await page.click(page.button("🗑"));
    await page.click(page.button(pt.history.confirm.submit(1)));
    expect(page.text()).not.toContain("exp_B");
    return page.text();
  };

  it.each([
    ["block", { block: "transfer_learning" }, "transfer_learning"],
    ["status", { status: "failed" }, "failed"],
    ["type", { task: "multiclass" }, "multiclass"],
  ])("lists the runs that are left: %s", async (_, over, chip) => {
    runs = [summary("A"), summary("B", over)];
    await open();
    const text = await remaining(chip);
    expect(text).toContain("exp_A");
    expect(text).not.toContain(pt.history.noMatch);
  });

  it("does the same for a task tab", async () => {
    runs = [summary("A"), summary("B", { task: "regression" })];
    await open();
    const tab = page.all("button").find((b) => b.textContent.startsWith("Regressão"))!;
    expect(await remaining(tab.textContent)).toContain("exp_A");
  });

  it("keeps the filter while another run is under it", async () => {
    runs = [summary("A"), summary("B", { status: "failed" }), summary("C", { status: "failed" })];
    await open();
    const text = await remaining("failed");
    expect(text).toContain("exp_C");
    expect(text).not.toContain("exp_A");
  });
});

describe("a run's page opened after another's", () => {
  /** History with a group of the seeds A and B, open on seed A. */
  async function onSeedA() {
    runs = [summary("G", { group: brief }), summary("A", { group_id: "G" }), summary("B", { group_id: "G" })];
    await open();
    await page.click(buttonWith("exp_G"));
    await page.click(page.button(pt.runGroup.detail.open, 0));
    expect(title()).toBe("exp_A");
  }
  async function thenSeedB() {
    await page.click(page.button(pt.runDetail.back));
    await page.click(page.button(pt.runGroup.detail.open, 1));
    expect(title()).toBe("exp_B");
  }

  it("keeps its own numbers when a test of the other ends late", async () => {
    let finish!: (r: Response) => void;
    reply = (url, method) =>
      method === "POST" && url.endsWith("/A/test") ? new Promise((r) => { finish = r; }) : undefined;
    await onSeedA();
    await page.click(page.button(pt.runDetail.tests.open));
    const folder = page.all("input").find(
      (n) => n.getAttribute("placeholder") === pt.runDetail.tests.folderPlaceholder)!;
    await page.fill(folder, "C:/teste");
    await page.click(page.button(pt.runDetail.tests.run));
    await thenSeedB();
    finish(json({ test_id: "t1" }));
    await settle();
    expect(title()).toBe("exp_B");
    expect(page.text()).toContain("0.9999");
    expect(page.text()).not.toContain("0.1111");
  });

  it("does not show the other's ONNX export as its own", async () => {
    const onnx = "C:/m/A/best_model.onnx";
    reply = (url, method) => (method === "POST" && url.includes("onnx")
      ? json({ output_onnx: onnx, file_size_bytes: 1048576, validation: null, benchmark: null })
      : undefined);
    await onSeedA();
    await page.click(page.button(pt.runDetail.onnx.open));
    await page.click(page.button(pt.runDetail.onnx.run));
    expect(page.text()).toContain(onnx);
    await thenSeedB();
    expect(page.text()).not.toContain(onnx);
  });
});
