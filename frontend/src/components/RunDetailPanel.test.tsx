import { afterEach, describe, expect, it, vi } from "vitest";
import { json, mount, settle, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { LOCAL_SESSION, ROUTE, setSession } from "../lib/session";
import { RunDetailPanel } from "./RunDetailPanel";

const detail = {
  run_id: "A", experiment_name: "exp_A", status: "completed", task: "classification",
  started_at: "2026-12-01T10:00:00", finished_at: "2026-12-01T11:00:00", device_used: "cpu",
  run_dir: "C:/m/A", config: { name: "exp_A", task: "binary", training: { epochs: 3 } },
  metrics: { best_epoch: 1, total_epochs: 3 }, history: [], tests: [],
  artifacts: { model: "C:/m/A/best_model.pth", graphics: [] },
};
// What tasks/engine.py writes: `custom:<key>` at the top, no task in the config.
const custom = {
  ...detail, task: "custom:counting", config: { name: "exp_A", training: { epochs: 3 } },
};
/** The actions the API answers with 400 (run.custom_action) for a custom task. */
const builtinOnly = [
  pt.runDetail.onnx.open,
  pt.runDetail.batch.open,
  pt.runDetail.gradcam.open,
  pt.labelSuspects.open,
  pt.runDetail.tests.open,
];

let page: Screen;
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
  setSession(LOCAL_SESSION);
});

async function open(run: object) {
  vi.stubGlobal("fetch", async (url: string) => (url.endsWith("/api/runs/A") ? json(run) : json({}, 503)));
  page = await mount(<RunDetailPanel runId="A" onBack={() => {}} />);
  await settle();
  expect(page.text()).toContain("exp_A");
  return page.text();
}

describe("a test recorded before the run was continued", () => {
  const test = (test_id: string, over = {}) => ({
    test_id, label: `holdout_${test_id}`, base_dir: "C:/d", timestamp: "2026-12-01T12:00:00",
    metrics: { accuracy: 0.5 }, artifacts: {}, ...over,
  });
  const words = pt.runDetail.tests;
  const marks = () => page.all().filter((n) => n.textContent === words.beforeResume);

  it("is marked where it is, and the others read as before", async () => {
    const tests = [test("1"), test("2", { before_resume: true }), test("3", { before_resume: false })];
    const text = await open({ ...detail, tests });
    expect(text.match(/holdout_\d/g)).toEqual(["holdout_1", "holdout_2", "holdout_3"]);
    expect(marks()).toHaveLength(1);
    expect(marks()[0].parentNode!.textContent).toContain("holdout_2");
    expect(marks()[0].getAttribute("title")).toBe(words.beforeResumeTitle);
  });
});

describe("what the run warned about", () => {
  const words = pt.runDetail.warnings;
  const lone = { code: "lone_batch_dropped", message: "9 imagens e lote 8: treine com lote 7." };
  const nan = { code: "non_finite_metric", message: "val_loss ficou nan na época 2." };
  const items = () => page.all().filter((n) => n.getAttribute("data-run-warning") !== null);
  const titles = () => page.all().filter((n) => n.tagName === "H3").map((n) => n.textContent);

  it("is listed in order, each known code under its heading with the recorded message", async () => {
    await open({ ...detail, status: "failed", warnings: [lone, nan] });
    expect(titles()).toContain(words.title);
    expect(items().map((n) => n.textContent)).toEqual([
      `⚠ ${words.byCode.lone_batch_dropped}${lone.message}`,
      `⚠ ${words.byCode.non_finite_metric}${nan.message}`,
    ]);
  });

  it("has no section when there is none, nor from a server that does not send the field", async () => {
    await open({ ...detail, warnings: [] });
    expect(titles()).not.toContain(words.title);
    await page.unmount();
    await open(detail);
    expect(titles()).not.toContain(words.title);
  });

  it("shows the message alone for a code the interface does not know", async () => {
    // "constructor" is a name every object answers to, not a heading.
    const unknown = ["future_check", "constructor"].map((code) => ({ code, message: `aviso ${code}` }));
    await open({ ...detail, warnings: unknown });
    expect(items().map((n) => n.textContent)).toEqual(["⚠ aviso future_check", "⚠ aviso constructor"]);
  });
});

describe("why a failed run failed", () => {
  const block = () => page.all().filter((n) => n.getAttribute("data-run-failure") !== null);

  it("is said beside the status, with the recorded message", async () => {
    const error = "RuntimeError: CUDA out of memory.";
    const text = await open({ ...detail, status: "failed", error, warnings: [] });
    expect(block().map((n) => n.textContent)).toEqual([`${pt.runDetail.failureCause}${error}`]);
    expect(text.indexOf(pt.runDetail.runStatus.failed)).toBeLessThan(text.indexOf(error));
    expect(text.indexOf(error)).toBeLessThan(text.indexOf(pt.runDetail.metrics.title));
  });

  it("is absent when the record does not say, and from a server that does not send it", async () => {
    await open({ ...detail, status: "failed", error: null });
    expect(block()).toEqual([]);
    await page.unmount();
    await open({ ...detail, status: "failed" });
    expect(block()).toEqual([]);
  });
});

describe("the actions of a finished run", () => {
  it("are all there for a classification run", async () => {
    const text = await open(detail);
    expect(builtinOnly.filter((label) => !text.includes(label))).toEqual([]);
  });

  it("leave out what the API refuses for a researcher's own task", async () => {
    const text = await open(custom);
    expect(builtinOnly.filter((label) => text.includes(label))).toEqual([]);
  });

  it("advise replicas of an own task only where the server runs them", async () => {
    const advice = "Rode réplicas com outras seeds";
    expect(await open(custom)).toContain(advice);
    await page.unmount();
    setSession({ ...LOCAL_SESSION, server_mode: true, closed: [ROUTE.customTaskReplicates] });
    expect(await open(custom)).not.toContain(advice);
  });
});
