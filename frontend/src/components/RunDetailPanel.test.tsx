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
