/** A run its job is still evaluating: deleting it, continuing it and asking for
 *  its evidence answer 409, and each place says the server's reason. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, settle, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { HistoryOverlay } from "./HistoryOverlay";
import { RunDetailPanel } from "./RunDetailPanel";

// Worded by the server (utils/messages.py): run.delete_busy, run.resume_busy, evidence.run_busy.
const reasons = {
  delete: "Este run está em execução, na fila para retomar ou sendo exportado. Exclua após o término.",
  resume: "Este run já está em execução ou na fila para continuar.",
  bundle: "Este run está em execução ou aguarda retomada. Exporte após o término.",
};
const summary = {
  run_id: "A", experiment_name: "exp_A", model_arch: "resnet18", task: "binary", status: "completed",
  started_at: "2026-12-01T10:00:00", finished_at: "2026-12-01T11:00:00", epochs_completed: 3,
  final_metrics: {}, block: "classification",
};
const detail = {
  run_id: "A", experiment_name: "exp_A", status: "stopped", task: "classification",
  started_at: "2026-12-01T10:00:00", finished_at: "2026-12-01T11:00:00", device_used: "cpu",
  run_dir: "C:/m/A", config: { task: "binary", block: "classification", training: { epochs: 3 } },
  metrics: { best_epoch: 1, total_epochs: 1 }, history: [], tests: [], resumable: true,
  artifacts: { model: "C:/m/A/best_model.pth", graphics: [] },
};

let page: Screen;
let refused: string[];
beforeEach(() => {
  refused = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const refuse = (reason: string) => {
      refused.push(url);
      return json({ detail: reason }, 409);
    };
    if (init?.method === "DELETE") return refuse(reasons.delete);
    if (url === "/api/runs/A/resume") return refuse(reasons.resume);
    if (url === "/api/runs/A/bundle") return refuse(reasons.bundle);
    if (url === "/api/runs/A") return json(detail);
    if (/^\/api\/runs(\?|$)/.test(url)) return json([summary]);
    return json({}, 503);
  });
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

describe("a 409 of a run its job is still evaluating", () => {
  it("is the reason the History gives for not deleting it", async () => {
    page = await mount(<HistoryOverlay onClose={() => {}} />);
    await settle();
    await page.click(page.button("🗑"));
    await page.click(page.button(pt.history.confirm.submit(1)));
    expect(refused).toEqual(["/api/runs/A"]);
    expect(page.text()).toContain(reasons.delete);
    expect(page.text()).toContain("exp_A");
  });

  it.each([
    ["continuing it", pt.runDetail.resume.button, reasons.resume, "/api/runs/A/resume"],
    ["the evidence bundle", pt.evidence.bundle, reasons.bundle, "/api/runs/A/bundle"],
  ])("is the reason the run's page gives for %s", async (_, button, reason, url) => {
    page = await mount(<RunDetailPanel runId="A" onBack={() => {}} />);
    await settle();
    expect(page.text()).not.toContain(reason);
    await page.click(page.button(button));
    await settle();
    expect(refused).toEqual([url]);
    expect(page.text()).toContain(reason);
  });
});
