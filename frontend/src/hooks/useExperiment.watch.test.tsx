/** What the page says of the run it follows, as the server answers its polls. */
import { act, useLayoutEffect } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { useExperiment } from "./useExperiment";

let hook: ReturnType<typeof useExperiment>;
function Probe() {
  const now = useExperiment();
  useLayoutEffect(() => {
    hook = now;
  });
  return null;
}

type Answer = Response | Promise<Response>;
let answer: (url: URL) => Answer;
let asked: string[];
let page: Screen;

beforeEach(async () => {
  asked = [];
  vi.stubGlobal("EventSource", class { close() {} });
  vi.stubGlobal("fetch", async (path: string) => {
    asked.push(path);
    return answer(new URL(path, "http://localhost"));
  });
  page = await mount(<Probe />);
  vi.useFakeTimers();
});
afterEach(async () => {
  vi.useRealTimers();
  await page.unmount();
  vi.unstubAllGlobals();
});

const pass = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const running = (run_id: string) => json({ status: "running", run_id, error: null });
const completed = (run_id: string) => json({ status: "completed", run_id, error: null });
const report = (run_id: string) => json({ run_id, metrics: {}, report: {}, artifacts: {} });
const seen = () => ({
  run: hook.status.run_id,
  status: hook.status.status,
  result: hook.result?.run_id ?? null,
  error: hook.error,
});

describe("a submission the server refuses", () => {
  it("shows the server's reason for a 409, which is not always a busy server", async () => {
    const why = "Este perfil ainda não entrou numa conta Google.";
    answer = () => json({ detail: why }, 409);
    await act(async () => hook.submit({}));
    expect(hook.error).toBe(why);
  });

  it("lists every reason of a 422, with the field of those that name one", async () => {
    answer = () => json({ detail: [
      { msg: "Value error, escolha um modelo." },
      { loc: null, msg: "falta o dataset" },
      { loc: ["body", "training", "epochs"], msg: "deve ser maior que 0" },
      { loc: ["body", "data"] },
    ] }, 422);
    await act(async () => hook.submit({}));
    expect(hook.validationErrors).toEqual([
      { field: [], message: "escolha um modelo." },
      { field: [], message: "falta o dataset" },
      { field: ["training", "epochs"], message: "deve ser maior que 0" },
      { field: ["data"], message: pt.errors.validation },
    ]);
    expect(hook.error).toBe(pt.experiment.validationFailed(4));
  });
});

describe("a run that ended while the connection dropped", () => {
  /** The run is over; its result answers as `results` says, one per request. */
  const over = (...results: (() => Answer)[]) => {
    answer = (url) =>
      url.pathname.startsWith("/api/experiment/result/") ? results.shift()!() : completed("A");
  };
  const dropped = () => Promise.reject(new TypeError("Failed to fetch"));

  it("asks for the result again instead of calling the training failed", async () => {
    over(dropped, () => report("A"));
    await act(async () => hook.attach("A"));
    await pass(2000);
    // Not over on screen either: its result is still to come.
    expect(seen()).toEqual({ run: "A", status: "running", result: null, error: null });
    expect(hook.status.connection).toBe("reconnecting");
    await pass(2000);
    expect(seen()).toEqual({ run: "A", status: "completed", result: "A", error: null });
    expect(hook.status.connection).toBeUndefined();
    const polls = asked.length;
    await pass(20_000);
    expect(asked).toHaveLength(polls);
  });

  it("reports what the server answered when it has no result to give", async () => {
    over(() => json({ detail: "sem resultado" }, 404));
    await act(async () => hook.attach("A"));
    await pass(2000);
    expect(seen()).toEqual({ run: "A", status: "failed", result: null, error: "sem resultado" });
    const polls = asked.length;
    await pass(20_000);
    expect(asked).toHaveLength(polls);
  });
});

describe("a poll of the run followed before", () => {
  it("does not end the run followed now", async () => {
    let late!: (r: Response) => void;
    answer = (url) => {
      if (url.pathname.startsWith("/api/experiment/result/")) return report(url.pathname.split("/").at(-1)!);
      return url.searchParams.get("run_id") === "A" ? new Promise((r) => { late = r; }) : running("B");
    };
    await act(async () => hook.attach("A"));
    await pass(2000);
    await act(async () => hook.attach("B"));
    late(completed("A"));
    await pass(5000);
    expect(seen()).toEqual({ run: "B", status: "running", result: null, error: null });
    expect(asked).toContain("/api/experiment/status?run_id=B");
  });

  it("does not put its result over the run followed now", async () => {
    let late!: (r: Response) => void;
    answer = (url) => {
      if (url.pathname === "/api/experiment/result/A") return new Promise((r) => { late = r; });
      return url.searchParams.get("run_id") === "A" ? completed("A") : running("B");
    };
    await act(async () => hook.attach("A"));
    await pass(2000);
    await act(async () => hook.attach("B"));
    late(report("A"));
    await pass(5000);
    expect(seen()).toEqual({ run: "B", status: "running", result: null, error: null });
    expect(asked).toContain("/api/experiment/status?run_id=B");
  });

  it("does not bring back a run the page let go of", async () => {
    let late!: (r: Response) => void;
    answer = (url) =>
      url.pathname.startsWith("/api/experiment/result/") ? report("A") : new Promise((r) => { late = r; });
    await act(async () => hook.attach("A"));
    await pass(2000);
    await act(async () => hook.reset());
    late(completed("A"));
    await pass(5000);
    expect(seen()).toEqual({ run: null, status: "idle", result: null, error: null });
  });

  it("does not put its place in line over the run followed now", async () => {
    let late!: (r: Response) => void;
    answer = (url) => {
      if (url.pathname === "/api/queue") return new Promise((r) => { late = r; });
      if (url.pathname === "/api/experiment/run") return json({ run_id: "A", status: "queued" });
      return url.searchParams.get("run_id") === "A" ? running("other") : running("B");
    };
    await act(async () => hook.submit({}));
    await pass(2000);
    await act(async () => hook.attach("B"));
    late(json({ active: null, pending: [] }));
    await pass(1000);
    expect(seen()).toEqual({ run: "B", status: "running", result: null, error: null });
  });
});
