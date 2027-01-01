import { afterEach, describe, expect, it, vi } from "vitest";

import {
  artifactUrl,
  createProfile,
  updateProfile,
  retryMLflowExport,
  fetchHubToken, saveHubToken, deleteHubToken, fetchHubPreview, exportRunToHub,
  deleteRun,
  detectDatasetSplits,
  downloadRunMarkdown,
  fetchProfiles,
  fetchResult,
  fetchRunDetail,
  fetchRuns,
  fetchStatus,
  withLang,
  withProfile,
} from "./client";
import { pt } from "../i18n/pt";

/** A fetch that records its calls and answers with `body`. */
function stubFetch(body: unknown = [], status = 200) {
  const fetchMock = vi.fn(async () => ({
    ok: status < 400,
    status,
    json: async () => body,
  }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function stubStorage(initial: Record<string, string>) {
  const data = new Map(Object.entries(initial));
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => void data.set(k, v),
    removeItem: (k: string) => void data.delete(k),
  });
}

/** The header named `name` on the init of call `n`, however it was given. */
function sentHeader(fetchMock: ReturnType<typeof stubFetch>, name: string, n = 0) {
  const calls = fetchMock.mock.calls as unknown as [string, RequestInit | undefined][];
  const init = calls[n][1];
  return new Headers(init?.headers).get(name);
}

afterEach(() => vi.unstubAllGlobals());

describe("an experiment name with URL characters", () => {
  /** The path a browser asks for; a "#" in the address never reaches the server. */
  const asked = (url: string) => decodeURIComponent(new URL(url, "http://localhost").pathname);

  it("asks for the whole run id when it fetches a result", async () => {
    const fetchMock = stubFetch({});
    await fetchResult("teste #3_20270101_120000");
    const [url] = fetchMock.mock.calls[0] as unknown as [string];
    expect(asked(url)).toBe("/api/experiment/result/teste #3_20270101_120000");
  });

  it.each([
    ["a folder", "outputs/models/teste #3/loss.png", "outputs/models/teste #3/loss.png"],
    ["a query mark and a percent", "outputs/50% ok?/loss.png", "outputs/50% ok?/loss.png"],
    ["a Windows path", "C:\\runs\\teste #3\\loss.png", "C:/runs/teste #3/loss.png"],
    ["a POSIX path", "/srv/runs/teste #3/loss.png", "/srv/runs/teste #3/loss.png"],
  ])("points at the artifact: %s", (_, path, file) => {
    expect(asked(artifactUrl(path))).toBe(`/api/artifacts/${file}`);
  });
});

describe("a request the server refuses as invalid", () => {
  const refuse = (...msgs: string[]) =>
    stubFetch(
      { detail: msgs.map((msg) => ({ type: "value_error", loc: ["body", "base_dir"], msg })) }, 422);

  it("fails with the server's reason", async () => {
    refuse("Value error, O dataset precisa estar na sua pasta de datasets.");
    await expect(detectDatasetSplits("/outra")).rejects.toMatchObject({
      status: 422,
      message: "O dataset precisa estar na sua pasta de datasets.",
    });
  });

  it("gives each reason once and keeps the list as it came", async () => {
    refuse("Value error, Falta a pasta.", "Value error, Falta a pasta.", "Campo obrigatório");
    const error = await detectDatasetSplits("/outra").catch((e: unknown) => e);
    expect(error).toMatchObject({ message: "Falta a pasta; Campo obrigatório" });
    expect((error as { validationErrors: unknown[] }).validationErrors).toHaveLength(3);
  });

  it("falls back to the general sentence when there is no reason", async () => {
    for (const msgs of [[], [""]]) {
      refuse(...msgs);
      await expect(detectDatasetSplits("/outra")).rejects.toThrow(pt.errors.validation);
    }
  });
});

describe("withProfile", () => {
  it("adds the profile header to an init that had none", () => {
    const init = withProfile(undefined, "ana");

    expect(new Headers(init.headers).get("X-VF-Profile")).toBe("ana");
  });

  it("keeps the headers and the rest of the init it was given", () => {
    const original = {
      method: "POST",
      body: "{}",
      headers: { "Content-Type": "application/json" },
    };

    const init = withProfile(original, "ana");

    expect(init.method).toBe("POST");
    expect(init.body).toBe("{}");
    const headers = new Headers(init.headers);
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(headers.get("X-VF-Profile")).toBe("ana");
    // And the caller's own object is not rewritten.
    expect(original.headers).toEqual({ "Content-Type": "application/json" });
  });

  it("sends nothing for the default profile or a malformed slug", () => {
    const init = { method: "DELETE" };

    for (const slug of ["default", "", "../x", "Ana"]) {
      expect(withProfile(init, slug)).toBe(init);
    }
    expect(withProfile(undefined, "default")).toEqual({});
  });
});

describe("every request carries the chosen profile", () => {
  it("reads the choice from the browser's storage on each call", async () => {
    stubStorage({ "vf.profile": "ana" });
    const fetchMock = stubFetch([]);

    await fetchRuns();

    expect(fetchMock).toHaveBeenCalledWith("/api/runs", expect.anything());
    expect(sentHeader(fetchMock, "X-VF-Profile")).toBe("ana");
  });

  it("follows a switch made between two calls", async () => {
    stubStorage({ "vf.profile": "ana" });
    const fetchMock = stubFetch([]);
    await fetchRuns();

    stubStorage({ "vf.profile": "bob" });
    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Profile", 0)).toBe("ana");
    expect(sentHeader(fetchMock, "X-VF-Profile", 1)).toBe("bob");
  });

  it("sends no header for the default profile or with nothing chosen", async () => {
    stubStorage({ "vf.profile": "default" });
    const fetchMock = stubFetch([]);
    await fetchRuns();
    stubStorage({});
    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Profile", 0)).toBeNull();
    expect(sentHeader(fetchMock, "X-VF-Profile", 1)).toBeNull();
  });

  it("does not let a damaged stored value reach the server", async () => {
    stubStorage({ "vf.profile": "../../etc" });
    const fetchMock = stubFetch([]);

    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Profile")).toBeNull();
  });

  it("is added to writes without losing their own headers", async () => {
    stubStorage({ "vf.profile": "ana" });
    const fetchMock = stubFetch({ slug: "bia", name: "Bia", is_default: false });

    await createProfile("Bia");

    expect(sentHeader(fetchMock, "X-VF-Profile")).toBe("ana");
    expect(sentHeader(fetchMock, "Content-Type")).toBe("application/json");
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    expect(calls[0][1].method).toBe("POST");
    expect(calls[0][1].body).toBe(JSON.stringify({ name: "Bia" }));
  });

  it("is added to a delete", async () => {
    stubStorage({ "vf.profile": "ana" });
    const fetchMock = stubFetch({ run_id: "r", status: "deleted" });

    await deleteRun("r");

    expect(sentHeader(fetchMock, "X-VF-Profile")).toBe("ana");
  });
});

describe("withLang", () => {
  it("adds the language header to an init that had none", () => {
    const init = withLang(undefined, "en");

    expect(new Headers(init.headers).get("X-VF-Lang")).toBe("en");
  });

  it("keeps the headers and the rest of the init it was given", () => {
    const original = {
      method: "POST",
      body: "{}",
      headers: { "Content-Type": "application/json" },
    };

    const init = withLang(original, "pt");

    expect(init.method).toBe("POST");
    expect(init.body).toBe("{}");
    const headers = new Headers(init.headers);
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(headers.get("X-VF-Lang")).toBe("pt");
    expect(original.headers).toEqual({ "Content-Type": "application/json" });
  });
});

describe("every request carries the language on screen", () => {
  it("sends the language the header toggle stored", async () => {
    stubStorage({ "vf.lang": "en" });
    const fetchMock = stubFetch([]);

    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Lang")).toBe("en");
  });

  it("follows a switch made between two calls", async () => {
    stubStorage({ "vf.lang": "en" });
    const fetchMock = stubFetch([]);
    await fetchRuns();

    stubStorage({ "vf.lang": "pt" });
    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Lang", 0)).toBe("en");
    expect(sentHeader(fetchMock, "X-VF-Lang", 1)).toBe("pt");
  });

  it("takes the browser's language when nothing was chosen yet", async () => {
    stubStorage({});
    vi.stubGlobal("navigator", { language: "pt-BR" });
    const fetchMock = stubFetch([]);
    await fetchRuns();

    vi.stubGlobal("navigator", { language: "de-DE" });
    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Lang", 0)).toBe("pt");
    expect(sentHeader(fetchMock, "X-VF-Lang", 1)).toBe("en");
  });

  it("ignores a stored value that is not a language", async () => {
    stubStorage({ "vf.lang": "klingon" });
    vi.stubGlobal("navigator", { language: "pt-BR" });
    const fetchMock = stubFetch([]);

    await fetchRuns();

    expect(sentHeader(fetchMock, "X-VF-Lang")).toBe("pt");
  });

  it("goes together with the profile and with a write's own headers", async () => {
    stubStorage({ "vf.lang": "en", "vf.profile": "ana" });
    const fetchMock = stubFetch({ slug: "bia", name: "Bia", is_default: false });

    await createProfile("Bia");

    expect(sentHeader(fetchMock, "X-VF-Lang")).toBe("en");
    expect(sentHeader(fetchMock, "X-VF-Profile")).toBe("ana");
    expect(sentHeader(fetchMock, "Content-Type")).toBe("application/json");
  });

  it("is also on the download, which does not go through request()", async () => {
    stubStorage({ "vf.lang": "en" });
    const fetchMock = stubFetch(null, 500);

    await expect(downloadRunMarkdown("r")).rejects.toThrow();

    expect(sentHeader(fetchMock, "X-VF-Lang")).toBe("en");
  });
});

describe("fetchProfiles", () => {
  it("unwraps the list", async () => {
    stubFetch({
      profiles: [
        { slug: "default", name: "default", is_default: true },
        { slug: "ana", name: "Ana", is_default: false },
      ],
    });

    expect((await fetchProfiles()).map((p) => p.slug)).toEqual(["default", "ana"]);
  });
});

describe("fetchStatus", () => {
  it("names the run it follows, since two queues run side by side", async () => {
    const fetchMock = stubFetch({ status: "running", run_id: "a b", queued: 0 });
    await fetchStatus("a b");
    await fetchStatus(null);
    const urls = (fetchMock.mock.calls as unknown as [string][]).map((c) => c[0]);
    expect(urls).toEqual([
      "/api/experiment/status?run_id=a%20b",
      "/api/experiment/status",
    ]);
  });
});

describe("fetchRunDetail", () => {
  it("hands an anomaly run saved before ADR-241 over with test_auroc", async () => {
    stubFetch({
      run_id: "r1",
      task: "anomaly",
      config: { task: "anomaly" },
      metrics: {},
      history: [{ epoch: 1, val_auroc: 0.9 }],
    });

    expect((await fetchRunDetail("r1")).history).toEqual([{ epoch: 1, test_auroc: 0.9 }]);
  });
});


describe("MLflow requests", () => {
  it("updates the explicitly named profile with nested settings", async () => {
    const fetchMock = stubFetch({ slug: "ana", settings: { mlflow: { enabled: true } } });
    await updateProfile("ana", { settings: { mlflow: { enabled: true } } });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/profiles/ana");
    expect(init.method).toBe("PUT");
    expect(JSON.parse(init.body as string)).toEqual({ settings: { mlflow: { enabled: true } } });
  });
  it("retries the encoded history ID in the active profile", async () => {
    stubStorage({ "vf.profile": "ana" });
    const fetchMock = stubFetch({ state: "completed", run_id: "external" });
    expect(await retryMLflowExport("exp/run")).toEqual({ state: "completed", run_id: "external" });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/runs/exp%2Frun/mlflow/retry");
    expect(init.method).toBe("POST");
    expect(sentHeader(fetchMock, "X-VF-Profile")).toBe("ana");
  });
  it("reports a disabled-profile conflict to the caller", async () => {
    stubFetch({ detail: "MLflow disabled" }, 409);
    await expect(retryMLflowExport("r1")).rejects.toMatchObject({ status: 409, message: "MLflow disabled" });
  });
});

describe("Hub requests", () => {
  it("reads token status in the selected profile", async () => {
    stubStorage({ "vf.profile": "ana" });
    const f = stubFetch({ configured: true, shared: true });
    expect(await fetchHubToken()).toEqual({ configured: true, shared: true });
    expect((f.mock.calls[0] as unknown as [string, RequestInit])[0]).toBe("/api/hub/token");
    expect(sentHeader(f, "X-VF-Profile")).toBe("ana");
  });
  it("saves and deletes credentials only through the token endpoint", async () => {
    const f = stubFetch({ configured: true, shared: false });
    await saveHubToken("hf_test_placeholder");
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/hub/token");
    expect(init.method).toBe("PUT");
    expect(JSON.parse(init.body as string)).toEqual({ token: "hf_test_placeholder" });
    await deleteHubToken();
    const deleted = f.mock.calls[1] as unknown as [string, RequestInit];
    expect(deleted[1].method).toBe("DELETE");
    expect(deleted[1].body).toBeUndefined();
  });
  it("previews the encoded history ID", async () => {
    const snapshot = { files: ["README.md", "run.json"], card: "# Example", digest: "snapshot" };
    const f = stubFetch(snapshot);
    expect(await fetchHubPreview("exp/run")).toEqual(snapshot);
    expect((f.mock.calls[0] as unknown as [string, RequestInit])[0]).toBe("/api/hub/preview?run_id=exp%2Frun");
  });
  it("sends the reviewed digest and explicit destination", async () => {
    const f = stubFetch({ url: "https://huggingface.co/ana/model" });
    await exportRunToHub("exp/run", "ana/model", "snapshot");
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/hub/export");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ run_id: "exp/run", repo_id: "ana/model", digest: "snapshot" });
  });
  it("propagates a stale-preview conflict", async () => {
    stubFetch({ detail: "Preview changed" }, 409);
    await expect(exportRunToHub("r1", "ana/model", "old")).rejects.toMatchObject({ status: 409 });
  });
});
