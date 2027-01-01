/** What the page still knows of a shared server when reading the session again
 *  fails right after a change to the person's own files. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { json, mount, settle, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { getSession, LOCAL_SESSION, setSession } from "../lib/session";
import { OwnDatasets } from "./OwnDatasets";
import { OwnTaskFiles } from "./OwnTaskFiles";

let uploaded: () => Promise<void>;
vi.mock("./OwnDatasetUpload", () => ({
  OwnDatasetUpload: (props: { onUploaded: () => Promise<void> }) => {
    uploaded = props.onUploaded;
    return null;
  },
}));

const server = {
  ...LOCAL_SESSION, server_mode: true, user: "ana", profile: "ana",
  dataset_dirs: ["/srv/ana/datasets"], closed: ["POST /api/dataset/pick"],
};
let page: Screen;
let session: () => Response;

beforeEach(() => {
  setSession(server);
  session = () => json({ detail: "Bad Gateway" }, 502);
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (url === "/api/session") return session();
    if (url.startsWith("/api/custom-sources")) {
      return json({ sources: init?.method === "DELETE" ? [] : ["conta"], tasks: [] });
    }
    if (init?.method === "DELETE") return json({});
    return json({ datasets: [{ name: "beans", path: "/srv/ana/beans", size_bytes: 10 }] });
  });
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
  setSession(LOCAL_SESSION);
});

describe("the session read again after a change", () => {
  it("stays a server's when the read fails after a dataset is deleted", async () => {
    page = await mount(<OwnDatasets />);
    await settle();
    await page.click(page.button(pt.ownDatasets.deleteLabel("beans")));
    await page.click(page.button(pt.ownDatasets.confirmYes));
    // The dataset is gone: the failed read is not a failure to delete it.
    expect(page.text()).toContain(pt.ownDatasets.deleted("beans"));
    expect(page.text()).not.toContain("Bad Gateway");
    expect(getSession()).toEqual(server);
  });

  it("stays a server's when the read fails after a task file is deleted", async () => {
    page = await mount(<OwnTaskFiles onChanged={() => {}} />);
    await settle();
    await page.click(page.button(pt.ownTaskFiles.deleteLabel("conta")));
    await page.click(page.button(pt.ownTaskFiles.confirmYes));
    expect(page.text()).toContain(pt.ownTaskFiles.deleted("conta"));
    expect(getSession()).toEqual(server);
  });

  it("stays a server's when the read fails after an upload", async () => {
    page = await mount(<OwnDatasets />);
    await uploaded();
    expect(getSession()).toEqual(server);
  });

  it("still takes the new disk figure when the read works", async () => {
    session = () => json({ ...server, user: "ana maria" });
    page = await mount(<OwnDatasets />);
    await uploaded();
    expect(getSession()).toMatchObject({ server_mode: true, user: "ana maria" });
  });
});
