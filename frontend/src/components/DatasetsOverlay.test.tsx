/** The datasets sheet as a dialog: its name, the focus and the keyboard. */
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { focused, json, mount, press, settle, type Screen } from "../test/dom";
import { pt } from "../i18n/pt";
import { DatasetsOverlay } from "./DatasetsOverlay";


function App() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>abrir</button>
      <DatasetsOverlay open={open} onClose={() => setOpen(false)} />
    </>
  );
}

let page: Screen;
beforeEach(async () => {
  vi.stubGlobal("fetch", async () => json({ providers: {} }));
  page = await mount(<App />);
  page.button("abrir").focus();
  await page.click(page.button("abrir"));
  await settle(5);
});
afterEach(async () => {
  await page.unmount();
  vi.unstubAllGlobals();
});

const dialogs = () =>
  page.all().filter((n) => n.getAttribute("role") === "dialog").map((n) => n.getAttribute("aria-label"));
const close = () => page.button(pt.common.close);

describe("the datasets sheet", () => {
  it("is a named dialog that takes the focus", () => {
    expect(dialogs()).toEqual([pt.datasetsOverlay.title]);
    expect(focused()).toBe(close());
  });

  it("closes on Escape and gives the focus back", async () => {
    const event = await press("Escape");
    expect(dialogs()).toEqual([]);
    expect(event.defaultPrevented).toBe(true);
    expect(focused()).toBe(page.button("abrir"));
  });

  it("leaves alone an Escape that something in it has used", async () => {
    await press("Escape", focused(), { defaultPrevented: true });
    expect(dialogs()).toHaveLength(1);
  });

  it("keeps Tab inside", async () => {
    await press("Tab", focused(), { shiftKey: true });
    const last = focused();
    expect(last).not.toBe(close());
    expect(last).not.toBe(page.button("abrir"));
    await press("Tab", last, { shiftKey: false });
    expect(focused()).toBe(close());
  });

  it("closes only the Laboratory when it is open on top", async () => {
    await page.click(page.button(pt.datasetsOverlay.tabExplore));
    await vi.waitFor(async () => {
      await settle(2);
      page.button(pt.datasetExplorer.taskDetection);
    });
    await page.click(page.button(pt.datasetExplorer.taskDetection));
    const opener = page.button(pt.datasetLab.cocoEntry);
    opener.focus();
    await page.click(opener);
    expect(dialogs()).toHaveLength(2);
    const lab = page.all().filter((n) => n.getAttribute("role") === "dialog")
      .find((n) => n.getAttribute("aria-label") !== pt.datasetsOverlay.title)!;
    // Tab in the middle of the Laboratory is the browser's to move: the sheet
    // below does not pull the focus back.
    const inside = lab.querySelectorAll("input")[0];
    inside.focus();
    await press("Tab", inside, { shiftKey: false });
    expect(focused()).toBe(inside);
    await press("Escape");
    expect(dialogs()).toEqual([pt.datasetsOverlay.title]);
    expect(focused()).toBe(page.button(pt.datasetLab.cocoEntry));
    await press("Escape");
    expect(dialogs()).toEqual([]);
  });
});
