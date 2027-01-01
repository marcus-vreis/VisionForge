import { afterEach, describe, expect, it, vi } from "vitest";

import { documentBody, mount, press, type FakeNode, type Screen } from "../test/dom";
import { GuidedTour } from "./GuidedTour";

const paths = { classification: "", detection: "", regression: "", segmentation: "", anomaly: "" };
let page: Screen;
afterEach(() => page.unmount());

const step = () => /\d\d \/ \d\d/.exec(page.text())![0].slice(0, 2);

/** The tour over a page with one control, which has the focus. */
async function tourWith(control: React.ReactNode, tag: string) {
  const onClose = vi.fn();
  page = await mount(
    <>
      {control}
      <GuidedTour guide="tour" events={[]} activeTask="classification" datasetPaths={paths}
        context={{} as never} onClose={onClose} />
    </>,
  );
  const target: FakeNode = page.all(tag)[0];
  target.focus();
  return { target, onClose };
}

describe("the arrow keys during the tour", () => {
  it("change the step from the page", async () => {
    await tourWith(null, "div");
    documentBody.focus();
    await press("ArrowRight");
    expect(step()).toBe("02");
    await press("ArrowLeft");
    expect(step()).toBe("01");
  });

  it.each([
    ["a text field", <input defaultValue="0,001" />, "input"],
    ["a text area", <textarea defaultValue="a" />, "textarea"],
    ["a list", <select><option>a</option></select>, "select"],
    ["editable text", <p contentEditable suppressContentEditableWarning>a</p>, "p"],
  ])("belong to %s that has the focus", async (_, control, tag) => {
    const { target, onClose } = await tourWith(control, tag);
    await press("ArrowRight", target);
    expect(step()).toBe("01");
    // Escape still leaves the tour from there.
    await press("Escape", target);
    expect(onClose).toHaveBeenCalled();
  });
});
