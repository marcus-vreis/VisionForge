import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";

import { LanguageContext } from "../i18n/context";
import { pt } from "../i18n/pt";
import { LOCAL_SESSION, ROUTE, setSession, type Session } from "../lib/session";
import { CustomTaskManageCard } from "./CustomTaskManageCard";

const lang = { lang: "pt" as const, t: pt, locale: "pt-BR", setLang: () => {} };

/** A server that runs a person's own code: hiding is open, deleting by key is not. */
const OWN_CODE_SERVER: Session = {
  ...LOCAL_SESSION,
  server_mode: true,
  user: "ana@lab.org",
  user_code: true,
  closed: [ROUTE.customTaskDelete],
};

function render(): string {
  return renderToStaticMarkup(
    <LanguageContext.Provider value={lang}>
      <CustomTaskManageCard taskKey="leaf" label="Leaf" onRemoved={() => {}} defaultOpen />
    </LanguageContext.Provider>,
  );
}

afterEach(() => setSession(LOCAL_SESSION));

describe("the custom task's manage card", () => {
  it("offers hiding and deleting on a local install", () => {
    const html = render();
    expect(html).toContain(pt.customTaskManage.hide);
    expect(html).toContain(pt.customTaskManage.hideTitle);
    expect(html).toContain(pt.customTaskManage.delete);
  });

  it("offers hiding but not deleting by key where a person's own code runs (ADR-255)", () => {
    setSession(OWN_CODE_SERVER);
    const html = render();
    expect(html).toContain(pt.customTaskManage.hide);
    expect(html).toContain(pt.customTaskManage.hideTitleServer);
    expect(html).not.toContain(pt.customTaskManage.delete);
    expect(html).not.toContain(pt.customTaskManage.deleteNote);
  });

  it("is absent where hiding is closed", () => {
    setSession({ ...OWN_CODE_SERVER, closed: [ROUTE.customTaskManage, ROUTE.customTaskDelete] });
    expect(render()).toBe("");
  });
});
