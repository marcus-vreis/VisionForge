import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { CvCard } from "./CvCard";

function render(blockedReason: string | null, t = pt) {
  const lang = { lang: t === pt ? ("pt" as const) : ("en" as const), t, locale: "pt-BR", setLang: () => { } };
  return renderToStaticMarkup(
    <LanguageContext.Provider value={lang}>
      <CvCard accent="#abc" onCv={() => { }} blockedReason={blockedReason} />
    </LanguageContext.Provider>,
  );
}

describe("CvCard", () => {
  it("runs from the bottom button when nothing blocks it", () => {
    const html = render(null);
    expect(html).not.toContain("data-cv-blocked");
    expect(html).not.toMatch(/<fieldset disabled=""/);
    expect(html).toContain(pt.cvCard.summary(5));
  });

  it("is disabled and says why when the form blocks the K-fold (ADR-270)", () => {
    for (const t of [pt, en]) {
      const reason = t.detectionPanel.dataset.kfoldNeedsFolder;
      const html = render(reason, t);
      expect(html).toMatch(/<fieldset disabled=""/);
      expect(html).toMatch(new RegExp(`<p role="note" data-cv-blocked=""[^>]*>${reason.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}</p>`));
      expect(html).toContain(`>${t.cvCard.unavailable}</div>`);
      expect(html).not.toContain(t.cvCard.summary(5));
    }
  });
});
