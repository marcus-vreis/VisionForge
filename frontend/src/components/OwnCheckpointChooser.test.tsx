import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { OwnCheckpoint } from "../api/client";
import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { OwnCheckpointChooserView } from "./OwnCheckpointChooser";

const lang = { lang: "pt" as const, t: pt, locale: "pt-BR", setLang: () => {} };
const RUN: OwnCheckpoint = {
  path: "/srv/ana/models/pets_1/best_model.pth",
  label: "models/pets_1/best_model.pth",
  source: "run",
  size_bytes: 2048,
  modified_at: 1_764_460_800,
};
const SENT: OwnCheckpoint = {
  ...RUN,
  path: "/srv/ana/datasets/x/w.pth",
  label: "datasets/x/w.pth",
  source: "dataset",
};

function view(fields: Partial<Parameters<typeof OwnCheckpointChooserView>[0]> = {}): string {
  return renderToStaticMarkup(
    <LanguageContext.Provider value={lang}>
      <OwnCheckpointChooserView
        load="ready"
        checkpoints={[RUN, SENT]}
        truncated={false}
        value=""
        onPick={() => {}}
        {...fields}
      />
    </LanguageContext.Provider>,
  );
}

describe("the chooser of the person's own checkpoints (ADR-258)", () => {
  it("offers each checkpoint as an option with its path as the value", () => {
    const markup = view();
    expect(markup).toContain(`aria-label="${pt.paramPanel.weights.own.label}"`);
    expect(markup).toContain(`value="${RUN.path}"`);
    expect(markup).toContain(`value="${SENT.path}"`);
    expect(markup).toContain(pt.paramPanel.weights.own.choose);
    expect(markup).not.toContain(pt.paramPanel.weights.own.truncated);
  });

  it("selects the option the field already holds", () => {
    const markup = view({ value: SENT.path });
    expect(markup).toMatch(new RegExp(`<option value="${SENT.path}"[^>]*selected`));
  });

  it("explains where checkpoints come from when there are none", () => {
    const markup = view({ checkpoints: [] });
    expect(markup).toContain("data-own-checkpoints-empty");
    expect(markup).toContain(pt.paramPanel.weights.own.empty);
    expect(markup).not.toContain("<select");
  });

  it("says so while loading, when it cannot list, and when the list was cut", () => {
    expect(view({ load: "loading", checkpoints: [] })).toContain(pt.paramPanel.weights.own.loading);
    const failed = view({ load: "failed", checkpoints: [] });
    expect(failed).toContain(pt.paramPanel.weights.own.failed);
    expect(failed).toContain('role="alert"');
    expect(view({ truncated: true })).toContain(pt.paramPanel.weights.own.truncated);
  });

  it("has the empty-state sentence in both languages", () => {
    expect(pt.paramPanel.weights.own.empty).toMatch(/treinos/);
    expect(en.paramPanel.weights.own.empty).toMatch(/runs/);
  });
});
