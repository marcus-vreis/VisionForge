/**
 * The tabs of the training sheet (ADR-118), rendered to markup: the setup has no
 * DOM, so what is read is which tab is open and what each one puts on the page.
 * Clicking is the browser check's.
 */
import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { prerenderToNodeStream } from "react-dom/static";
import { describe, expect, it } from "vitest";

import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { storySpecFor } from "../lib/story-family";
import type { SheetTab } from "../lib/training-story";
import type { RunStatus, TrainingEvent } from "../types/run";
import { TrainingOverlay } from "./TrainingOverlay";

const running: RunStatus = { status: "running", run_id: "run-1", error: null };
const events: TrainingEvent[] = [
  { event: "start", total_epochs: 4 },
  {
    event: "epoch_end",
    epoch: 1,
    total_epochs: 4,
    train_loss: 0.7,
    val_loss: 0.8,
    val_accuracy: 0.5,
  },
];

function sheetElement(lang: "pt" | "en", tab: SheetTab, visible = true, status = running) {
  return (
    <LanguageContext.Provider
      value={{
        lang,
        t: lang === "pt" ? pt : en,
        locale: lang === "pt" ? "pt-BR" : "en-US",
        setLang: () => {},
      }}
    >
      <TrainingOverlay
        status={status}
        progressEvents={events}
        visible={visible}
        taskAccent="oklch(0.74 0.18 22)"
        taskLabel="Classificação"
        taskKey="classification"
        story={storySpecFor("classification", { model: { name: "vit_b_16" } })}
        tab={tab}
        onTabChange={() => {}}
        onClose={() => {}}
      />
    </LanguageContext.Provider>
  );
}

function sheet(lang: "pt" | "en", tab: SheetTab, visible = true, status = running) {
  return renderToStaticMarkup(sheetElement(lang, tab, visible, status));
}

/** The markup once every lazy tab has loaded (GUI-12): "Como funciona" is its
 *  own chunk, so a one-pass render would only hold its loading status. */
async function settled(element: ReactElement): Promise<string> {
  const { prelude } = await prerenderToNodeStream(element);
  let html = "";
  for await (const chunk of prelude) html += String(chunk);
  return html;
}

function storySheet(lang: "pt" | "en", visible = true) {
  return settled(sheetElement(lang, "story", visible));
}

describe("the training sheet's tabs", () => {
  it("offers the log, the results and 'Como funciona', in that order, and no separate code tab", () => {
    const html = sheet("pt", "log");
    expect(html).toContain('role="tablist"');
    const log = html.indexOf(`>${pt.trainingStory.logTab}<`);
    const results = html.indexOf(`>${pt.liveResults.tab}<`);
    const story = html.indexOf(`>${pt.trainingStory.tab}<`);
    expect(log).toBeGreaterThan(-1);
    expect(results).toBeGreaterThan(log);
    expect(story).toBeGreaterThan(results);
    expect(pt.trainingStory.tab).toBe("Código ao vivo");
    // The code lives in "Como funciona" now (the "Código" tab was merged into it).
    expect(html.match(/role="tab"/g)).toHaveLength(3);
    expect(html).not.toContain('id="training-tab-code"');
  });

  it("shows the live curves when the results are the open tab", () => {
    const html = sheet("pt", "results");
    expect(html).toMatch(/id="training-tab-results"[^>]*aria-selected="true"/s);
    expect(html).toContain('id="training-panel-results"');
    expect(html).toContain(pt.liveResults.best(1, pt.compareRuns.curves.val_loss, "0.8000"));
    expect(html).toContain(`aria-label="${pt.liveResults.lossChart}"`);
    // The log stays in the page, hidden; the story is not mounted.
    expect(html).toMatch(/id="training-panel-log"[^>]*hidden/s);
    expect(html).not.toContain("data-story-stage");
  });

  it("opens on the log, with the story left out until it is chosen", () => {
    const html = sheet("pt", "log");
    expect(html).toMatch(/id="training-tab-log"[^>]*aria-selected="true"/s);
    expect(html).toMatch(/id="training-tab-story"[^>]*aria-selected="false"/s);
    expect(html).toMatch(/id="training-tab-results"[^>]*aria-selected="false"/s);
    expect(html).not.toContain("data-story-stage");
    expect(html).not.toContain('id="training-panel-results"');
    expect(html).not.toContain("animateMotion");
    // The log is in the page and in view.
    expect(html).toContain("$ visionforge train --task classification");
    expect(html).not.toMatch(/id="training-panel-log"[^>]*hidden/);
  });

  it("shows the steps and the code when 'Como funciona' is open, and keeps the log in the page, hidden", async () => {
    const html = await storySheet("en");
    expect(html).toMatch(/id="training-tab-story"[^>]*aria-selected="true"/s);
    expect(html).toContain('data-story-stage="training"');
    // The epoch in flight: training or validation, which the stream cannot tell apart.
    expect(html).toMatch(/data-step="train" data-running="true"/);
    expect(html).toContain(en.codeTour.steps.train.text);
    // The code is asked of the server once the tab is on screen.
    expect(html).toContain(en.codeTour.loading);
    // The run's own model, not the tab's: a ViT is a transformer.
    expect(html).toContain('data-family="transformer"');
    expect(html).toMatch(/id="training-panel-log"[^>]*hidden/s);
    expect(html).toContain("$ visionforge train --task classification");
  });

  it("widens the sheet for the code and for the charts, and keeps the log narrow", async () => {
    expect(await storySheet("pt")).toContain("min(1080px, 100%)");
    expect(sheet("pt", "results")).toContain("min(1080px, 100%)");
    expect(sheet("pt", "results")).not.toContain("min(720px, 100%)");
    expect(sheet("pt", "log")).toContain("min(720px, 100%)");
    expect(sheet("pt", "log")).not.toContain("min(1080px, 100%)");
  });

  it.each(["queued", "running"] as const)("can be put away while the run is %s", (state) => {
    const actions = sheet("pt", "log", true, { ...running, status: state })
      .match(/<button[^>]*>[^<]*/g)!
      .filter((tag) => !tag.includes('role="tab"'));
    expect(actions.some((tag) => tag.endsWith(`>${pt.trainingOverlay.minimize}`))).toBe(true);
  });

  it("lets a minimized sheet's drawing stand still", async () => {
    expect(await storySheet("pt", true)).toContain("animateMotion");
    expect(await storySheet("pt", false)).not.toContain("animateMotion");
  });
});

describe("the training sheet without the server", () => {
  it.each([
    ["pt", pt],
    ["en", en],
  ] as const)("says it is reconnecting, not that the training failed (%s)", (lang, t) => {
    const html = sheet(lang, "log", true, { ...running, connection: "reconnecting" });
    expect(html).toContain(t.trainingOverlay.reconnecting);
    expect(html).toContain(t.trainingOverlay.reconnectingNote);
    expect(html).not.toContain(t.trainingOverlay.trainingFailed);
  });

  it("names a lost connection and that the panel resumes by itself", () => {
    const html = sheet("pt", "log", true, { ...running, connection: "lost" });
    expect(html).toContain(pt.trainingOverlay.connectionLost);
    expect(html).toContain(pt.trainingOverlay.connectionLostNote);
    expect(html).not.toContain(pt.trainingOverlay.trainingFailed);
  });

  it("drops the note once the server answers again", () => {
    const html = sheet("pt", "log");
    expect(html).not.toContain(pt.trainingOverlay.reconnectingNote);
    expect(html).toContain(pt.trainingOverlay.training("Classificação"));
  });
});

describe("a finished job whose History entry was not written (ADR-278)", () => {
  const completed: RunStatus = { status: "completed", run_id: "rep_1", error: null };
  const reason = "FileNotFoundError: [WinError 3] path too long";

  function finished(lang: "pt" | "en", report: Record<string, unknown>) {
    return renderToStaticMarkup(
      <LanguageContext.Provider
        value={{
          lang,
          t: lang === "pt" ? pt : en,
          locale: lang === "pt" ? "pt-BR" : "en-US",
          setLang: () => {},
        }}
      >
        <TrainingOverlay
          status={completed}
          progressEvents={events}
          visible
          taskAccent="oklch(0.74 0.18 22)"
          taskLabel="Ownt"
          taskKey="custom:ownt"
          report={report}
          tab="log"
          onTabChange={() => {}}
          onClose={() => {}}
        />
      </LanguageContext.Provider>,
    );
  }

  it("says so in the log, with the server's reason, in both languages", () => {
    const report = { report_dir: "/r", history_error: reason };
    expect(finished("pt", report)).toContain(
      `&gt; treino concluído, mas a entrada do Histórico não foi gravada: ${reason}`,
    );
    expect(finished("en", report)).toContain(
      `&gt; training complete, but the History entry was not written: ${reason}`,
    );
  });

  it("says nothing of the kind when the entry was written", () => {
    for (const report of [{ report_dir: "/r" }, { report_dir: "/r", history_error: null }]) {
      expect(finished("pt", report)).not.toContain("entrada do Histórico");
    }
  });
});
