/**
 * The "Resultados" tab, rendered to markup: which card, charts and table the
 * events put on the page. The drawing itself is the browser check's.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { storySpecFor, type StorySpec } from "../lib/story-family";
import type { TrainingEvent } from "../types/run";
import { LiveResults } from "./LiveResults";

const classification = storySpecFor("classification", { model: { name: "resnet18" } });

function render(events: TrainingEvent[], spec: StorySpec = classification, lang: "pt" | "en" = "pt") {
  return renderToStaticMarkup(
    <LanguageContext.Provider
      value={{
        lang,
        t: lang === "pt" ? pt : en,
        locale: lang === "pt" ? "pt-BR" : "en-US",
        setLang: () => {},
      }}
    >
      <LiveResults events={events} spec={spec} accent="oklch(0.74 0.18 22)" />
    </LanguageContext.Provider>,
  );
}

function epoch(n: number, valLoss: number, extra: Record<string, unknown> = {}): TrainingEvent {
  return {
    event: "epoch_end",
    epoch: n,
    total_epochs: 3,
    train_loss: 1 / n,
    val_loss: valLoss,
    val_accuracy: 0.5 + n / 10,
    ...extra,
  } as TrainingEvent;
}

describe("LiveResults", () => {
  it("waits for the first epoch before drawing anything", () => {
    const html = render([{ event: "start", total_epochs: 3 }]);
    expect(html).toContain(pt.liveResults.empty);
    expect(html).not.toContain("<svg");
  });

  it("keeps the trainings already closed while the next one runs its first epoch", () => {
    const trial = (index: number, event: string, extra = {}) =>
      ({ event, trial_index: index, total_trials: 2, ...extra }) as TrainingEvent;
    const html = render([
      trial(0, "trial_start", { overrides: { "training.learning_rate": 0.01 }, seed: 1 }),
      epoch(1, 0.4),
      trial(0, "trial_end", { total_epochs: 1 }),
      trial(1, "trial_start", { overrides: { "training.learning_rate": 0.1 }, seed: 1 }),
    ]);
    expect(html).toContain(pt.liveResults.empty);
    expect(html).toContain(pt.liveResults.unitsTitle);
    expect(html).toContain("0.01");
    expect(html).not.toContain("<svg");
  });

  it("says PatchCore has no epochs instead of waiting for one", () => {
    const spec = storySpecFor("anomaly", { model: { name: "patchcore" } });
    const html = render([{ event: "phase", label: "memory_bank", done: 1, total: 4 }], spec);
    expect(html).toContain(pt.liveResults.noEpochsPatchcore);
  });

  it("names the epoch of the saved checkpoint and marks it on the charts", () => {
    const html = render([epoch(1, 0.9), epoch(2, 0.3), epoch(3, 0.5)], classification, "en");
    expect(html).toContain(en.liveResults.best(2, en.compareRuns.curves.val_loss, "0.3000"));
    expect(html).toContain(en.compareRuns.direction.lower);
    // One marker per chart: the loss and the headline metric.
    expect(html.match(/data-best-epoch="2"/g)).toHaveLength(2);
    expect(html).toContain(`aria-label="${en.compareRuns.curves.val_accuracy}"`);
  });

  it("draws the curves of the trial in flight and lists the closed ones", () => {
    const html = render([
      { event: "trial_start", trial_index: 0, total_trials: 2, overrides: { lr: 0.1 }, seed: 7 },
      epoch(1, 0.8),
      epoch(2, 0.6),
      { event: "trial_end", trial_index: 0, total_trials: 2, total_epochs: 2 },
      { event: "trial_start", trial_index: 1, total_trials: 2, overrides: { lr: 0.01 }, seed: 7 },
      epoch(1, 0.7),
    ]);
    expect(html).toContain(pt.liveResults.unitsTitle);
    expect(html).toContain("lr=0.1");
    expect(html).toContain(pt.liveResults.bestShort(2, pt.compareRuns.curves.val_loss, "0.6000"));
    // The card is the running trial's, not the sweep's best.
    expect(html).toContain(pt.liveResults.best(1, pt.compareRuns.curves.val_loss, "0.7000"));
    expect(html).not.toContain("lr=0.01");
  });

  it("draws a number that never moved as one level line with one label", () => {
    const flat = [1, 2, 3].map((n) => ({ ...epoch(n, 0.5 - n / 10), val_accuracy: 1 })) as TrainingEvent[];
    const html = render(flat);
    const accuracy = html.slice(html.indexOf(`aria-label="${pt.compareRuns.curves.val_accuracy}"`));
    expect(accuracy.match(/>1\.0000</g)).toHaveLength(1);
  });

  it("states no best epoch for a researcher's own task", () => {
    const spec = storySpecFor("custom:my_task", {});
    const html = render([epoch(1, 0.4), epoch(2, 0.2)], spec);
    expect(html).not.toContain(pt.liveResults.bestNote);
    expect(html).toContain("<svg");
  });

  it("warns of overfitting from the reported losses", () => {
    const events = [
      { event: "epoch_end", epoch: 1, total_epochs: 5, train_loss: 0.9, val_loss: 0.5, val_accuracy: 0.6 },
      { event: "epoch_end", epoch: 2, total_epochs: 5, train_loss: 0.7, val_loss: 0.6, val_accuracy: 0.6 },
      { event: "epoch_end", epoch: 3, total_epochs: 5, train_loss: 0.5, val_loss: 0.7, val_accuracy: 0.6 },
      { event: "epoch_end", epoch: 4, total_epochs: 5, train_loss: 0.3, val_loss: 0.8, val_accuracy: 0.6 },
    ] as TrainingEvent[];
    expect(render(events)).toContain(pt.trainingStory.overfitting(2));
  });

  it("charts the learning rate the epochs reported", () => {
    const html = render([epoch(1, 0.9, { lr: 0.1 }), epoch(2, 0.8, { lr: 0.05 })]);
    expect(html).toContain(`aria-label="${pt.liveResults.lrChart}"`);
  });

  it("leaves the rate out for a server that does not send it", () => {
    const html = render([epoch(1, 0.9), epoch(2, 0.8)]);
    expect(html).not.toContain(`aria-label="${pt.liveResults.lrChart}"`);
  });

  it("shows the latest epoch's confusion matrix", () => {
    const html = render([
      epoch(1, 0.9, { confusion: { classes: ["ok", "defeito"], matrix: [[5, 1], [2, 7]] } }),
      epoch(2, 0.8, { confusion: { classes: ["ok", "defeito"], matrix: [[6, 0], [1, 8]] } }),
    ]);
    expect(html).toContain('data-confusion="matrix"');
    expect(html).toContain(pt.liveResults.confusionTitle(2));
    expect(html).toContain('title="defeito → ok: 1"');
    expect(html).not.toContain('title="defeito → ok: 2"');
  });

  it("shows the best epoch's matrix beside the latest when they differ", () => {
    const html = render([
      epoch(1, 0.5, { confusion: { classes: ["ok", "defeito"], matrix: [[6, 0], [1, 8]] } }),
      epoch(2, 0.8, { confusion: { classes: ["ok", "defeito"], matrix: [[5, 1], [2, 7]] } }),
    ]);
    expect(html).toContain(pt.liveResults.confusionTitle(2));
    expect(html).toContain(pt.liveResults.confusionBestTitle(1));
    expect(html.match(/data-confusion="matrix"/g)).toHaveLength(2);
    expect(html).toContain('title="defeito → ok: 1"');
    expect(html).toContain('title="defeito → ok: 2"');
  });

  it("draws one matrix, named as both, when the latest epoch is the best", () => {
    const html = render([
      epoch(1, 0.9, { confusion: { classes: ["ok", "defeito"], matrix: [[5, 1], [2, 7]] } }),
      epoch(2, 0.8, { confusion: { classes: ["ok", "defeito"], matrix: [[6, 0], [1, 8]] } }),
    ]);
    expect(html.match(/data-confusion="matrix"/g)).toHaveLength(1);
    expect(html).toContain(pt.liveResults.confusionLatestIsBest(2));
  });

  it("charts macro F1 and the recall of each class from the epochs' matrices", () => {
    const html = render([
      epoch(1, 0.9, { confusion: { classes: ["ok", "defeito"], matrix: [[5, 1], [2, 7]] } }),
      epoch(2, 0.8, { confusion: { classes: ["ok", "defeito"], matrix: [[6, 0], [1, 8]] } }),
    ]);
    expect(html).toContain(`aria-label="${pt.liveResults.f1Chart}"`);
    expect(html).toContain(`aria-label="${pt.liveResults.recallChart}"`);
  });

  it("draws neither derived chart without a matrix", () => {
    const html = render([epoch(1, 0.9), epoch(2, 0.8)]);
    expect(html).not.toContain(`aria-label="${pt.liveResults.f1Chart}"`);
    expect(html).not.toContain(`aria-label="${pt.liveResults.recallChart}"`);
  });

  it("says how many classes the recall chart leaves out", () => {
    const classes = Array.from({ length: 10 }, (_, i) => `c${i}`);
    const matrix = classes.map((_, i) => classes.map((_, j) => (i === j ? 5 : 0)));
    const html = render([epoch(1, 0.9, { confusion: { classes, matrix } })]);
    expect(html).toContain(pt.liveResults.recallOmitted(8, 2));
  });

  it("lists the most frequent mistakes when there are too many classes", () => {
    const classes = Array.from({ length: 31 }, (_, i) => `c${i}`);
    const html = render([epoch(1, 0.9, { confusion: { classes, top: [[5, 7, 3]] } })]);
    expect(html).toContain('data-confusion="top"');
    expect(html).toContain(pt.liveResults.topRow("c5", "c7"));
  });

  it("draws no confusion for a task that does not send one", () => {
    expect(render([epoch(1, 0.9)])).not.toContain("data-confusion");
  });

  it("shows the unit's latest Grad-CAM with what each image was read as", () => {
    const html = render([
      epoch(1, 0.9),
      {
        event: "insight",
        kind: "gradcam",
        epoch: 1,
        best: true,
        images: [
          { path: "outputs/models/r/insights/latest/0.png", true_class: "ok", predicted_class: "ok" },
          { path: "outputs/models/r/insights/latest/1.png", true_class: "ok", predicted_class: "defeito" },
        ],
      },
    ]);
    expect(html).toContain('data-insight="gradcam"');
    expect(html).toContain(pt.liveResults.gradcamTitle(1, true));
    expect(html).toContain("/artifacts/outputs/models/r/insights/latest/1.png?epoch=1");
    expect(html).toContain(pt.liveResults.gradcamCaption("ok", "defeito"));
  });

  it("groups the gallery by the images' true class", () => {
    const image = (n: number, cls: string) => ({
      path: `outputs/models/r/insights/latest/${n}.png`,
      true_class: cls,
      predicted_class: cls,
    });
    const html = render([
      epoch(1, 0.9),
      {
        event: "insight",
        kind: "gradcam",
        epoch: 1,
        best: false,
        images: [image(0, "gato"), image(1, "cachorro"), image(2, "gato")],
      },
    ]);
    expect(html).toContain(pt.liveResults.gradcamClass("gato", 2));
    expect(html).toContain(pt.liveResults.gradcamClass("cachorro", 1));
    // Classes in name order: cachorro before gato.
    expect(html.indexOf('data-gradcam-class="cachorro"')).toBeLessThan(
      html.indexOf('data-gradcam-class="gato"'),
    );
  });

  it("shows no gallery for a run that did not ask for one", () => {
    expect(render([epoch(1, 0.9)])).not.toContain("data-insight");
  });
});
