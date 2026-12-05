import { describe, expect, it } from "vitest";

import type { OwnCheckpoint } from "../api/client";
import {
  announceCheckpointsChanged,
  checkpointOptionText,
  chosenCheckpoint,
  offersOwnCheckpoints,
  onCheckpointsChanged,
} from "./own-checkpoints";

const RUN: OwnCheckpoint = {
  path: "/srv/p/ana/models/pets_1/best_model.pth",
  label: "models/pets_1/best_model.pth",
  source: "run",
  size_bytes: 12 * 1024 ** 2,
  modified_at: 1_764_460_800,
};
const SENT: OwnCheckpoint = { ...RUN, path: "/srv/p/ana/datasets/x/w.pth", label: "datasets/x/w.pth", source: "dataset" };
const WORDS = { run: "treino", dataset: "dataset" };

describe("the checkpoint chooser's logic (ADR-258)", () => {
  it("words each option with its place, origin, size and date", () => {
    const text = checkpointOptionText(RUN, WORDS, "pt-BR");
    expect(text).toContain("models/pets_1/best_model.pth");
    expect(text).toContain("treino");
    expect(text).toContain("12,0 MB");
    expect(text).toContain(new Date(RUN.modified_at * 1000).toLocaleDateString("pt-BR"));
    expect(checkpointOptionText(SENT, WORDS, "pt-BR")).toContain("· dataset ·");
  });

  it("finds the entry the field holds, and none for a typed path", () => {
    expect(chosenCheckpoint([RUN, SENT], SENT.path)).toBe(SENT);
    expect(chosenCheckpoint([RUN, SENT], "/typed/by/hand.pth")).toBeNull();
    expect(chosenCheckpoint([RUN], "")).toBeNull();
  });

  it("offers the list only on a server whose native picker is closed", () => {
    expect(offersOwnCheckpoints(true, false)).toBe(true);
    expect(offersOwnCheckpoints(true, true)).toBe(false);
    expect(offersOwnCheckpoints(false, true)).toBe(false);
    expect(offersOwnCheckpoints(false, false)).toBe(false);
  });
});

describe("a finished run tells the chooser to list again (aceite 2026-12-05)", () => {
  it("calls every listener once per announcement, until it unsubscribes", () => {
    let first = 0;
    let second = 0;
    const stopFirst = onCheckpointsChanged(() => (first += 1));
    const stopSecond = onCheckpointsChanged(() => (second += 1));

    announceCheckpointsChanged();
    stopFirst();
    announceCheckpointsChanged();
    stopSecond();
    announceCheckpointsChanged();

    expect([first, second]).toEqual([1, 2]);
  });
});
