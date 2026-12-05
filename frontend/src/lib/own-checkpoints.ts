import type { OwnCheckpoint } from "../api/client";
import { diskSize } from "./session";

/** The tasks whose weights field takes a checkpoint; anomaly has none. */
export type CheckpointTask = "classification" | "regression" | "segmentation" | "detection";

/** The `<option>` text of one checkpoint: where it sits, where it came from,
 *  its size and its date, so two files named `best_model.pth` tell apart. */
export function checkpointOptionText(
  entry: OwnCheckpoint,
  words: { run: string; dataset: string },
  locale: string,
): string {
  const origin = entry.source === "run" ? words.run : words.dataset;
  const date = new Date(entry.modified_at * 1000).toLocaleDateString(locale);
  return `${entry.label} · ${origin} · ${diskSize(entry.size_bytes, locale)} · ${date}`;
}

/** The entry whose path is `value`, or null when the field holds something typed. */
export function chosenCheckpoint(
  entries: readonly OwnCheckpoint[],
  value: string,
): OwnCheckpoint | null {
  return entries.find((e) => e.path === value) ?? null;
}

// Every step of a panel stays mounted (StepShell), so the chooser loaded its
// list once, with the page, and a run that finished later saved a checkpoint it
// never showed until a reload. A finished run announces it here.
const changes = new EventTarget();
const CHANGED = "changed";

/** Says that the person's checkpoints may have changed: a run has finished. */
export function announceCheckpointsChanged(): void {
  changes.dispatchEvent(new Event(CHANGED));
}

/** Calls `listener` on every announcement; returns the call that stops it. */
export function onCheckpointsChanged(listener: () => void): () => void {
  changes.addEventListener(CHANGED, listener);
  return () => changes.removeEventListener(CHANGED, listener);
}

/** True when the chooser is shown: a server whose native picker is closed. */
export function offersOwnCheckpoints(serverMode: boolean, pickerOpen: boolean): boolean {
  return serverMode && !pickerOpen;
}
