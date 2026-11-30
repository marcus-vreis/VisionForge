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

/** True when the chooser is shown: a server whose native picker is closed. */
export function offersOwnCheckpoints(serverMode: boolean, pickerOpen: boolean): boolean {
  return serverMode && !pickerOpen;
}
