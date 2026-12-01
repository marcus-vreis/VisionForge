/** Sending a person's own task file to a shared server (ADR-255).
 *
 * The checks here only save a round trip: the server judges the name and the
 * size again. What they must not do is let a file reach the network that the
 * server is certain to refuse.
 */
import { ApiError, type CustomSources } from "../api/client";
import type { Dict } from "../i18n/pt";

export const MAX_TASK_FILE_BYTES = 256 * 1024;
export const MAX_TASK_FILES = 32;
export const TASK_FILE_NAME = /^[a-z][a-z0-9_]{0,39}$/;

export type FileProblem = "extension" | "name" | "empty" | "size";

/** The name a file is kept under: its stem, lowercased. */
export function taskFileStem(fileName: string): string {
  return fileName.replace(/\.py$/i, "").toLowerCase();
}

/** What is wrong with a file before it is sent, or null when nothing is. */
export function taskFileProblem(fileName: string, size: number): FileProblem | null {
  if (!/\.py$/i.test(fileName)) return "extension";
  if (!TASK_FILE_NAME.test(taskFileStem(fileName))) return "name";
  if (size === 0) return "empty";
  if (size > MAX_TASK_FILE_BYTES) return "size";
  return null;
}

/** The part of a `File` the send reads; a test hands in a plain object. */
export interface TaskFileLike {
  name: string;
  size: number;
  text: () => Promise<string>;
}

export type SendOutcome =
  | { kind: "sent"; name: string; listing: CustomSources }
  | { kind: "invalid"; problem: FileProblem; name: string }
  | { kind: "refused"; status: number; detail: string }
  | { kind: "failed"; detail: string };

/** Check, read and send one file. `put` is injected so the checks can be tested
 *  without a server; nothing reaches it for a file that fails the checks. */
export async function sendTaskFile(
  file: TaskFileLike,
  put: (name: string, source: string) => Promise<CustomSources>,
): Promise<SendOutcome> {
  const name = taskFileStem(file.name);
  const problem = taskFileProblem(file.name, file.size);
  if (problem) return { kind: "invalid", problem, name };
  try {
    const listing = await put(name, await file.text());
    return { kind: "sent", name, listing };
  } catch (e) {
    if (e instanceof ApiError) return { kind: "refused", status: e.status, detail: e.message };
    return { kind: "failed", detail: e instanceof Error ? e.message : String(e) };
  }
}

/** The file name a stored task file is shown under. */
export function taskFileLabel(name: string): string {
  return `${name}.py`;
}

/** The tasks the file `name` (without `.py`) registers, in the index's order. */
export function tasksOf(listing: CustomSources, name: string): CustomSources["tasks"] {
  const file = taskFileLabel(name);
  return listing.tasks.filter((task) => task.source === file);
}

/** What the screen says about a send that did not keep the file. */
export interface Problem {
  headline: string;
  detail: string | null;
}

const KIB = 1024;

/** The words for a send that was stopped, or that the server refused. */
export function problemOf(
  words: Dict["ownTaskFiles"],
  fileName: string,
  outcome: Exclude<SendOutcome, { kind: "sent" }>,
): Problem {
  if (outcome.kind === "invalid") {
    const limit = `${MAX_TASK_FILE_BYTES / KIB} KiB`;
    const headline =
      outcome.problem === "extension"
        ? words.invalidExtension(fileName)
        : outcome.problem === "name"
          ? words.invalidName(outcome.name)
          : outcome.problem === "empty"
            ? words.invalidEmpty(fileName)
            : words.invalidSize(fileName, limit);
    return { headline, detail: null };
  }
  if (outcome.kind === "failed") return { headline: words.failed, detail: outcome.detail };
  const headline =
    outcome.status === 422
      ? words.rejected
      : outcome.status === 507
        ? words.quotaFull
        : outcome.status === 429
          ? words.busy
          : words.failed;
  return { headline, detail: outcome.detail };
}
