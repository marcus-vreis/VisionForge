/**
 * Pydantic words a model-level check as "Value error, <message>"; the prefix is
 * the library's, not the server's message, and means nothing to the user.
 */
export function validationMessage(msg: string): string {
  return msg.replace(/^Value error, /, "");
}

/** The reason one entry of a 422 gives; empty when it has none to read. */
export function validationReason(entry: unknown): string {
  const msg = (entry as { msg?: unknown } | null)?.msg;
  return typeof msg === "string" ? validationMessage(msg).trim() : "";
}

/** The field one entry names, without the `body` in front; empty when it names
 *  none: a check of the whole config, or an entry with no `loc`. */
export function validationField(entry: unknown): string[] {
  const loc = (entry as { loc?: unknown } | null)?.loc;
  return Array.isArray(loc) ? loc.filter((part) => part !== "body").map(String) : [];
}

/** The reasons of a 422 as one line, each once; empty when it gave none. */
export function validationSummary(errors: readonly unknown[]): string {
  const reasons = errors
    .map(validationReason)
    .filter((msg) => msg !== "");
  const once = [...new Set(reasons)];
  return once
    .map((msg, i) => (i < once.length - 1 ? msg.replace(/\.$/, "") : msg))
    .join("; ");
}
