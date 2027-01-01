/**
 * Pydantic words a model-level check as "Value error, <message>"; the prefix is
 * the library's, not the server's message, and means nothing to the user.
 */
export function validationMessage(msg: string): string {
  return msg.replace(/^Value error, /, "");
}

/** The reasons of a 422 as one line, each once; empty when it gave none. */
export function validationSummary(errors: readonly { msg?: unknown }[]): string {
  const reasons = errors
    .map((e) => (typeof e.msg === "string" ? validationMessage(e.msg).trim() : ""))
    .filter((msg) => msg !== "");
  const once = [...new Set(reasons)];
  return once
    .map((msg, i) => (i < once.length - 1 ? msg.replace(/\.$/, "") : msg))
    .join("; ");
}
