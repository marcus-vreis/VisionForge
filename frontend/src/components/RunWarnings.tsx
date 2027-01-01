import { useT } from "../i18n/useT";
import { STOPPED_COLOR } from "../lib/unit-status";
import type { RunWarning } from "../types/run";

/** What a run warned about, one entry each (ADR-099).
 *
 * A code the interface knows gets a heading in its language; the message, with
 * the numbers of that run, comes as run.json recorded it. A code it does not
 * know (a newer server, a researcher's own task) shows the message alone.
 */
export function RunWarnings({ warnings }: { warnings: readonly RunWarning[] }) {
  const t = useT();
  const headings = new Map(Object.entries(t.runDetail.warnings.byCode));
  return (
    <ul style={{ listStyle: "none", margin: 0, padding: 0, display: "flex", flexDirection: "column", gap: 10 }}>
      {warnings.map((warning, index) => {
        const heading = headings.get(warning.code);
        return (
          <li
            key={index}
            data-run-warning={warning.code}
            style={{ fontSize: 13, lineHeight: 1.5, color: "var(--vf-text-dim)", overflowWrap: "anywhere" }}
          >
            <span style={{ color: STOPPED_COLOR }}>⚠ {heading}</span>
            {heading ? <div>{warning.message}</div> : warning.message}
          </li>
        );
      })}
    </ul>
  );
}
