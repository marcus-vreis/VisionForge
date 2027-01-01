import { useT } from "../i18n/useT";
import { statusColor } from "../lib/run-status-color";

/** Why a failed run failed (ADR-182): the message run.json recorded, as the
 *  server hands it over: no traceback, and the local paths it recognizes cut to
 *  the final name (ADR-174). */
export function RunFailure({ cause }: { cause: string }) {
  const t = useT();
  return (
    <div
      data-run-failure
      style={{ fontSize: 13, lineHeight: 1.5, color: "var(--vf-text-dim)", overflowWrap: "anywhere" }}
    >
      <span style={{ color: statusColor("failed") }}>{t.runDetail.failureCause}</span>
      <div style={{ whiteSpace: "pre-wrap" }}>{cause}</div>
    </div>
  );
}
