import { useEffect, useState } from "react";

import { fetchOwnCheckpoints, type OwnCheckpoint } from "../api/client";
import { useI18n } from "../i18n/useT";
import {
  checkpointOptionText,
  chosenCheckpoint,
  onCheckpointsChanged,
} from "../lib/own-checkpoints";
import { useStepNav } from "../lib/steps";

type Load = "loading" | "ready" | "failed";

const NOTE = {
  fontFamily: "var(--font-mono)",
  fontSize: 10,
  color: "var(--vf-text-muted)",
} as const;

interface ViewProps {
  load: Load;
  checkpoints: readonly OwnCheckpoint[];
  truncated: boolean;
  /** The path now in the weights field. */
  value: string;
  onPick: (path: string) => void;
}

/** The select of the person's own checkpoints, or the sentence that explains
 *  where they come from when there are none (ADR-258). */
export function OwnCheckpointChooserView({
  load,
  checkpoints,
  truncated,
  value,
  onPick,
}: ViewProps) {
  const { t, locale } = useI18n();
  const words = t.paramPanel.weights.own;
  if (load === "loading") return <span style={NOTE}>{words.loading}</span>;
  if (load === "failed") {
    return (
      <span role="alert" style={NOTE}>
        {words.failed}
      </span>
    );
  }
  if (checkpoints.length === 0) {
    return (
      <span data-own-checkpoints-empty style={NOTE}>
        {words.empty}
      </span>
    );
  }
  const chosen = chosenCheckpoint(checkpoints, value);
  return (
    <div data-own-checkpoints style={{ display: "flex", flexDirection: "column", gap: 4 }}>
      <select
        aria-label={words.label}
        value={chosen?.path ?? ""}
        onChange={(e) => {
          if (e.target.value !== "") onPick(e.target.value);
        }}
        style={{
          padding: "8px 12px",
          background: "rgb(var(--lt-shade, 0 0 0) / 0.30)",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 8,
          fontFamily: "var(--font-mono)",
          fontSize: 12,
          color: "var(--vf-text)",
        }}
      >
        <option value="">{words.choose}</option>
        {checkpoints.map((c) => (
          <option key={c.path} value={c.path}>
            {checkpointOptionText(c, words, locale)}
          </option>
        ))}
      </select>
      {truncated && <span style={NOTE}>{words.truncated}</span>}
    </div>
  );
}

/** Loads the person's checkpoints for `task` and offers them in the weights
 *  field of a server, where the native file dialog is closed.
 *
 *  The panel keeps every step mounted, so the list is read again each time the
 *  Modelo step of `stepKey` opens and whenever a run finishes, not only once
 *  with the page. */
export function OwnCheckpointChooser({
  task,
  stepKey,
  value,
  onPick,
}: {
  task: string;
  /** The panel's key in the step navigation; without it the list loads on mount. */
  stepKey?: string;
  value: string;
  onPick: (path: string) => void;
}) {
  const [load, setLoad] = useState<Load>("loading");
  const [checkpoints, setCheckpoints] = useState<OwnCheckpoint[]>([]);
  const [truncated, setTruncated] = useState(false);
  const nav = useStepNav();
  const shown = stepKey === undefined || nav === null || nav.stepFor(stepKey) === "model";
  const [version, setVersion] = useState(0);

  useEffect(() => onCheckpointsChanged(() => setVersion((n) => n + 1)), []);

  useEffect(() => {
    if (!shown) return;
    let alive = true;
    fetchOwnCheckpoints(task)
      .then((body) => {
        if (!alive) return;
        setCheckpoints(body.checkpoints);
        setTruncated(body.truncated);
        setLoad("ready");
      })
      .catch(() => {
        if (alive) setLoad("failed");
      });
    return () => {
      alive = false;
    };
  }, [task, shown, version]);

  return (
    <OwnCheckpointChooserView
      load={load}
      checkpoints={checkpoints}
      truncated={truncated}
      value={value}
      onPick={onPick}
    />
  );
}
