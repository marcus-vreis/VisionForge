import { lazy, useEffect, useRef, useState } from "react";
import { ApiError, cancelQueuedRun, fetchQueue } from "../api/client";
import { driveConsentPrompt } from "../lib/drive-consent";
import { historyErrorOf } from "../lib/history-target";
import { findQueuedJob, isColabLane, laneAccount } from "../lib/queue-lanes";
import type { Dict } from "../i18n/pt";
import { useT } from "../i18n/useT";
import {
  awaitingReport,
  epochLoop,
  hasEnded,
  isCustomJob,
  stopMode,
  stopOutcome,
  stopSummary,
  stoppedFraction,
} from "../lib/run-control";
import { stopLogLine } from "../lib/stop-log";
import { logLinesFor, type LogLine } from "../lib/training-log";
import { GENERIC_STORY, type StorySpec } from "../lib/story-family";
import { phaseName } from "../lib/training-phase";
import { liveBatchFraction } from "../lib/training-progress";
import { SHEET_TABS, type SheetTab } from "../lib/training-story";
import { STOPPED_COLOR } from "../lib/unit-status";
import type { QueuedJobInfo, RunStatus, TrainingEvent } from "../types/run";
import { DriveConsentPrompt } from "./DriveConsentPrompt";
import { LiveResults } from "./LiveResults";
import { LazySurface } from "./ErrorBoundary";
import type { CodeSettings } from "../api/client";

// "Como funciona" (the run's steps, its code and the drawing) is a tab the log
// does not need: its own chunk, fetched the first time the tab opens (GUI-12).
const TrainingCodeTab = lazy(() =>
  import("./training-code/TrainingCodeTab").then((m) => ({ default: m.TrainingCodeTab })),
);

interface TrainingOverlayProps {
  status: RunStatus;
  progressEvents: TrainingEvent[];
  /** When false the overlay is hidden with CSS but stays MOUNTED, so logs and
   *  progress survive minimize/reopen instead of resetting. */
  visible: boolean;
  taskAccent: string;
  taskLabel: string;
  /** Active task key (classification/detection/…) — drives the CLI echo line. */
  taskKey: string;
  /** Ordered preprocessing filter names from the submitted config, if any. */
  pipelineSummary?: string[];
  /** Block key from config — drives the "multi-trial" banner. Empty/unknown → no banner. */
  blockKind?: string;
  /** For grid_search: total trials (cartesian product); for random_search: n_trials.
   *  Lets the overlay say "fila: N treinos" before the first SSE epoch arrives. */
  queueSize?: number;
  /** The run's result report once it is fetched. A multi-unit job names the unit
   *  the server cut in it, which settles whether the run was stopped. */
  report?: Record<string, unknown> | null;
  /** The result's own `stopped` marker: true when a stop cut the run, false when
   *  it cut nothing. Absent until the result is fetched, and from older servers. */
  stopped?: boolean | null;
  /** The run was submitted from a researcher's own task. Its sweeps and replicate
   *  sets are queued under a plain label, so the queue cannot say. */
  customRun?: boolean;
  /** Which drawing the "Como funciona" tab shows, recorded when the run was
   *  submitted: the sheet outlives the form it came from (ADR-118). */
  story?: StorySpec;
  /** What picks the branches of the code on "Como funciona"; null when the run's settings are unknown. */
  codeSettings?: CodeSettings | null;
  /** The tab of the sheet that is open. The log is the default, and the guide can
   *  ask for the other one, so the choice lives in the page. */
  tab: SheetTab;
  onTabChange: (tab: SheetTab) => void;
  onClose: () => void;
  onViewResults?: () => void;
}


/** Where a stop request stands. `requested` means the server accepted it, not
 *  that the run has ended: it still finishes its epoch (ADR-088). */
type StopPhase = "idle" | "confirming" | "sending" | "requested";

/** The stop state belongs to one run: a different `run_id` reads as idle. */
interface StopState {
  runId: string | null;
  phase: StopPhase;
  error: string | null;
}

/** Modal overlay shown while an experiment is running or just completed. */
export function TrainingOverlay({
  status,
  progressEvents,
  visible,
  taskAccent,
  taskLabel,
  taskKey,
  pipelineSummary,
  blockKind,
  queueSize,
  report = null,
  stopped = null,
  customRun = false,
  story = GENERIC_STORY,
  codeSettings = null,
  tab,
  onTabChange,
  onClose,
  onViewResults,
}: TrainingOverlayProps) {
  const t = useT();
  // The blocks that run several trainings in a row.
  const queueBlocks: Record<string, string> = {
    grid_search: t.paramPanel.blocks.gridSearch,
    random_search: t.paramPanel.blocks.randomSearch,
    model_comparison: t.trainingOverlay.blocks.modelComparison,
    cross_validation: t.trainingOverlay.blocks.crossValidation,
    replicates: t.trainingOverlay.blocks.replicates,
    // The queue names it by its route (ADR-193).
    "replicated-comparison": t.trainingOverlay.blocks.replicatedComparison,
  };
  const queueLabel = blockKind ? queueBlocks[blockKind] : undefined;
  const isRunning = status.status === "running";
  const isCompleted = status.status === "completed";
  const hasFailed = status.status === "failed";
  const isFinished = isCompleted || hasFailed;
  // Waiting for the GPU (ADR-075): no epochs will arrive yet, so the synthetic
  // progress crawl must stay off — a moving bar here would claim work that has
  // not begun.
  const isQueued = status.status === "queued";

  // Derive real progress from the most recent epoch_end event.
  const epochEvents = progressEvents.filter(
    (e): e is Extract<TrainingEvent, { event: "epoch_end" }> =>
      e.event === "epoch_end",
  );
  const startEvent = progressEvents.find(
    (e): e is Extract<TrainingEvent, { event: "start" }> => e.event === "start",
  );
  const latestEpoch = epochEvents.at(-1);
  const totalEpochs = latestEpoch?.total_epochs ?? startEvent?.total_epochs ?? 0;
  const currentEpoch = latestEpoch?.epoch ?? 0;

  // Multi-trial blocks (grid/random search) stream a trial_start before each
  // inner training and a trial_end after. Progress then spans all trials, not
  // just the active one's epochs.
  const trialStartEvents = progressEvents.filter(
    (e): e is Extract<TrainingEvent, { event: "trial_start" }> =>
      e.event === "trial_start",
  );
  const trialEndCount = progressEvents.filter(
    (e) => e.event === "trial_end",
  ).length;
  const latestTrialStart = trialStartEvents.at(-1);
  const totalTrials =
    latestEpoch?.total_trials ?? latestTrialStart?.total_trials ?? 0;
  const isMultiTrial = totalTrials > 1;
  const currentTrialIndex = latestTrialStart?.trial_index ?? 0;
  // Don't double-count: the just-finished trial's epochs are already folded
  // into trialEndCount, so only add an in-flight fraction for a live trial.
  const currentTrialDone = trialEndCount > currentTrialIndex;
  // Inside a long epoch: the latest batch report, when nothing newer came.
  const batchFraction = liveBatchFraction(progressEvents);
  const epochFraction =
    batchFraction ??
    (!currentTrialDone &&
    latestEpoch &&
    (latestEpoch.trial_index ?? 0) === currentTrialIndex &&
    totalEpochs > 0
      ? currentEpoch / totalEpochs
      : 0);

  // Trabalho longo que não é época. O PatchCore não tem épocas — ele extrai
  // features, monta um banco de memória e pontua, e o banco leva de minutos a
  // horas. Antes disso a barra ficava em 0% o caminho inteiro e só pulava para
  // 100% no fim, que é indistinguível de um processo travado.
  const phaseEvents = progressEvents.filter(
    (e): e is Extract<TrainingEvent, { event: "phase" }> => e.event === "phase",
  );
  const latestPhase = phaseEvents.at(-1);
  const phaseFraction =
    latestPhase && latestPhase.total > 0
      ? Math.min(1, latestPhase.done / latestPhase.total)
      : 0;

  // Fall back to synthetic crawl when SSE has not delivered an epoch yet.
  const [fakeProgress, setFakeProgress] = useState(0);
  const hasRealProgress =
    currentEpoch > 0 ||
    trialEndCount > 0 ||
    latestPhase !== undefined ||
    batchFraction !== null;
  const realProgress = isMultiTrial
    ? Math.min(1, (trialEndCount + epochFraction) / totalTrials)
    : batchFraction !== null
      ? batchFraction
      : // Sem época ainda, mas com fase em andamento: a fase é o progresso real
      // que existe. `totalEpochs` já vale 1 aqui (veio do evento `start`), então
      // sem esta preferência a conta daria 0/1 o tempo todo.
      latestEpoch === undefined && latestPhase
      ? phaseFraction
      : totalEpochs > 0
        ? currentEpoch / totalEpochs
        : 0;

  // The lines that are our own words are kept as functions of the dictionary, so
  // they follow a language switch made while the run is going.
  const [logs, setLogs] = useState<LogLine[]>([
    `$ visionforge train --task ${taskKey}`,
    (d) => d.trainingOverlay.initializing(status.run_id ?? "..."),
    (d) => d.trainingOverlay.loadingDataset,
  ]);
  const logRef = useRef<HTMLDivElement>(null);
  // Tracks which terminal status we already processed so the effect only runs once.
  const handledStatusRef = useRef<string | null>(null);

  // Synthetic progress crawl only while running and before real epochs arrive.
  useEffect(() => {
    if (!isRunning || hasRealProgress) return;
    const id = setInterval(() => {
      setFakeProgress((p) => Math.min(p + 0.004, 0.92));
    }, 2000);
    return () => clearInterval(id);
  }, [isRunning, hasRealProgress]);

  // Append the lines of the events that are new. A run opened mid-way receives
  // its history in a burst, so this walks them all rather than reading the latest
  // (ADR-159). The refs make a second strict-mode pass find nothing to add.
  const loggedEvents = useRef(0);
  const loggedPhase = useRef<string | null>(null);
  useEffect(() => {
    const { lines, phase } = logLinesFor(
      progressEvents.slice(loggedEvents.current),
      loggedPhase.current,
    );
    loggedEvents.current = progressEvents.length;
    loggedPhase.current = phase;
    if (lines.length === 0) return;
    // Deferred so it does not run synchronously inside the effect body (avoids
    // cascading renders); same pattern as the terminal-state effect. Not cleared:
    // the next batch must not cancel this one.
    setTimeout(() => setLogs((prev) => [...prev, ...lines].slice(-25)), 0);
  }, [progressEvents]);

  // Stopping the running job (ADR-088, ADR-111). Where a stop lands depends on
  // the kind of run, which the queue snapshot knows (`stop_at`) and this sheet
  // does not: read it once the run starts executing, and again until it is read
  // (a custom task is not offered the stop before the queue says which level it is).
  const runId = status.run_id;
  const drivePrompt = driveConsentPrompt(progressEvents);
  const [activeJob, setActiveJob] = useState<QueuedJobInfo | null>(null);
  const jobKnown = activeJob !== null && activeJob.run_id === runId;
  useEffect(() => {
    if (!isRunning || !runId || jobKnown) return;
    let alive = true;
    const read = () => {
      fetchQueue()
        .then((snap) => {
          // In whichever queue runs it: the local one or its Colab account's.
          const found = findQueuedJob(snap, runId);
          if (alive && found?.running) setActiveJob(found.job);
        })
        .catch(() => {
          // Unreadable queue: the mode falls back to what this sheet knows of
          // its own run (below), and the read is tried again.
        });
    };
    read();
    const id = setInterval(read, 3000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [isRunning, runId, jobKnown]);
  const job = jobKnown ? activeJob : null;
  // The snapshot decides when there is one. Without it, the block recorded at
  // submission and the stream decide (lib/run-control.ts).
  const mode = stopMode(job, {
    blockKind: blockKind ?? "classification",
    epochLoop: epochLoop(progressEvents),
  });
  // The stop points are the modes that are neither "none" nor "unconfirmed".
  const stopPoint = mode === "none" || mode === "unconfirmed" ? null : mode;
  // A researcher's own task is never resumable, and one that owns its loop has no
  // epoch to cut a trial at: what the confirmation promises differs.
  const customJob = isCustomJob(job, blockKind ?? "classification", customRun);

  const [stop, setStop] = useState<StopState>({
    runId: null,
    phase: "idle",
    error: null,
  });
  // Why the stop is not on offer, in words, when it is not.
  const stopBlockedNote =
    mode === "none"
      ? t.trainingOverlay.stopUnavailable
      : mode === "unconfirmed"
        ? t.trainingOverlay.stopUnconfirmed
        : null;
  const stopPhase: StopPhase = stop.runId === runId ? stop.phase : "idle";
  const stopError = stop.runId === runId ? stop.error : null;
  const setStopPhase = (phase: StopPhase) =>
    setStop({ runId, phase, error: null });

  const confirmStop = async () => {
    if (!runId) return;
    setStop({ runId, phase: "sending", error: null });
    try {
      await cancelQueuedRun(runId);
      setStop({ runId, phase: "requested", error: null });
    } catch (e) {
      setStop({
        runId,
        phase: "idle",
        // 404: the run ended between the click and the request. The server's
        // own text ("may have already started") is English and wrong here.
        // 409: the server runs a job it will not stop (its `stop_at` is null),
        // in its own Portuguese; the interface words it in the reader's language.
        error:
          e instanceof ApiError
            ? e.status === 404
              ? t.trainingOverlay.stopAlreadyEnded
              : e.status === 409
                ? t.trainingOverlay.stopRefused
                : e.message
            : t.trainingOverlay.stopFailed,
      });
    }
  };

  // The server reports a stopped run as an ordinary completed one, so the
  // outcome is read from the stream: the `end` event closes it, and a run that
  // ends short of its configured length is the one that stopped.
  const stopOutcomeNow = stopOutcome({
    requested: stopPhase === "requested",
    ended: hasEnded(progressEvents) || isFinished,
    events: progressEvents,
    report,
    stopped,
  });
  // What the stopped run has to say for itself: the epoch it reached, the units
  // it finished, or what PatchCore kept.
  const summary = stopSummary(mode, progressEvents, report, queueSize);
  // Read by the terminal-state effect below through a ref: that effect appends
  // its line once, and a dependency that changed under its pending timer would
  // cancel the line without ever re-running it.
  const stopSummaryRef = useRef({ outcome: stopOutcomeNow, summary });
  useEffect(() => {
    stopSummaryRef.current = { outcome: stopOutcomeNow, summary };
  });

  // The run is marked completed a moment before its result is fetched. For a
  // stop, the closing line has to name what the report says was cut, so it waits
  // for it (and this effect, which writes it once, runs again when it arrives).
  const awaiting = awaitingReport({
    requested: stopPhase === "requested",
    completed: isCompleted,
    report,
  });
  const historyError = isCompleted ? historyErrorOf(report) : null;

  // Handle terminal states — subscribe to status.status changes as an external signal.
  useEffect(() => {
    if (handledStatusRef.current === status.status) return;
    if (isCompleted) {
      if (awaiting) return;
      handledStatusRef.current = status.status;
      const { outcome, summary: sum } = stopSummaryRef.current;
      const stoppedLine = (d: Dict): string => stopLogLine(d, sum);
      const timer = setTimeout(() => {
        setLogs((prev) => [
          ...prev.slice(-24),
          outcome === "stopped"
            ? (d) => `$ ${stoppedLine(d)}`
            : (d) => `$ ${d.trainingOverlay.trainingComplete}`,
          ...(outcome === "too-late"
            ? [(d: Dict) => d.trainingOverlay.stopTooLate]
            : []),
        ]);
      }, 0);
      return () => clearTimeout(timer);
    }
    if (hasFailed) {
      handledStatusRef.current = status.status;
      const error = status.error;
      const timer = setTimeout(() => {
        setLogs((prev) => [
          ...prev.slice(-24),
          (d) =>
            `$ ${d.trainingOverlay.trainingFailed} · ${error ?? d.trainingOverlay.logUnknownError}`,
        ]);
      }, 0);
      return () => clearTimeout(timer);
    }
  }, [status.status, isCompleted, hasFailed, status.error, awaiting]);

  // Auto-scroll logs — also when the overlay is re-shown after a minimize
  // (scrollHeight is 0 while display:none, so re-anchor on visibility).
  useEffect(() => {
    if (visible && tab === "log" && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs, visible, tab]);

  // A run that was stopped did not get to 100%: show how far it did (the units
  // it finished of those planned, the epoch it reached of those configured, or the
  // phase it was in), in a colour of its own.
  const wasStopped = isCompleted && stopOutcomeNow === "stopped";
  // The units (or the epoch of a single run) that finished — none, when the stop
  // landed in the first unit — else what the stream showed. With none of them
  // known the figure is left out rather than shown as 0%.
  const stopShare =
    stoppedFraction(mode, summary) ?? (hasRealProgress ? realProgress : null);
  const shareUnknown = wasStopped && stopShare === null;
  const progressFraction = wasStopped
    ? Math.min(1, stopShare ?? 0)
    : isCompleted
      ? 1
      : hasRealProgress
        ? realProgress
        : fakeProgress;
  const pct = Math.round(progressFraction * 100);
  const barColor = wasStopped ? STOPPED_COLOR : taskAccent;

  return (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget && isFinished) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 90,
        background: "rgb(var(--lt-surface, 4 5 7) / 0.78)",
        display: visible ? "flex" : "none",
        alignItems: "center",
        justifyContent: "center",
        animation: "overlayIn 220ms ease forwards",
        padding: 24,
      }}
    >
      <div
        data-tour="training-sheet"
        style={{
          // "Como funciona" puts the steps beside the code and the results
          // put their charts side by side: both want the width. The log keeps
          // the narrow sheet, where its lines read best.
          width: tab === "log" ? "min(720px, 100%)" : "min(1080px, 100%)",
          background: "rgb(var(--lt-surface, 12 14 18) / 0.95)",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 18,
          padding: 28,
          animation: "sheetIn 260ms cubic-bezier(0.2, 0.9, 0.2, 1) forwards",
        }}
      >
        {/* Header */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 14,
            marginBottom: 18,
          }}
        >
          <span
            style={{
              width: 16,
              height: 16,
              borderRadius: "50%",
              border: `2px solid ${taskAccent}`,
              borderTopColor: isFinished ? taskAccent : "transparent",
              animation: isFinished ? "none" : "spin 0.8s linear infinite",
              flexShrink: 0,
            }}
          />
          <div style={{ flex: 1, minWidth: 0, overflowWrap: "anywhere" }}>
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 10,
                letterSpacing: "0.22em",
                textTransform: "uppercase",
                color: "var(--vf-text-muted)",
              }}
            >
              {isFinished
                ? hasFailed
                  ? t.trainingOverlay.trainingFailed
                  : stopOutcomeNow === "stopped"
                    ? t.trainingOverlay.stopped
                    : t.trainingOverlay.trainingComplete
                : status.connection === "lost"
                  ? t.trainingOverlay.connectionLost
                  : status.connection === "reconnecting"
                    ? t.trainingOverlay.reconnecting
                    : isQueued
                      ? t.trainingOverlay.queued(taskLabel)
                      : latestEpoch === undefined && latestPhase
                        ? // Diz o que está acontecendo: "montando o banco" por uma
                          // hora é espera; uma barra muda sem legenda é suspeita.
                          `${phaseName(t, latestPhase.label)} · ${latestPhase.done}/${latestPhase.total}`
                        : t.trainingOverlay.training(taskLabel)}
            </div>
            <div
              style={{
                fontSize: 18,
                fontWeight: 600,
                marginTop: 4,
                fontFamily: "var(--font-mono)",
                color: "var(--vf-text)",
              }}
            >
              {status.run_id ?? t.trainingOverlay.starting}
            </div>
            {isQueued && (
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  marginTop: 6,
                  color: "var(--vf-text-muted)",
                }}
              >
                {status.lane !== undefined && isColabLane(status.lane)
                  ? t.trainingOverlay.queuedColabNote(
                      laneAccount(status.lane) ?? "",
                      status.position,
                    )
                  : t.trainingOverlay.queuedNote(status.position, status.queued)}
              </div>
            )}
            {!isFinished && drivePrompt !== null && runId && (
              <DriveConsentPrompt key={drivePrompt.url} prompt={drivePrompt} runId={runId} />
            )}
            {!isFinished && status.connection && (
              <div
                role="status"
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  marginTop: 6,
                  color: "var(--vf-text-muted)",
                }}
              >
                {status.connection === "lost"
                  ? t.trainingOverlay.connectionLostNote
                  : t.trainingOverlay.reconnectingNote}
              </div>
            )}
          </div>
          <div
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: 28,
              fontWeight: 600,
              flexShrink: 0,
              color: hasFailed ? "oklch(calc(0.74 - var(--lt-flip, 0) * 0.18) 0.18 22)" : barColor,
            }}
          >
            {shareUnknown ? "—" : `${pct}%`}
          </div>
        </div>

        {/* Progress bar */}
        <div
          style={{
            height: 6,
            borderRadius: 999,
            overflow: "hidden",
            background: "rgb(var(--lt-ink, 255 255 255) / 0.04)",
            marginBottom: 18,
          }}
        >
          <div
            style={{
              width: `${pct}%`,
              height: "100%",
              background: hasFailed
                ? `linear-gradient(90deg, oklch(calc(0.74 - var(--lt-flip, 0) * 0.18) 0.18 22), oklch(0.74 0.18 22 / 0.6))`
                : `linear-gradient(90deg, ${barColor}, ${barColor}aa)`,
              boxShadow: `0 0 12px ${barColor}`,
              transition: "width 320ms ease",
            }}
          />
        </div>

        {/* Failure detail panel — shown above logs when failed */}
        {hasFailed && (
          <div
            style={{
              padding: "14px 16px",
              marginBottom: 14,
              background: "oklch(0.704 0.191 22.216 / 0.10)",
              border: "1px solid oklch(0.704 0.191 22.216 / 0.45)",
              borderRadius: 12,
              fontFamily: "var(--font-mono)",
              fontSize: 12.5,
              color: "oklch(calc(0.88 - var(--lt-flip, 0) * 0.46) 0.14 22)",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              lineHeight: 1.55,
              maxHeight: 180,
              overflowY: "auto",
            }}
          >
            <div
              style={{
                fontSize: 10,
                letterSpacing: "0.18em",
                textTransform: "uppercase",
                color: "oklch(0.7 0.18 22)",
                marginBottom: 6,
              }}
            >
              {t.trainingOverlay.errorDetail}
            </div>
            {status.error ?? t.trainingOverlay.unknownError}
          </div>
        )}

        {/* Multi-trial queue banner — when the block runs N inner trainings
            sequentially (grid_search, random_search, etc.) the overlay's
            single progress bar tracks only the active trial. This banner
            sets expectations up front. */}
        {queueLabel && (
          <div
            style={{
              marginBottom: 14,
              padding: "10px 14px",
              background: "rgba(180, 140, 255, 0.10)",
              border: "1px solid rgba(180, 140, 255, 0.45)",
              borderRadius: 12,
              display: "flex",
              flexDirection: "column",
              gap: 4,
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 9,
                letterSpacing: "0.18em",
                textTransform: "uppercase",
                color: "var(--lt-group-fg, rgba(220, 190, 255, 0.85))",
              }}
            >
              {t.trainingOverlay.queueBanner(queueLabel, queueSize)}
            </div>
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                color: "var(--vf-text-dim)",
                lineHeight: 1.5,
              }}
            >
              {t.trainingOverlay.queueBannerBody}
            </div>
          </div>
        )}

        {/* Active preprocessing pipeline — surfaced so the researcher can
            confirm at a glance which filters this run is using. */}
        {pipelineSummary && pipelineSummary.length > 0 && (
          <div
            style={{
              marginBottom: 14,
              padding: "10px 14px",
              background: "oklch(0.72 0.16 150 / 0.10)",
              border: "1px solid oklch(0.72 0.16 150 / 0.40)",
              borderRadius: 12,
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 9,
                letterSpacing: "0.18em",
                textTransform: "uppercase",
                color: "oklch(calc(0.85 - var(--lt-flip, 0) * 0.4) 0.14 150)",
              }}
            >
              {t.trainingOverlay.pipeline(pipelineSummary.length)}
            </div>
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 12,
                color: "var(--vf-text)",
                wordBreak: "break-all",
              }}
            >
              {pipelineSummary.join(" → ")}
            </div>
          </div>
        )}

        {/* Log, results and "Como funciona" (the steps and their code): the log
            is what the sheet opens on. */}
        <div
          role="tablist"
          aria-label={t.trainingStory.tabsLabel}
          style={{ display: "flex", gap: 18, marginBottom: 8 }}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
              e.preventDefault();
              const step = e.key === "ArrowRight" ? 1 : -1;
              const at = SHEET_TABS.indexOf(tab);
              onTabChange(SHEET_TABS[(at + step + SHEET_TABS.length) % SHEET_TABS.length]);
            }
          }}
        >
          {SHEET_TABS.map((name) => {
            const selected = tab === name;
            return (
              <button
                key={name}
                type="button"
                role="tab"
                id={`training-tab-${name}`}
                aria-selected={selected}
                aria-controls={`training-panel-${name}`}
                tabIndex={selected ? 0 : -1}
                onClick={() => onTabChange(name)}
                style={{
                  padding: "4px 0",
                  background: "transparent",
                  border: "none",
                  borderBottom: `2px solid ${selected ? taskAccent : "transparent"}`,
                  color: selected ? "var(--vf-text)" : "var(--vf-text-muted)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 10,
                  letterSpacing: "0.18em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                }}
              >
                {name === "log"
                  ? t.trainingStory.logTab
                  : name === "results"
                    ? t.liveResults.tab
                    : t.trainingStory.tab}
              </button>
            );
          })}
        </div>

        {tab === "results" && (
          <div
            role="tabpanel"
            id="training-panel-results"
            aria-labelledby="training-tab-results"
            style={{ maxHeight: "min(640px, 62vh)", overflowY: "auto" }}
          >
            <LiveResults events={progressEvents} spec={story} accent={taskAccent} />
          </div>
        )}

        {/* "Como funciona" is mounted only while it is the open tab, so its
            drawing stops with it; the log stays mounted (hidden), to keep what
            it holds. On a narrow window its columns stack, and the panel scrolls. */}
        {tab === "story" && (
          <div
            role="tabpanel"
            id="training-panel-story"
            aria-labelledby="training-tab-story"
            style={{ maxHeight: "max(360px, calc(100vh - 260px))", overflowY: "auto" }}
          >
            <LazySurface>
              <TrainingCodeTab
                events={progressEvents}
                status={status.status}
                stopped={stopOutcomeNow === "stopped"}
                unitKind={
                  mode === "trial" || mode === "fold" || mode === "model" || mode === "replicate"
                    ? mode
                    : null
                }
                spec={story}
                accent={taskAccent}
                sheetVisible={visible}
                taskKey={taskKey}
                settings={codeSettings}
                custom={customRun}
              />
            </LazySurface>
          </div>
        )}

        {/* Log stream */}
        <div
          ref={logRef}
          role="tabpanel"
          id="training-panel-log"
          aria-labelledby="training-tab-log"
          hidden={tab !== "log"}
          style={{
            height: hasFailed ? 120 : 220,
            padding: 16,
            background: "rgb(var(--lt-shade, 0 0 0) / 0.45)",
            border: "1px solid var(--vf-panel-stroke)",
            borderRadius: 12,
            fontFamily: "var(--font-mono)",
            fontSize: 12,
            color: "var(--vf-text-dim)",
            overflowY: "auto",
            lineHeight: 1.6,
          }}
        >
          {logs.map((entry, i) => {
            const line = typeof entry === "function" ? entry(t) : entry;
            return (
              <div
                key={i}
                style={{
                  color: line.startsWith("$")
                    ? taskAccent
                    : line.startsWith(">")
                      ? "var(--vf-text)"
                      : "var(--vf-text-muted)",
                }}
              >
                {line}
              </div>
            );
          })}
          {/* The job finished, but its History entry was not written (ADR-278):
              derived from the report, so it stays last however late it comes. */}
          {historyError !== null && (
            <div style={{ color: "var(--vf-text)" }}>
              {t.trainingOverlay.historyNotWritten(historyError)}
            </div>
          )}
        </div>

        {/* Stop: asks first, because one mis-click ends a long training. The
            run still finishes its epoch and keeps what it has saved. */}
        {isRunning && stopPhase === "confirming" && stopPoint !== null && (
          <div
            role="group"
            aria-label={t.trainingOverlay.stop}
            style={{
              marginTop: 14,
              padding: "12px 14px",
              background: "oklch(0.704 0.191 22.216 / 0.08)",
              border: "1px solid oklch(0.78 0.16 22 / 0.45)",
              borderRadius: 12,
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11.5,
                color: "var(--vf-text-dim)",
                lineHeight: 1.6,
              }}
            >
              {customJob &&
              (stopPoint === "epoch" ||
                stopPoint === "trial" ||
                stopPoint === "replicate")
                ? t.trainingOverlay.stopConfirmCustom[stopPoint]
                : t.trainingOverlay.stopConfirm[stopPoint]}
            </div>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() => void confirmStop()}
                style={{
                  padding: "8px 14px",
                  background: "oklch(0.704 0.191 22.216 / 0.24)",
                  border: "1px solid oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.16 22)",
                  borderRadius: 8,
                  color: "oklch(calc(0.95 - var(--lt-flip, 0) * 0.6) 0.10 22)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {t.trainingOverlay.stopConfirmYes}
              </button>
              <button
                type="button"
                onClick={() => setStopPhase("idle")}
                style={{
                  padding: "8px 14px",
                  background: "transparent",
                  border: "1px solid var(--vf-panel-stroke)",
                  borderRadius: 8,
                  color: "var(--vf-text-dim)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.08em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                }}
              >
                {t.trainingOverlay.stopConfirmNo}
              </button>
            </div>
          </div>
        )}

        {/* What the server said, and what it will do next. The stop only
            reports an outcome once the stream ends (the `end` event). */}
        {(stopError !== null ||
          (isRunning && stopOutcomeNow === "stopping")) && (
          <div
            role="status"
            aria-live="polite"
            style={{
              marginTop: 12,
              fontFamily: "var(--font-mono)",
              fontSize: 11.5,
              lineHeight: 1.6,
              color:
                stopError !== null
                  ? "oklch(calc(0.82 - var(--lt-flip, 0) * 0.34) 0.14 22)"
                  : "var(--vf-text-dim)",
            }}
          >
            {stopError ??
              (mode === "phase"
                ? t.trainingOverlay.stopRequestedPhase
                : t.trainingOverlay.stopRequested)}
          </div>
        )}

        {/* Action buttons */}
        <div
          style={{
            display: "flex",
            gap: 10,
            marginTop: 18,
            alignItems: "center",
            justifyContent: "flex-end",
          }}
        >
          {isRunning && stopBlockedNote !== null && (
            <span
              style={{
                flex: 1,
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                color: "var(--vf-text-muted)",
                lineHeight: 1.5,
              }}
            >
              {stopBlockedNote}
            </span>
          )}
          {isRunning && (
            <button
              type="button"
              onClick={() => setStopPhase("confirming")}
              disabled={stopBlockedNote !== null || stopPhase !== "idle"}
              title={
                stopBlockedNote ??
                (mode === "phase"
                  ? t.trainingOverlay.stopTitlePhase
                  : t.trainingOverlay.stopTitle)
              }
              style={{
                padding: "10px 18px",
                background: "transparent",
                border: "1px solid oklch(0.78 0.16 22 / 0.6)",
                borderRadius: 10,
                color: "oklch(calc(0.88 - var(--lt-flip, 0) * 0.46) 0.14 22)",
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                cursor:
                  stopBlockedNote !== null
                    ? "not-allowed"
                    : stopPhase === "sending"
                      ? "wait"
                      : stopPhase === "idle"
                        ? "pointer"
                        : "default",
                opacity: stopBlockedNote !== null || stopPhase !== "idle" ? 0.5 : 1,
              }}
            >
              {stopPhase === "sending" || stopPhase === "requested"
                ? t.trainingOverlay.stopSending
                : t.trainingOverlay.stop}
            </button>
          )}
          {/* A waiting run too: the sheet covers the queue it can be removed from. */}
          {(isRunning || isQueued) && (
            <button
              type="button"
              onClick={onClose}
              style={{
                padding: "10px 18px",
                background: "transparent",
                border: "1px solid var(--vf-panel-stroke)",
                borderRadius: 10,
                color: "var(--vf-text-dim)",
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                cursor: "pointer",
              }}
            >
              {t.trainingOverlay.minimize}
            </button>
          )}
          {isFinished && (
            <>
              <button
                type="button"
                onClick={onClose}
                style={{
                  padding: "10px 18px",
                  background: "transparent",
                  border: "1px solid var(--vf-panel-stroke)",
                  borderRadius: 10,
                  color: "var(--vf-text-dim)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.08em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                }}
              >
                {t.common.close}
              </button>
              {!hasFailed && onViewResults && (
                <button
                  type="button"
                  onClick={onViewResults}
                  style={{
                    padding: "10px 18px",
                    background: "var(--accent-soft)",
                    border: `1px solid ${taskAccent}`,
                    borderRadius: 10,
                    color: "var(--vf-text)",
                    fontFamily: "var(--font-mono)",
                    fontSize: 11,
                    letterSpacing: "0.08em",
                    textTransform: "uppercase",
                    boxShadow: "inset 0 0 14px var(--accent-glow)",
                    cursor: "pointer",
                  }}
                >
                  {t.trainingOverlay.viewResults}
                </button>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
