import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  fetchQueue,
  fetchResult,
  fetchStatus,
  runAnomaly,
  runDetection,
  runExperiment,
  runRegression,
  runSegmentation,
} from "../api/client";
import { useT } from "../i18n/useT";
import { announceCheckpointsChanged } from "../lib/own-checkpoints";
import { findQueuedJob } from "../lib/queue-lanes";
import type { Dict } from "../i18n/pt";
import { PREPROCESS_KIND_LABELS } from "../lib/preprocess-kinds";
import { isNetworkError, startStatusPoll } from "../lib/status-poll";
import type {
  RunResponse,
  RunResult,
  RunStatus,
  TrainingEvent,
} from "../types/run";

interface ExperimentState {
  status: RunStatus;
  result: RunResult | null;
  error: string | null;
  validationErrors: ValidationError[];
  progressEvents: TrainingEvent[];
  submit: (
    config: Record<string, unknown>,
    opts?: SubmitOptions,
  ) => Promise<void>;
  /** Send a run to the queue without leaving the run being followed (ADR-159).
   *  Null when it was refused; the reason lands in `error`. */
  enqueue: (
    config: Record<string, unknown>,
    opts?: SubmitOptions,
  ) => Promise<RunResponse | null>;
  /** Follow a run that is already executing, reading its log from the start. */
  attach: (runId: string) => void;
  reset: () => void;
}

interface SubmitOptions {
  detection?: boolean;
  regression?: boolean;
  segmentation?: boolean;
  anomaly?: boolean;
  /** Custom submitter (e.g. comparison/sweep endpoints); overrides the
   *  task-based dispatch when provided. */
  run?: (config: Record<string, unknown>) => Promise<RunResponse>;
}

function dispatchRun(
  config: Record<string, unknown>,
  opts?: SubmitOptions,
): Promise<RunResponse> {
  if (opts?.run) return opts.run(config);
  if (opts?.detection) return runDetection(config);
  if (opts?.regression) return runRegression(config);
  if (opts?.segmentation) return runSegmentation(config);
  if (opts?.anomaly) return runAnomaly(config);
  return runExperiment(config);
}

export interface ValidationError {
  field: string[];
  message: string;
}

/** Build a user-readable path like "Treinamento › Learning rate", with the
 * section and field names in the language of `t` (`const t = useT()`).
 *
 * The names are the form's own (`paramPanel.sectionLabels`/`fieldLabels`), so an
 * error names a field exactly as the field is labelled; only the segments the
 * form has no label for (the preprocessing pipeline, the scheduler block, the
 * device) come from `experiment.sections`. As in the form, a path-qualified
 * label wins over a leaf name: `model.name` is the architecture.
 *
 * Numeric segments (Pydantic list index) become "#N" so the user can tell
 * which filter slot in the pipeline failed validation. A preprocessing filter's
 * id (the `edges` segment of a union error) is shown by its name in
 * `lib/preprocess-kinds`.
 */
export function humanizeFieldPath(t: Dict, loc: (string | number)[]): string {
  const formSections: Record<string, string> = t.paramPanel.sectionLabels;
  const formFields: Record<string, string> = t.paramPanel.fieldLabels;
  const extraSections: Record<string, string> = t.experiment.sections;
  const path = loc.filter((p) => p !== "body");
  return path
    .map((p, i) => {
      if (typeof p === "number") {
        // List index inside steps[] — show as "#N" so the user can tell
        // which filter slot in the pipeline failed validation.
        return `#${p + 1}`;
      }
      const k = String(p);
      const known = PREPROCESS_KIND_LABELS[k];
      if (known) return known;
      const dotPath = path.slice(0, i + 1).join(".");
      return (
        formSections[k] ??
        extraSections[k] ??
        formFields[dotPath] ??
        formFields[k] ??
        k
      );
    })
    .filter((s) => s !== "")
    .join(" › ");
}

/**
 * Pydantic words a model-level check as "Value error, <message>"; the prefix is
 * the library's, not the server's message, and means nothing to the user.
 */
export function validationMessage(msg: string): string {
  return msg.replace(/^Value error, /, "");
}

/**
 * One validation error as a line. A check on the whole config (``loc`` is just
 * ``["body"]``) has no field to name, so the line is the message alone rather
 * than an orphan separator in front of it.
 */
export function validationLine(field: string, message: string, separator = " — "): string {
  return field ? `${field}${separator}${message}` : message;
}

export function useExperiment(): ExperimentState {
  const t = useT();
  // The polling timer and the submit callback outlive the render that made them,
  // so they word their messages from this ref and not from the dictionary they
  // closed over: a language switched mid-run still applies to what comes next.
  const tRef = useRef(t);
  useEffect(() => {
    tRef.current = t;
  }, [t]);
  const [status, setStatus] = useState<RunStatus>({
    status: "idle",
    run_id: null,
    error: null,
  });
  const [result, setResult] = useState<RunResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [validationErrors, setValidationErrors] = useState<ValidationError[]>(
    [],
  );
  const [progressEvents, setProgressEvents] = useState<TrainingEvent[]>([]);
  const stopPollRef = useRef<(() => void) | null>(null);
  const esRef = useRef<EventSource | null>(null);
  // Which run this hook is following, and whether it has been seen executing.
  // The status poll names it (`?run_id=`): with a local and a Colab job running
  // at once (ADR-163), the job started last is not necessarily this one. A
  // submission still waiting reads as idle and must not take another job's
  // completion for its own.
  const myRunRef = useRef<string | null>(null);
  const startedRef = useRef(false);
  // How many events of the followed run have arrived: a stream that reopens asks
  // only for the rest, since the server keeps them all (ADR-159).
  const eventCountRef = useRef(0);

  const stopPolling = useCallback(() => {
    if (stopPollRef.current) {
      stopPollRef.current();
      stopPollRef.current = null;
    }
  }, []);

  const closeEventSource = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
  }, []);

  const openEventSource = useCallback(() => {
    closeEventSource();
    const query = new URLSearchParams({ after: String(eventCountRef.current) });
    if (myRunRef.current !== null) query.set("run_id", myRunRef.current);
    const es = new EventSource(`/api/experiment/events?${query}`);
    esRef.current = es;

    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data) as TrainingEvent;
        // Ignore the empty sentinel emitted when no run is active.
        if (!data.event) return;
        eventCountRef.current += 1;
        setProgressEvents((prev) => [...prev, data]);
        if (data.event === "end") {
          closeEventSource();
        }
      } catch {
        // Malformed frame — skip.
      }
    };

    es.onerror = () => {
      // SSE failed or server closed; fall back to the existing 2s polling.
      closeEventSource();
    };
  }, [closeEventSource]);

  const collectResult = useCallback(
    async (runId: string) => {
      try {
        const found = await fetchResult(runId);
        // The page may follow another run, or none, by the time it arrives.
        if (myRunRef.current !== runId) return;
        stopPolling();
        setResult(found);
        setStatus({ status: "completed", run_id: runId, error: null });
        // The run may have saved a checkpoint the weights field should offer.
        announceCheckpointsChanged();
      } catch (e) {
        // Not an answer about the run: the poll goes on and asks again.
        if (isNetworkError(e)) throw e;
        if (myRunRef.current !== runId) return;
        stopPolling();
        const msg = (e as ApiError).message;
        setError(msg);
        setStatus({ status: "failed", run_id: runId, error: msg });
      }
    },
    [stopPolling],
  );

  const startPolling = useCallback(
    () => {
      stopPolling();
      const tick = async () => {
        const mine = myRunRef.current;
        const s = await fetchStatus(mine);
        // A poll in flight when the page moved to another run (attach, submit)
        // or let this one go (reset) has nothing more to say.
        if (myRunRef.current !== mine) return;

        if (mine !== null && s.run_id !== mine) {
          if (startedRef.current) {
            // Our run held the slot and no longer does: it finished and the
            // next queued job took over. Its report is still fetchable by id.
            await collectResult(mine);
            return;
          }
          // Still waiting behind someone else — show where in line, in its own
          // queue: a Colab job waits for its account, not for the local GPU.
          try {
            const found = findQueuedJob(await fetchQueue(), mine);
            if (myRunRef.current !== mine) return;
            setStatus({
              status: "queued",
              run_id: mine,
              error: null,
              queued: found?.waiting,
              position: found?.position,
              lane: found?.lane,
            });
          } catch {
            // Queue endpoint hiccup — keep waiting rather than failing the run.
          }
          return;
        }

        if (mine !== null && s.status === "running") {
          startedRef.current = true;
          if (esRef.current === null) {
            // The stream may fail independently of the status endpoint.
            openEventSource();
          }
        }
        if (s.status === "completed" && s.run_id) {
          // Shown as completed together with its result, not before it.
          await collectResult(s.run_id);
          return;
        }
        setStatus(s);

        if (s.status === "failed") {
          stopPolling();
          setError(
            s.error ?? tRef.current.experiment.failedNoDetail,
          );
        }
      };
      stopPollRef.current = startStatusPoll({
        tick,
        onConnection: (connection) => {
          setStatus((prev) => ({ ...prev, connection: connection ?? undefined }));
          // The live stream dropped with the connection; attach again so the
          // epochs that follow keep arriving.
          if (connection === null && startedRef.current && esRef.current === null) {
            openEventSource();
          }
        },
        onError: (e) => {
          stopPollRef.current = null;
          const msg =
            e instanceof ApiError
              ? e.message
              : tRef.current.experiment.connectionLost;
          setError(msg);
          setStatus((prev) => ({
            status: "failed",
            run_id: prev.run_id,
            error: msg,
          }));
        },
      });
    },
    [stopPolling, collectResult, openEventSource],
  );

  useEffect(() => () => {
    stopPolling();
    closeEventSource();
  }, [stopPolling, closeEventSource]);

  const reportSubmitError = useCallback((e: unknown) => {
    if (e instanceof ApiError) {
      if (e.status === 422 && e.validationErrors) {
        setValidationErrors(
          e.validationErrors.map((err) => ({
            field: err.loc.filter((l) => l !== "body").map((l) => String(l)),
            message: validationMessage(err.msg),
          })),
        );
        setError(
          tRef.current.experiment.validationFailed(e.validationErrors.length),
        );
        return;
      }
      // Kept for older servers: since ADR-075 a busy server queues the
      // submission instead of refusing it.
      setError(e.status === 409 ? tRef.current.experiment.alreadyRunning : e.message);
      return;
    }
    setError(
      e instanceof Error
        ? tRef.current.experiment.unexpected(e.message)
        : tRef.current.experiment.unknown,
    );
  }, []);

  const submit = useCallback(
    async (config: Record<string, unknown>, opts?: SubmitOptions) => {
      setError(null);
      setResult(null);
      setValidationErrors([]);
      setProgressEvents([]);
      eventCountRef.current = 0;

      try {
        const res = await dispatchRun(config, opts);
        myRunRef.current = res.run_id;
        startedRef.current = res.status === "running";
        if (res.status === "queued") {
          // No live stream yet — polling promotes this to "running" and attaches
          // the EventSource when the queue reaches this job.
          setStatus({ status: "queued", run_id: res.run_id, error: null });
        } else {
          setStatus({ status: "running", run_id: res.run_id, error: null });
          openEventSource();
        }
        startPolling();
      } catch (e) {
        reportSubmitError(e);
      }
    },
    [startPolling, openEventSource, reportSubmitError],
  );

  const enqueue = useCallback(
    async (config: Record<string, unknown>, opts?: SubmitOptions) => {
      setError(null);
      setValidationErrors([]);
      try {
        return await dispatchRun(config, opts);
      } catch (e) {
        reportSubmitError(e);
        return null;
      }
    },
    [reportSubmitError],
  );

  const attach = useCallback(
    (runId: string) => {
      stopPolling();
      closeEventSource();
      myRunRef.current = runId;
      startedRef.current = true;
      eventCountRef.current = 0;
      setResult(null);
      setError(null);
      setValidationErrors([]);
      setProgressEvents([]);
      setStatus({ status: "running", run_id: runId, error: null });
      openEventSource();
      startPolling();
    },
    [stopPolling, closeEventSource, openEventSource, startPolling],
  );

  const reset = useCallback(() => {
    stopPolling();
    closeEventSource();
    myRunRef.current = null;
    startedRef.current = false;
    eventCountRef.current = 0;
    setStatus({ status: "idle", run_id: null, error: null });
    setResult(null);
    setError(null);
    setValidationErrors([]);
    setProgressEvents([]);
  }, [stopPolling, closeEventSource]);

  return { status, result, error, validationErrors, progressEvents, submit, enqueue, attach, reset };
}
