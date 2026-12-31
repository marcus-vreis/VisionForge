import { useEffect } from "react";
import { isJobFinished, type IncorporateJob } from "./dataset-incorporate";
import { watchJob } from "./watch-job";

export const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Polls a running derived-dataset job (incorporate or merge) every 500 ms until it
 *  leaves "running". `poll` must be a stable function. `fail` gets `null` when the
 *  server answers again after a failure. */
export function useJobPolling<R>(
  job: IncorporateJob<R> | null,
  poll: (jobId: string) => Promise<IncorporateJob<R>>,
  set: (j: IncorporateJob<R>) => void,
  fail: (m: string | null) => void,
) {
  const jobId = job?.job_id ?? null;
  const running = job !== null && !isJobFinished(job.state);
  useEffect(() => {
    if (!job || !running) return;
    return watchJob(job, poll, 500, set, fail);
    // One watch per job, not per answer: `job` changes at every poll.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, running, poll, set, fail]);
}
