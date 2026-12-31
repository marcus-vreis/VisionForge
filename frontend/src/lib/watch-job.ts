import { ApiError } from "../api/client";

interface WatchedJob {
  job_id: string;
  state: string;
  error: string | null;
}

/** Asks for a running job every `ms` until stopped; returns the stop function.
 *
 * `onError` gets why a poll had no answer, and `null` once the next one does. A
 * job the server does not know any more (404: it restarted, and jobs live in its
 * memory) has nothing left to wait for: it is handed over as failed, with the
 * server's message, so the page can start another.
 */
export function watchJob<J extends WatchedJob>(
  job: J,
  poll: (jobId: string) => Promise<J>,
  ms: number,
  onJob: (job: J) => void,
  onError: (message: string | null) => void,
): () => void {
  let stopped = false;
  let failing = false;
  let last = job;
  const recovered = () => {
    if (failing) onError(null);
    failing = false;
  };
  const timer = setInterval(() => {
    poll(job.job_id)
      .then((next) => {
        if (stopped) return;
        last = next;
        recovered();
        onJob(next);
      })
      .catch((e: unknown) => {
        if (stopped) return;
        const message = e instanceof Error ? e.message : String(e);
        if (e instanceof ApiError && e.status === 404) {
          recovered();
          onJob({ ...last, state: "failed", error: message });
          return;
        }
        failing = true;
        onError(message);
      });
  }, ms);
  return () => {
    stopped = true;
    clearInterval(timer);
  };
}
