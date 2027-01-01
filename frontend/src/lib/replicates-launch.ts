/** The request App sends for a multi-seed replicate set (ADR-056). Kept out of
 *  App so what reaches the server is testable without rendering the page. */

import { runReplicates } from "../api/client";
import type { RunResponse } from "../types/run";
import type { ReplicatesPayload } from "./replicates-form";

export interface ReplicatesLaunch {
  body: Record<string, unknown>;
  run: (payload: Record<string, unknown>) => Promise<RunResponse>;
}

/** A classification config for a job that trains it once per seed. The server
 *  runs the two blocks that are one training, `classification` and
 *  `transfer_learning`, and refuses any other (ADR-056); a form that still
 *  names one of those goes as plain classification. */
export function withOneTrainingBlock(config: Record<string, unknown>): Record<string, unknown> {
  return config["block"] === "transfer_learning" ? config : { ...config, block: "classification" };
}

/** The body and the submit call for `task`'s replicate route.
 *
 *  Classification's Réplicas is a strategy of the GUI, not a block: each seed
 *  is a single run, of the block `withOneTrainingBlock` leaves. */
export function replicatesLaunch(
  task: string,
  config: Record<string, unknown>,
  payload: ReplicatesPayload,
): ReplicatesLaunch {
  const base = task === "classification" ? withOneTrainingBlock(config) : config;
  return {
    body: { config: base, ...payload },
    run: (p) => runReplicates(task, p),
  };
}
