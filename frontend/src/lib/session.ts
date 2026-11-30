/** What this server offers to whoever is asking (ADR-216).
 *
 * `GET /api/session` says whether the server is shared (`--server`), who the
 * login proxy says is asking, where their datasets may live, and which routes
 * answer 404 there. The screen hides what is closed instead of offering a
 * button that fails.
 *
 * The session is read once, when the page loads, and kept here, outside React:
 * the components that hide something are spread over the whole tree, and a
 * provider would have to wrap every test that renders one of them. A local
 * install, an older server and a failed read all mean the same: nothing is
 * closed. The server is what refuses; this only keeps the screen honest.
 */
import { useSyncExternalStore } from "react";

/** What a person's folder holds against the server's ceiling (ADR-225). */
export interface Quota {
  used_bytes: number;
  limit_bytes: number;
}

export interface Session {
  server_mode: boolean;
  /** The account the login proxy named; null on a local install. */
  user: string | null;
  /** The profile folder of that account; null on a local install. */
  profile: string | null;
  /** Where this person's datasets may live: their own folder, then the shared ones. */
  dataset_dirs: string[];
  /** The routes that answer 404 here, as "METHOD /api/template". */
  closed: string[];
  /** Classification sends its strategies inside the run, as `block`: the
   *  values this server refuses. */
  closed_blocks: string[];
  /** The disk ceiling of this person's folder; absent or null when the server
   *  sets none. */
  quota?: Quota | null;
  /** Whether "Conectar com GitHub" works here: the operator gave the server a
   *  GitHub OAuth App (ADR-250). Absent from an older server: no button. */
  github_oauth?: boolean;
  /** Whether a saved token is encrypted on the server's disk (ADR-253).
   *  Absent from a local install and from an older server: nothing is said. */
  tokens_encrypted?: boolean;
  /** Whether this server runs a person's own task files, in an isolated
   *  process (ADR-255). Null on a local install; absent from an older server. */
  user_code?: boolean | null;
}

export const LOCAL_SESSION: Session = {
  server_mode: false,
  user: null,
  profile: null,
  dataset_dirs: [],
  closed: [],
  closed_blocks: [],
};

/** The routes the screen asks about, by what they do. A test on the server
 *  side checks that every one of them is a route the server knows. */
export const ROUTE = {
  pickFolder: "POST /api/dataset/pick",
  pickYaml: "POST /api/detection/dataset/pick_yaml",
  pickCheckpoint: "POST /api/checkpoint/pick",
  customModels: "GET /api/model/custom",
  sampleDataset: "POST /api/sample-dataset",
  datasetDownload: "POST /api/dataset/download",
  datasetLab: "POST /api/explorer/summary",
  ownDatasets: "GET /api/datasets/own",
  datasetUpload: "POST /api/uploads",
  datasetAudit: "POST /api/dataset/audit",
  maskAnalysis: "POST /api/explorer/masks",
  targetAnalysis: "POST /api/explorer/targets",
  anomalyAnalysis: "POST /api/explorer/anomaly",
  classSimilarity: "POST /api/explorer/classes",
  previewAugment: "POST /api/dataset/preview_augment",
  previewPreprocess: "POST /api/dataset/preview_preprocess",
  colab: "GET /api/colab/status",
  customTasks: "GET /api/custom/{key}/schema",
  customTaskManage: "POST /api/custom/{key}/hide",
  /** Deleting a custom task's file by its key; closed on every server, where a
   *  person deletes the file in "Minhas tarefas" (ADR-255). */
  customTaskDelete: "DELETE /api/custom/{key}",
  customSources: "PUT /api/custom-sources/{name}",
  customTaskSweep: "POST /api/custom/{key}/sweep",
  customTaskReplicates: "POST /api/custom/{key}/replicates",
  customTaskReplicatedComparison: "POST /api/custom/{key}/replicated-comparison",
  customTaskCodeTour: "GET /api/custom/{key}/code-tour",
  credentials: "GET /api/credentials",
  profiles: "GET /api/profiles",
  profileCreate: "POST /api/profiles",
  profileUpdate: "PUT /api/profiles/{slug}",
  updateApply: "POST /api/update/apply",
  runResume: "POST /api/runs/{run_id}/resume",
  runReveal: "POST /api/runs/{run_id}/reveal",
  runTest: "POST /api/runs/{run_id}/test",
  runGradcam: "POST /api/runs/{run_id}/gradcam",
  runBatchPredict: "POST /api/runs/{run_id}/batch_predict",
  runLabelSuspects: "POST /api/runs/{run_id}/label_suspects",
  runExportOnnx: "POST /api/runs/{run_id}/export_onnx",
  runBundle: "GET /api/runs/{run_id}/bundle",
  runMarkdown: "GET /api/runs/{run_id}/export_md",
  hubExport: "GET /api/hub/preview",
  githubExport: "GET /api/github/preview",
  githubOAuth: "POST /api/github/oauth/start",
  zenodoExport: "GET /api/zenodo/preview",
  dvcExport: "GET /api/dvc/preview",
  mlflowRetry: "POST /api/runs/{run_id}/mlflow/retry",
  wandbRetry: "POST /api/wandb/runs/{run_id}/retry",
  cometRetry: "POST /api/comet/runs/{run_id}/retry",
} as const;

/** The route a strategy of a task submits to, for the strategies that have one
 *  of their own. Classification sends cross-validation, the search and the
 *  comparison through its `run`, inside the config, so those have none. */
const STRATEGY_PATH: Record<string, string> = {
  cv: "cv",
  sweep: "sweep",
  compare: "compare",
  replicates: "replicates",
  replicatedComparison: "replicated-comparison",
};

export function strategyRoute(task: string, strategy: string): string | null {
  const path = STRATEGY_PATH[strategy];
  return path ? `POST /api/${task}/${path}` : null;
}

function strings(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string")
    : [];
}

/** The session as the server sent it; anything else reads as a local install. */
export function parseSession(raw: unknown): Session {
  if (typeof raw !== "object" || raw === null) return LOCAL_SESSION;
  const body = raw as Record<string, unknown>;
  // A local install can offer the GitHub connection too, when its operator
  // set it up; nothing else of the session applies there.
  if (body.server_mode !== true) {
    return body.github_oauth === true ? { ...LOCAL_SESSION, github_oauth: true } : LOCAL_SESSION;
  }
  return {
    server_mode: true,
    user: typeof body.user === "string" ? body.user : null,
    profile: typeof body.profile === "string" ? body.profile : null,
    dataset_dirs: strings(body.dataset_dirs),
    closed: strings(body.closed),
    closed_blocks: strings(body.closed_blocks),
    quota: parseQuota(body.quota),
    github_oauth: body.github_oauth === true,
    ...(typeof body.tokens_encrypted === "boolean"
      ? { tokens_encrypted: body.tokens_encrypted }
      : {}),
    ...(typeof body.user_code === "boolean" ? { user_code: body.user_code } : {}),
  };
}

function parseQuota(raw: unknown): Quota | null {
  if (typeof raw !== "object" || raw === null) return null;
  const { used_bytes: used, limit_bytes: limit } = raw as Record<string, unknown>;
  if (typeof used !== "number" || typeof limit !== "number" || !(limit > 0)) return null;
  return { used_bytes: Math.max(0, used), limit_bytes: limit };
}

const GIB = 1024 ** 3;

/** Bytes as gigabytes with one decimal, in the locale's notation: "1,5 GB". */
export function gigabytes(bytes: number, locale: string): string {
  const value = (bytes / GIB).toLocaleString(locale, {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  return `${value} GB`;
}

/** A folder's size for a list, in the unit that reads best: "340,0 KB",
 *  "12,3 MB", "3,0 GB". A small dataset must not read as "0,0 MB". */
export function diskSize(bytes: number, locale: string): string {
  if (bytes >= GIB) return gigabytes(bytes, locale);
  const mega = bytes >= 1024 ** 2;
  const value = (bytes / (mega ? 1024 ** 2 : 1024)).toLocaleString(locale, {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  return `${value} ${mega ? "MB" : "KB"}`;
}

/** True when nothing that writes will start until the person deletes runs. */
export function quotaFull(quota: Quota | null | undefined): boolean {
  return !!quota && quota.used_bytes >= quota.limit_bytes;
}

/** The signed-in person's own datasets folder on a shared server (the server
 *  lists it first in `dataset_dirs`); null on a local install. */
export function ownDatasetsDir(session: Session): string | null {
  return session.server_mode ? (session.dataset_dirs[0] ?? null) : null;
}

/** True when `route` answers for this session. */
export function routeOpen(session: Session, route: string | null): boolean {
  return route === null || !session.closed.includes(route);
}

/** The strategies of `task` this session can submit; the first always stays. */
export function openStrategies<S extends { value: string }>(
  session: Session,
  task: string,
  strategies: readonly S[],
): S[] {
  return strategies.filter(
    (s) =>
      routeOpen(session, strategyRoute(task, s.value)) &&
      !(task === "classification" && session.closed_blocks.includes(s.value)),
  );
}

/** Whether the datasets sheet has anything in it: the download card or the
 *  Laboratory. With neither, its button and the tour's stop on it go away. */
export function datasetsOffered(session: Session): boolean {
  return (
    routeOpen(session, ROUTE.datasetDownload) || routeOpen(session, ROUTE.datasetLab)
  );
}

let current: Session = LOCAL_SESSION;
const listeners = new Set<() => void>();

export function getSession(): Session {
  return current;
}

export function setSession(next: Session): void {
  current = next;
  listeners.forEach((notify) => notify());
}

/** Read the session before the page is first drawn, without holding it for long.
 *
 * Drawn first, the page would show (and call) what a shared server has closed
 * until the answer arrived. A server that takes longer than `waitMs` gets the
 * page anyway, and the session is applied when it comes.
 */
export async function bootSession(
  read: () => Promise<Session>,
  waitMs = 3000,
): Promise<void> {
  const arrived = read().then(setSession);
  await Promise.race([
    arrived,
    new Promise<void>((resolve) => setTimeout(resolve, waitMs)),
  ]);
}

function subscribe(notify: () => void): () => void {
  listeners.add(notify);
  return () => listeners.delete(notify);
}

/** The browser tab title: "local" on a person's own machine, a shared server
 *  otherwise (`--server`, ADR-212). */
export function pageTitle(
  app: { pageTitle: string; pageTitleServer: string },
  session: Session,
): string {
  return session.server_mode ? app.pageTitleServer : app.pageTitle;
}

/** The line under the logo, kept in English like the logo itself. */
export function studioLine(sharedServer: boolean): string {
  return sharedServer ? "shared ai studio" : "local ai studio";
}

export function useSession(): Session {
  return useSyncExternalStore(subscribe, getSession, getSession);
}

export function useRouteOpen(route: string | null): boolean {
  return routeOpen(useSession(), route);
}

export function useOpenStrategies<S extends { value: string }>(
  task: string,
  strategies: readonly S[],
): S[] {
  return openStrategies(useSession(), task, strategies);
}

/** The route each strategy of a custom task submits to; "simple" has none. */
const STRATEGY_ROUTE: Record<string, string> = {
  sweep: ROUTE.customTaskSweep,
  replicates: ROUTE.customTaskReplicates,
  replicatedComparison: ROUTE.customTaskReplicatedComparison,
};

/** True when this session can submit a custom task's `strategy`. */
export function customStrategyOpen(session: Session, strategy: string): boolean {
  return routeOpen(session, STRATEGY_ROUTE[strategy] ?? null);
}

/** The strategies this session can submit; "simple" always stays. */
export function openCustomStrategies<S extends { value: string }>(
  session: Session,
  strategies: readonly S[],
): S[] {
  return strategies.filter((s) => customStrategyOpen(session, s.value));
}
