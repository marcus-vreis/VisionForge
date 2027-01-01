import { lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fetchQueue,
  fetchSchema,
  fetchTasks,
  runCustomReplicates,
  runCustomReplicatedComparison,
  runCustomSweep,
  runCustomTask,
  runCompare,
  runSweep,
  runTaskCv,
  runColabExperiment,
} from "./api/client";
import type { CvPayload } from "./components/CvCard";
import {
  colabBlock,
  colabDataProblem,
  colabLaunchOf,
  defaultColabSetup,
  type ColabSetup,
} from "./lib/colab-target";
import { ColabTargetContext } from "./lib/colab-target-context";
import { loadMyDriveRoot } from "./lib/drive-consent";
import type { PanelStrategy } from "./components/ExperimentHeader";
import type { SweepPayload } from "./components/SweepCard";
import type { ReplicatesPayload } from "./lib/replicates-form";
import { replicatesLaunch } from "./lib/replicates-launch";
import type { ReplicatedComparisonPayload } from "./lib/replicated-comparison-form";
import {
  comparisonUnits,
  replicatedComparisonLaunch,
} from "./lib/replicated-comparison-launch";
import type { ComparePayload } from "./lib/compare-form";
import { announce, requestPermission, resetTitle } from "./lib/run-notify";
import { runIdentityFromJob, serverRunning } from "./lib/run-control";
import { GENERIC_STORY, storySpecFor, type StorySpec } from "./lib/story-family";
import { codeSettingsFor } from "./lib/code-settings";
import type { CodeSettings } from "./api/client";
import type { SheetTab } from "./lib/training-story";
import { BottomBar } from "./components/BottomBar";
import type { DeviceSelection } from "./components/DeviceSelector";
import { Header } from "./components/Header";
import { SkipLink } from "./components/SkipLink";
import { WelcomeOverlay } from "./components/WelcomeOverlay";
import { GuidedTour } from "./components/GuidedTour";
import { readTourSeen } from "./lib/tour";
import { StepNavContext, type StepId, type StepNav } from "./lib/steps";
import {
  planRerun,
  takePendingImport,
  type PendingImport,
  type RerunRequest,
} from "./lib/history-rerun";
import type { GuideContext, GuideId, GuideTask } from "./lib/guides";
import {
  sampleAnomalyForm,
  sampleClassificationForm,
  sampleDetectionForm,
  sampleRegressionForm,
  sampleSegmentationForm,
} from "./lib/guides/sample-forms";
import { readUserName, readUserPronoun } from "./lib/user-name";
import {
  isProfileStorageKey,
  profileAfterStorageChange,
  profileHasName,
  readProfile,
  type ProfileInfo,
} from "./lib/profile";
import { useT } from "./i18n/useT";
import { ROUTE, getSession, pageTitle, routeOpen, useSession } from "./lib/session";
import { DatasetsOverlay } from "./components/DatasetsOverlay";
import { CustomAccentsContext } from "./lib/custom-accents";
import { customAccentMap } from "./lib/task-accent";
import { QueueOverlay } from "./components/QueueOverlay";
import { queueTotals } from "./lib/queue-lanes";
import { ParamPanel } from "./components/ParamPanel";
import { DetectionPanel } from "./components/DetectionPanel";
import { RegressionPanel } from "./components/RegressionPanel";
import { SegmentationPanel } from "./components/SegmentationPanel";
import { AnomalyPanel } from "./components/AnomalyPanel";
import {
  buildDetectionPayload,
  makeDefaultDetectionForm,
  type DetectionForm,
} from "./lib/detection-models";
import {
  buildRegressionPayload,
  makeDefaultRegressionForm,
  type RegressionForm,
} from "./lib/regression-models";
import {
  buildSegmentationPayload,
  makeDefaultSegmentationForm,
  type SegmentationForm,
} from "./lib/segmentation-models";
import {
  buildAnomalyPayload,
  makeDefaultAnomalyForm,
  type AnomalyForm,
} from "./lib/anomaly-models";
import { buildDefaults } from "./lib/schema-defaults";
import {
  buildCustomPayload,
  isCustomTask,
  mergeTasks,
  type TaskDescriptor,
} from "./lib/custom-tasks";
import {
  readTaskColor,
  saveTaskColor,
  stageAccentVars,
  withTaskColors,
} from "./lib/task-color";
import { CustomTaskPanel } from "./components/CustomTaskPanel";
import { ContentBoundary, LazySurface } from "./components/ErrorBoundary";
import { ResultsView } from "./components/ResultsView";
import { historyTargetForResult, type HistoryTarget } from "./lib/history-target";
import { TabBar } from "./components/TabBar";
import { resultsOnTab } from "./lib/results-tab";
import { TaskHero } from "./components/TaskHero";
import { TrainingOverlay } from "./components/TrainingOverlay";
import { useExperiment } from "./hooks/useExperiment";
import {
  clearGitHubOAuthResult,
  gitHubOAuthNotice,
  peekGitHubOAuthResult,
} from "./lib/github-oauth";
import { useRunMotionPause } from "./hooks/useRunMotionPause";
import type { QueuedJobInfo, RunResponse } from "./types/run";
import type { JsonSchema } from "./types/schema";
import { taskDefinitions } from "./types/tasks";

// The History (and the run detail, comparisons and exports under it) is its own
// chunk, fetched the first time it opens (GUI-12).
const HistoryOverlay = lazy(() =>
  import("./components/HistoryOverlay").then((m) => ({ default: m.HistoryOverlay })),
);
const LearnOverlay = lazy(() =>
  import("./components/learn/LearnOverlay").then((m) => ({ default: m.LearnOverlay })),
);

/** What the training sheet shows about a run, fixed when it is submitted: the
 *  forms go on changing while it trains or waits (ADR-159). */
interface RunMeta {
  custom: boolean;
  taskKey: string;
  blockKind: string;
  pipeline: string[];
  queueSize: number | undefined;
  story: StorySpec;
  /** The branches of the "Código" tab (ADR-173); null when unknown. */
  code?: CodeSettings | null;
}

/** Standalone tasks that expose the comparison/sweep advanced surface. */
type AdvancedTask = "regression" | "segmentation" | "detection" | "anomaly";

/** Read the queue depth for the bottom-bar badge, ignoring transport hiccups.
 *
 * A failed read leaves the previous number alone on purpose: the badge is
 * ambient information, and flickering it to zero on one dropped request would
 * be a worse lie than being a few seconds late.
 */
async function readQueueDepth(
  setDepth: (n: number) => void,
  setRunning: (running: boolean) => void,
): Promise<void> {
  try {
    // Every queue counts: a Colab job waiting for its account is in line too.
    const totals = queueTotals(await fetchQueue());
    setDepth(totals.pending);
    setRunning(totals.running);
  } catch {
    // keep the last known depth
  }
}

export default function App() {
  const t = useT();
  const { status, result, error, validationErrors, progressEvents, submit, enqueue, attach, reset } =
    useExperiment();

  const [activeKey, setActiveKey] = useState("classification");
  const [device, setDevice] = useState<DeviceSelection>({
    kind: "cuda",
    gpu_ids: null,
  });
  // Where the next training runs: this machine, or the account's Colab picked
  // in the device selector (ADR-211). `device` stays this machine's choice.
  const [target, setTarget] = useState<"local" | "colab">("local");
  const [colabSetup, setColabSetup] = useState<ColabSetup>(() =>
    defaultColabSetup(loadMyDriveRoot()),
  );
  const [userName, setUserName] = useState(() => readUserName());
  // "convite" na primeira visita; um id de guia quando escolhido no menu do
  // cabeçalho (ADR-115).
  const [tour, setTour] = useState<"none" | "convite" | GuideId>("none");
  // The "Começando do zero" page (ADR-207), opened from the guide menu or the
  // first-visit invitation.
  const [showLearn, setShowLearn] = useState(false);
  // Set by the header chip: remounts the overlay so the intro replays clean.
  const [askName, setAskName] = useState(false);
  // The profile in use and whether there is more than one (ADR-114). The
  // header's profile chip edits its integrations and offers "switch profile"
  // when there is another, "new profile" when there is not.
  const [profile, setProfile] = useState<ProfileInfo | null>(null);
  const [sharedServer, setSharedServer] = useState(false);
  // Set by the profile menu: remounts the overlay straight on "who are you".
  const [pickProfile, setPickProfile] = useState(false);
  // Set by the profile menu's "new profile": remounts it on the create step.
  const [newProfile, setNewProfile] = useState(false);
  const profileSlugRef = useRef<string | null>(null);
  const profileRef = useRef<ProfileInfo | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  // The run History opens on: the one the results view sent it to (ADR-193), or
  // the job the training sheet's "Ver resultados" just finished.
  const [historyTarget, setHistoryTarget] = useState<HistoryTarget | null>(null);
  const [showDatasets, setShowDatasets] = useState(false);
  const [showQueue, setShowQueue] = useState(false);
  const [historyCount, setHistoryCount] = useState(0);
  useEffect(() => {
    profileRef.current = profile;
  }, [profile]);
  // The choice lives in localStorage, which every tab of the browser shares and
  // the API client reads on each call: a switch in another tab already moves
  // this tab's next requests. Follow it on screen too (chip, History, name), as
  // a local switch does, instead of keeping a chip that names the old profile.
  // The event never fires in the tab that wrote, so this is only the others.
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (!isProfileStorageKey(e.key)) return;
      const next = profileAfterStorageChange(profileRef.current, readProfile());
      if (!next) return;
      if (profileSlugRef.current !== next.slug) {
        setHistoryCount(0);
        setShowHistory(false);
      }
      profileSlugRef.current = next.slug;
      profileRef.current = next;
      setProfile(next);
      if (!next.is_default) setSharedServer(true);
      // Choosing a named profile also saves its name as the greeting's.
      setUserName(readUserName());
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);
  // Seeded once on mount so a reload mid-queue still shows the badge, then kept
  // live by the run status the training hook already polls (ADR-075).
  const [seededQueueCount, setSeededQueueCount] = useState(0);
  // Whether the server is executing a job this tab did not start (or no longer
  // follows): after a reload the running job has no training sheet, and the
  // queue button is the way back to it.
  const [seededRunning, setSeededRunning] = useState(false);
  // The current run was submitted from a researcher's own task. What a stop
  // promises differs for it, and its sweeps and replicate sets are queued under a
  // plain label, so the queue entry cannot say.
  const [customRun, setCustomRun] = useState(false);
  // Which drawing the "Como funciona" tab shows for the current run, read from its
  // config when it is submitted (the sheet outlives the form), and which tab of the
  // sheet is open: the log, until a guide asks for the other one (ADR-118).
  const [storySpec, setStorySpec] = useState<StorySpec>(GENERIC_STORY);
  const [codeSettings, setCodeSettings] = useState<CodeSettings | null>(null);
  const [sheetTab, setSheetTab] = useState<SheetTab>("log");
  const [overlayVisible, setOverlayVisible] = useState(false);
  // The task the followed run belongs to, which may not be the open tab.
  const [runTaskKey, setRunTaskKey] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  // The one-line notice above the bottom bar. A page that came back from
  // "Conectar com GitHub" opens with the outcome there (ADR-250).
  const [queueNotice, setQueueNotice] = useState<string | null>(() =>
    gitHubOAuthNotice(peekGitHubOAuthResult(), t.github),
  );
  useEffect(() => clearGitHubOAuthResult(), []);
  const queuedMeta = useRef(new Map<string, RunMeta>());
  const [resultsVisible, setResultsVisible] = useState(false);
  const [schema, setSchema] = useState<JsonSchema | null>(null);
  const [formData, setFormData] = useState<Record<string, unknown>>({});
  const [pipelineSummary, setPipelineSummary] = useState<string[]>([]);
  const [blockKind, setBlockKind] = useState<string>("classification");
  const [queueSize, setQueueSize] = useState<number | undefined>(undefined);
  const [detectionForm, setDetectionForm] = useState<DetectionForm>(
    makeDefaultDetectionForm,
  );
  const [regressionForm, setRegressionForm] = useState<RegressionForm>(
    makeDefaultRegressionForm,
  );
  const [segmentationForm, setSegmentationForm] = useState<SegmentationForm>(
    makeDefaultSegmentationForm,
  );
  const [anomalyForm, setAnomalyForm] = useState<AnomalyForm>(
    makeDefaultAnomalyForm,
  );
  // Tabs are data-driven: built-ins are local (their text comes from the
  // dictionary, so it follows the language), custom tasks arrive from
  // /api/tasks (ADR-058). One form per custom key so switching tabs
  // preserves what the researcher typed.
  const [taskRows, setTaskRows] = useState<TaskDescriptor[]>([]);
  // A researcher's task can wear another color than the one it registered
  // (ADR-137); the choice is per browser.
  // Bumped when a color is chosen, so the stored colors are read again.
  const [colorVersion, setColorVersion] = useState(0);
  // A researcher's own task is code on the server: a shared server runs none
  // (ADR-216), so its tab is not offered there.
  const customTasksOpen = routeOpen(useSession(), ROUTE.customTasks);
  const registeredTasks = useMemo(
    () => mergeTasks(t, taskDefinitions(t), customTasksOpen ? taskRows : []),
    [t, taskRows, customTasksOpen],
  );
  const taskColors = useMemo(() => {
    const stored: Record<string, string> = {};
    for (const task of registeredTasks) {
      const color = isCustomTask(task) ? readTaskColor(task.key) : null;
      if (color) stored[task.key] = color;
    }
    return stored;
    // colorVersion is the signal that storage changed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [registeredTasks, colorVersion]);
  const tasks = useMemo(
    () => withTaskColors(registeredTasks, taskColors, isCustomTask),
    [registeredTasks, taskColors],
  );
  const customAccents = useMemo(() => customAccentMap(tasks), [tasks]);
  const chooseTaskColor = (key: string, color: string | null) => {
    saveTaskColor(key, color);
    setColorVersion((v) => v + 1);
  };
  const [customForms, setCustomForms] = useState<
    Record<string, Record<string, unknown>>
  >({});
  // The strategy of each task, picked in its panel. It lives here because the
  // panel unmounts with its tab, and the main Treinar button must run what the
  // selector shows instead of silently starting a plain single run. `runSignal` is the trigger the active
  // strategy's card listens to.
  const [strategyByTask, setStrategyByTask] = useState<
    Record<string, PanelStrategy>
  >({});
  const [runSignal, setRunSignal] = useState(0);
  // The step each task shows (ADR-156), here so switching task tabs keeps it.
  const [stepByTask, setStepByTask] = useState<Record<string, StepId>>({});
  const stepNav = useMemo<StepNav>(
    () => ({
      stepFor: (key) => stepByTask[key] ?? "data",
      setStep: (key, step) =>
        setStepByTask((prev) =>
          prev[key] === step ? prev : { ...prev, [key]: step },
        ),
    }),
    [stepByTask],
  );
  // A run History sent back to a form (#200), one per task until that task's
  // panel has applied it through its own YAML import.
  const [pendingImports, setPendingImports] = useState<
    Readonly<Record<string, PendingImport>>
  >({});
  const rerunCount = useRef(0);

  // What the guides read and change (ADR-115, ADR-117). Each task keeps its
  // dataset folder in its own form, so the "dataset set" gate follows what the
  // field of the guide's task shows, and the guide's button fills the same field
  // the picker does. Detection reads the field of the source in use.
  const guideDatasetPaths: Record<GuideTask, string> = {
    classification:
      (((formData["data"] ?? {}) as Record<string, unknown>)["base_dir"] as
        | string
        | undefined) ?? "",
    detection:
      detectionForm.data.source === "folder"
        ? detectionForm.data.base_dir
        : detectionForm.data.data_yaml,
    regression: regressionForm.data.base_dir,
    segmentation: segmentationForm.data.base_dir,
    anomaly: anomalyForm.data.base_dir,
  };
  const guideContext = useMemo<GuideContext>(
    () => ({
      selectTask: setActiveKey,
      setDatasetPath: (path, task, setup) => {
        switch (task) {
          case "classification":
            setFormData((prev) => sampleClassificationForm(prev, path));
            break;
          case "detection":
            setDetectionForm((prev) => sampleDetectionForm(prev, path, setup));
            break;
          case "regression":
            setRegressionForm((prev) => sampleRegressionForm(prev, path, setup));
            break;
          case "segmentation":
            setSegmentationForm((prev) => sampleSegmentationForm(prev, path, setup));
            break;
          case "anomaly":
            setAnomalyForm((prev) => sampleAnomalyForm(prev, path, setup));
            break;
        }
      },
      hideTrainingSheet: () => setOverlayVisible(false),
      showTrainingStory: () => setSheetTab("story"),
    }),
    [],
  );

  // Runs are meant to be left alone, so the tab has to say when one ends.
  // Permission is asked when a run actually starts, never on load: a prompt
  // before the user has done anything is the one people reflexively deny, and
  // a denial sticks.
  const announced = useRef<string | null>(null);
  // The latest dictionary for code that must not re-run when only the language
  // changes: the effect below (a re-run mid-run would ask for notification
  // permission again and reset the tab title) and the tasks reload. A ref is
  // not a dependency, so the effect reads the words through it.
  const tRef = useRef(t);
  useEffect(() => {
    tRef.current = t;
  }, [t]);
  useEffect(() => {
    if (status.status === "running") {
      void requestPermission();
      announced.current = null;
      resetTitle(pageTitle(tRef.current.app, getSession()));
      return;
    }
    if (status.status !== "completed" && status.status !== "failed") return;
    const key = `${status.run_id ?? ""}:${status.status}`;
    if (announced.current === key) return;
    announced.current = key;
    announce(
      tRef.current,
      status.status,
      status.run_id ?? tRef.current.app.unnamedRun,
      status.error ?? undefined,
    );
  }, [status.status, status.run_id, status.error]);

  // The overlay stays MOUNTED for the whole life of a run (hidden via CSS when
  // minimized) so its logs and progress survive minimize/reopen.
  const runActive =
    status.status === "queued" ||
    status.status === "running" ||
    status.status === "completed" ||
    status.status === "failed";
  const showOverlay = overlayVisible && runActive;
  const activeTask = tasks.find((task) => task.key === activeKey) ?? tasks[0];
  // The queue snapshot, not the followed run: that run may have ended with others
  // still in line.
  const queuedCount = seededQueueCount;
  const serverBusy = serverRunning({ status: status.status, seededRunning });
  const queueMode = serverBusy || queuedCount > 0;
  const runTask = tasks.find((task) => task.key === runTaskKey) ?? activeTask;

  useRunMotionPause(serverBusy);

  // A page reload does not clear the server's queue, so ask once whether
  // anything is already running or waiting.
  useEffect(() => {
    void readQueueDepth(setSeededQueueCount, setSeededRunning);
  }, []);

  // A followed run that starts or ends changes the line right away.
  useEffect(() => {
    void readQueueDepth(setSeededQueueCount, setSeededRunning);
  }, [status.status]);

  // Keep asking while anything is up: those jobs still drain, and a stale badge
  // is worse than no badge. Stops on its own once the server is idle.
  useEffect(() => {
    if (!queueMode) return;
    const id = setInterval(
      () => void readQueueDepth(setSeededQueueCount, setSeededRunning),
      3000,
    );
    return () => clearInterval(id);
  }, [queueMode]);

  useEffect(() => {
    if (queueNotice === null) return;
    const id = setTimeout(() => setQueueNotice(null), 5000);
    return () => clearTimeout(id);
  }, [queueNotice]);

  useEffect(() => {
    fetchSchema()
      .then((s) => {
        setSchema(s);
        const defaults = buildDefaults(s, s.$defs ?? {}) as Record<
          string,
          unknown
        >;
        setFormData(defaults);
      })
      .catch(() => {
        /* server not running during build — ignore */
      });
  }, []);

  const reloadTasks = useCallback(() => {
    fetchTasks()
      .then((res) => {
        setTaskRows(res.tasks);
        // A hidden or deleted task must not stay selected — its panel would
        // fetch a schema for a tab that no longer exists.
        const merged = mergeTasks(
          tRef.current,
          taskDefinitions(tRef.current),
          res.tasks,
        );
        setActiveKey((current) =>
          merged.some((task) => task.key === current) ? current : merged[0].key,
        );
      })
      .catch(() => {
        /* older server or none: the five built-in tabs still work */
      });
  }, []);

  useEffect(() => {
    reloadTasks();
  }, [reloadTasks]);

  const activeCustomForm = customForms[activeKey] ?? {};
  // Stable per key: CustomTaskPanel's schema effect depends on this identity.
  const setActiveCustomForm = useCallback(
    (next: Record<string, unknown>) =>
      setCustomForms((prev) => ({ ...prev, [activeKey]: next })),
    [activeKey],
  );

  const showRunMeta = (meta: RunMeta) => {
    setCustomRun(meta.custom);
    setRunTaskKey(meta.taskKey);
    setBlockKind(meta.blockKind);
    setPipelineSummary(meta.pipeline);
    setQueueSize(meta.queueSize);
    setStorySpec(meta.story);
    setCodeSettings(meta.code ?? null);
    // A run opens on its log.
    setSheetTab("log");
  };

  // Opens the training sheet on a run that is executing. Its record comes from
  // this tab's submission or, after a reload or from another tab, its queue entry.
  const watchRun = (runId: string, meta: RunMeta) => {
    showRunMeta(meta);
    setResultsVisible(false);
    setOverlayVisible(true);
    attach(runId);
  };

  const watchJob = (job: QueuedJobInfo) => {
    setShowQueue(false);
    if (status.run_id === job.run_id && status.status === "running") {
      setOverlayVisible(true);
      return;
    }
    const identity = runIdentityFromJob(job);
    watchRun(
      job.run_id,
      queuedMeta.current.get(job.run_id) ?? {
        ...identity,
        pipeline: [],
        queueSize: undefined,
        story: storySpecFor(identity.custom ? "custom" : identity.taskKey, null),
      },
    );
  };

  // Every submission goes through here. With the server idle the run starts fresh
  // and the sheet follows it; with anything in flight it joins the line, and the
  // run being followed, its log and its result stay as they are (ADR-159).
  const launch = async (
    meta: RunMeta,
    body: Record<string, unknown>,
    opts?: Parameters<typeof submit>[1],
  ) => {
    setSubmitting(true);
    try {
      if (!queueMode) {
        reset();
        showRunMeta(meta);
        setResultsVisible(false);
        setOverlayVisible(true);
        await submit(body, opts);
        return;
      }
      const res = await enqueue(body, opts);
      if (res === null) return;
      queuedMeta.current.set(res.run_id, meta);
      void readQueueDepth(setSeededQueueCount, setSeededRunning);
      if (res.status === "running") watchRun(res.run_id, meta);
      else setQueueNotice(t.bottomBar.enqueued);
    } finally {
      setSubmitting(false);
    }
  };

  // A custom task shares the whole single-run surface (overlay, results,
  // history); only the submit URL differs (ADR-058).
  const startCustom = async (
    key: string,
    body: Record<string, unknown>,
    kind: string,
    queue?: number,
    run?: (p: Record<string, unknown>) => Promise<RunResponse>,
  ) => {
    await launch(
      {
        custom: true,
        taskKey: key,
        blockKind: kind,
        pipeline: [],
        queueSize: queue,
        story: storySpecFor("custom", null),
      },
      body,
      { run: run ?? ((p) => runCustomTask(key, p)) },
    );
  };

  // The task families History can send a run back to: the tabs there are now.
  const rerunFamilies = useMemo(
    () => tasks.map((task) => (isCustomTask(task) ? `custom:${task.key}` : task.key)),
    [tasks],
  );
  const openRerun = (request: RerunRequest) => {
    rerunCount.current += 1;
    const plan = planRerun(request, rerunFamilies, rerunCount.current);
    if (!plan) return;
    setShowHistory(false);
    setResultsVisible(false);
    setActiveKey(plan.tab);
    setPendingImports((prev) => ({ ...prev, [plan.tab]: plan.pending }));
  };
  const takeImport = (id: number) =>
    setPendingImports((prev) => takePendingImport(prev, activeKey, id));

  const activeStrategy = strategyByTask[activeKey] ?? "simple";
  const setActiveStrategy = (s: PanelStrategy) =>
    setStrategyByTask((prev) => ({ ...prev, [activeKey]: s }));

  // Why the open experiment cannot train on Colab: another task, or a strategy
  // that is several runs (ADR-056, ADR-193).
  const colabBlocked = colabBlock({
    task: activeKey,
    custom: isCustomTask(activeTask),
    strategy: activeStrategy,
  });
  // Colab stays picked across tabs, and counts only where it can train.
  const colabOn = target === "colab" && colabBlocked !== "task";
  const classificationBaseDir = String(
    ((formData["data"] ?? {}) as Record<string, unknown>)["base_dir"] ?? "",
  );
  const colabProblem = colabOn ? colabDataProblem(colabSetup, classificationBaseDir) : null;

  // What the Dados step shows while Colab is picked; null on this machine.
  const colabTarget = useMemo(
    () =>
      colabOn
        ? {
            setup: colabSetup,
            onChange: (patch: Partial<ColabSetup>) =>
              setColabSetup((prev) => ({ ...prev, ...patch })),
            formBaseDir: classificationBaseDir,
            problem: colabProblem,
          }
        : null,
    [colabOn, colabSetup, classificationBaseDir, colabProblem],
  );

  const handleTrain = async () => {
    // A Colab run (ADR-163) is a classification payload sent to another route.
    const colab = colabOn ? colabLaunchOf(colabSetup, classificationBaseDir) : undefined;
    if (colabOn && (colabBlocked !== null || !colab)) return;
    // Classification encodes most strategies in config.block, so its payload
    // already carries them, and its panel only reports "replicates", which is
    // not a block. That one, like the standalone panels' strategies, lives in
    // a card this signal triggers.
    if (activeStrategy !== "simple") {
      setRunSignal((n) => n + 1);
      return;
    }
    if (isCustomTask(activeTask)) {
      await startCustom(
        activeTask.key,
        buildCustomPayload(activeCustomForm, device),
        "custom",
      );
      return;
    }
    if (activeKey === "detection") {
      const payload: Record<string, unknown> = {
        ...buildDetectionPayload(detectionForm),
        device: { kind: device.kind, gpu_ids: device.gpu_ids },
      };
      await launch(
        {
          custom: false,
          taskKey: "detection",
          blockKind: "detection",
          pipeline: [],
          queueSize: undefined,
          story: storySpecFor("detection", payload),
          code: codeSettingsFor("detection", payload),
        },
        payload,
        { detection: true },
      );
      return;
    }
    if (activeKey === "regression") {
      const payload: Record<string, unknown> = {
        ...buildRegressionPayload(regressionForm),
        device: { kind: device.kind, gpu_ids: device.gpu_ids },
      };
      await launch(
        {
          custom: false,
          taskKey: "regression",
          blockKind: "regression",
          pipeline: [],
          queueSize: undefined,
          story: storySpecFor("regression", payload),
          code: codeSettingsFor("regression", payload),
        },
        payload,
        { regression: true },
      );
      return;
    }
    if (activeKey === "segmentation") {
      const payload: Record<string, unknown> = {
        ...buildSegmentationPayload(segmentationForm),
        device: { kind: device.kind, gpu_ids: device.gpu_ids },
      };
      await launch(
        {
          custom: false,
          taskKey: "segmentation",
          blockKind: "segmentation",
          pipeline: [],
          queueSize: undefined,
          story: storySpecFor("segmentation", payload),
          code: codeSettingsFor("segmentation", payload),
        },
        payload,
        { segmentation: true },
      );
      return;
    }
    if (activeKey === "anomaly") {
      const payload: Record<string, unknown> = {
        ...buildAnomalyPayload(anomalyForm),
        device: { kind: device.kind, gpu_ids: device.gpu_ids },
      };
      await launch(
        {
          custom: false,
          taskKey: "anomaly",
          blockKind: "anomaly",
          pipeline: [],
          queueSize: undefined,
          story: storySpecFor("anomaly", payload),
          code: codeSettingsFor("anomaly", payload),
        },
        payload,
        { anomaly: true },
      );
      return;
    }
    if (activeKey !== "classification") return;
    // Inject the live device selection so the backend actually honors it
    // (instead of always defaulting to CUDA when present).
    const payload: Record<string, unknown> = {
      ...formData,
      device: { kind: device.kind, gpu_ids: device.gpu_ids },
    };
    // Extract pipeline filter names so the overlay can surface what's active.
    const data = (payload["data"] as Record<string, unknown> | undefined) ?? {};
    const pp = (data["preprocessing"] as Record<string, unknown> | undefined) ?? {};
    const steps = Array.isArray(pp["steps"])
      ? (pp["steps"] as Array<Record<string, unknown>>)
      : [];
    const pipeline = steps.map((s) => String(s["kind"] ?? "")).filter(Boolean);

    // Surface the active block kind + queue size so the overlay can warn
    // about multi-trial blocks before the first SSE epoch lands.
    const kind = String(payload["block"] ?? "classification");
    let qSize: number | undefined;
    if (kind === "grid_search") {
      const gs = (payload["grid_search"] ?? {}) as Record<string, unknown>;
      const hp = (gs["hyperparameters"] ?? {}) as Record<string, unknown>;
      const trials = Object.values(hp).reduce<number>(
        (acc, vals) => acc * Math.max(Array.isArray(vals) ? vals.length : 1, 1),
        Object.keys(hp).length === 0 ? 0 : 1,
      );
      qSize = trials || undefined;
    } else if (kind === "random_search") {
      const rs = (payload["random_search"] ?? {}) as Record<string, unknown>;
      const n = rs["n_trials"];
      qSize = typeof n === "number" ? n : undefined;
    } else if (kind === "cross_validation") {
      const cv = (payload["cross_validation"] ?? {}) as Record<string, unknown>;
      const n = cv["n_folds"];
      qSize = typeof n === "number" ? n : undefined;
    } else if (kind === "model_comparison") {
      const mc = (payload["model_comparison"] ?? {}) as Record<string, unknown>;
      const names = mc["model_names"];
      qSize = Array.isArray(names) ? names.length : undefined;
    }
    await launch(
      {
        custom: false,
        taskKey: "classification",
        blockKind: kind,
        pipeline,
        queueSize: qSize,
        story: storySpecFor("classification", payload),
        code: codeSettingsFor("classification", payload),
      },
      colab ? { config: payload, ...colab } : payload,
      colab ? { run: runColabExperiment } : undefined,
    );
  };

  // Model comparison (ADR-044) for the standalone tasks: trains the picked
  // architectures on the same dataset and ranks them. Reuses the overlay (queue
  // banner) + ResultsView (comparison report); no per-epoch stream.
  // Build the base task config dict for an advanced run (comparison / sweep).
  const buildTaskBase = (task: AdvancedTask): Record<string, unknown> => {
    if (task === "regression") return buildRegressionPayload(regressionForm);
    if (task === "segmentation") return buildSegmentationPayload(segmentationForm);
    if (task === "anomaly") return buildAnomalyPayload(anomalyForm);
    return buildDetectionPayload(detectionForm);
  };

  // Task K-fold CV (ADR-050): folds over the train split, fold-a-fold metrics
  // + mean ± std. Same overlay/results flow; one fold trains at a time.
  const handleTaskCv = async (
    task: "regression" | "segmentation" | "detection",
    payload: CvPayload,
  ) => {
    const config = {
      ...buildTaskBase(task),
      device: { kind: device.kind, gpu_ids: device.gpu_ids },
    };
    await launch(
      {
        custom: false,
        taskKey: task,
        blockKind: "cross_validation",
        pipeline: [],
        queueSize: payload.n_folds,
        story: storySpecFor(task, config),
      },
      { config, ...payload },
      { run: (p) => runTaskCv(task, p) },
    );
  };

  // Multi-seed replicates (ADR-056): same config, N seeds, mean ± CI report.
  // Same overlay/results flow as sweeps; one trial trains at a time.
  // Classification's form is the config itself; its block goes as a single
  // training's (replicatesLaunch).
  const handleReplicates = async (
    task: AdvancedTask | "classification",
    payload: ReplicatesPayload,
  ) => {
    const config = {
      ...(task === "classification" ? formData : buildTaskBase(task)),
      device: { kind: device.kind, gpu_ids: device.gpu_ids },
    };
    const { body, run } = replicatesLaunch(task, config, payload);
    await launch(
      {
        custom: false,
        taskKey: task,
        blockKind: "replicates",
        pipeline: [],
        queueSize: payload.seeds?.length ?? payload.n_replicates ?? undefined,
        story: storySpecFor(task, config),
      },
      body,
      { run },
    );
  };

  // Replicated comparison (ADR-061, ADR-193): the form is the baseline, each
  // variant overrides one field, and all train on the same seeds so the
  // backend can pair them. Classification's block goes as in Réplicas.
  const handleReplicatedComparison = async (
    task: AdvancedTask | "classification",
    payload: ReplicatedComparisonPayload,
  ) => {
    const config = {
      ...(task === "classification" ? formData : buildTaskBase(task)),
      device: { kind: device.kind, gpu_ids: device.gpu_ids },
    };
    const { body, run, units } = replicatedComparisonLaunch(task, config, payload);
    await launch(
      {
        custom: false,
        taskKey: task,
        blockKind: "replicated-comparison",
        pipeline: [],
        queueSize: units,
        story: storySpecFor(task, config),
      },
      body,
      { run },
    );
  };

  // Hyperparameter sweep (ADR-045) for the standalone tasks: grid/random search
  // over dot-paths, ranked by the chosen metric. Same overlay/results flow.
  const handleSweep = async (
    task: AdvancedTask,
    payload: SweepPayload,
  ) => {
    const space = payload.search_space;
    const qSize =
      payload.mode === "grid"
        ? Object.values(space).reduce<number>(
            (acc, v) => acc * (Array.isArray(v) ? v.length : 1),
            Object.keys(space).length === 0 ? 0 : 1,
          )
        : payload.n_trials;
    const config = {
      ...buildTaskBase(task),
      device: { kind: device.kind, gpu_ids: device.gpu_ids },
    };
    await launch(
      {
        custom: false,
        taskKey: task,
        blockKind: payload.mode === "grid" ? "grid_search" : "random_search",
        pipeline: [],
        queueSize: qSize || undefined,
        story: storySpecFor(task, config),
      },
      { config, ...payload },
      { run: (p) => runSweep(task, p) },
    );
  };

  // Model comparison (ADR-044): one unit per architecture, ranked by the
  // chosen metric. Same overlay/results flow.
  const handleCompare = async (task: AdvancedTask, payload: ComparePayload) => {
    const config = {
      ...buildTaskBase(task),
      device: { kind: device.kind, gpu_ids: device.gpu_ids },
    };
    await launch(
      {
        custom: false,
        taskKey: task,
        blockKind: "model_comparison",
        pipeline: [],
        queueSize: payload.model_names.length,
        story: storySpecFor(task, config),
      },
      { config, ...payload },
      { run: (p) => runCompare(task, p) },
    );
  };

  // A finished run's results stay on the tab of the task that ran it: another
  // task's tab shows its own form, and coming back shows the results again.
  const showResults =
    resultsVisible && result !== null && resultsOnTab(
    runTaskKey,
    activeKey,
    tasks.map((task) => task.key),
  );

  // Treinar unlocks on the Revisão step once the dataset is set (ADR-156).
  // A researcher's own task has no dataset field App can read: its review is
  // the only gate.
  const activeStep = stepNav.stepFor(activeKey);
  const datasetReady = isCustomTask(activeTask)
    ? true
    : (guideDatasetPaths[activeKey as GuideTask] ?? "").trim() !== "";
  const trainLockReason = showResults
    ? null
    : activeStep !== "review"
      ? t.bottomBar.trainLockedReview
      : colabOn && colabBlocked === "replicates"
        ? t.colab.replicatesBlocked
        : colabOn && colabBlocked === "comparison"
          ? t.colab.comparisonBlocked
          : colabOn
            ? colabProblem !== null
              ? t.colab.target.lockedData
              : null
            : !datasetReady
              ? t.bottomBar.trainLockedData
              : null;

  return (
    <div
      className="stage"
      data-task={activeKey}
      style={{
        // index.css colors the built-in tasks; a researcher's task takes its own.
        ...(isCustomTask(activeTask) ? stageAccentVars(activeTask.accent) : {}),
        minHeight: "100vh",
        position: "relative",
        // `clip`, not `hidden`: a hidden overflow is a scroll container, and
        // the step rail's `position: sticky` would stick to it, not the page.
        overflow: "clip",
        fontFamily: "var(--font-sans)",
        color: "var(--vf-text)",
      }}
    >
      {/* The welcome and the guide come before the skip link on purpose. Both are
          fixed layers (z-index 40 and 95), so their place in the DOM changes
          nothing on screen; but when one closes with the focus on its own button
          ("Entrar", "Fechar o guia"), the browser resumes Tab from where that
          button was. Here, the next Tab lands on the skip link; rendered after
          <main>, it left the page. A keyboard user also reaches an open guide
          card first. */}
      <WelcomeOverlay
        key={askName ? "ask" : pickProfile ? "pick" : newProfile ? "create" : "boot"}
        forceAsk={askName}
        forcePick={pickProfile}
        forceCreate={newProfile}
        onProfile={(p, shared) => {
          // The History is the profile's: another profile's count and open sheet
          // would describe runs this one cannot see.
          if (profileSlugRef.current !== null && profileSlugRef.current !== p.slug) {
            setHistoryCount(0);
            setShowHistory(false);
          }
          profileSlugRef.current = p.slug;
          setProfile(p);
          setSharedServer(shared);
        }}
        onName={(n) => {
          setUserName(n);
          setAskName(false);
          setPickProfile(false);
          setNewProfile(false);
          // Só na primeira vez: quem já viu (ou dispensou) o guia entra direto.
          if (!readTourSeen()) setTour("convite");
        }}
      />
      {tour !== "none" && (
        <GuidedTour
          key={tour}
          invite={tour === "convite"}
          guide={tour === "convite" ? undefined : tour}
          events={progressEvents}
          activeTask={activeKey}
          datasetPaths={guideDatasetPaths}
          context={guideContext}
          onClose={() => setTour("none")}
          onLearn={() => {
            setTour("none");
            setShowLearn(true);
          }}
        />
      )}
      <SkipLink />

      <Header
        userName={profile && profileHasName(profile) ? profile.name : userName}
        pronoun={profile?.pronoun ?? readUserPronoun()}
        onChangeName={() => setAskName(true)}
        onGuide={setTour}
        onLearn={() => setShowLearn(true)}
        profile={profile}
        sharedServer={sharedServer}
        onProfileSaved={(p) => {
          profileRef.current = p;
          setProfile(p);
        }}
        onChangeProfile={() => setPickProfile(true)}
        onNewProfile={() => setNewProfile(true)}
        profileSlug={profile?.slug}
        taskColor={
          isCustomTask(activeTask)
            ? {
                color: activeTask.accent,
                registered:
                  registeredTasks.find((task) => task.key === activeTask.key)?.accent ??
                  activeTask.accent,
                taskLabel: activeTask.label,
                onChange: (color) => chooseTaskColor(activeTask.key, color),
              }
            : undefined
        }
      />

      <TabBar tasks={tasks} activeKey={activeKey} setActiveKey={setActiveKey} />

      <main
        id="vf-main"
        tabIndex={-1}
        className="vf-app-main"
        style={{
          position: "relative",
          zIndex: 2,
          maxWidth: 1280,
          margin: "0 auto",
          padding: "34px 40px",
          paddingBottom: "max(140px, var(--vf-bar-clearance, 0px))",
        }}
      >
        <TaskHero task={activeTask} />

        {/* A crash in a panel leaves the header, tabs and bottom bar up with a
            notice in its place, instead of a blank page. */}
        <ContentBoundary resetKey={activeKey}>
        <StepNavContext.Provider value={stepNav}>
        {showResults ? (
          <ResultsView
            result={result}
            taskAccent={activeTask.accent}
            // Anomaly ranks on the test set: say so under its comparison (ADR-131).
            comparisonNote={
              activeKey === "anomaly"
                ? t.resultsView.comparison.testSetNote
                : undefined
            }
            // Only a stopped run lists fewer units than it planned; for any other
            // the report's own count is the one to trust.
            submittedUnits={result.stopped === true ? (queueSize ?? null) : null}
            onOpenInHistory={(runId) => {
              setHistoryTarget({ runId });
              setShowHistory(true);
            }}
            onClose={() => {
              setResultsVisible(false);
              reset();
            }}
          />
        ) : isCustomTask(activeTask) ? (
          <CustomTaskPanel
            task={activeTask}
            formData={activeCustomForm}
            setFormData={setActiveCustomForm}
            validationErrors={validationErrors}
            busy={submitting}
            onSweep={(payload) =>
              void startCustom(
                activeTask.key,
                {
                  config: buildCustomPayload(activeCustomForm, device),
                  ...payload,
                },
                payload.mode === "grid" ? "grid_search" : "random_search",
                undefined,
                (p) => runCustomSweep(activeTask.key, p),
              )
            }
            onReplicates={(payload) =>
              void startCustom(
                activeTask.key,
                {
                  config: buildCustomPayload(activeCustomForm, device),
                  ...payload,
                },
                "replicates",
                payload.seeds?.length ?? payload.n_replicates ?? undefined,
                (p) => runCustomReplicates(activeTask.key, p),
              )
            }
            onReplicatedComparison={(payload) =>
              void startCustom(
                activeTask.key,
                {
                  config: buildCustomPayload(activeCustomForm, device),
                  ...payload,
                },
                "replicated-comparison",
                comparisonUnits(payload),
                (p) => runCustomReplicatedComparison(activeTask.key, p),
              )
            }
            strategy={activeStrategy}
            onStrategyChange={setActiveStrategy}
            runSignal={runSignal}
            pendingImport={pendingImports[activeKey]}
            onImportApplied={takeImport}
            onRemoved={reloadTasks}
          />
        ) : activeKey === "detection" ? (
          <DetectionPanel
            formData={detectionForm}
            setFormData={setDetectionForm}
            accent={activeTask.accent}
            validationErrors={validationErrors}
            busy={submitting}
            onSweep={(payload) => void handleSweep("detection", payload)}
            onReplicates={(payload) =>
              void handleReplicates("detection", payload)
            }
            onReplicatedComparison={(payload) =>
              void handleReplicatedComparison("detection", payload)
            }
            onCv={(payload) => void handleTaskCv("detection", payload)}
            strategy={activeStrategy}
            onStrategyChange={setActiveStrategy}
            runSignal={runSignal}
            pendingImport={pendingImports[activeKey]}
            onImportApplied={takeImport}
          />
        ) : activeKey === "regression" ? (
          <RegressionPanel
            formData={regressionForm}
            setFormData={setRegressionForm}
            accent={activeTask.accent}
            validationErrors={validationErrors}
            busy={submitting}
            onSweep={(payload) => void handleSweep("regression", payload)}
            onReplicates={(payload) =>
              void handleReplicates("regression", payload)
            }
            onReplicatedComparison={(payload) =>
              void handleReplicatedComparison("regression", payload)
            }
            onCv={(payload) => void handleTaskCv("regression", payload)}
            strategy={activeStrategy}
            onStrategyChange={setActiveStrategy}
            runSignal={runSignal}
            pendingImport={pendingImports[activeKey]}
            onImportApplied={takeImport}
          />
        ) : activeKey === "segmentation" ? (
          <SegmentationPanel
            formData={segmentationForm}
            setFormData={setSegmentationForm}
            accent={activeTask.accent}
            validationErrors={validationErrors}
            busy={submitting}
            onSweep={(payload) => void handleSweep("segmentation", payload)}
            onReplicates={(payload) =>
              void handleReplicates("segmentation", payload)
            }
            onReplicatedComparison={(payload) =>
              void handleReplicatedComparison("segmentation", payload)
            }
            onCv={(payload) => void handleTaskCv("segmentation", payload)}
            strategy={activeStrategy}
            onStrategyChange={setActiveStrategy}
            runSignal={runSignal}
            pendingImport={pendingImports[activeKey]}
            onImportApplied={takeImport}
          />
        ) : activeKey === "anomaly" ? (
          <AnomalyPanel
            formData={anomalyForm}
            setFormData={setAnomalyForm}
            accent={activeTask.accent}
            validationErrors={validationErrors}
            busy={submitting}
            onReplicates={(payload) =>
              void handleReplicates("anomaly", payload)
            }
            onReplicatedComparison={(payload) =>
              void handleReplicatedComparison("anomaly", payload)
            }
            onCompare={(payload) => void handleCompare("anomaly", payload)}
            strategy={activeStrategy}
            onStrategyChange={setActiveStrategy}
            runSignal={runSignal}
            pendingImport={pendingImports[activeKey]}
            onImportApplied={takeImport}
          />
        ) : (
          <ColabTargetContext.Provider value={colabTarget}>
          <ParamPanel
            task={activeTask}
            schema={schema}
            formData={formData}
            setFormData={setFormData}
            validationErrors={validationErrors}
            busy={submitting}
            strategy={activeStrategy}
            onStrategyChange={setActiveStrategy}
            onReplicates={(payload) =>
              void handleReplicates("classification", payload)
            }
            onReplicatedComparison={(payload) =>
              void handleReplicatedComparison("classification", payload)
            }
            runSignal={runSignal}
            pendingImport={pendingImports[activeKey]}
            onImportApplied={takeImport}
          />
          </ColabTargetContext.Provider>
        )}
        </StepNavContext.Provider>
        </ContentBoundary>

        {error && !showOverlay && (
          <div
            style={{
              marginTop: 16,
              padding: "14px 18px",
              background: "oklch(0.704 0.191 22.216 / 0.10)",
              border: "1px solid oklch(0.704 0.191 22.216 / 0.4)",
              borderRadius: 12,
              fontFamily: "var(--font-mono)",
              fontSize: 13,
              color: "oklch(calc(0.85 - var(--lt-flip, 0) * 0.4) 0.14 22)",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              lineHeight: 1.55,
            }}
          >
            <div style={{ fontSize: 10, letterSpacing: "0.16em", textTransform: "uppercase", color: "oklch(0.7 0.18 22)", marginBottom: 4 }}>
              {t.app.error}
            </div>
            {error}
          </div>
        )}
      </main>

      <BottomBar
        onHistory={() => {
          // The header opens the list, never a run a results view asked for.
          setHistoryTarget(null);
          setShowHistory(true);
        }}
        onDatasets={() => setShowDatasets(true)}
        onQueue={() => setShowQueue(true)}
        onTrain={() => void handleTrain()}
        disabled={submitting}
        trainLabel={
          colabOn && colabBlocked === null
            ? t.colab.target.train
            : (t.app.train[activeStrategy] ?? t.app.train.simple)
        }
        lockReason={trainLockReason}
        historyCount={historyCount}
        queuedCount={queuedCount}
        serverRunning={serverBusy}
        selection={device}
        onSelectionChange={(next) => {
          setDevice(next);
          setTarget("local");
        }}
        colab={{
          active: colabOn,
          accelerator: colabSetup.accelerator,
          blocked:
            colabBlocked === "task"
              ? t.colab.target.onlyClassification
              : colabBlocked === "replicates"
                ? t.colab.replicatesBlocked
                : colabBlocked === "comparison"
                  ? t.colab.comparisonBlocked
                  : undefined,
          onPick: (accelerator) => {
            setColabSetup((prev) => ({ ...prev, accelerator }));
            setTarget("colab");
          },
        }}
        isRunning={status.status === "running"}
        queueMode={queueMode}
        notice={queueNotice}
      />

      {showHistory && (
      <CustomAccentsContext.Provider value={customAccents}>
      <LazySurface>
      <HistoryOverlay
        onClose={() => {
          setShowHistory(false);
          setHistoryTarget(null);
        }}
        initialTarget={historyTarget}
        // The finished job is not listed (its History entry failed to write, or
        // a Colab search left its units on the VM): its results view stays.
        onTargetMissing={() => {
          setShowHistory(false);
          setHistoryTarget(null);
          setResultsVisible(true);
        }}
        onCountChange={setHistoryCount}
        onFirstTraining={() => {
          setShowHistory(false);
          setHistoryTarget(null);
          setTour("firstTraining");
        }}
        // `activeKey` is already the family the history groups by: the task
        // tabs are classification/detection/... and custom tasks carry their
        // own key, which the history prefixes to match its `custom:<key>` runs.
        initialTask={
          isCustomTask(activeTask) ? `custom:${activeKey}` : activeKey
        }
        rerun={{ families: rerunFamilies, onRerun: openRerun }}
      />
      </LazySurface>
      </CustomAccentsContext.Provider>
      )}

      <DatasetsOverlay
        open={showDatasets}
        onClose={() => setShowDatasets(false)}
        onTasksChanged={reloadTasks}
      />

      <QueueOverlay
        open={showQueue}
        onClose={() => setShowQueue(false)}
        onCountChange={setSeededQueueCount}
        onRunningChange={setSeededRunning}
        onWatch={watchJob}
        tourOpen={tour !== "none"}
      />

      {runActive && (
        <TrainingOverlay
          key={status.run_id ?? "pending"}
          status={status}
          progressEvents={progressEvents}
          visible={overlayVisible}
          taskAccent={runTask.accent}
          taskLabel={runTask.label}
          taskKey={runTask.key}
          pipelineSummary={pipelineSummary}
          blockKind={blockKind}
          queueSize={queueSize}
          report={result?.report ?? null}
          stopped={result?.stopped ?? null}
          customRun={customRun}
          story={storySpec}
          codeSettings={codeSettings}
          tab={sheetTab}
          onTabChange={setSheetTab}
          onClose={() => setOverlayVisible(false)}
          onViewResults={() => {
            setOverlayVisible(false);
            // The run's History entry is its results page; a job History cannot
            // name keeps the results view.
            const target = result ? historyTargetForResult(result) : null;
            if (target) {
              setHistoryTarget(target);
              setShowHistory(true);
            } else {
              setResultsVisible(true);
            }
          }}
        />
      )}
      {showLearn && (
        <LazySurface>
          <LearnOverlay
            onClose={() => setShowLearn(false)}
            onFirstTraining={() => {
              setShowLearn(false);
              setTour("firstTraining");
            }}
          />
        </LazySurface>
      )}
    </div>
  );
}
