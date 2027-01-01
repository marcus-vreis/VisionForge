import { StepShell } from "./StepShell";
import { ReviewStep, type ReviewSection } from "./ReviewStep";
import { countChanged, errorsUnder, type StepId } from "../lib/steps";
import { datasetLabel, suggestExperimentName } from "../lib/experiment-name";
import { useAutoExperimentName } from "../lib/use-auto-experiment-name";
import { paramHelp } from "../lib/param-help";
import { useT } from "../i18n/useT";
import { runPicker } from "../lib/picker-feedback";
import { PickerNote } from "./PickerNote";
import { sampleSegmentationForm } from "../lib/guides/sample-forms";
import { SampleDatasetButton } from "./SampleDatasetButton";
import { ServerFoldersNote } from "./ServerFoldersNote";
import { ModelAdvice } from "./ModelAdvice";
import { AdvancedFields } from "./AdvancedFields";
import { useState } from "react";
import { fetchTaskSchema, pickDatasetFolder } from "../api/client";
import {
  makeDefaultSegmentationForm,
  SEGMENTATION_LOSSES,
  segmentationModels,
  buildSegmentationPayload,
  ignoreIndexCollides,
  segmentationFormFromPayload,
  type SegmentationForm,
} from "../lib/segmentation-models";
import { importedAlternateModel, withoutImportedModel } from "../lib/model-source";
import { exportConfigToYaml, importIntoForm } from "../lib/yaml-config";
import { usePendingImport, type PendingImportProps } from "../hooks/usePendingImport";
import { validationLine, type ValidationError } from "../hooks/useExperiment";
import { NumberField, SelectField, Segmented, TextField, Toggle } from "./controls";
import { CvCard, type CvPayload } from "./CvCard";
import { StrategyCard, type PanelStrategy } from "./ExperimentHeader";
import { ReplicatesCard } from "./ReplicatesCard";
import { ReplicatedComparisonCard } from "./ReplicatedComparisonCard";
import type { ReplicatedComparisonPayload } from "../lib/replicated-comparison-form";
import { SegmentationDatasetStats } from "./TaskDatasetStats";
import { DatasetAudit } from "./DatasetAudit";
import { OtherModelNote } from "./OtherModelNote";
import { MaskAnalysis } from "./MaskAnalysis";
import { SweepCard, type SweepPayload } from "./SweepCard";
import { TransformsSection } from "./TransformsSection";
import type { ReplicatesPayload } from "../lib/replicates-form";
import { ROUTE, useOpenStrategies, useRouteOpen } from "../lib/session";

/** A split's image folder for the audit; blank when the split is (it is then left out). */
function imagesOf(dir: string, subdir: string): string {
  return dir.trim() ? `${dir}/${subdir}` : "";
}

const SWEEP_PATH_HINTS = [
  "training.learning_rate",
  "training.batch_size",
  "model.name",
];

interface SegmentationPanelProps extends PendingImportProps {
  formData: SegmentationForm;
  setFormData: (updater: (prev: SegmentationForm) => SegmentationForm) => void;
  accent: string;
  validationErrors: ValidationError[];
  busy?: boolean;
  onSweep?: (payload: SweepPayload) => void;
  onReplicates?: (payload: ReplicatesPayload) => void;
  /** Launches the paired comparison (ADR-193); without it, no card. */
  onReplicatedComparison?: (payload: ReplicatedComparisonPayload) => void;
  /** The active strategy. App holds it: this panel unmounts with its tab, and
   *  the main Treinar button is labelled and routed by it. */
  strategy?: PanelStrategy;
  onStrategyChange?: (strategy: PanelStrategy) => void;
  /** Incremented by Treinar so the selected strategy's card runs. */
  runSignal?: number;
  onCv?: (payload: CvPayload) => void;
}

const sectionLabel: React.CSSProperties = {
  fontFamily: "var(--font-mono)",
  fontSize: 10,
  letterSpacing: "0.22em",
  textTransform: "uppercase",
  color: "var(--vf-text-muted)",
  marginBottom: 12,
};

const grid: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))",
  gap: 18,
};

/** Schema-aligned form for a paired image/mask semantic-segmentation run. */
export function SegmentationPanel({
  formData,
  setFormData,
  accent,
  validationErrors,
  busy,
  onSweep,
  onReplicates,
  strategy = "simple",
  onStrategyChange,
  onReplicatedComparison,
  runSignal,
  onCv,
  pendingImport,
  onImportApplied,
}: SegmentationPanelProps) {
  const t = useT();
  const compareMetrics = [
    { value: "miou", label: "mIoU" },
    { value: "dice", label: "Dice" },
    { value: "pixel_acc", label: t.segmentationPanel.pixelAcc },
  ];
  const [picking, setPicking] = useState(false);
  const [pickNote, setPickNote] = useState<string | null>(null);
  const chooseStrategy = (s: PanelStrategy) => onStrategyChange?.(s);
  // The YAML button's import; a run sent from History goes through it too (#200).
  const importConfig = async (data: Record<string, unknown>): Promise<string | null> => {
    // Schema unavailable → import tolerantly; the submit's 422 covers it.
    const schema = await fetchTaskSchema("segmentation").catch(() => null);
    const imported = importIntoForm(t, data, schema, segmentationFormFromPayload);
    if ("problem" in imported) return imported.problem;
    setFormData(() => imported.form);
    return null;
  };
  const { notice, replicatesPreset } = usePendingImport({
    taskKey: "segmentation",
    pendingImport,
    onImportApplied,
    ready: true,
    importConfig,
    refusesOnProblem: true,
    onStrategy: chooseStrategy,
  });

  const setModel = (patch: Partial<SegmentationForm["model"]>) =>
    setFormData((p) => ({ ...p, model: { ...p.model, ...patch } }));
  const setData = (patch: Partial<SegmentationForm["data"]>) =>
    setFormData((p) => ({ ...p, data: { ...p.data, ...patch } }));
  const setTraining = (patch: Partial<SegmentationForm["training"]>) =>
    setFormData((p) => ({ ...p, training: { ...p.training, ...patch } }));
  const setTransforms = (patch: Partial<SegmentationForm["transforms"]>) =>
    setFormData((p) => ({ ...p, transforms: { ...p.transforms, ...patch } }));
  const setPreprocessing = (steps: SegmentationForm["preprocessing"]) =>
    setFormData((p) => ({ ...p, preprocessing: steps }));

  const canPickFolder = useRouteOpen(ROUTE.pickFolder);
  const onPickFolder = async () => {
    setPicking(true);
    try {
      setPickNote(
        await runPicker(
          pickDatasetFolder,
          (path) => setData({ base_dir: path }),
          { canceled: t.datasetPicker.cancelled, failed: t.datasetPicker.pickFailed },
        ),
      );
    } finally {
      setPicking(false);
    }
  };

  const collides = ignoreIndexCollides(formData);

  const card: React.CSSProperties = {
    background: "var(--vf-panel)",
    border: "1px solid var(--vf-panel-stroke)",
    borderRadius: 18,
    padding: 26,
    backdropFilter: "blur(14px)",
  };

  const warnBanner: React.CSSProperties = {
    padding: "12px 16px",
    background: "oklch(0.704 0.191 22.216 / 0.10)",
    border: "1px solid oklch(0.704 0.191 22.216 / 0.4)",
    borderRadius: 12,
    fontFamily: "var(--font-mono)",
    fontSize: 12,
    color: "oklch(calc(0.85 - var(--lt-flip, 0) * 0.4) 0.14 22)",
  };

  const defaults = makeDefaultSegmentationForm();
  // A model of `user_models/` that replaces the architecture, from an imported
  // YAML; the segmentation config has no `timm_model`.
  const otherModel = importedAlternateModel(formData.imported, ["custom_model"]);
  const datasetPath = formData.data.base_dir;
  const strategies = useOpenStrategies<{ value: PanelStrategy; label: string }>("segmentation", [
    { value: "simple", label: t.paramPanel.blocks.simple },
    { value: "cv", label: t.paramPanel.blocks.crossValidation },
    { value: "sweep", label: t.taskPanel.sweep },
    { value: "replicates", label: t.taskPanel.replicates },
    { value: "replicatedComparison", label: t.taskPanel.replicatedComparison },
  ]);
  const strategyLabel = strategies.find((s) => s.value === strategy)!.label;
  const suggestion = suggestExperimentName({
    datasetPath, model: formData.model.name,
    epochs: formData.training.epochs, learningRate: formData.training.learning_rate, strategy
  });
  useAutoExperimentName("segmentation", formData.name, suggestion, (name) => setFormData((p) => ({ ...p, name })), [defaults.name]);
  const paths: Record<Exclude<StepId, "review">, string[]> = {
    data: ["data.base_dir", "data.images_subdir", "data.masks_subdir", "data.train_dir", "data.val_dir", "data.test_dir", "data.ignore_index", "model.num_classes"],
    strategy: [],
    model: ["model.name", "model.pretrained", "transfer", "backbone_lr_multiplier"],
    training: Object.keys(formData.training).filter((key) => !([] as string[]).includes(key)).map((key) => `training.${key}`),
    image: ["data.image_size", "preprocessing", "transforms"]
  };
  const sections: ReviewSection[] = [
    {
      step: "data", rows: [
        { label: t.stepShell.steps.data, value: datasetPath, changed: !!datasetPath },
        { label: t.segmentationPanel.model.numClasses, value: String(formData.model.num_classes), changed: formData.model.num_classes !== defaults.model.num_classes },
        { label: t.segmentationPanel.dataset.ignoreIndex, value: String(formData.data.ignore_index), changed: formData.data.ignore_index !== defaults.data.ignore_index },
      ]
    },
    { step: "strategy", rows: [{ label: t.stepShell.steps.strategy, value: strategyLabel, changed: strategy !== "simple" }] },
    {
      step: "model", rows: [
        otherModel
          ? { label: t.paramPanel.otherModel.label[otherModel.source], value: otherModel.name, changed: true }
          : { label: t.stepShell.steps.model, value: String(formData.model.name), changed: formData.model.name !== defaults.model.name },
        ...(otherModel
          ? []
          : [{ label: t.taskPanel.pretrained, value: String(formData.model.pretrained), changed: formData.model.pretrained !== defaults.model.pretrained }]),
        { label: t.taskPanel.transfer.mode, value: String(formData.transfer), changed: formData.transfer !== defaults.transfer },
      ]
    },
    {
      step: "training", rows: [
        { label: t.taskPanel.training.epochs, value: String(formData.training.epochs), changed: formData.training.epochs !== defaults.training.epochs },
        { label: t.taskPanel.training.learningRate, value: String(formData.training.learning_rate), changed: formData.training.learning_rate !== defaults.training.learning_rate },
        { label: t.taskPanel.training.batchSize, value: String(formData.training.batch_size), changed: formData.training.batch_size !== defaults.training.batch_size },
        { label: t.taskPanel.training.seed, value: String(formData.training.seed), changed: formData.training.seed !== defaults.training.seed },
        { label: t.taskPanel.training.loss, value: String(formData.training.loss), changed: formData.training.loss !== defaults.training.loss },
      ]
    },
    { step: "image", rows: [{ label: t.taskPanel.dataset.imageSize, value: `${formData.data.image_size} px`, changed: formData.data.image_size !== defaults.data.image_size }] },
  ];
  // Server errors carry payload paths (buildSegmentationPayload), which differ
  // from the form's for transfer learning and the image transforms.
  const errorPaths: Record<Exclude<StepId, "review">, string[]> = {
    ...paths,
    model: ["model", "transfer_learning"],
    image: ["data.image_size", "data.preprocessing", "data.transforms"],
  };
  const metadata = (id: Exclude<StepId, "review">) => ({ changes: id === "strategy" ? Number(strategy !== "simple") : countChanged(formData, defaults, paths[id]), errors: errorsUnder(validationErrors, errorPaths[id]) });
  return (<StepShell taskKey="segmentation" steps={[
    {
      id: "data", ...metadata("data"), summary: datasetLabel(datasetPath), missing: !datasetPath.trim(), content: (
        <>
          <div style={card}>

            <div style={sectionLabel}>{t.segmentationPanel.dataset.title}</div>
            <div style={grid}>

              <div
                data-tour="dataset"
                style={{
                  gridColumn: "1 / -1",
                  display: "flex",
                  gap: 10,
                  alignItems: "flex-end",
                }}
              >
                <div style={{ flex: 1 }}>
                  <TextField
                    label={t.taskPanel.dataset.baseDir}
                    value={formData.data.base_dir}
                    onChange={(v) => setData({ base_dir: v })}
                    placeholder={t.segmentationPanel.dataset.baseDirPlaceholder}
                    hint={t.taskPanel.dataset.baseDirHint}
                    mono
                  />
                </div>
                {canPickFolder && (
                  <button
                    type="button"
                    onClick={() => void onPickFolder()}
                    disabled={picking}
                    style={{
                      padding: "12px 16px",
                      background: "var(--accent-soft)",
                      border: `1px solid ${accent}`,
                      borderRadius: 10,
                      color: "var(--vf-text)",
                      fontFamily: "var(--font-mono)",
                      fontSize: 12,
                      cursor: picking ? "default" : "pointer",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {picking ? "…" : t.taskPanel.dataset.browse}
                  </button>
                )}
              </div>
              <PickerNote text={pickNote} />
              <ServerFoldersNote />
              <SampleDatasetButton
                task="segmentation"
                onApply={(path, setup) => setFormData((p) => sampleSegmentationForm(p, path, setup))}
              />
              <TextField
                label={t.taskPanel.dataset.imagesSubdir}
                value={formData.data.images_subdir}
                onChange={(v) => setData({ images_subdir: v })}
                hint={t.segmentationPanel.dataset.imagesSubdirHint}
                mono
              />
              <TextField
                label={t.segmentationPanel.dataset.masksSubdir}
                value={formData.data.masks_subdir}
                onChange={(v) => setData({ masks_subdir: v })}
                hint={t.segmentationPanel.dataset.masksSubdirHint}
                mono
              />
              <TextField
                label={t.taskPanel.dataset.trainSplit}
                value={formData.data.train_dir}
                onChange={(v) => setData({ train_dir: v })}
                mono
              />
              <TextField
                label={t.taskPanel.dataset.valSplit}
                value={formData.data.val_dir}
                onChange={(v) => setData({ val_dir: v })}
                mono
              />
              <TextField
                label={t.taskPanel.dataset.testSplit}
                value={formData.data.test_dir}
                onChange={(v) => setData({ test_dir: v })}
                hint={t.taskPanel.dataset.optional}
                mono
              />

              <NumberField
                label={t.segmentationPanel.model.numClasses}
                value={formData.model.num_classes}
                onChange={(v) => setModel({ num_classes: Math.round(v) })}
                min={1}
                step={1}
                hint={t.segmentationPanel.model.numClassesHint}
              />
              <NumberField
                label={t.segmentationPanel.dataset.ignoreIndex}
                value={formData.data.ignore_index}
                onChange={(v) => setData({ ignore_index: Math.round(v) })}
                step={1}
                hint={t.segmentationPanel.dataset.ignoreIndexHint}
              />
            </div>
            {collides && (
              <div style={warnBanner}>
                {t.segmentationPanel.ignoreIndexCollision(
                  formData.data.ignore_index,
                  formData.model.num_classes - 1,
                )}
              </div>
            )}

            <div data-tour="dataset-stats">
              <SegmentationDatasetStats
                baseDir={formData.data.base_dir}
                imagesSubdir={formData.data.images_subdir}
                masksSubdir={formData.data.masks_subdir}
                trainDir={formData.data.train_dir}
                valDir={formData.data.val_dir}
                testDir={formData.data.test_dir}
                onApplyClasses={(n) => setModel({ num_classes: n })}
              />
              <DatasetAudit
                baseDir={formData.data.base_dir}
                splits={{
                  train: imagesOf(formData.data.train_dir, formData.data.images_subdir),
                  val: imagesOf(formData.data.val_dir, formData.data.images_subdir),
                  test: imagesOf(formData.data.test_dir, formData.data.images_subdir),
                }}
                optionalSplits={["test"]}
                note={t.evidence.notes.masks}
              />
              <MaskAnalysis
                request={{
                  base_dir: formData.data.base_dir,
                  train_dir: formData.data.train_dir,
                  val_dir: formData.data.val_dir,
                  test_dir: formData.data.test_dir,
                  images_subdir: formData.data.images_subdir,
                  masks_subdir: formData.data.masks_subdir,
                  num_classes: formData.model.num_classes,
                  ignore_index: formData.data.ignore_index,
                }}
              />
            </div>
          </div>

        </>
      )
    },
    {
      id: "strategy", ...metadata("strategy"), summary: strategyLabel, content: (
        <>
          <StrategyCard
            strategy={strategy}
            onStrategyChange={chooseStrategy}
            strategies={strategies}

          />
          {strategy === "sweep" && onSweep && (
            <SweepCard
              metrics={compareMetrics}
              pathHints={SWEEP_PATH_HINTS}
              modelOptions={segmentationModels(t)}
              accent={accent}
              disabled={busy}
              onSweep={onSweep}
              runSignal={runSignal}
            />
          )}
          {strategy === "replicates" && onReplicates && (
            <ReplicatesCard
              metrics={compareMetrics}
              accent={accent}
              disabled={busy}
              onReplicates={onReplicates}
              runSignal={runSignal}
              preset={replicatesPreset}
            />
          )}
          {strategy === "replicatedComparison" && onReplicatedComparison && (
            <ReplicatedComparisonCard
              metrics={compareMetrics}
              pathHints={SWEEP_PATH_HINTS}
              accent={accent}
              disabled={busy}
              onReplicatedComparison={onReplicatedComparison}
              runSignal={runSignal}
            />
          )}
          {strategy === "cv" && onCv && (
            <CvCard accent={accent} disabled={busy} onCv={onCv} runSignal={runSignal} />
          )}

        </>
      )
    },
    {
      id: "model",
      ...metadata("model"),
      summary: otherModel?.name ?? formData.model.name,
      changes: metadata("model").changes + (otherModel ? 1 : 0),
      content: (
        <>
          {otherModel && (
            <OtherModelNote
              model={otherModel}
              onUseBuiltin={() => setFormData((p) => withoutImportedModel(p, otherModel.source))}
            />
          )}
          {/* Modelo */}
          <div style={card}>

            <div style={sectionLabel}>{t.segmentationPanel.model.title}</div>
            <div style={grid}>

              <SelectField
                label={t.segmentationPanel.model.architecture}
                value={formData.model.name}
                onChange={(v) => setModel({ name: v })}
                options={segmentationModels(t)}
                hint={t.segmentationPanel.model.architectureHint}
              />

              {/* A model of the researcher's own ignores `pretrained`. */}
              {!otherModel && (
                <Toggle
                  label={t.taskPanel.pretrained}
                  value={formData.model.pretrained}
                  onChange={(v) => setModel({ pretrained: v })}
                  hint={t.segmentationPanel.model.pretrainedHint}
                />
              )}
            </div>
          </div>

          {/* Transfer learning */}
          <div style={card}>

            <div style={sectionLabel}>{t.taskPanel.transfer.title}</div>
            <div style={grid}>

              <Segmented
                label={t.taskPanel.transfer.mode}
                value={formData.transfer}
                onChange={(v) =>
                  setFormData((p) => ({
                    ...p,
                    transfer: v as SegmentationForm["transfer"],
                  }))
                }
                options={[
                  { value: "none", label: t.taskPanel.transfer.full },
                  { value: "feature_extraction", label: t.taskPanel.transfer.featureExtraction },
                  { value: "fine_tuning", label: t.taskPanel.transfer.fineTuning },
                ]}
                hint={t.taskPanel.transferHint}
              />
              {formData.transfer === "fine_tuning" && (
                <NumberField
                  label={t.taskPanel.transfer.backboneLr}
                  value={formData.backbone_lr_multiplier}
                  onChange={(v) =>
                    setFormData((p) => ({ ...p, backbone_lr_multiplier: v }))
                  }
                  min={0.0001}
                  max={1}
                  step={0.05}
                  hint={t.taskPanel.transfer.backboneLrHint}
                />
              )}
            </div>
          </div>

          <div style={card}>

            <ModelAdvice
              task="segmentation"
              architecture={formData.model.name}
              optimizer={formData.training.optimizer}
              learningRate={formData.training.learning_rate}
              baseDir={String(formData.data.base_dir || "") || undefined}
              pretrained={formData.model.pretrained !== false}
              onApply={(next) => {
                setTraining({
                  optimizer: next.optimizer as typeof formData.training.optimizer,
                  learning_rate: next.learning_rate,
                });
              }}
            />
          </div>
        </>
      )
    },
    {
      id: "training", ...metadata("training"), summary: `e${formData.training.epochs} · lr ${formData.training.learning_rate}`, content: (
        <>
          {/* Treinamento */}
          <div style={card}>

            <div style={sectionLabel}>{t.taskPanel.training.title}</div>
            <div data-tour="training" style={grid}>
              <NumberField
                label={t.taskPanel.training.epochs}
                value={formData.training.epochs}
                onChange={(v) => setTraining({ epochs: Math.round(v) })}
                min={1}
                step={1}
                help={paramHelp(t, "epochs")}
              />
              <NumberField
                label={t.taskPanel.training.batchSize}
                value={formData.training.batch_size}
                onChange={(v) => setTraining({ batch_size: Math.round(v) })}
                min={1}
                step={1}
                hint={t.taskPanel.training.batchSizeHint}
                help={paramHelp(t, "batch_size")}
              />
              <NumberField
                label={t.taskPanel.training.learningRate}
                value={formData.training.learning_rate}
                onChange={(v) => setTraining({ learning_rate: v })}
                min={0.000001}
                step={0.0001}
                help={paramHelp(t, "learning_rate")}
              />
              <Segmented
                label={t.taskPanel.training.loss}
                value={formData.training.loss}
                onChange={(v) => setTraining({ loss: v })}
                options={SEGMENTATION_LOSSES}
                hint={t.segmentationPanel.lossHint}
              />
              <NumberField
                label={t.taskPanel.training.seed}
                value={formData.training.seed}
                onChange={(v) => setTraining({ seed: Math.round(v) })}
                min={0}
                step={1}
                help={paramHelp(t, "seed")}
              />
            </div>
            <AdvancedFields count={3} startOpen={countChanged(formData, defaults, ["training.optimizer", "training.early_stopping_patience", "training.deterministic"]) > 0} flush>
              <Segmented
                label={t.taskPanel.training.optimizer}
                value={formData.training.optimizer}
                onChange={(v) => setTraining({ optimizer: v })}
                options={[
                  { value: "adam", label: "Adam" },
                  { value: "sgd", label: "SGD" },
                  { value: "adamw", label: "AdamW" },
                ]}
                help={paramHelp(t, "optimizer")}
              />
              <NumberField
                label={t.taskPanel.training.earlyStop}
                value={formData.training.early_stopping_patience}
                onChange={(v) => setTraining({ early_stopping_patience: Math.round(v) })}
                min={0}
                step={1}
                hint={t.taskPanel.training.earlyStopHint}
                help={paramHelp(t, "early_stopping_patience")}
                emptyValue={0}
              />
              <Toggle
                label={t.taskPanel.training.deterministic}
                value={formData.training.deterministic}
                onChange={(v) => setTraining({ deterministic: v })}
                hint={t.taskPanel.training.deterministicHint}
                help={paramHelp(t, "deterministic")}
              />
            </AdvancedFields>

          </div>

        </>
      )
    },
    {
      id: "image", ...metadata("image"), summary: `${formData.data.image_size} px`, content: (
        <>
          <div style={card}>

            <div style={grid}>
              <NumberField
                label={t.taskPanel.dataset.imageSize}
                value={formData.data.image_size}
                onChange={(v) => setData({ image_size: Math.round(v) })}
                min={32}
                step={32}
                suffix="px"
                help={paramHelp(t, "image_size")}
              />
            </div>
          </div>
          {/* Pré-processamento + augmentação (ADR-059) */}
          <TransformsSection
            baseDir={formData.data.base_dir}
            steps={formData.preprocessing}
            onStepsChange={setPreprocessing}
            transforms={formData.transforms}
            onTransformsChange={setTransforms}
            imageSize={formData.data.image_size}
          />

        </>
      )
    },
    {
      id: "review", content: (
        <>
          <ReviewStep taskKey="segmentation" name={formData.name} onNameChange={(name) => setFormData((p) => ({ ...p, name }))} suggestion={suggestion} sections={sections} errors={validationErrors.map((e) => validationLine(e.field.join(" > "), e.message, ": "))} ready={!!datasetPath.trim()}
            onExportYaml={() =>
              exportConfigToYaml(buildSegmentationPayload(formData), formData.name)
            }
            onImportConfig={importConfig}
            importNotice={notice}
          />
        </>
      )
    },
  ]} />);
}
