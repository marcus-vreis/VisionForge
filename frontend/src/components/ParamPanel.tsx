import { createContext, useContext, useMemo, useState } from "react";
import { pickCheckpointFile } from "../api/client";
import { humanizeFieldPath, validationLine, type ValidationError } from "../hooks/useExperiment";
import { usePendingImport, type PendingImportProps } from "../hooks/usePendingImport";
import { useT } from "../i18n/useT";
import { resolveSchema as resolveNullableSchema } from "../lib/schema-form";
import type { JsonSchema } from "../types/schema";
import type { TaskDefinition } from "../types/tasks";
import {
  exportConfigToYaml,
  importReviewMessage,
  reviewImportedConfig,
} from "../lib/yaml-config";
import {
  datasetLabel,
  suggestExperimentName,
  type NameStrategy,
} from "../lib/experiment-name";
import { buildDefaults, fillDefaults } from "../lib/schema-defaults";
import { countChanged, errorsUnder } from "../lib/steps";
import { useAutoExperimentName } from "../lib/use-auto-experiment-name";
import { AugmentPreview } from "./AugmentPreview";
import { ColabDatasetCard } from "./ColabTarget";
import { colabOriginLabel } from "../lib/colab-target";
import { ColabTargetContext } from "../lib/colab-target-context";
import { DatasetPicker } from "./DatasetPicker";
import { DatasetStats } from "./DatasetStats";
import { DatasetAudit } from "./DatasetAudit";
import {
  PreprocessingPanel,
  type PreprocessingStep as PreprocessingUIStep,
} from "./PreprocessingPanel";
import { resolveKind } from "./field-renderer";
import { hasNonDefaultAdvanced, isAdvanced, paramHelp } from "../lib/param-help";
import { pickerCancelText } from "../lib/picker-feedback";
import { AdvancedFields } from "./AdvancedFields";
import { ModelAdvice } from "./ModelAdvice";
import { ReviewStep, type ReviewRow, type ReviewSection } from "./ReviewStep";
import { ReplicatesCard } from "./ReplicatesCard";
import { ReplicatedComparisonCard } from "./ReplicatedComparisonCard";
import type { PanelStrategy } from "./ExperimentHeader";
import type { ReplicatesPayload } from "../lib/replicates-form";
import type { ReplicatedComparisonPayload } from "../lib/replicated-comparison-form";
import { Rich } from "./Rich";
import { alternateModel, customModelChoice, withCustomModel } from "../lib/model-source";
import { CustomModelField } from "./CustomModelField";
import { ActionButton } from "./ui/ActionButton";
import { StepShell, type StepDef } from "./StepShell";
import {
  coerceGridValue,
  isGridableField,
  suggestNextGridValue,
  validateGridValue,
  canUseLrMultiplier,
  withGridAxis,
  withAxisStart,
  withLrMultiplier,
} from "../lib/grid-axis";
import { learningRatePlanRequest, rateIsPerModel } from "../lib/lr-plan";
import { WhenToUse, type WhenToUseKey } from "./WhenToUse";
import {
  DraftInput,
  MenuSelect,
  NumberField,
  SelectField,
  Segmented,
  TextField,
  Toggle,
  WorkersField,
} from "./controls";
import { offersOwnCheckpoints } from "../lib/own-checkpoints";
import { ROUTE, useOpenStrategies, useRouteOpen, useSession } from "../lib/session";
import { OwnCheckpointChooser } from "./OwnCheckpointChooser";

interface ParamPanelProps extends PendingImportProps {
  task: TaskDefinition;
  schema: JsonSchema | null;
  formData: Record<string, unknown>;
  setFormData: React.Dispatch<React.SetStateAction<Record<string, unknown>>>;
  validationErrors: ValidationError[];
  /** A run is being submitted: the replicates card waits. */
  busy?: boolean;
  /** The strategy App mirrors for Treinar. Only "replicates" and
   *  "replicatedComparison" are read here: every other strategy is
   *  `config.block` (ADR-056 amendment, ADR-193). */
  strategy?: PanelStrategy;
  onStrategyChange?: (strategy: PanelStrategy) => void;
  /** Launches a replicate set; without it, Réplicas is not offered. */
  onReplicates?: (payload: ReplicatesPayload) => void;
  /** Launches the paired comparison (ADR-193); without it, it is not offered. */
  onReplicatedComparison?: (payload: ReplicatedComparisonPayload) => void;
  /** Incremented by Treinar so the replicates card runs. */
  runSignal?: number;
}

/** Section labels for config sub-models. */
/** The order the training fields are read in, basics first.
 *
 * Ordered by *what a researcher changes between two experiments*, which is not
 * the same as what matters most: the optimizer decides a great deal and is
 * still further down, because it gets set once. `param-help` classifies each
 * one; this list only fixes the sequence within each tier.
 */
const TRAINING_FIELD_ORDER = [
  "epochs",
  "learning_rate",
  "batch_size",
  "seed",
  "optimizer",
  // `scheduler` fica fora desta lista: é um objeto aninhado com card próprio
  // (`SchedulerFields`), que mostra só os parâmetros do tipo escolhido. Deixá-lo
  // aqui fazia o renderizador genérico desenhar os seis de uma vez, empilhados
  // numa coluna, ao lado do card dedicado — dois schedulers na mesma tela.
  "weight_decay",
  "early_stopping_patience",
  "deterministic",
  "mixed_precision",
  "live_gradcam_every",
  "live_gradcam_per_class",
];

function resolveSchema(
  schema: JsonSchema,
  defs: Record<string, JsonSchema>,
): JsonSchema {
  if (schema.$ref) {
    const refName = schema.$ref.split("/").pop()!;
    return defs[refName] ?? schema;
  }
  return schema;
}

// `data.transforms` carries two unrelated things. Resize and normalization
// apply to train, val and test alike; only these three run inside the
// `if is_train and config.augment` branch of `_build_transforms`. Splitting the
// keys here is what lets the toggle hide the augmentation without also hiding
// settings that still apply.
const IMAGE_KEYS = ["image_size", "normalize_mean", "normalize_std"];
const AUGMENT_KEYS = ["horizontal_flip", "rotation_degrees", "color_jitter"];



/** Render a chosen subset of an object schema's fields, flat.
 *
 * Every instance is bound to the same object and merges into it on change, so
 * the subsets stay parts of one value rather than becoming separate ones.
 */
function TransformFields({
  keys,
  schema,
  defs,
  value,
  onChange,
  errors,
}: {
  keys: string[];
  schema: JsonSchema;
  defs: Record<string, JsonSchema>;
  value: unknown;
  onChange: (v: Record<string, unknown>) => void;
  errors: ValidationError[];
}) {
  const inner = resolveSchema(schema, defs);
  if (!inner.properties) return null;
  const objVal = (value ?? {}) as Record<string, unknown>;
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
        gap: 16,
      }}
    >
      {keys
        .filter((key) => inner.properties?.[key])
        .map((key) => (
          <SchemaFieldVF
            key={key}
            name={key}
            schema={inner.properties![key]}
            defs={defs}
            value={objVal[key]}
            onChange={(v) => onChange({ ...objVal, [key]: v })}
            errors={errors}
            path={["data", "transforms", key]}
          />
        ))}
    </div>
  );
}

/** Convert the schema-flat preprocessing step (``{kind, ...params}``) the
 * backend expects into the nested ``{kind, params}`` shape the UI panel uses.
 * The backend's PreprocessingStep model uses extra="allow", so any field other
 * than ``kind`` is treated as a filter parameter. */
function toUIPreprocessingSteps(
  raw: unknown,
): PreprocessingUIStep[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((s): s is Record<string, unknown> => typeof s === "object" && s !== null)
    .map((s) => {
      const { kind, ...rest } = s as { kind?: unknown } & Record<string, unknown>;
      const params: Record<string, string | number> = {};
      for (const [k, v] of Object.entries(rest)) {
        if (typeof v === "number" || typeof v === "string") {
          params[k] = v;
        }
      }
      return { kind: String(kind ?? ""), params };
    })
    .filter((s) => s.kind !== "");
}

/** Inverse of toUIPreprocessingSteps — flattens params back into the
 * schema-level shape so the Pydantic ``PreprocessingStep`` model accepts it. */
function fromUIPreprocessingSteps(
  steps: PreprocessingUIStep[],
): Array<Record<string, unknown>> {
  return steps.map((s) => ({ kind: s.kind, ...s.params }));
}


interface SchedulerFieldsProps {
  schema: JsonSchema;
  defs: Record<string, JsonSchema>;
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
  errors: ValidationError[];
}

/** Scheduler config UI — picks ``kind`` and shows only the relevant params. */
function SchedulerFields({
  schema,
  defs,
  value,
  onChange,
  errors,
}: SchedulerFieldsProps) {
  // Read before the early return: a hook that runs only on some renders puts
  // the whole hook order out of step the first time this schema has no
  // properties.
  const t = useT();
  const grid = useContext(GridContext);
  const resolved = resolveSchema(schema, defs);
  if (!resolved.properties) return null;

  const kind = (value["kind"] as string) ?? "none";
  const setParam = (k: string, v: unknown) => onChange({ ...value, [k]: v });

  // Only show params relevant to the selected kind so the form stays tidy.
  const visibleParams: Record<string, string[]> = {
    none: [],
    cosine: [],
    step: ["step_size", "gamma"],
    plateau: ["patience", "factor", "min_lr"],
  };

  // A grid axis over `kind` sweeps schedulers the scalar control is not
  // currently showing, and their parameters have to be reachable — otherwise
  // adding "step" to the grid silently runs it on the default step_size/gamma,
  // with no way to see or sweep them (ADR-078).
  const axisKinds = grid.enabled
    ? (grid.hyperparameters["training.scheduler.kind"] ?? []).map(String)
    : [];
  const shown = Array.from(
    new Set([kind, ...axisKinds].flatMap((k) => visibleParams[k] ?? [])),
  );

  return (
    <div
      style={{
        marginTop: 4,
        marginBottom: 26,
        padding: 14,
        background: "rgb(var(--lt-ink, 255 255 255) / 0.015)",
        border: "1px solid var(--vf-panel-stroke)",
        borderRadius: 10,
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      <div
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 10,
          letterSpacing: "0.18em",
          textTransform: "uppercase",
          color: "var(--vf-text-muted)",
        }}
      >
        {t.paramPanel.kickers.scheduler}
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1fr 1fr 1fr",
          gap: 14,
        }}
      >
        {resolved.properties["kind"] && (
          <SchemaFieldVF
            name="kind"
            schema={resolved.properties["kind"]}
            defs={defs}
            value={kind}
            onChange={(v) => setParam("kind", v)}
            errors={errors}
            path={["training", "scheduler", "kind"]}
          />
        )}
        {shown.map((paramKey) =>
          resolved.properties?.[paramKey] ? (
            <SchemaFieldVF
              key={paramKey}
              name={paramKey}
              schema={resolved.properties[paramKey]}
              defs={defs}
              value={value[paramKey]}
              onChange={(v) => setParam(paramKey, v)}
              errors={errors}
              path={["training", "scheduler", paramKey]}
            />
          ) : null,
        )}
      </div>
    </div>
  );
}


/** weights_path field with a server-side file picker button.
 *
 * When set, the backend bypasses ImageNet weights and loads this .pth/.pt
 * checkpoint into the architecture before training begins. Useful when the
 * researcher wants to fine-tune from a previously trained run of their own.
 */
function WeightsPathField({
  task,
  stepKey,
  value,
  onChange,
}: {
  task: string;
  /** The panel's key in the step navigation (`StepShell`'s `taskKey`). */
  stepKey: string;
  value: string;
  onChange: (v: string) => void;
}) {
  const t = useT();
  const [picking, setPicking] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const canPickCheckpoint = useRouteOpen(ROUTE.pickCheckpoint);
  // A server has no native dialog: it lists the person's own checkpoints (ADR-258).
  const ownList = offersOwnCheckpoints(useSession().server_mode, canPickCheckpoint);
  const handlePick = async () => {
    setPicking(true);
    setMessage(null);
    try {
      const res = await pickCheckpointFile();
      if (res.cancelled) {
        setMessage(pickerCancelText(res, t.paramPanel.weights.cancelled));
        return;
      }
      onChange(res.path);
    } catch (e) {
      setMessage(e instanceof Error ? e.message : t.paramPanel.weights.pickFailed);
    } finally {
      setPicking(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <span
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 9,
          letterSpacing: "0.14em",
          textTransform: "uppercase",
          color: "var(--vf-text-muted)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
        }}
      >
        <span>{t.paramPanel.weights.label}</span>
        {value && (
          <button
            type="button"
            onClick={() => onChange("")}
            title={t.paramPanel.weights.clearTitle}
            style={{
              padding: "2px 8px",
              background: "transparent",
              border: "1px solid var(--vf-panel-stroke)",
              borderRadius: 6,
              color: "var(--vf-text-dim)",
              fontFamily: "var(--font-mono)",
              fontSize: 9,
              letterSpacing: "0.10em",
              textTransform: "uppercase",
              cursor: "pointer",
            }}
          >
            {t.paramPanel.weights.clear}
          </button>
        )}
      </span>
      <div style={{ display: "flex", gap: 6, alignItems: "stretch" }}>
        <input
          type="text"
          value={value}
          placeholder={t.paramPanel.weights.placeholder}
          onChange={(e) => onChange(e.target.value)}
          style={{
            flex: 1,
            padding: "8px 12px",
            background: "rgb(var(--lt-shade, 0 0 0) / 0.30)",
            border: "1px solid var(--vf-panel-stroke)",
            borderRadius: 8,
            fontFamily: "var(--font-mono)",
            fontSize: 12,
            color: "var(--vf-text)",
          }}
        />
        {canPickCheckpoint && (
          <button
            type="button"
            onClick={() => void handlePick()}
            disabled={picking}
            style={{
              padding: "0 14px",
              background: "transparent",
              border: "1px solid var(--vf-panel-stroke)",
              borderRadius: 8,
              color: "var(--vf-text-dim)",
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              cursor: picking ? "wait" : "pointer",
              whiteSpace: "nowrap",
            }}
          >
            📁 {picking ? "…" : t.paramPanel.weights.browse}
          </button>
        )}
      </div>
      {ownList && (
        <OwnCheckpointChooser task={task} stepKey={stepKey} value={value} onPick={onChange} />
      )}
      {message && (
        <span
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 10,
            color: "var(--vf-text-muted)",
          }}
        >
          {message}
        </span>
      )}
    </div>
  );
}


/** The "when to use" sentence of each entry of the block selector. */
const WHEN_TO_USE: Record<string, WhenToUseKey | undefined> = {
  classification: "simple",
  cross_validation: "cv",
  grid_search: "grid",
  random_search: "random",
  replicates: "replicates",
  replicatedComparison: "replicatedComparison",
};

/** Block selector — the first card of the Estratégia step.
 *
 * Transfer learning is not offered here: it is a single run with a frozen
 * backbone, switched on in Modelo (ADR-156). The backend still runs one block
 * at a time, so with it on, "Treino simples" shows as the active strategy.
 */
function BlockSelector({
  value,
  onChange,
  replicates,
  comparison,
}: {
  value: string;
  onChange: (v: string) => void;
  /** Offers Réplicas, a strategy of the GUI and not a block (ADR-056). */
  replicates?: boolean;
  /** Offers the replicated comparison, also a strategy of the GUI (ADR-193). */
  comparison?: boolean;
}) {
  // "Comparar modelos" saiu do seletor (ADR-059): comparar arquiteturas
  // é um grid de um eixo só sobre "Arquitetura" (+ valor ao grid) — um conceito,
  // uma superfície. O ModelComparisonBlock continua no backend; configs YAML
  // legadas com block=model_comparison seguem editáveis e executáveis.
  const t = useT();
  // Replicates and the paired comparison have a route of their own, which a
  // shared server may not answer yet (ADR-216); the rest goes inside the run.
  const options = useOpenStrategies("classification", [
    { value: "classification", label: t.paramPanel.blocks.simple },
    { value: "cross_validation", label: t.paramPanel.blocks.crossValidation },
    { value: "grid_search", label: t.paramPanel.blocks.gridSearch },
    { value: "random_search", label: t.paramPanel.blocks.randomSearch },
    ...(replicates
      ? [{ value: REPLICATES, label: t.taskPanel.replicates }]
      : []),
    ...(comparison
      ? [{ value: REPLICATED_COMPARISON, label: t.taskPanel.replicatedComparison }]
      : []),
  ]);
  return (
    <div
      style={{
        ...card,
        display: "flex",
        flexDirection: "column",
        gap: 8,
      }}
    >
      <div
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 10,
          letterSpacing: "0.20em",
          textTransform: "uppercase",
          color: "var(--vf-text-muted)",
        }}
      >
        {t.paramPanel.kickers.strategy}
      </div>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {options.map((o) => {
          const selected = value === o.value;
          return (
            <button
              key={o.value}
              type="button"
              onClick={() => onChange(o.value)}
              style={{
                flex: 1,
                padding: "10px 14px",
                background: selected
                  ? "var(--accent-soft)"
                  : "rgb(var(--lt-shade, 0 0 0) / 0.30)",
                border: `1px solid ${selected ? "var(--accent-vf)" : "var(--vf-panel-stroke)"}`,
                borderRadius: 10,
                color: selected ? "var(--vf-text)" : "var(--vf-text-dim)",
                fontFamily: "var(--font-mono)",
                fontSize: 12,
                letterSpacing: "0.08em",
                cursor: "pointer",
                boxShadow: selected ? "inset 0 0 12px var(--accent-glow)" : "none",
                transition: "background 160ms ease, color 160ms ease",
              }}
            >
              {o.label}
            </button>
          );
        })}
      </div>
      {WHEN_TO_USE[value] && <WhenToUse strategy={WHEN_TO_USE[value]} />}
      {value === "cross_validation" && (
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 12,
            color: "var(--vf-text-muted)",
            lineHeight: 1.6,
            marginTop: 2,
          }}
        >
          <Rich text={t.paramPanel.blockHints.crossValidation} />
        </div>
      )}
      {value === "grid_search" && (
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 12,
            color: "var(--vf-text-muted)",
            lineHeight: 1.6,
            marginTop: 2,
          }}
        >
          <Rich text={t.paramPanel.blockHints.gridSearch} />
        </div>
      )}
      {value === "random_search" && (
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 12,
            color: "var(--vf-text-muted)",
            lineHeight: 1.6,
            marginTop: 2,
          }}
        >
          <Rich text={t.paramPanel.blockHints.randomSearch} />
        </div>
      )}
    </div>
  );
}


/** Classification cross-validation settings, including optional group isolation. */
function CrossValidationFields({
  schema,
  defs,
  value,
  onChange,
  errors,
}: {
  schema: JsonSchema;
  defs: Record<string, JsonSchema>;
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
  errors: ValidationError[];
}) {
  const t = useT();
  // Pydantic wraps this optional config in anyOf[$ref, null].
  const configSchema = schema.anyOf?.find((branch) => branch.type !== "null") ?? schema;
  const resolved = resolveSchema(configSchema, defs);
  if (!resolved.properties) return null;

  const setParam = (k: string, v: unknown) => onChange({ ...value, [k]: v });
  const fields = ["n_folds", "stratified", "shuffle", "fold_seed", "select_on"];

  return (
    <div
      data-testid="classification-cross-validation"
      style={{
        marginBottom: 0,
        padding: 18,
        background: "rgb(var(--lt-ink, 255 255 255) / 0.02)",
        border: "1px solid var(--vf-panel-stroke)",
        borderRadius: 12,
        display: "flex",
        flexDirection: "column",
        gap: 12,
      }}
    >
      <div
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 10,
          letterSpacing: "0.20em",
          textTransform: "uppercase",
          color: "var(--vf-text-muted)",
        }}
      >
        {t.paramPanel.kickers.crossValidation}
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, 1fr)",
          gap: 14,
        }}
      >
        {fields.map((key) =>
          resolved.properties?.[key] ? (
            <SchemaFieldVF
              key={key}
              name={key}
              schema={resolved.properties[key]}
              defs={defs}
              value={value[key]}
              onChange={(v) => setParam(key, v)}
              errors={errors}
              path={["cross_validation", key]}
            />
          ) : null,
        )}
      </div>
      <TextField
        label={t.evidence.groupManifest}
        value={typeof value.group_manifest === "string" ? value.group_manifest : ""}
        onChange={(v) => setParam("group_manifest", v.trim() ? v : null)}
        placeholder={t.evidence.groupPlaceholder}
        help={t.evidence.groupHint}
        mono
      />
    </div>
  );
}


/** Parse a CSV-style list of values into a list with smart type coercion.
 *
 * Numeric tokens become numbers, "true"/"false" become booleans, everything
 * else stays as a string. Empty entries are dropped. Used by GridSearch and
 * RandomSearch (when wired) to keep the editor a single textarea per key.
 */
function parseGridValuesCsv(raw: string): Array<number | boolean | string> {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s !== "")
    .map((s) => {
      const n = Number(s);
      if (s !== "" && !Number.isNaN(n)) return n;
      if (s.toLowerCase() === "true") return true;
      if (s.toLowerCase() === "false") return false;
      return s;
    });
}

// ── Grid search: per-hyperparameter axis editing ────────────────────────────
// Pure helpers (validation, coercion, gridability) live in lib/grid-axis.ts.

interface GridContextValue {
  enabled: boolean;
  hyperparameters: Record<string, unknown[]>;
  setAxis: (dotPath: string, values: unknown[] | null) => void;
}

const GridContext = createContext<GridContextValue>({
  enabled: false,
  hyperparameters: {},
  setAxis: () => {},
});

const gridAddBtnStyle: React.CSSProperties = {
  marginTop: 8,
  width: "100%",
  minHeight: 40,
  padding: "10px 14px",
  background: "var(--accent-soft)",
  border: "1px solid var(--accent-vf)",
  borderRadius: 10,
  color: "var(--vf-text)",
  fontFamily: "var(--font-mono)",
  fontSize: 11.5,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  cursor: "pointer",
};

const gridRowControlStyle: React.CSSProperties = {
  flex: 1,
  minWidth: 0,
  padding: "12px 14px",
  background: "rgb(var(--lt-shade, 0 0 0) / 0.30)",
  border: "1px solid var(--vf-panel-stroke)",
  borderRadius: 10,
  fontFamily: "var(--font-mono)",
  fontSize: 13,
  color: "var(--vf-text)",
  outline: "none",
};

const gridRemoveBtnStyle: React.CSSProperties = {
  width: 44,
  alignSelf: "stretch",
  minHeight: 44,
  flexShrink: 0,
  padding: 0,
  background: "transparent",
  border: "1px solid var(--vf-panel-stroke)",
  borderRadius: 10,
  color: "var(--vf-text-dim)",
  fontFamily: "var(--font-mono)",
  fontSize: 14,
  cursor: "pointer",
};

const gridErrStyle: React.CSSProperties = {
  marginTop: 3,
  fontFamily: "var(--font-mono)",
  fontSize: 10.5,
  color: "oklch(0.704 0.191 22.216)",
};

const gridAxisTagStyle: React.CSSProperties = {
  fontFamily: "var(--font-mono)",
  fontSize: 11,
  letterSpacing: "0.18em",
  textTransform: "uppercase",
  color: "var(--vf-text-muted)",
};

const gridBannerStyle: React.CSSProperties = {
  marginBottom: 0,
  padding: "14px 16px",
  background: "var(--accent-soft)",
  border: "1px solid var(--accent-vf)",
  borderRadius: 12,
  color: "var(--vf-text)",
};

/** Inline editor for the extra grid values of one hyperparameter.
 *
 * The field's normal control owns value #1 of the axis; this renders the "+"
 * button and values #2, #3… so the axis is ``[primary, ...extras]``. Collapsing
 * back to a single value removes the field from the search space. */
function GridAxisExtension({
  dotPath,
  name,
  schema,
  primaryValue,
}: {
  dotPath: string;
  name: string;
  schema: JsonSchema;
  primaryValue: unknown;
}) {
  const t = useT();
  const ctx = useContext(GridContext);
  const axis = ctx.hyperparameters[dotPath];
  const values = Array.isArray(axis) ? axis : [];
  const extras = values.slice(1);
  const enumOpts = schema.enum?.map(String);

  const addValue = () => {
    const base = values.length ? [...values] : [primaryValue];
    base.push(suggestNextGridValue(base[base.length - 1], name, schema));
    ctx.setAxis(dotPath, base);
  };
  const setExtra = (i: number, raw: string) => {
    const next = [...values];
    next[i + 1] = coerceGridValue(raw, Boolean(enumOpts));
    ctx.setAxis(dotPath, next);
  };
  const removeExtra = (i: number) => {
    const next = values.filter((_, idx) => idx !== i + 1);
    ctx.setAxis(dotPath, next.length <= 1 ? null : next);
  };

  if (extras.length === 0) {
    return (
      <button type="button" onClick={addValue} style={gridAddBtnStyle}>
        {t.paramPanel.grid.addValue}
      </button>
    );
  }

  return (
    <div
      style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 6 }}
    >
      <div style={gridAxisTagStyle}>{t.paramPanel.grid.axisTag(values.length)}</div>
      {extras.map((v, i) => {
        const err = validateGridValue(t, name, schema, v);
        return (
          <div key={i}>
            <div style={{ display: "flex", gap: 6, alignItems: "stretch" }}>
              {enumOpts ? (
                <MenuSelect
                  value={String(v)}
                  onChange={(nv) => setExtra(i, nv)}
                  options={enumOpts.map(String)}
                  minWidth={150}
                  size="field"
                />
              ) : (
                <DraftInput
                  inputMode="decimal"
                  value={String(v ?? "")}
                  onCommit={(raw) => setExtra(i, raw)}
                  style={gridRowControlStyle}
                />
              )}
              <button
                type="button"
                onClick={() => removeExtra(i)}
                title={t.paramPanel.grid.removeValue}
                aria-label={t.paramPanel.grid.removeValue}
                style={gridRemoveBtnStyle}
              >
                ×
              </button>
            </div>
            {err && <div style={gridErrStyle}>{err}</div>}
          </div>
        );
      })}
      <button type="button" onClick={addValue} style={gridAddBtnStyle}>
        {t.paramPanel.grid.addAnother}
      </button>
    </div>
  );
}

/** Banner shown when the grid_search block is active: explains the inline "+"
 * workflow and previews the Cartesian trial count from the active axes. */
function GridSearchBanner({
  hyperparameters,
  lrMultiplier,
  onLrMultiplierChange,
}: {
  hyperparameters: Record<string, unknown[]>;
  lrMultiplier: boolean;
  onLrMultiplierChange: (on: boolean) => void;
}) {
  const t = useT();
  const axes = Object.entries(hyperparameters).filter(
    ([, v]) => Array.isArray(v) && v.length > 1,
  );
  const totalTrials = axes.reduce(
    (acc, [, v]) => acc * v.length,
    axes.length ? 1 : 0,
  );
  return (
    <div style={gridBannerStyle}>
      <div
        style={{ fontFamily: "var(--font-mono)", fontSize: 11, lineHeight: 1.6 }}
      >
        <Rich text={t.paramPanel.grid.banner} />
      </div>
      {canUseLrMultiplier(hyperparameters) && (
        <label
          style={{
            marginTop: 8,
            display: "flex",
            gap: 8,
            alignItems: "baseline",
            fontFamily: "var(--font-mono)",
            fontSize: 11,
          }}
        >
          <input
            type="checkbox"
            checked={lrMultiplier}
            onChange={(e) => onLrMultiplierChange(e.target.checked)}
          />
          <span>
            {t.paramPanel.grid.lrMultiplier}
            {lrMultiplier && ` ${t.paramPanel.grid.lrMultiplierHint}`}
          </span>
        </label>
      )}
      {axes.length > 0 && (
        <div
          style={{
            marginTop: 8,
            display: "flex",
            flexDirection: "column",
            gap: 4,
          }}
        >
          <div style={gridAxisTagStyle}>
            {t.paramPanel.grid.trials(totalTrials)}
          </div>
          {axes.map(([k, v]) => (
            <div
              key={k}
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                color: "var(--vf-text-dim)",
              }}
            >
              <code>{k}</code>: {v.map(String).join(", ")}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}


/** Random search editor — dot-path keys mapped to (type, params) rows.
 *
 * Each row picks one of the three param types accepted by the backend:
 * - uniform(low, high)
 * - log_uniform(low, high)   ← natural for LR and weight_decay
 * - choice(options)          ← CSV-typed list, smart-coerced to int/float/bool
 *
 * The output shape matches what ``visionforge.blocks.random_search`` expects:
 * a dict from dot-path → {type, ...}. ``n_trials`` controls how many
 * configurations are sampled before the search ends.
 */
type RandomParamType = "uniform" | "log_uniform" | "choice";

interface RandomParamDef {
  type: RandomParamType;
  low?: number;
  high?: number;
  options?: Array<number | boolean | string>;
}

function defaultRandomParam(type: RandomParamType): RandomParamDef {
  if (type === "choice") return { type, options: [] };
  if (type === "log_uniform") return { type, low: 1e-5, high: 1e-1 };
  return { type, low: 0, high: 1 };
}

function RandomSearchFields({
  value,
  onChange,
}: {
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
}) {
  const t = useT();
  const n_trials = typeof value["n_trials"] === "number"
    ? (value["n_trials"] as number)
    : 10;
  const seed = typeof value["seed"] === "number" ? (value["seed"] as number) : 42;
  const space = (value["search_space"] ?? {}) as Record<string, RandomParamDef>;
  const entries = Object.entries(space);

  const setSpace = (next: Record<string, RandomParamDef>) =>
    onChange({ ...value, search_space: next });

  const renameKey = (oldKey: string, newKey: string) => {
    if (oldKey === newKey) return;
    if (newKey in space && newKey !== oldKey) return;
    const next: Record<string, RandomParamDef> = {};
    for (const [k, v] of entries) {
      next[k === oldKey ? newKey : k] = v;
    }
    setSpace(next);
  };

  const setParamType = (key: string, type: RandomParamType) => {
    setSpace({ ...space, [key]: defaultRandomParam(type) });
  };

  const setParamField = (
    key: string,
    field: "low" | "high",
    raw: string,
  ) => {
    const n = parseFloat(raw);
    if (Number.isNaN(n)) return;
    setSpace({ ...space, [key]: { ...space[key], [field]: n } });
  };

  const setChoiceOptions = (key: string, csv: string) => {
    setSpace({ ...space, [key]: { ...space[key], options: parseGridValuesCsv(csv) } });
  };

  const addRow = () => {
    let suffix = entries.length + 1;
    let key = `param_${suffix}`;
    while (key in space) {
      suffix += 1;
      key = `param_${suffix}`;
    }
    setSpace({ ...space, [key]: defaultRandomParam("uniform") });
  };

  const removeRow = (key: string) => {
    const next = { ...space };
    delete next[key];
    setSpace(next);
  };

  return (
    <div
      style={{
        marginBottom: 0,
        padding: 18,
        background: "rgb(var(--lt-ink, 255 255 255) / 0.02)",
        border: "1px solid var(--vf-panel-stroke)",
        borderRadius: 12,
        display: "flex",
        flexDirection: "column",
        gap: 12,
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 12,
        }}
      >
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 10,
            letterSpacing: "0.20em",
            textTransform: "uppercase",
            color: "var(--vf-text-muted)",
          }}
        >
          {t.paramPanel.randomSearch.kicker(n_trials)}
        </div>
        <button
          type="button"
          onClick={addRow}
          style={{
            padding: "6px 12px",
            background: "var(--accent-soft)",
            border: "1px solid var(--accent-vf)",
            borderRadius: 8,
            color: "var(--vf-text)",
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            letterSpacing: "0.10em",
            textTransform: "uppercase",
            cursor: "pointer",
          }}
        >
          {t.paramPanel.randomSearch.add}
        </button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
        <NumberField
          label={t.paramPanel.randomSearch.trialsLabel}
          value={n_trials}
          onChange={(v) => onChange({ ...value, n_trials: Math.max(1, Math.round(v)) })}
          min={1}
          step={1}
        />
        <NumberField
          label={t.paramPanel.randomSearch.seedLabel}
          value={seed}
          onChange={(v) => onChange({ ...value, seed: Math.max(0, Math.round(v)) })}
          min={0}
          step={1}
        />
      </div>

      {entries.length === 0 ? (
        <div
          style={{
            padding: "12px 14px",
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: "var(--vf-text-muted)",
            border: "1px dashed var(--vf-panel-stroke)",
            borderRadius: 10,
            textAlign: "center",
            lineHeight: 1.6,
          }}
        >
          {t.paramPanel.randomSearch.empty}
          <div style={{ fontSize: 10, marginTop: 4, opacity: 0.7 }}>
            <Rich text={t.paramPanel.randomSearch.example} />
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {entries.map(([key, def]) => (
            <RandomSearchRow
              key={key}
              paramKey={key}
              def={def}
              onRenameKey={(nk) => renameKey(key, nk)}
              onChangeType={(type) => setParamType(key, type)}
              onChangeField={(field, raw) => setParamField(key, field, raw)}
              onChangeChoices={(csv) => setChoiceOptions(key, csv)}
              onRemove={() => removeRow(key)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function RandomSearchRow({
  paramKey,
  def,
  onRenameKey,
  onChangeType,
  onChangeField,
  onChangeChoices,
  onRemove,
}: {
  paramKey: string;
  def: RandomParamDef;
  onRenameKey: (k: string) => void;
  onChangeType: (type: RandomParamType) => void;
  onChangeField: (field: "low" | "high", raw: string) => void;
  onChangeChoices: (csv: string) => void;
  onRemove: () => void;
}) {
  const t = useT();
  const isChoice = def.type === "choice";
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: isChoice ? "1fr 130px 2fr auto" : "1fr 130px 1fr 1fr auto",
        gap: 8,
        alignItems: "center",
      }}
    >
      <input
        type="text"
        value={paramKey}
        onChange={(e) => onRenameKey(e.target.value)}
        placeholder={t.paramPanel.randomSearch.keyPlaceholder}
        style={rsInputStyle}
      />
      <MenuSelect
        value={def.type}
        onChange={(v) => onChangeType(v as RandomParamType)}
        options={["uniform", "log_uniform", "choice"]}
        minWidth={130}
      />
      {isChoice ? (
        <DraftInput
          value={
            Array.isArray(def.options) ? def.options.map(String).join(", ") : ""
          }
          onCommit={onChangeChoices}
          placeholder={t.paramPanel.randomSearch.choicesPlaceholder}
          style={rsInputStyle}
        />
      ) : (
        <>
          <input
            type="number"
            value={def.low ?? 0}
            step="any"
            onChange={(e) => onChangeField("low", e.target.value)}
            placeholder={t.paramPanel.randomSearch.low}
            style={rsInputStyle}
          />
          <input
            type="number"
            value={def.high ?? 1}
            step="any"
            onChange={(e) => onChangeField("high", e.target.value)}
            placeholder={t.paramPanel.randomSearch.high}
            style={rsInputStyle}
          />
        </>
      )}
      <button
        type="button"
        onClick={onRemove}
        title={t.paramPanel.randomSearch.removeRow}
        style={{
          width: 32,
          height: 32,
          padding: 0,
          background: "transparent",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 8,
          color: "var(--vf-text-dim)",
          fontFamily: "var(--font-mono)",
          fontSize: 14,
          cursor: "pointer",
        }}
      >
        ×
      </button>
    </div>
  );
}

const rsInputStyle: React.CSSProperties = {
  padding: "8px 12px",
  background: "rgb(var(--lt-shade, 0 0 0) / 0.30)",
  border: "1px solid var(--vf-panel-stroke)",
  borderRadius: 8,
  fontFamily: "var(--font-mono)",
  fontSize: 12,
  color: "var(--vf-text)",
};


/** ModelComparison hyperparameters — model_names multi-select + ranking metric.
 *
 * The list of available architectures comes from the JSON Schema for
 * ``ModelComparisonConfig.model_names.items.enum`` so it stays in sync with
 * the backend's Literal type without duplication.
 */
function ModelComparisonFields({
  schema,
  defs,
  value,
  onChange,
  errors,
}: {
  schema: JsonSchema;
  defs: Record<string, JsonSchema>;
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
  errors: ValidationError[];
}) {
  const t = useT();
  const resolved = resolveSchema(schema, defs);
  if (!resolved.properties) return null;

  const namesSchema = resolved.properties["model_names"];
  const namesResolved = namesSchema ? resolveSchema(namesSchema, defs) : null;
  const itemEnum =
    namesResolved?.items && "enum" in namesResolved.items
      ? (namesResolved.items.enum as string[] | undefined)
      : undefined;
  const archOptions = itemEnum ?? [];

  const selectedNames = Array.isArray(value["model_names"])
    ? (value["model_names"] as string[])
    : [];
  const metric = String(value["metric"] ?? "f1");

  const toggleArch = (arch: string) => {
    const next = selectedNames.includes(arch)
      ? selectedNames.filter((a) => a !== arch)
      : [...selectedNames, arch];
    onChange({ ...value, model_names: next });
  };

  const setMetric = (v: string) => onChange({ ...value, metric: v });
  const lrPolicy = String(value["lr_policy"] ?? "fixed");

  const namesErr = errors.find(
    (e) =>
      e.field.length === 2 &&
      e.field[0] === "model_comparison" &&
      e.field[1] === "model_names",
  );

  return (
    <div
      style={{
        marginBottom: 0,
        padding: 18,
        background: "rgb(var(--lt-ink, 255 255 255) / 0.02)",
        border: "1px solid var(--vf-panel-stroke)",
        borderRadius: 12,
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 10,
            letterSpacing: "0.20em",
            textTransform: "uppercase",
            color: "var(--vf-text-muted)",
          }}
        >
          {t.paramPanel.modelComparison.kicker(selectedNames.length)}
        </div>
        <div style={{ minWidth: 200 }}>
          {resolved.properties["metric"] && (
            <SchemaFieldVF
              name="metric"
              schema={resolved.properties["metric"]}
              defs={defs}
              value={metric}
              onChange={(v) => setMetric(String(v))}
              errors={errors}
              path={["model_comparison", "metric"]}
            />
          )}
        </div>
        <div style={{ minWidth: 200 }}>
          {resolved.properties["lr_policy"] && (
            <SchemaFieldVF
              name="lr_policy"
              schema={resolved.properties["lr_policy"]}
              defs={defs}
              value={lrPolicy}
              onChange={(v) => onChange({ ...value, lr_policy: String(v) })}
              errors={errors}
              path={["model_comparison", "lr_policy"]}
            />
          )}
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))",
          gap: 8,
        }}
      >
        {archOptions.map((arch) => {
          const selected = selectedNames.includes(arch);
          return (
            <label
              key={arch}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                padding: "8px 12px",
                background: selected
                  ? "var(--accent-soft)"
                  : "rgb(var(--lt-shade, 0 0 0) / 0.30)",
                border: `1px solid ${selected ? "var(--accent-vf)" : "var(--vf-panel-stroke)"}`,
                borderRadius: 8,
                fontFamily: "var(--font-mono)",
                fontSize: 12,
                color: selected ? "var(--vf-text)" : "var(--vf-text-dim)",
                cursor: "pointer",
                transition: "background 160ms ease, color 160ms ease",
              }}
            >
              <input
                type="checkbox"
                checked={selected}
                onChange={() => toggleArch(arch)}
                style={{ accentColor: "var(--accent-vf)" }}
              />
              {arch}
            </label>
          );
        })}
      </div>

      {namesErr && (
        <p
          style={{
            fontSize: 11,
            color: "oklch(0.704 0.191 22.216)",
            fontFamily: "var(--font-mono)",
            margin: 0,
          }}
        >
          {namesErr.message}
        </p>
      )}
      {selectedNames.length < 2 && (
        <p
          style={{
            fontSize: 10,
            color: "var(--vf-text-muted)",
            fontFamily: "var(--font-mono)",
            margin: 0,
            fontStyle: "italic",
          }}
        >
          {t.paramPanel.modelComparison.needTwo}
        </p>
      )}
    </div>
  );
}


/** Transfer-learning hyperparameters — mode, unfreeze_from_layer, backbone_lr_multiplier. */
function TransferLearningFields({
  schema,
  defs,
  value,
  onChange,
  errors,
}: {
  schema: JsonSchema;
  defs: Record<string, JsonSchema>;
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
  errors: ValidationError[];
}) {
  const t = useT();
  // `transfer_learning` is optional in the config, so its schema arrives as
  // anyOf [$ref, null]: the panel's own resolver follows a bare $ref only.
  const resolved = resolveNullableSchema(schema, defs);
  if (!resolved.properties) return null;

  const setParam = (k: string, v: unknown) => onChange({ ...value, [k]: v });
  const mode = String(value["mode"] ?? "feature_extraction");

  // unfreeze_from_layer only applies in fine_tuning mode; backbone_lr_multiplier
  // is most useful in fine_tuning but also valid in feature_extraction (no-op).
  const showLayer = mode === "fine_tuning";

  return (
    <div
      style={{
        marginBottom: 0,
        padding: 18,
        background: "rgb(var(--lt-ink, 255 255 255) / 0.02)",
        border: "1px solid var(--vf-panel-stroke)",
        borderRadius: 12,
        display: "flex",
        flexDirection: "column",
        gap: 12,
      }}
    >
      <div
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 10,
          letterSpacing: "0.20em",
          textTransform: "uppercase",
          color: "var(--vf-text-muted)",
        }}
      >
        {t.paramPanel.kickers.transferLearning}
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: showLayer
            ? "repeat(3, 1fr)"
            : "repeat(2, 1fr)",
          gap: 14,
        }}
      >
        {resolved.properties["mode"] && (
          <SchemaFieldVF
            name="mode"
            schema={resolved.properties["mode"]}
            defs={defs}
            value={mode}
            onChange={(v) => setParam("mode", v)}
            errors={errors}
            path={["transfer_learning", "mode"]}
          />
        )}
        {showLayer && resolved.properties["unfreeze_from_layer"] && (
          <SchemaFieldVF
            name="unfreeze_from_layer"
            schema={resolved.properties["unfreeze_from_layer"]}
            defs={defs}
            value={value["unfreeze_from_layer"]}
            onChange={(v) =>
              setParam("unfreeze_from_layer", v === "" ? null : v)
            }
            errors={errors}
            path={["transfer_learning", "unfreeze_from_layer"]}
          />
        )}
        {resolved.properties["backbone_lr_multiplier"] && (
          <SchemaFieldVF
            name="backbone_lr_multiplier"
            schema={resolved.properties["backbone_lr_multiplier"]}
            defs={defs}
            value={value["backbone_lr_multiplier"]}
            onChange={(v) => setParam("backbone_lr_multiplier", v)}
            errors={errors}
            path={["transfer_learning", "backbone_lr_multiplier"]}
          />
        )}
      </div>
    </div>
  );
}


/** Read-only display for num_classes when task=binary forces it to 1. */
function LockedNumClasses() {
  const t = useT();
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
      <span
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 9,
          letterSpacing: "0.14em",
          textTransform: "uppercase",
          color: "var(--vf-text-muted)",
        }}
      >
        {t.paramPanel.fieldLabels.num_classes}
      </span>
      <div
        title={t.paramPanel.lockedClasses.title}
        style={{
          padding: "8px 12px",
          background: "rgb(var(--lt-shade, 0 0 0) / 0.35)",
          border: "1px dashed var(--vf-panel-stroke)",
          borderRadius: 8,
          fontFamily: "var(--font-mono)",
          fontSize: 13,
          color: "var(--vf-text-dim)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          opacity: 0.85,
        }}
      >
        <span>1</span>
        <span
          style={{
            fontSize: 9,
            letterSpacing: "0.14em",
            color: "var(--vf-text-muted)",
            textTransform: "uppercase",
          }}
        >
          {t.paramPanel.lockedClasses.badge}
        </span>
      </div>
    </div>
  );
}


interface FieldProps {
  name: string;
  schema: JsonSchema;
  defs: Record<string, JsonSchema>;
  value: unknown;
  onChange: (v: unknown) => void;
  errors: ValidationError[];
  path: string[];
}

/** Render a single schema field using the VisionForge design-system controls. */
function SchemaFieldVF({
  name,
  schema,
  defs,
  value,
  onChange,
  errors,
  path,
}: FieldProps) {
  const t = useT();
  const resolved = resolveSchema(schema, defs);
  const kind = resolveKind(name, resolved);
  // Path-qualified labels win over leaf-name labels: `model.name` is the
  // architecture, not the experiment name. The keys are the backend's field
  // names, so the lookup is open even though the dictionaries pin the set.
  const labels: Record<string, string> = t.paramPanel.fieldLabels;
  const sectionLabels: Record<string, string> = t.paramPanel.sectionLabels;
  const label = labels[path.join(".")] ?? labels[name] ?? resolved.title ?? name;
  // Same rule for the explanation: the scheduler's `patience` (reduce on
  // plateau) is not early stopping's, and only its dot-path tells them apart.
  const help = paramHelp(t, path.join(".")) ?? paramHelp(t, name);
  const errorMsg = errors.find(
    (e) =>
      e.field.length === path.length && e.field.every((f, i) => f === path[i]),
  )?.message;

  const grid = useContext(GridContext);
  const dotPath = path.join(".");
  const gridable = grid.enabled && isGridableField(name, kind);

  // When this field is an active grid axis, keep value #0 of the axis in sync
  // with the primary control so the scalar config stays valid for everything else.
  const handleChange = (v: unknown) => {
    onChange(v);
    if (gridable) {
      const axis = grid.hyperparameters[dotPath];
      if (Array.isArray(axis) && axis.length) {
        const next = [...axis];
        next[0] = v;
        grid.setAxis(dotPath, next);
      }
    }
  };

  const gridExt = gridable ? (
    <GridAxisExtension
      dotPath={dotPath}
      name={name}
      schema={resolved}
      primaryValue={value}
    />
  ) : null;

  if (kind === "skip") return null;

  if (kind === "object") {
    // Recurse into nested object
    const inner = resolveSchema(schema, defs);
    if (inner.type !== "object" || !inner.properties) return null;
    const objVal = (value ?? {}) as Record<string, unknown>;
    return (
      <div
        style={{
          padding: 18,
          background: "rgb(var(--lt-ink, 255 255 255) / 0.015)",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 12,
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
          gap: 16,
        }}
      >
        <div
          style={{
            gridColumn: "1 / -1",
            fontFamily: "var(--font-mono)",
            fontSize: 10,
            color: "var(--vf-text-muted)",
            letterSpacing: "0.18em",
            textTransform: "uppercase",
            marginBottom: 4,
          }}
        >
          {sectionLabels[name] ?? resolved.title ?? name}
        </div>
        {Object.entries(inner.properties).map(([key, propSchema]) => (
          <SchemaFieldVF
            key={key}
            name={key}
            schema={propSchema}
            defs={defs}
            value={objVal[key]}
            onChange={(v) => onChange({ ...objVal, [key]: v })}
            errors={errors}
            path={[...path, key]}
          />
        ))}
      </div>
    );
  }

  if (kind === "select") {
    const opts = (resolved.enum ?? []).map((e) => ({
      value: String(e),
      label: String(e),
    }));
    return (
      <div>
        <SelectField
          error={errorMsg}
          help={help}
          label={label}
          value={String(value ?? resolved.default ?? resolved.enum?.[0] ?? "")}
          onChange={(v) => handleChange(v)}
          options={opts}
        />
        {gridExt}
      </div>
    );
  }

  if (kind === "segmented") {
    const opts = (resolved.enum ?? []).map((e) => ({
      value: String(e),
      label: String(e),
    }));
    return (
      <div>
        <Segmented
          error={errorMsg}
          help={help}
          label={label}
          value={String(value ?? resolved.default ?? resolved.enum?.[0] ?? "")}
          onChange={(v) => handleChange(v)}
          options={opts}
        />
        {gridExt}
      </div>
    );
  }

  if (kind === "toggle") {
    return (
      <div>
        <Toggle
          error={errorMsg}
          help={help}
          label={label}
          value={Boolean(value)}
          onChange={(v) => onChange(v)}
        />
      </div>
    );
  }

  if (kind === "number") {
    return (
      <div>
        <NumberField
          error={errorMsg}
          help={help}
          label={label}
          value={(value as number) ?? 0}
          onChange={(v) => handleChange(v)}
          min={resolved.minimum ?? resolved.exclusiveMinimum}
          step={resolved.type === "integer" ? 1 : undefined}
        />
        {gridExt}
      </div>
    );
  }

  if (kind === "array-number") {
    const arrVal = Array.isArray(value) ? value : [];
    return (
      <div>
        <TextField
          error={errorMsg}
          help={help}
          label={label}
          value={arrVal.join(", ")}
          onChange={(v) => {
            const parts = v
              .split(",")
              .map((s) => s.trim())
              .filter((s) => s !== "")
              .map(Number);
            onChange(parts);
          }}
          placeholder={t.paramPanel.normalizePlaceholder}
          mono
          commitOnBlur
        />
      </div>
    );
  }

  // text
  return (
    <div>
      <TextField
        error={errorMsg}
        help={help}
        label={label}
        value={String(value ?? "")}
        onChange={(v) => onChange(v)}
        mono={name === "base_dir"}
      />
    </div>
  );
}

// The step cards (ADR-156): the same surface the other task panels use.
const card: React.CSSProperties = {
  background: "var(--vf-panel)",
  border: "1px solid var(--vf-panel-stroke)",
  borderRadius: 18,
  padding: 26,
  minWidth: 0,
};

const sectionLabel: React.CSSProperties = {
  fontFamily: "var(--font-mono)",
  fontSize: 10,
  color: "var(--vf-text-muted)",
  letterSpacing: "0.20em",
  textTransform: "uppercase",
  marginBottom: 14,
};

const fieldGrid: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))",
  gap: 18,
};

const stepStack: React.CSSProperties = { display: "grid", gap: 16, minWidth: 0 };

const hintText: React.CSSProperties = {
  fontFamily: "var(--font-mono)",
  fontSize: 10,
  color: "var(--vf-text-muted)",
  lineHeight: 1.5,
};

// Blocks chosen on the Estratégia step. Transfer learning is a single run
// with a frozen backbone, so it lives on Modelo; the backend still takes one
// block at a time, which is why the two cannot be combined.
const STRATEGY_BLOCKS = [
  "cross_validation",
  "grid_search",
  "random_search",
  "model_comparison",
];

// Réplicas on the strategy step: a value of the selector, never of `block`.
const REPLICATES = "replicates";
// The paired comparison, likewise a value of the selector (ADR-193).
const REPLICATED_COMPARISON = "replicatedComparison";

// Suggested axes for the classification comparison.
const CLASSIFICATION_PATH_HINTS = [
  "training.learning_rate",
  "training.batch_size",
  "model.name",
];

const NAME_STRATEGY: Record<string, NameStrategy> = {
  classification: "simple",
  cross_validation: "cv",
  grid_search: "grid",
  random_search: "random",
  transfer_learning: "transfer",
  model_comparison: "compare",
};

// The schema default ("experiment_001") and the old export fallback.
const DEFAULT_NAMES = ["config", "experiment_001"];

/** `prev` with `block` set, its own section filled with defaults when absent. */
function withBlock(
  prev: Record<string, unknown>,
  v: string,
): Record<string, unknown> {
  // Auto-populate sensible defaults so the field block below has
  // something to render. Backend Pydantic does the rest of the
  // validation at submit time.
  const next: Record<string, unknown> = { ...prev, block: v };
  if (v === "cross_validation" && !prev["cross_validation"]) {
    next["cross_validation"] = {
      n_folds: 5,
      stratified: true,
      shuffle: true,
      fold_seed: 42,
      select_on: "best",
    };
  }
  if (v === "transfer_learning" && !prev["transfer_learning"]) {
    next["transfer_learning"] = {
      mode: "feature_extraction",
      unfreeze_from_layer: null,
      backbone_lr_multiplier: 0.1,
    };
  }
  if (v === "model_comparison" && !prev["model_comparison"]) {
    // Default to two light architectures so the user only has to
    // confirm or extend the list — never an empty selection that
    // would block submit.
    next["model_comparison"] = {
      model_names: ["resnet18", "resnet50"],
      metric: "f1",
    };
  }
  if (v === "grid_search" && !prev["grid_search"]) {
    // Axes are now built inline: the user clicks "+ valor ao grid" on
    // the model/training fields. Start with an empty search space.
    next["grid_search"] = { hyperparameters: {} };
  }
  if (v === "random_search" && !prev["random_search"]) {
    // Default search_space exercises the two most common axes —
    // LR (log_uniform) and weight_decay (log_uniform). Cheap to
    // edit, immediately runnable.
    next["random_search"] = {
      n_trials: 10,
      seed: 42,
      search_space: {
        "training.learning_rate": {
          type: "log_uniform",
          low: 1e-5,
          high: 1e-2,
        },
        "training.weight_decay": {
          type: "log_uniform",
          low: 1e-6,
          high: 1e-3,
        },
      },
    };
  }
  return next;
}

/** The classification configuration, split into steps (ADR-156). */
export function ParamPanel({
  task,
  schema,
  formData,
  setFormData,
  validationErrors,
  busy,
  strategy,
  onStrategyChange,
  onReplicates,
  onReplicatedComparison,
  runSignal,
  pendingImport,
  onImportApplied,
}: ParamPanelProps) {
  const t = useT();
  const isClassification = task.key === "classification";

  const block = String(formData["block"] ?? "classification");
  // The replicate set trains `block: "classification"` once per seed.
  const replicatesOn = strategy === REPLICATES && onReplicates !== undefined;
  // So does each (variant, seed) of the paired comparison.
  const comparisonOn =
    strategy === REPLICATED_COMPARISON && onReplicatedComparison !== undefined;
  // Either one: a strategy of the GUI, not a `block`.
  const guiStrategyOn = replicatesOn || comparisonOn;
  const modelData = (formData["model"] ?? {}) as Record<string, unknown>;
  // A model that replaces the builtin one, from an imported YAML (lib/model-source.ts).
  const otherModel = alternateModel(modelData);
  const trainingData = (formData["training"] ?? {}) as Record<string, unknown>;
  const dataData = (formData["data"] ?? {}) as Record<string, unknown>;
  const baseDir = String(dataData["base_dir"] ?? "");
  // While Colab is the place to train, the dataset is the one asked for it
  // (ADR-211): the step is missing when that origin is, not the local folder.
  const colabTarget = useContext(ColabTargetContext);
  const gridHyperparameters = (((formData["grid_search"] ??
    {}) as Record<string, unknown>)["hyperparameters"] ?? {}) as Record<
    string,
    unknown[]
  >;
  const randomSpace = (((formData["random_search"] ?? {}) as Record<
    string,
    unknown
  >)["search_space"] ?? {}) as Record<string, unknown>;
  const cvData = (formData["cross_validation"] ?? {}) as Record<string, unknown>;
  const sweepKeys =
    block === "grid_search"
      ? Object.keys(gridHyperparameters)
      : block === "random_search"
        ? Object.keys(randomSpace)
        : [];
  const asNumber = (v: unknown) => (typeof v === "number" ? v : undefined);
  const suggestion = suggestExperimentName({
    datasetPath: baseDir,
    model: String(modelData["name"] ?? "") || undefined,
    epochs: asNumber(trainingData["epochs"]),
    learningRate: asNumber(trainingData["learning_rate"]),
    strategy: replicatesOn
      ? REPLICATES
      : comparisonOn
        ? REPLICATED_COMPARISON
        : (NAME_STRATEGY[block] ?? "simple"),
    sweepKeys,
    folds:
      block === "cross_validation" ? asNumber(cvData["n_folds"]) : undefined,
  });
  const name = typeof formData["name"] === "string" ? formData["name"] : "";
  useAutoExperimentName(
    task.key,
    name,
    suggestion,
    (next) => {
      // Before the schema arrives the form is replaced wholesale by its
      // defaults, so a name written now would be lost anyway.
      if (isClassification && schema) {
        setFormData((prev) => ({ ...prev, name: next }));
      }
    },
    DEFAULT_NAMES,
  );
  const defaults = useMemo(
    () =>
      schema
        ? (buildDefaults(schema, schema.$defs ?? {}) as Record<string, unknown>)
        : {},
    [schema],
  );

  const handleExport = () => {
    const expName = name || "config";
    exportConfigToYaml(formData, expName);
  };

  // ExperimentNameCard parses the file; this vouches for the types.
  const handleImportConfig = (raw: Record<string, unknown>): string | null => {
    // Without the schema there is nothing to vouch for the types, and the
    // panel only offers the import once it has loaded.
    if (!schema) return null;
    // Load what we can so the user sees it in the form, but never a value of
    // the wrong type: the panels call string methods on these fields, and one
    // number in `data.base_dir` blanks the whole page. A flagged value is
    // left out (as if the YAML had not set it) and reported below.
    const review = reviewImportedConfig(t, raw, schema, schema.$defs ?? {});
    // The defaults go under it, or the fields the file leaves out would read 0
    // and off while the backend trains with their defaults.
    setFormData(fillDefaults(review.data, schema, schema.$defs));
    // The file's `block` is its strategy; Réplicas and the replicated
    // comparison are not ones it can name.
    if (guiStrategyOn) onStrategyChange?.("simple");
    return importReviewMessage(t, review);
  };
  // A run sent from History goes through the same import (#200); this form
  // loads what it can and warns, so a warning does not stop Réplicas.
  const { notice, replicatesPreset } = usePendingImport({
    taskKey: task.key,
    pendingImport,
    onImportApplied,
    ready: isClassification && schema !== null,
    importConfig: handleImportConfig,
    refusesOnProblem: false,
    onStrategy: (s) => onStrategyChange?.(s),
  });

  if (!isClassification) {
    return (
      <section
        style={{
          position: "relative",
          padding: 48,
          background: "rgb(var(--lt-surface, 10 12 16) / 0.55)",
          backdropFilter: "blur(20px) saturate(140%)",
          WebkitBackdropFilter: "blur(20px) saturate(140%)",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 20,
          textAlign: "center",
        }}
      >
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: "var(--vf-text-muted)",
            letterSpacing: "0.22em",
            textTransform: "uppercase",
            marginBottom: 12,
          }}
        >
          {t.paramPanel.kickers.comingSoon}
        </div>
        <div
          style={{
            fontSize: 22,
            fontWeight: 600,
            color: "var(--vf-text-dim)",
          }}
        >
          {t.paramPanel.unavailable(task.label)}
        </div>
        <p
          style={{
            color: "var(--vf-text-muted)",
            fontSize: 14,
            marginTop: 8,
          }}
        >
          {t.paramPanel.unavailableBody}
        </p>
      </section>
    );
  }

  if (!schema) {
    return (
      <section
        style={{
          padding: 28,
          background: "rgb(var(--lt-surface, 10 12 16) / 0.55)",
          backdropFilter: "blur(20px) saturate(140%)",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 20,
          textAlign: "center",
          color: "var(--vf-text-muted)",
          fontFamily: "var(--font-mono)",
          fontSize: 13,
          letterSpacing: "0.08em",
        }}
      >
        {t.paramPanel.loadingSchema}
      </section>
    );
  }

  const defs = schema.$defs ?? {};

  // Helper for nested field update
  const setField = (section: string, field: string, val: unknown) => {
    setFormData((prev) => {
      const sec = (prev[section] ?? {}) as Record<string, unknown>;
      return { ...prev, [section]: { ...sec, [field]: val } };
    });
  };

  // Model section from schema
  const modelSchema =
    schema.properties?.["model"] &&
    resolveSchema(schema.properties["model"], defs);
  const modelProps = modelSchema?.properties ?? {};

  // Training section from schema
  const trainingSchema =
    schema.properties?.["training"] &&
    resolveSchema(schema.properties["training"], defs);
  const trainingProps = trainingSchema?.properties ?? {};

  // Data section from schema
  const dataSchema =
    schema.properties?.["data"] &&
    resolveSchema(schema.properties["data"], defs);
  const dataProps = dataSchema?.properties ?? {};

  // O scheduler mora dentro do avançado; se já houver um escolhido, a seção abre
  // sozinha — esconder uma decisão que a pessoa tomou é pior que mostrar demais.
  const schedulerChosen =
    String(
      ((trainingData["scheduler"] ?? {}) as Record<string, unknown>)["kind"] ?? "none",
    ) !== "none";
  // Absent means on: a config written before the flag existed trained augmented.
  const augmentOn =
    ((dataData["transforms"] ?? {}) as Record<string, unknown>)["augment"] !== false;

  // Grid search axis state, shared with every SchemaFieldVF via context so each
  // gridable field can render its "+ valor ao grid" affordance.
  const gridEnabled = block === "grid_search";
  const gridCtx: GridContextValue = {
    enabled: gridEnabled,
    hyperparameters: gridHyperparameters,
    setAxis: (dotPath, values) =>
      setFormData((prev) => ({
        ...prev,
        grid_search: withGridAxis(
          (prev["grid_search"] ?? {}) as Record<string, unknown>,
          dotPath,
          values,
        ),
      })),
  };

  const tlOn = block === "transfer_learning";
  // The replicate runner trains each seed with the plain classification
  // block, which has no frozen backbone: transfer learning waits too.
  const tlLocked = guiStrategyOn || STRATEGY_BLOCKS.includes(block);

  const changed = (paths: readonly string[]) =>
    countChanged(formData, defaults, paths);
  const errorsIn = (include: string[], exclude: string[] = []) =>
    errorsUnder(validationErrors, include) - errorsUnder(validationErrors, exclude);

  // DataLoader knobs sit on Treinamento, the transforms on Imagem: both are
  // under `data`, so they are taken out of the Dados count.
  const dataElsewhere = [
    "data.transforms",
    "data.preprocessing",
    "data.num_workers",
    "data.pin_memory",
  ];
  const imagePaths = [...IMAGE_KEYS, "augment", ...AUGMENT_KEYS].map(
    (k) => `data.transforms.${k}`,
  );
  const trainingPaths = [
    ...TRAINING_FIELD_ORDER.map((k) => `training.${k}`),
    "training.scheduler",
    "data.num_workers",
    "data.pin_memory",
  ];

  const strategyLabel = replicatesOn
    ? t.taskPanel.replicates
    : comparisonOn
      ? t.taskPanel.replicatedComparison
    : block === "cross_validation"
      ? t.paramPanel.blocks.crossValidation
      : block === "grid_search"
        ? t.paramPanel.blocks.gridSearch
        : block === "random_search"
          ? t.paramPanel.blocks.randomSearch
          : block === "model_comparison"
            ? t.anomalyPanel.compareLabel
            : t.paramPanel.blocks.simple;

  const labels = t.paramPanel.fieldLabels;
  const show = (v: unknown): string =>
    v == null || v === ""
      ? "—"
      : typeof v === "boolean"
        ? (v ? t.toggle.on : t.toggle.off).toLowerCase()
        : Array.isArray(v)
          ? v.join(", ")
          : String(v);
  const row = (label: string, value: unknown, path?: string): ReviewRow => ({
    label,
    value: show(value),
    changed: path ? changed([path]) > 0 : undefined,
  });
  const transforms = (dataData["transforms"] ?? {}) as Record<string, unknown>;
  const tlData = (formData["transfer_learning"] ?? {}) as Record<string, unknown>;

  const reviewSections: ReviewSection[] = [
    {
      step: "data",
      rows: [
        row(labels.base_dir, baseDir),
        // Where the VM takes the dataset from, while Colab trains (ADR-211).
        ...(colabTarget
          ? [
              row(
                t.colab.target.reviewOrigin,
                colabOriginLabel(colabTarget.setup, colabTarget.formBaseDir),
              ),
            ]
          : []),
        row(labels.task, formData["task"], "task"),
        row(
          labels.num_classes,
          formData["task"] === "binary" ? 1 : modelData["num_classes"],
          "model.num_classes",
        ),
      ],
    },
    {
      step: "strategy",
      rows: [
        {
          ...row(t.experimentHeader.strategyTitle, strategyLabel, tlLocked ? "block" : undefined),
          ...(guiStrategyOn ? { changed: true } : {}),
        },
        ...(block === "cross_validation"
          ? [row(labels.n_folds, cvData["n_folds"], "cross_validation.n_folds")]
          : []),
        ...(block === "model_comparison"
          ? [
              row(
                labels.model_names,
                ((formData["model_comparison"] ?? {}) as Record<string, unknown>)[
                  "model_names"
                ],
              ),
            ]
          : []),
      ],
    },
    {
      step: "model",
      rows: [
        ...(otherModel
          ? [
              {
                ...row(t.paramPanel.otherModel.label[otherModel.source], otherModel.name),
                changed: true,
              },
            ]
          : [row(labels["model.name"], modelData["name"], "model.name")]),
        // A model of the researcher's own ignores `pretrained`; timm honours it.
        ...(otherModel?.source === "custom_model"
          ? []
          : [row(labels.pretrained, modelData["pretrained"], "model.pretrained")]),
        ...(modelData["weights_path"]
          ? [row(labels.weights_path, modelData["weights_path"], "model.weights_path")]
          : []),
        {
          label: t.paramPanel.blocks.transferLearning,
          value: tlOn ? show(tlData["mode"]) : show(false),
          changed: tlOn,
        },
      ],
    },
    {
      step: "training",
      rows: (["epochs", "learning_rate", "batch_size", "seed", "optimizer"] as const).map(
        (k) =>
          k === "learning_rate" && rateIsPerModel(formData)
            ? { label: labels[k], value: t.stepShell.review.lrPlan.perModel }
            : row(labels[k], trainingData[k], `training.${k}`),
      ),
    },
    {
      step: "image",
      rows: [
        row(labels.image_size, transforms["image_size"], "data.transforms.image_size"),
        row(t.detectionPanel.augmentation.title, augmentOn, "data.transforms.augment"),
      ],
    },
  ];

  const steps: StepDef[] = [
    {
      id: "data",
      summary: datasetLabel(baseDir) || undefined,
      changes: changed([
        "data.train_dir",
        "data.val_dir",
        "data.test_dir",
        "task",
        "model.num_classes",
      ]),
      missing: colabTarget ? colabTarget.problem !== null : baseDir.trim() === "",
      errors: errorsIn(["data", "task", "model.num_classes"], dataElsewhere),
      content: (
        <div style={stepStack}>
          {/* Only while Colab is the place to train (ADR-211). */}
          <ColabDatasetCard
            onLocalFolder={(path) =>
              setFormData((prev) => {
                const sec = (prev["data"] ?? {}) as Record<string, unknown>;
                return { ...prev, data: { ...sec, base_dir: path } };
              })
            }
          />
          <div style={card}>
            <div style={sectionLabel}>{t.paramPanel.kickers.dataset}</div>
            <DatasetPicker
              baseDir={(dataData["base_dir"] as string) ?? ""}
              trainDir={(dataData["train_dir"] as string) ?? ""}
              valDir={(dataData["val_dir"] as string) ?? ""}
              testDir={(dataData["test_dir"] as string) ?? ""}
              onChange={(next) =>
                setFormData((prev) => {
                  const sec = (prev["data"] ?? {}) as Record<string, unknown>;
                  return { ...prev, data: { ...sec, ...next } };
                })
              }
            />

            <DatasetStats
              baseDir={(dataData["base_dir"] as string) ?? ""}
              trainDir={(dataData["train_dir"] as string) ?? ""}
              valDir={(dataData["val_dir"] as string) ?? ""}
              testDir={(dataData["test_dir"] as string) ?? ""}
              onApplyClasses={(n) =>
                setFormData((prev) => {
                  // 2-class datasets → BCE head (num_classes=1, task=binary)
                  // Anything else → multiclass with the detected count
                  const model = (prev["model"] ?? {}) as Record<string, unknown>;
                  const isBinary = n === 2;
                  return {
                    ...prev,
                    task: isBinary ? "binary" : "multiclass",
                    model: { ...model, num_classes: isBinary ? 1 : n },
                  };
                })
              }
            />

            <DatasetAudit
              baseDir={(dataData["base_dir"] as string) ?? ""}
              splits={{
                train: (dataData["train_dir"] as string) ?? "train",
                val: (dataData["val_dir"] as string) ?? "val",
                test: (dataData["test_dir"] as string) ?? "test",
              }}
            />
          </div>

          {/* Classes — task + nº de classes, alimentados pela detecção do
              dataset: o número de classes é uma propriedade do dataset. */}
          <div style={card}>
            <div style={sectionLabel}>{t.paramPanel.kickers.classes}</div>
            <div style={fieldGrid}>
              {schema.properties?.["task"] && (
                <SchemaFieldVF
                  name="task"
                  schema={schema.properties["task"]}
                  defs={defs}
                  value={formData["task"]}
                  onChange={(v) =>
                    setFormData((prev) => {
                      // Binary task is incompatible with num_classes >= 2; auto-lock
                      // num_classes = 1 to mirror the Pydantic model_validator.
                      const model = (prev["model"] ?? {}) as Record<string, unknown>;
                      const nextNumClasses =
                        v === "binary"
                          ? 1
                          : (model["num_classes"] === 1 ? 2 : model["num_classes"]);
                      return {
                        ...prev,
                        task: v,
                        model: { ...model, num_classes: nextNumClasses },
                      };
                    })
                  }
                  errors={validationErrors}
                  path={["task"]}
                />
              )}
              {modelProps["num_classes"] &&
                (formData["task"] === "binary" ? (
                  <LockedNumClasses />
                ) : (
                  <SchemaFieldVF
                    name="num_classes"
                    schema={modelProps["num_classes"]}
                    defs={defs}
                    value={modelData["num_classes"]}
                    onChange={(v) => setField("model", "num_classes", v)}
                    errors={validationErrors}
                    path={["model", "num_classes"]}
                  />
                ))}
            </div>
          </div>
        </div>
      ),
    },
    {
      id: "strategy",
      summary: strategyLabel,
      changes: guiStrategyOn ? 1 : tlLocked ? changed(["block", block]) : 0,
      errors: errorsIn(["block", ...STRATEGY_BLOCKS]),
      content: (
        <div style={stepStack}>
          <BlockSelector
            // Transfer learning is a single run switched on in Modelo.
            value={
              replicatesOn
                ? REPLICATES
                : comparisonOn
                  ? REPLICATED_COMPARISON
                  : tlOn
                    ? "classification"
                    : block
            }
            replicates={onReplicates !== undefined}
            comparison={onReplicatedComparison !== undefined}
            onChange={(v) => {
              onStrategyChange?.(
                v === REPLICATES
                  ? "replicates"
                  : v === REPLICATED_COMPARISON
                    ? "replicatedComparison"
                    : "simple",
              );
              setFormData((prev) =>
                v === REPLICATES || v === REPLICATED_COMPARISON
                  ? withBlock(prev, "classification")
                  : // "Treino simples" already shows as active with transfer
                    // learning on; picking it again must not switch that off.
                    v === "classification" && prev["block"] === "transfer_learning"
                    ? prev
                    : withBlock(prev, v),
              );
            }}
          />

          {replicatesOn && onReplicates && (
            <ReplicatesCard
              metrics={[
                { value: "accuracy", label: t.runDetail.metrics.labels.accuracy },
              ]}
              accent={task.accent}
              disabled={busy}
              onReplicates={onReplicates}
              runSignal={runSignal}
              preset={replicatesPreset}
            />
          )}

          {comparisonOn && onReplicatedComparison && (
            <ReplicatedComparisonCard
              metrics={[
                { value: "accuracy", label: t.runDetail.metrics.labels.accuracy },
              ]}
              pathHints={CLASSIFICATION_PATH_HINTS}
              accent={task.accent}
              disabled={busy}
              onReplicatedComparison={onReplicatedComparison}
              runSignal={runSignal}
            />
          )}

          {/* Cross-validation fields — only when the block is K-Fold */}
          {block === "cross_validation" &&
            schema.properties?.["cross_validation"] && (
              <CrossValidationFields
                schema={schema.properties["cross_validation"]}
                defs={defs}
                value={cvData}
                onChange={(v) =>
                  setFormData((prev) => ({ ...prev, cross_validation: v }))
                }
                errors={validationErrors}
              />
            )}

          {/* Model comparison fields — only when comparing architectures */}
          {block === "model_comparison" &&
            schema.properties?.["model_comparison"] && (
              <ModelComparisonFields
                schema={schema.properties["model_comparison"]}
                defs={defs}
                value={
                  (formData["model_comparison"] ?? {}) as Record<string, unknown>
                }
                onChange={(v) =>
                  setFormData((prev) => ({ ...prev, model_comparison: v }))
                }
                errors={validationErrors}
              />
            )}

          {/* Grid search — inline "+" axis editing happens on the model and
              training fields; this banner explains the workflow + previews trials. */}
          {block === "grid_search" && (
            <GridSearchBanner
              hyperparameters={gridHyperparameters}
              lrMultiplier={
                ((formData["grid_search"] ?? {}) as Record<string, unknown>)["lr_mode"] ===
                "suggested_multiplier"
              }
              onLrMultiplierChange={(on) =>
                setFormData((prev) => ({
                  ...prev,
                  grid_search: withLrMultiplier(
                    (prev["grid_search"] ?? {}) as Record<string, unknown>,
                    on,
                  ),
                }))
              }
            />
          )}

          {/* Random search fields — only when block is random_search */}
          {block === "random_search" && (
            <RandomSearchFields
              value={(formData["random_search"] ?? {}) as Record<string, unknown>}
              onChange={(v) =>
                setFormData((prev) => ({ ...prev, random_search: v }))
              }
            />
          )}
        </div>
      ),
    },
    {
      id: "model",
      summary: otherModel?.name ?? (String(modelData["name"] ?? "") || undefined),
      changes:
        changed(["model.name", "model.pretrained", "model.weights_path"]) +
        (tlOn ? 1 : 0) +
        (otherModel ? 1 : 0),
      errors: errorsIn(["model", "transfer_learning"], ["model.num_classes"]),
      content: (
        <div style={stepStack}>
          {otherModel && (
            <div
              data-other-model={otherModel.source}
              role="note"
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                gap: 12,
                padding: "12px 14px",
                borderLeft: "2px solid var(--accent-vf)",
                borderRadius: "0 10px 10px 0",
                background: "var(--accent-soft)",
                fontSize: 13,
                lineHeight: 1.55,
                color: "var(--vf-text)",
              }}
            >
              <span style={{ flex: "1 1 320px", minWidth: 0 }}>
                <Rich text={t.paramPanel.otherModel.note[otherModel.source](otherModel.name)} />
              </span>
              <ActionButton
                size="sm"
                onClick={() => setField("model", otherModel.source, null)}
              >
                {t.paramPanel.otherModel.useBuiltin}
              </ActionButton>
            </div>
          )}
          <div style={card}>
            <div style={sectionLabel}>{t.paramPanel.kickers.model}</div>
            <div style={fieldGrid}>
              {modelProps["custom_model"] && (
                <CustomModelField
                  value={customModelChoice(modelData)}
                  onChange={(choice) =>
                    setFormData((prev) => ({
                      ...prev,
                      model: withCustomModel(
                        (prev["model"] ?? {}) as Record<string, unknown>,
                        choice,
                      ),
                    }))
                  }
                />
              )}
              {modelProps["name"] && (
                <SchemaFieldVF
                  name="name"
                  schema={modelProps["name"]}
                  defs={defs}
                  value={modelData["name"]}
                  onChange={(v) => setField("model", "name", v)}
                  errors={validationErrors}
                  path={["model", "name"]}
                />
              )}
              {/* A model of the researcher's own ignores `pretrained`. */}
              {modelProps["pretrained"] && otherModel?.source !== "custom_model" && (
                <SchemaFieldVF
                  name="pretrained"
                  schema={modelProps["pretrained"]}
                  defs={defs}
                  value={modelData["pretrained"]}
                  onChange={(v) => setField("model", "pretrained", v)}
                  errors={validationErrors}
                  path={["model", "pretrained"]}
                />
              )}
              <WeightsPathField
                task="classification"
                stepKey={task.key}
                value={String(modelData["weights_path"] ?? "")}
                onChange={(v) => setField("model", "weights_path", v === "" ? null : v)}
              />
            </div>
          </div>

          <div style={card} data-testid="classification-transfer-learning">
            <div style={fieldGrid}>
              {/* A disabled fieldset disables the switch inside it. */}
              <fieldset
                disabled={tlLocked}
                style={{
                  border: 0,
                  padding: 0,
                  margin: 0,
                  minWidth: 0,
                  opacity: tlLocked ? 0.55 : 1,
                }}
              >
                <Toggle
                  label={t.paramPanel.blocks.transferLearning}
                  value={tlOn}
                  onChange={(on) =>
                    setFormData((prev) =>
                      withBlock(prev, on ? "transfer_learning" : "classification"),
                    )
                  }
                />
              </fieldset>
            </div>
            <div style={{ ...hintText, marginTop: 10 }}>
              {tlLocked ? (
                t.stepShell.transferLocked
              ) : (
                <Rich text={t.paramPanel.blockHints.transferLearning} />
              )}
            </div>
            {tlOn && schema.properties?.["transfer_learning"] && (
              <div style={{ marginTop: 18 }}>
                <TransferLearningFields
                  schema={schema.properties["transfer_learning"]}
                  defs={defs}
                  value={tlData}
                  onChange={(v) =>
                    setFormData((prev) => ({ ...prev, transfer_learning: v }))
                  }
                  errors={validationErrors}
                />
              </div>
            )}
          </div>

          <ModelAdvice
            task="classification"
            architecture={String(modelData["name"] ?? "")}
            optimizer={String(trainingData["optimizer"] ?? "adam")}
            learningRate={Number(trainingData["learning_rate"] ?? 0)}
            baseDir={String(dataData["base_dir"] ?? "") || undefined}
            pretrained={modelData["pretrained"] !== false}
            onApply={(next) => {
              setField("training", "optimizer", next.optimizer);
              setField("training", "learning_rate", next.learning_rate);
              // Each field owns the first value of its grid axis.
              setFormData((prev) => {
                if (!prev["grid_search"]) return prev;
                let grid = prev["grid_search"] as Record<string, unknown>;
                grid = withAxisStart(grid, "training.optimizer", next.optimizer);
                grid = withAxisStart(grid, "training.learning_rate", next.learning_rate);
                return { ...prev, grid_search: grid };
              });
            }}
          />
        </div>
      ),
    },
    {
      id: "training",
      summary: `e${show(trainingData["epochs"])} · lr ${show(trainingData["learning_rate"])}`,
      changes: changed(trainingPaths),
      errors: errorsIn(["training", "data.num_workers", "data.pin_memory"]),
      content: (
        <div data-tour="training" style={card}>
          <div style={fieldGrid}>
            {TRAINING_FIELD_ORDER.filter((key) => !isAdvanced(key)).map((key) =>
              trainingProps[key] ? (
                <SchemaFieldVF
                  key={key}
                  name={key}
                  schema={trainingProps[key]}
                  defs={defs}
                  value={trainingData[key]}
                  onChange={(v) => setField("training", key, v)}
                  errors={validationErrors}
                  path={["training", key]}
                />
              ) : null,
            )}
          </div>
          <div style={{ marginTop: 22 }}>
            <AdvancedFields
              flush
              count={
                TRAINING_FIELD_ORDER.filter((key) => isAdvanced(key) && trainingProps[key])
                  .length +
                (trainingProps["scheduler"] ? 1 : 0) +
                (dataProps["num_workers"] ? 1 : 0) +
                (dataProps["pin_memory"] ? 1 : 0)
              }
              startOpen={
                schedulerChosen ||
                hasNonDefaultAdvanced(
                  trainingData,
                  Object.fromEntries(
                    Object.entries(trainingProps).map(([k, v]) => [
                      k,
                      resolveSchema(v, defs).default,
                    ]),
                  ),
                ) ||
                changed(["data.num_workers", "data.pin_memory"]) > 0
              }
            >
              {TRAINING_FIELD_ORDER.filter((key) => isAdvanced(key)).map((key) =>
                trainingProps[key] ? (
                  <SchemaFieldVF
                    key={key}
                    name={key}
                    schema={trainingProps[key]}
                    defs={defs}
                    value={trainingData[key]}
                    onChange={(v) => setField("training", key, v)}
                    errors={validationErrors}
                    path={["training", key]}
                  />
                ) : null,
              )}
              {trainingProps["scheduler"] && (
                <div style={{ gridColumn: "1 / -1" }}>
                  <SchedulerFields
                    schema={trainingProps["scheduler"]}
                    defs={defs}
                    value={(trainingData["scheduler"] ?? {}) as Record<string, unknown>}
                    onChange={(v) => setField("training", "scheduler", v)}
                    errors={validationErrors}
                  />
                </div>
              )}
              {(dataProps["num_workers"] || dataProps["pin_memory"]) && (
                <div style={{ ...sectionLabel, gridColumn: "1 / -1", marginBottom: 0 }}>
                  {t.stepShell.groups.mechanics}
                </div>
              )}
              {dataProps["num_workers"] && (
                <WorkersField
                  value={(dataData["num_workers"] as number) ?? -1}
                  onChange={(v) => setField("data", "num_workers", v)}
                />
              )}
              {dataProps["pin_memory"] && (
                <SchemaFieldVF
                  name="pin_memory"
                  schema={dataProps["pin_memory"]}
                  defs={defs}
                  value={dataData["pin_memory"]}
                  onChange={(v) => setField("data", "pin_memory", v)}
                  errors={validationErrors}
                  path={["data", "pin_memory"]}
                />
              )}
            </AdvancedFields>
          </div>
        </div>
      ),
    },
    {
      id: "image",
      summary:
        transforms["image_size"] != null
          ? `${show(transforms["image_size"])} px`
          : undefined,
      changes: changed(imagePaths) + changed(["data.preprocessing"]),
      errors: errorsIn(["data.transforms", "data.preprocessing"]),
      content: (
        <div style={stepStack}>
          {/* Pré-processamento (filtros) — roda antes de augmentation/normalização */}
          <PreprocessingPanel
            baseDir={(dataData["base_dir"] as string) ?? ""}
            steps={toUIPreprocessingSteps(
              ((dataData["preprocessing"] ?? {}) as Record<string, unknown>)["steps"],
            )}
            onChange={(uiSteps) =>
              setFormData((prev) => {
                const sec = (prev["data"] ?? {}) as Record<string, unknown>;
                const pp = (sec["preprocessing"] ?? {}) as Record<string, unknown>;
                return {
                  ...prev,
                  data: {
                    ...sec,
                    preprocessing: {
                      ...pp,
                      steps: fromUIPreprocessingSteps(uiSteps),
                    },
                  },
                };
              })
            }
          />

          {dataProps["transforms"] && (
            <>
              <div style={card}>
                <div style={sectionLabel}>{t.paramPanel.kickers.image}</div>
                <TransformFields
                  keys={IMAGE_KEYS}
                  schema={dataProps["transforms"]}
                  defs={defs}
                  value={dataData["transforms"]}
                  onChange={(v) => setField("data", "transforms", v)}
                  errors={validationErrors}
                />
              </div>

              <div style={card}>
                <div style={sectionLabel}>{t.paramPanel.kickers.augmentation}</div>
                <TransformFields
                  keys={["augment"]}
                  schema={dataProps["transforms"]}
                  defs={defs}
                  value={dataData["transforms"]}
                  onChange={(v) => setField("data", "transforms", v)}
                  errors={validationErrors}
                />
                {augmentOn ? (
                  <div style={{ marginTop: 18 }}>
                    <TransformFields
                      keys={AUGMENT_KEYS}
                      schema={dataProps["transforms"]}
                      defs={defs}
                      value={dataData["transforms"]}
                      onChange={(v) => setField("data", "transforms", v)}
                      errors={validationErrors}
                    />
                    {/* Previewing transforms the run will not apply would show
                        something that never happens, so it follows the toggle. */}
                    <AugmentPreview
                      baseDir={(dataData["base_dir"] as string) ?? ""}
                      transforms={transforms}
                    />
                  </div>
                ) : (
                  <div
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: 11,
                      color: "var(--vf-text-muted)",
                      marginTop: 10,
                    }}
                  >
                    {t.paramPanel.hiddenParams(AUGMENT_KEYS.length)}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      ),
    },
    {
      id: "review",
      errors: errorsIn(["name"]),
      content: (
        <ReviewStep
          taskKey={task.key}
          name={name}
          onNameChange={(v) => setFormData((prev) => ({ ...prev, name: v }))}
          suggestion={suggestion}
          sweepKeys={sweepKeys}
          onExportYaml={handleExport}
          onImportConfig={handleImportConfig}
          importNotice={notice}
          sections={reviewSections}
          learningRatePlan={learningRatePlanRequest(formData)}
          errors={validationErrors.map(
            (err) => validationLine(humanizeFieldPath(t, err.field), err.message),
          )}
          ready={baseDir.trim() !== ""}
        />
      ),
    },
  ];

  return (
    <GridContext.Provider value={gridCtx}>
      <StepShell taskKey={task.key} steps={steps} />
    </GridContext.Provider>
  );
}
