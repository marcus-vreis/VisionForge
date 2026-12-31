import { useCallback, useEffect, useState } from "react";
import { deleteRun, fetchRuns } from "../api/client";
import { useI18n, useT } from "../i18n/useT";
import { cardMetrics } from "../lib/compare-metrics";
import { resolveHistoryTarget, type HistoryTarget } from "../lib/history-target";
import { runStatusLabel, statusColor } from "../lib/run-status-color";
import {
  foldGroups,
  formatAggregate,
  sweepBestLabel,
  isGroupRun,
  type HistoryEntry,
} from "../lib/run-groups";
import { accentForTask } from "../lib/task-accent";
import { useResolvedTheme } from "./training-story/use-viewing";
import { useCustomAccents } from "../lib/custom-accents";
import { FAMILY_ORDER, familyLabel, taskFamily } from "../lib/task-family";
import type { RunSummary } from "../types/run";
import { CompareRunsPanel } from "./CompareRunsPanel";
import { MenuSelect } from "./controls";
import { LeaderboardView } from "./LeaderboardView";
import { RunDetailPanel } from "./RunDetailPanel";
import { ActionButton } from "./ui/ActionButton";
import type { RerunHandle } from "./RerunActions";

interface HistoryOverlayProps {
  onClose: () => void;
  onCountChange?: (count: number) => void;
  /** Task family the app is currently on. Opening the history from the
   * Classification panel means you want *its* runs — landing on "Todos" and
   * making you click again is a step nobody wants. Falls back to "all" when
   * the active task has no runs yet, so the sheet is never empty on open. */
  initialTask?: string;
  /** Sends a run back to its task's form (#200). */
  rerun?: RerunHandle;
  /** A run to open on arrival: the results view's "open in History" (ADR-193),
   *  or the job the training sheet's "Ver resultados" just finished. */
  initialTarget?: HistoryTarget | null;
  /** Called when `initialTarget` is still not listed after the last retry, so
   *  the caller can show what it has instead of an empty sheet. */
  onTargetMissing?: () => void;
  /** Starts the "first training" guide: the empty History offers it, so the
   *  sheet with nothing in it says how to put something there. */
  onFirstTraining?: () => void;
}

// A job's run.json is written as it ends, so the list fetched right after can
// still miss it: a few spaced retries before giving up on the target.
const TARGET_RETRIES = 4;
const TARGET_RETRY_MS = 750;

/** Inline caption preceding a filter control. */
function FilterLabel({ children }: { children: React.ReactNode }) {
  return (
    <span
      style={{
        fontFamily: "var(--font-mono)",
        fontSize: 11,
        letterSpacing: "0.16em",
        textTransform: "uppercase",
        color: "var(--vf-text-muted)",
      }}
    >
      {children}
    </span>
  );
}

/** One filter dimension as a row of chips that wraps.
 *
 * Chips, not a dropdown: every option and the current one are readable without
 * opening anything. The clipping that made the original row unusable came from
 * it being a single non-wrapping line — `flexWrap` fixes that directly, and a
 * long list grows downward instead of disappearing off the edge.
 *
 * The label sits on its own line so the chips always start from the same
 * column, however long the caption is.
 */
function FilterChips({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: { value: string; label: string }[];
  onChange: (v: string) => void;
}) {
  const t = useT();
  const entries = [{ value: "all", label: t.history.allChip }, ...options];
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <FilterLabel>{label}</FilterLabel>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {entries.map((o) => {
          const active = o.value === value;
          return (
            <button
              key={o.value}
              type="button"
              onClick={() => onChange(o.value)}
              style={{
                padding: "5px 11px",
                background: active ? "var(--accent-soft)" : "rgb(var(--lt-ink, 255 255 255) / 0.04)",
                border: `1px solid ${active ? "var(--accent-vf)" : "var(--vf-panel-stroke)"}`,
                borderRadius: 999,
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                letterSpacing: "0.10em",
                textTransform: "uppercase",
                color: active ? "var(--vf-text)" : "var(--vf-text-dim)",
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** One history tab per task, each scoped to that task's runs.
 *
 * Replaces the task chip row: a researcher looks for "that detection run",
 * not for a run among all tasks, so the task is navigation rather than a
 * filter competing for space with status, block and sort.
 */
function TaskTabs({
  tasks,
  counts,
  active,
  onSelect,
  total,
}: {
  tasks: string[];
  counts: Record<string, number>;
  active: string;
  onSelect: (task: string) => void;
  total: number;
}) {
  const t = useT();
  const theme = useResolvedTheme();
  const customAccents = useCustomAccents();
  const entries: { key: string; label: string; count: number }[] = [
    { key: "all", label: t.history.allTab, count: total },
    ...tasks.map((task) => ({
      key: task,
      label: familyLabel(t, task),
      count: counts[task] ?? 0,
    })),
  ];
  return (
    <div
      style={{
        display: "flex",
        gap: 2,
        overflowX: "auto",
        scrollbarWidth: "none",
        borderBottom: "1px solid var(--vf-panel-stroke)",
        padding: "0 24px",
        flexShrink: 0,
      }}
    >
      {entries.map((e) => {
        const on = e.key === active;
        const accent = e.key === "all" ? "var(--vf-text-dim)" : accentForTask(e.key, theme, customAccents);
        return (
          <button
            key={e.key}
            type="button"
            onClick={() => onSelect(e.key)}
            style={{
              padding: "10px 14px",
              whiteSpace: "nowrap",
              flexShrink: 0,
              background: "transparent",
              border: "none",
              borderBottom: `2px solid ${on ? accent : "transparent"}`,
              color: on ? "var(--vf-text)" : "var(--vf-text-dim)",
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              letterSpacing: "0.10em",
              textTransform: "uppercase",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: 7,
            }}
          >
            {e.label}
            <span
              style={{
                padding: "1px 6px",
                borderRadius: 999,
                background: on ? "rgb(var(--lt-ink, 255 255 255) / 0.10)" : "rgb(var(--lt-ink, 255 255 255) / 0.04)",
                fontSize: 13,
                color: "var(--vf-text-dim)",
              }}
            >
              {e.count}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/** Format an ISO date string in the interface language's locale. */
function fmtDate(iso: string, locale: string): string {
  try {
    return new Date(iso).toLocaleString(locale, {
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

/** Ordering options for the run list. */
type SortKey = "recent" | "oldest" | "epochs";

const SORT_KEYS: SortKey[] = ["recent", "oldest", "epochs"];

/** One run card inside the history list. */
function RunCard({
  run,
  onClick,
  selectable,
  selected,
  onToggleSelect,
  onDelete,
  deleting,
}: {
  run: RunSummary;
  onClick: () => void;
  selectable?: boolean;
  selected?: boolean;
  onToggleSelect?: () => void;
  onDelete?: () => void;
  deleting?: boolean;
}) {
  const { t, locale } = useI18n();
  // Keyed by family: a classification run records `binary`/`multiclass`, which
  // has no accent of its own — the card used to fall back to grey for the most
  // common task in the list.
  const accent = accentForTask(run.task, useResolvedTheme(), useCustomAccents());
  const dot = statusColor(run.status);
  // The server already projected the run onto its headline numbers
  // (`final_metrics`, in the order it sends them); the card names them from the
  // comparison's metric table (lib/compare-metrics.ts), so it keeps no list of
  // its own. A researcher's task (custom:<key>, ADR-058) renders under the names
  // it reported. A metric that was never measured (a run stopped before its
  // first epoch) is left out, never printed as null or NaN.
  const shownMetrics = cardMetrics(run.task, run.final_metrics);
  // A replicate group (ADR-113) is one entry for a job of several trainings: its
  // numbers are means over the seeds, printed with the interval the report gave.
  const group = run.group ?? null;

  const handleClick = () => {
    if (selectable && onToggleSelect) {
      onToggleSelect();
    } else {
      onClick();
    }
  };

  return (
    <button
      type="button"
      onClick={handleClick}
      style={{
        position: "relative",
        padding: "14px 18px",
        background: selected
          ? "rgba(120, 200, 130, 0.10)"
          : "rgb(var(--lt-ink, 255 255 255) / 0.025)",
        border: `1px solid ${selected ? "oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.18 150)" : "var(--vf-panel-stroke)"}`,
        borderRadius: 12,
        display: "flex",
        flexDirection: "column",
        gap: 8,
        cursor: "pointer",
        textAlign: "left",
        width: "100%",
        color: "inherit",
      }}
    >
      {selectable && (
        <span
          style={{
            position: "absolute",
            top: 8,
            right: 8,
            width: 18,
            height: 18,
            borderRadius: 4,
            border: `1.5px solid ${selected ? "oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.18 150)" : "var(--vf-panel-stroke)"}`,
            background: selected ? "oklch(0.78 0.18 150 / 0.3)" : "transparent",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: 13,
            color: "var(--vf-text)",
          }}
        >
          {selected ? "✓" : ""}
        </span>
      )}
      {!selectable && onDelete && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            if (deleting) return;
            onDelete();
          }}
          disabled={deleting}
          title={group ? t.runGroup.card.deleteTitle : t.history.card.deleteTitle}
          style={{
            position: "absolute",
            top: 8,
            right: 8,
            width: 26,
            height: 26,
            borderRadius: 8,
            background: deleting ? "rgb(var(--lt-ink, 255 255 255) / 0.04)" : "transparent",
            border: "1px solid var(--vf-panel-stroke)",
            color: deleting ? "var(--vf-text-muted)" : "oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.16 22)",
            fontSize: 13,
            cursor: deleting ? "wait" : "pointer",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            opacity: deleting ? 0.5 : 1,
          }}
        >
          {deleting ? "…" : "🗑"}
        </button>
      )}
      {/* Top row: name + status dot. Clear of the corner button (delete or
          checkbox), which sits over the row's right end. */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          paddingRight: selectable || onDelete ? 26 : 0,
        }}
      >
        <div
          style={{
            fontWeight: 600,
            fontSize: 14,
            color: "var(--vf-text)",
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
          }}
        >
          {run.experiment_name}
        </div>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            flexShrink: 0,
          }}
        >
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: "50%",
              background: dot,
              boxShadow: `0 0 8px ${dot}`,
              flexShrink: 0,
            }}
          />
          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              letterSpacing: "0.12em",
              textTransform: "uppercase",
              color: dot,
            }}
          >
            {runStatusLabel(run.status, t.runDetail.runStatus)}
          </span>
        </div>
      </div>

      {/* Second row: arch + task pill + epochs */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 8,
          flexWrap: "wrap",
        }}
      >
        <span
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 13,
            color: "var(--vf-text-dim)",
          }}
        >
          {run.model_arch}
        </span>
        <span
          style={{
            padding: "2px 8px",
            background: `${accent}1a`,
            border: `1px solid ${accent}55`,
            borderRadius: 999,
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: accent,
            letterSpacing: "0.10em",
            textTransform: "uppercase",
          }}
        >
          {run.task}
        </span>
        {run.preprocessing_count !== undefined && run.preprocessing_count > 0 && (
          <span
            title={t.history.card.preprocessingTitle(run.preprocessing_count)}
            style={{
              padding: "2px 8px",
              background: "oklch(0.72 0.16 150 / 0.14)",
              border: "1px solid oklch(0.72 0.16 150 / 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "oklch(calc(0.88 - var(--lt-flip, 0) * 0.46) 0.15 150)",
              letterSpacing: "0.10em",
              textTransform: "uppercase",
            }}
          >
            {t.history.card.preprocessing(run.preprocessing_count)}
          </span>
        )}
        {run.dataset_name && (
          <span
            title={run.dataset_root ?? run.dataset_name}
            style={{
              padding: "2px 8px",
              background: "oklch(0.70 0.12 250 / 0.14)",
              border: "1px solid oklch(0.70 0.12 250 / 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 13,
              color: "oklch(calc(0.86 - var(--lt-flip, 0) * 0.42) 0.11 250)",
              letterSpacing: "0.10em",
              // A long dataset name must not push the other pills out of the
              // row; the row wraps, but the pill itself has to stay bounded.
              maxWidth: 220,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            🗂 {run.dataset_name}
          </span>
        )}
        {run.resumable && (
          <span
            title={
              run.configured_epochs
                ? t.history.card.resumeTitle(run.epochs_completed, run.configured_epochs)
                : t.history.card.resumeTitleNoTotal
            }
            style={{
              padding: "2px 8px",
              background: "oklch(0.80 0.16 85 / 0.14)",
              border: "1px solid oklch(0.80 0.16 85 / 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "oklch(calc(0.90 - var(--lt-flip, 0) * 0.5) 0.15 85)",
              letterSpacing: "0.10em",
              textTransform: "uppercase",
            }}
          >
            ⏸ {run.epochs_completed}
            {run.configured_epochs ? `/${run.configured_epochs}` : ""}
          </span>
        )}
        {group && (
          <span
            title={t.history.card.blockTitle(run.block ?? group.kind)}
            style={{
              padding: "2px 8px",
              background: "rgba(180, 140, 255, 0.12)",
              border: "1px solid rgba(180, 140, 255, 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "var(--lt-group-fg, rgba(220, 190, 255, 0.95))",
              letterSpacing: "0.10em",
              textTransform: "uppercase",
            }}
          >
            ⛓ {t.runGroup.kind[group.kind]}
          </span>
        )}
        {group?.stopped && (
          <span
            title={t.runGroup.card.stoppedTitle}
            style={{
              padding: "2px 8px",
              background: "oklch(0.84 0.12 85 / 0.14)",
              border: "1px solid oklch(0.84 0.12 85 / 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "oklch(calc(0.90 - var(--lt-flip, 0) * 0.5) 0.12 85)",
              letterSpacing: "0.10em",
              textTransform: "uppercase",
            }}
          >
            ■ {t.runGroup.card.stopped}
          </span>
        )}
        {!group && run.block && run.block !== "classification" && (
          <span
            title={t.history.card.blockTitle(run.block)}
            style={{
              padding: "2px 8px",
              background: "rgba(180, 140, 255, 0.12)",
              border: "1px solid rgba(180, 140, 255, 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "var(--lt-group-fg, rgba(220, 190, 255, 0.95))",
              letterSpacing: "0.10em",
              textTransform: "uppercase",
            }}
          >
            ⛓ {run.block}
          </span>
        )}
        {run.origin === "colab" && (
          <span
            title={t.history.card.originColabTitle}
            data-testid="history-origin-colab"
            style={{
              padding: "2px 8px",
              background: "oklch(0.78 0.14 60 / 0.14)",
              border: "1px solid oklch(0.78 0.14 60 / 0.45)",
              borderRadius: 999,
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "oklch(calc(0.88 - var(--lt-flip, 0) * 0.5) 0.14 60)",
              letterSpacing: "0.10em",
              textTransform: "uppercase",
            }}
          >
            ☁ {t.history.card.originColab}
          </span>
        )}
        <span
          style={{
            marginLeft: "auto",
            fontFamily: "var(--font-mono)",
            fontSize: 13,
            color: "var(--vf-text-muted)",
          }}
        >
          {group
            ? group.kind === "replicates"
              ? t.runGroup.card.seeds(group.n_finished, group.n_requested)
              : group.kind === "kfold"
                ? t.runGroup.card.folds(group.n_finished, group.n_requested)
                : group.kind === "sweep"
                  ? t.runGroup.card.trials(group.n_finished, group.n_requested)
                  : t.runGroup.card.trainings(group.n_finished, group.n_requested)
            : t.history.card.epochs(run.epochs_completed)}
        </span>
      </div>

      {/* A replicated comparison has no single number: it names its variants and
          the one with the best mean, or says there is none. */}
      {/* A sweep names how it searched and the hyperparameters ranked first. */}
      {group?.kind === "sweep" && (
        <div
          style={{
            display: "flex",
            gap: 14,
            flexWrap: "wrap",
            paddingTop: 4,
            borderTop: "1px solid var(--vf-panel-stroke)",
            fontFamily: "var(--font-mono)",
            fontSize: 13,
            color: "var(--vf-text-dim)",
          }}
        >
          <span>{t.runGroup.detail.modes[group.mode ?? ""] ?? group.mode ?? ""}</span>
          {(() => {
            const best = sweepBestLabel(group.mode, group.best_overrides);
            return (
              <span style={{ color: best ? accent : "var(--vf-text-muted)" }}>
                {best ? t.runGroup.card.bestTrial(best) : t.runGroup.card.noBestTrial}
              </span>
            );
          })()}
        </div>
      )}

      {group?.kind === "replicated_comparison" && (
        <div
          style={{
            display: "flex",
            gap: 14,
            flexWrap: "wrap",
            paddingTop: 4,
            borderTop: "1px solid var(--vf-panel-stroke)",
            fontFamily: "var(--font-mono)",
            fontSize: 13,
            color: "var(--vf-text-dim)",
          }}
        >
          <span>{t.runGroup.card.variants(group.variants.length)}</span>
          <span style={{ color: group.best_by_mean ? accent : "var(--vf-text-muted)" }}>
            {group.best_by_mean
              ? t.runGroup.card.best(group.best_by_mean)
              : t.runGroup.card.noBest}
          </span>
        </div>
      )}

      {/* Metrics row */}
      {shownMetrics.length > 0 && (
        <div
          style={{
            display: "flex",
            // The labels now say the split ("(teste)"), so three can outgrow a card.
            flexWrap: "wrap",
            gap: "6px 14px",
            paddingTop: 4,
            borderTop: "1px solid var(--vf-panel-stroke)",
          }}
        >
          {shownMetrics.map(({ key: k, label }) => {
            const shown =
              group?.kind === "replicates" || group?.kind === "kfold"
                ? formatAggregate(group.final_aggregates[k])
                : null;
            return (
            <div
              key={k}
              title={
                shown
                  ? group?.kind === "kfold"
                    ? t.runGroup.card.foldMeanTitle(shown.n, shown.std)
                    : t.runGroup.card.meanTitle(shown.n, shown.low, shown.high)
                  : undefined
              }
              style={{ display: "flex", flexDirection: "column", gap: 1 }}
            >
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.16em",
                  textTransform: "uppercase",
                  color: "var(--vf-text-muted)",
                }}
              >
                {label ? t.compareRuns.metrics[label] : k}
              </span>
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 13,
                  fontWeight: 600,
                  color: accent,
                }}
              >
                {shown ? shown.mean : run.final_metrics[k].toFixed(4)}
                {shown?.half != null && (
                  <span
                    style={{ fontSize: 13, fontWeight: 400, color: "var(--vf-text-muted)" }}
                  >
                    {" ± "}
                    {shown.half}
                  </span>
                )}
              </span>
            </div>
            );
          })}
        </div>
      )}

      {/* Date row */}
      <div
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 13,
          color: "var(--vf-text-muted)",
          letterSpacing: "0.06em",
        }}
      >
        {fmtDate(run.started_at, locale)}
        {run.finished_at
          ? ` → ${fmtDate(run.finished_at, locale)}`
          : ` · ${t.history.card.inProgress}`}
      </div>
    </button>
  );
}

/** A History row: the run's card and, when it is a replicate group, its seeds
 *  folded underneath (ADR-113). They stay runs of their own once opened: each is
 *  a card that can be opened, selected, compared or deleted like any other. */
function GroupedRun({
  entry,
  expandAll,
  renderCard,
}: {
  entry: HistoryEntry;
  /** Open every group, as a search does so the match is visible. */
  expandAll: boolean;
  renderCard: (run: RunSummary) => React.ReactNode;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const { run, children } = entry;
  const shown = open || expandAll;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {renderCard(run)}
      {children.length > 0 && (
        <>
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={shown}
            style={{
              alignSelf: "flex-start",
              marginLeft: 18,
              padding: "3px 10px",
              background: "transparent",
              border: "1px solid var(--vf-panel-stroke)",
              borderRadius: 8,
              color: "var(--vf-text-dim)",
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              letterSpacing: "0.10em",
              textTransform: "uppercase",
              cursor: "pointer",
            }}
          >
            {shown
              ? t.runGroup.card.hideRuns(children.length)
              : t.runGroup.card.showRuns(children.length)}
          </button>
          {shown && (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 8,
                marginLeft: 18,
                paddingLeft: 12,
                borderLeft: "2px solid var(--vf-panel-stroke)",
              }}
            >
              {children.map((child) => (
                <div key={child.run_id}>{renderCard(child)}</div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}

/** History overlay — fetches and displays past experiment runs from /api/runs. */
export function HistoryOverlay({
  onClose,
  onCountChange,
  initialTask,
  rerun,
  initialTarget,
  onTargetMissing,
  onFirstTraining,
}: HistoryOverlayProps) {
  const t = useT();
  const [runs, setRuns] = useState<RunSummary[]>([]);
  // Mounted means opening, and opening always fetches.
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // Mounted on open, so the run asked for is the first one shown once the list
  // says it exists.
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  // The run to return to from the one open: a seed opened from its group goes
  // back to the group, not to the list.
  const [backTo, setBackTo] = useState<string | null>(null);
  const [selectMode, setSelectMode] = useState(false);
  const [selection, setSelection] = useState<string[]>([]);
  const [compareActiveIds, setCompareActiveIds] = useState<string[] | null>(null);
  const [query, setQuery] = useState("");
  const [taskChoice, setTaskFilter] = useState<string>("all");
  const [statusChoice, setStatusFilter] = useState<string>("all");
  const [blockChoice, setBlockFilter] = useState<string>("all");
  // The raw `run.task` within a family — `binary` vs `multiclass` inside
  // Classificação. Only meaningful where the family has more than one.
  const [subtypeChoice, setSubtypeFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<SortKey>("recent");
  const [pendingDeletes, setPendingDeletes] = useState<RunSummary[] | null>(null);
  const [deletingIds, setDeletingIds] = useState<string[]>([]);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  // The list of runs, or the same runs as a ranking per dataset (lib/leaderboard.ts).
  // What the ranking needs to survive a comparison or a run detail opened from it
  // lives here, since the view is unmounted while either is open.
  const [view, setView] = useState<"list" | "ranking">("list");
  const [rankTicks, setRankTicks] = useState<string[]>([]);
  const [rankMetrics, setRankMetrics] = useState<Record<string, string>>({});
  // A stray click outside the sheet used to throw away the whole navigation, so
  // the backdrop and Esc both step back exactly one level: gráfico → treinamento
  // → histórico → gui. The × in the header is the deliberate "close it all".
  // Declared before the `!open` early return so the Esc effect can depend on it.
  const stepBack = useCallback(() => {
    if (selectedRunId) {
      setSelectedRunId(backTo);
      setBackTo(null);
      return;
    }
    if (compareActiveIds) {
      setCompareActiveIds(null);
      return;
    }
    onClose();
  }, [selectedRunId, backTo, compareActiveIds, onClose]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // The lightbox is on top and owns Esc while it is open; it stops there.
      if (e.key === "Escape" && !document.querySelector("[data-lightbox]")) {
        stepBack();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [stepBack]);

  useEffect(() => {
    // No resetting here: this component is mounted when the sheet opens, so the
    // initial state *is* the reset. It used to stay mounted and re-clear twelve
    // pieces of state on the way in, which is a cascade of renders to reach the
    // values a fresh mount already has.
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = (attempt: number) => {
      fetchRuns()
        .then((data) => {
          if (cancelled) return;
          setRuns(data);
          // A group counts as the one entry the list shows for it.
          onCountChange?.(foldGroups(data).length);
          // Only land on the active task's tab if that tab will actually exist.
          if (initialTask && data.some((r) => taskFamily(r.task) === initialTask)) {
            setTaskFilter(initialTask);
          }
          if (!initialTarget) {
            setLoading(false);
            return;
          }
          const id = resolveHistoryTarget(initialTarget, data);
          if (id !== null) {
            setSelectedRunId(id);
            setLoading(false);
          } else if (attempt < TARGET_RETRIES) {
            timer = setTimeout(() => load(attempt + 1), TARGET_RETRY_MS);
          } else {
            setLoading(false);
            // The caller's setters only: the first render's callback is current.
            onTargetMissing?.();
          }
        })
        .catch((e: unknown) => {
          if (cancelled) return;
          // Empty means "no message of its own": the view then shows the
          // dictionary's text, in whichever language is active when it renders.
          setError(e instanceof Error ? e.message : "");
          setLoading(false);
        });
    };
    load(0);
    return () => {
      cancelled = true;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleSelect = (runId: string) => {
    setSelection((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId],
    );
  };

  /** Delete every run in `pendingDeletes`, one request at a time.
   *
   * Sequential rather than parallel: each call is an `rmtree` on the same
   * disk, and a partial failure has to name the runs that survived, which a
   * racing `Promise.all` cannot do cleanly. Runs that succeeded are dropped
   * from the list even when a later one fails, so the view never claims a
   * deleted run still exists. The overlay stays open either way.
   */
  const confirmDelete = async () => {
    if (!pendingDeletes || pendingDeletes.length === 0) return;
    const targets = pendingDeletes.map((r) => r.run_id);
    setDeletingIds(targets);
    setDeleteError(null);

    const deleted: string[] = [];
    const failures: string[] = [];
    for (const id of targets) {
      try {
        await deleteRun(id);
        deleted.push(id);
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : t.history.confirm.unknownError;
        failures.push(`${id}: ${msg}`);
      }
    }

    if (deleted.length > 0) {
      const next = runs.filter((r) => !deleted.includes(r.run_id));
      setRuns(next);
      onCountChange?.(foldGroups(next).length);
      if (selectedRunId && deleted.includes(selectedRunId)) setSelectedRunId(null);
      setSelection((prev) => prev.filter((rid) => !deleted.includes(rid)));
    }
    setDeletingIds([]);

    if (failures.length > 0) {
      setDeleteError(
        `${t.history.confirm.failed(failures.length, targets.length)}\n${failures.join("\n")}`,
      );
      // Keep the dialog open on the ones that survived so the message has a
      // subject; dismissing it is the researcher's call.
      setPendingDeletes(pendingDeletes.filter((r) => !deleted.includes(r.run_id)));
      return;
    }
    setPendingDeletes(null);
  };

  // Client-side filter + sort — keeps the list responsive even with hundreds of
  // runs. Search is case-insensitive and matches experiment name, arch or run_id.
  // A replicate group is one entry with its seeds under it (ADR-113); the filters,
  // the tab counts and the sort all work on those entries, so a group and its
  // seeds are never counted twice. A search that only a seed matches keeps its
  // group, so the match has somewhere to be shown.
  const entries = foldGroups(runs);
  const taskCounts = entries.reduce<Record<string, number>>((acc, { run: r }) => {
    const f = taskFamily(r.task);
    acc[f] = (acc[f] ?? 0) + 1;
    return acc;
  }, {});
  const knownRunIds = new Set(runs.map((r) => r.run_id));
  // Built-in families in the GUI's own order, then the researcher's custom
  // tasks alphabetically after them.
  const presentFamilies = new Set(Object.keys(taskCounts));
  const availableTasks = [
    ...FAMILY_ORDER.filter((f) => presentFamilies.has(f)),
    ...Array.from(presentFamilies).filter((f) => f.startsWith("custom:")).sort(),
  ];

  // A choice lasts while there are runs under it. Once the last one is deleted
  // its chip or tab is gone too, and the empty list would have no way out.
  const standing = (choice: string, options: readonly string[]) =>
    options.includes(choice) ? choice : "all";
  const taskFilter = standing(taskChoice, availableTasks);

  // Status and block options are derived from the runs of the *active tab*, so
  // a tab never offers a filter that would empty its own list.
  const listedRuns = entries.map((e) => e.run);
  const tabRuns =
    taskFilter === "all"
      ? listedRuns
      : listedRuns.filter((r) => taskFamily(r.task) === taskFilter);
  const availableStatuses = Array.from(new Set(tabRuns.map((r) => r.status))).sort();
  const availableBlocks = Array.from(
    new Set(tabRuns.map((r) => r.block ?? "classification")),
  ).sort();
  // Classification records `binary`/`multiclass`/`multilabel` as its task, so
  // inside that tab the raw value is a real second dimension to filter by.
  const availableSubtypes = Array.from(new Set(tabRuns.map((r) => r.task))).sort();
  const statusFilter = standing(statusChoice, availableStatuses);
  const blockFilter = standing(blockChoice, availableBlocks);
  const subtypeFilter = standing(subtypeChoice, availableSubtypes);

  const filteredEntries = (() => {
    if (entries.length === 0) return entries;
    const q = query.trim().toLowerCase();
    const named = (r: RunSummary) =>
      r.experiment_name.toLowerCase().includes(q) ||
      r.model_arch.toLowerCase().includes(q) ||
      r.run_id.toLowerCase().includes(q);
    const matches = entries.filter(({ run: r, children }) => {
      if (taskFilter !== "all" && taskFamily(r.task) !== taskFilter) return false;
      if (subtypeFilter !== "all" && r.task !== subtypeFilter) return false;
      if (statusFilter !== "all" && r.status !== statusFilter) return false;
      if (blockFilter !== "all" && (r.block ?? "classification") !== blockFilter)
        return false;
      if (q === "") return true;
      return named(r) || children.some(named);
    });
    const sorted = [...matches];
    if (sortBy === "oldest") {
      sorted.sort((a, b) => a.run.started_at.localeCompare(b.run.started_at));
    } else if (sortBy === "epochs") {
      sorted.sort((a, b) => b.run.epochs_completed - a.run.epochs_completed);
    } else {
      sorted.sort((a, b) => b.run.started_at.localeCompare(a.run.started_at));
    }
    return sorted;
  })();

  const activeFilterCount =
    (query !== "" ? 1 : 0) +
    (statusFilter !== "all" ? 1 : 0) +
    (subtypeFilter !== "all" ? 1 : 0) +
    (blockFilter !== "all" ? 1 : 0);

  const selectedRuns = runs.filter((r) => selection.includes(r.run_id));
  const busyDeleting = deletingIds.length > 0;


  return (
    <div
      data-testid="history-overlay"
      onClick={stepBack}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 100,
        background: "rgb(var(--lt-surface, 4 5 7) / 0.72)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 24,
        animation: "overlayIn 220ms ease forwards",
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width:
            selectedRunId || compareActiveIds
              ? "min(960px, 100%)"
              : // Wide enough for the family tab row not to need scrolling at
                // the five built-ins plus a custom task.
                "min(760px, 100%)",
          maxHeight: "85vh",
          background: "rgb(var(--lt-surface, 12 14 18) / 0.95)",
          border: "1px solid var(--vf-panel-stroke)",
          borderRadius: 18,
          boxShadow: "0 50px 120px rgb(var(--lt-shade, 0 0 0) / 0.7)",
          overflow: "hidden",
          display: "flex",
          flexDirection: "column",
          animation: "sheetIn 260ms cubic-bezier(0.2, 0.9, 0.2, 1) forwards",
        }}
      >
        {/* Header */}
        <div
          style={{
            padding: "20px 24px 16px",
            borderBottom: "1px solid var(--vf-panel-stroke)",
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            flexShrink: 0,
          }}
        >
          <div>
            <div
              style={{
                fontSize: 11,
                letterSpacing: "0.22em",
                color: "var(--vf-text-muted)",
                fontFamily: "var(--font-mono)",
                textTransform: "uppercase",
                marginBottom: 6,
              }}
            >
              {t.history.eyebrow}
            </div>
            <div
              style={{
                fontSize: 22,
                fontWeight: 600,
                letterSpacing: "-0.01em",
                color: "var(--vf-text)",
              }}
            >
              {t.history.title}
              {runs.length > 0 && (
                <span
                  style={{
                    marginLeft: 10,
                    padding: "2px 9px",
                    background: "rgb(var(--lt-ink, 255 255 255) / 0.06)",
                    border: "1px solid var(--vf-panel-stroke)",
                    borderRadius: 999,
                    fontSize: 13,
                    fontWeight: 500,
                    color: "var(--vf-text-dim)",
                    verticalAlign: "middle",
                  }}
                >
                  {entries.length}
                </span>
              )}
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexShrink: 0 }}>
            {/* One selection mode drives both actions. Separate "compare
                mode" and "delete mode" toggles would make the researcher
                declare intent before picking runs, which is backwards: you
                pick the runs, then decide what to do with them. */}
            {!selectedRunId && !compareActiveIds && runs.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setView((v) => (v === "list" ? "ranking" : "list"));
                  // Ticking is the ranking's own; a selection left from the list
                  // would be invisible there and still count when coming back.
                  setSelectMode(false);
                  setSelection([]);
                }}
                title={t.leaderboard.viewRankingTitle}
                style={{
                  padding: "8px 14px",
                  background: view === "ranking" ? "var(--accent-soft)" : "rgb(var(--lt-ink, 255 255 255) / 0.04)",
                  border: `1px solid ${view === "ranking" ? "var(--accent-vf)" : "var(--vf-panel-stroke)"}`,
                  borderRadius: 10,
                  color: view === "ranking" ? "var(--vf-text)" : "var(--vf-text-dim)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                }}
              >
                {view === "ranking" ? t.leaderboard.viewList : t.leaderboard.viewRanking}
              </button>
            )}
            {!selectedRunId && !compareActiveIds && runs.length > 0 && view === "list" && (
              <button
                type="button"
                onClick={() => {
                  setSelectMode((m) => !m);
                  if (selectMode) setSelection([]);
                }}
                style={{
                  padding: "8px 14px",
                  background: selectMode ? "oklch(0.78 0.18 150 / 0.18)" : "rgb(var(--lt-ink, 255 255 255) / 0.04)",
                  border: `1px solid ${selectMode ? "oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.18 150)" : "var(--vf-panel-stroke)"}`,
                  borderRadius: 10,
                  color: selectMode ? "oklch(calc(0.88 - var(--lt-flip, 0) * 0.46) 0.16 150)" : "var(--vf-text-dim)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                }}
              >
                {selectMode ? t.history.cancelSelect : t.history.select}
              </button>
            )}
            {selectMode && selection.length >= 2 && (
              <button
                type="button"
                onClick={() => setCompareActiveIds(selection)}
                style={{
                  padding: "8px 14px",
                  background: "oklch(0.78 0.18 150 / 0.30)",
                  border: "1px solid oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.18 150)",
                  borderRadius: 10,
                  color: "var(--vf-text)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                  fontWeight: 600,
                }}
              >
                {t.history.compare(selection.length)}
              </button>
            )}
            {selectMode && selection.length >= 1 && (
              <button
                type="button"
                onClick={() => {
                  setDeleteError(null);
                  setPendingDeletes(selectedRuns);
                }}
                title={t.history.deleteSelectedTitle(selection.length)}
                style={{
                  padding: "8px 14px",
                  background: "oklch(0.704 0.191 22.216 / 0.18)",
                  border: "1px solid oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.16 22)",
                  borderRadius: 10,
                  color: "oklch(calc(0.92 - var(--lt-flip, 0) * 0.54) 0.12 22)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                  fontWeight: 600,
                }}
              >
                {t.history.deleteSelected(selection.length)}
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              style={{
                width: 36,
                height: 36,
                borderRadius: "50%",
                border: "1px solid var(--vf-panel-stroke)",
                background: "rgb(var(--lt-ink, 255 255 255) / 0.03)",
                color: "var(--vf-text)",
                fontSize: 20,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                cursor: "pointer",
              }}
            >
              ×
            </button>
          </div>
        </div>

        {/* One tab per task — the researcher navigates by task, then filters
            inside it. Hidden while a run detail or a comparison is open. */}
        {!selectedRunId &&
          !compareActiveIds &&
          !loading &&
          error === null &&
          availableTasks.length > 1 && (
            <TaskTabs
              tasks={availableTasks}
              counts={taskCounts}
              active={taskFilter}
              onSelect={(task) => {
                setTaskFilter(task);
                // All three are scoped to the tab; carrying them across would
                // show an empty list under a filter the new tab cannot satisfy.
                setStatusFilter("all");
                setBlockFilter("all");
                setSubtypeFilter("all");
              }}
              total={entries.length}
            />
          )}

        {/* Body */}
        <div style={{ flex: 1, overflowY: "auto", padding: "16px 24px 24px" }}>
          {/* Loading state */}
          {loading && (
            <div
              style={{
                padding: 48,
                textAlign: "center",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 16,
              }}
            >
              <span
                style={{
                  width: 22,
                  height: 22,
                  borderRadius: "50%",
                  border: "2px solid var(--vf-panel-stroke)",
                  borderTopColor: "var(--vf-text-dim)",
                  animation: "spin 0.8s linear infinite",
                  display: "block",
                }}
              />
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 13,
                  color: "var(--vf-text-muted)",
                  letterSpacing: "0.08em",
                }}
              >
                {t.history.loading}
              </span>
            </div>
          )}

          {/* Error state */}
          {!loading && error !== null && (
            <div
              style={{
                padding: "14px 18px",
                background: "oklch(0.704 0.191 22.216 / 0.10)",
                border: "1px solid oklch(0.704 0.191 22.216 / 0.4)",
                borderRadius: 12,
                fontFamily: "var(--font-mono)",
                fontSize: 13,
                color: "oklch(calc(0.85 - var(--lt-flip, 0) * 0.4) 0.14 22)",
                lineHeight: 1.55,
              }}
            >
              <div
                style={{
                  fontSize: 11,
                  letterSpacing: "0.16em",
                  textTransform: "uppercase",
                  color: "oklch(0.7 0.18 22)",
                  marginBottom: 4,
                }}
              >
                {t.history.errorTitle}
              </div>
              {error || t.history.loadFailed}
            </div>
          )}

          {/* Empty state */}
          {!loading && error === null && runs.length === 0 && (
            <div
              style={{
                padding: 48,
                textAlign: "center",
              }}
            >
              <div
                style={{
                  fontSize: 40,
                  color: "var(--vf-text-muted)",
                  marginBottom: 16,
                }}
              >
                ◇
              </div>
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 14,
                  color: "var(--vf-text-dim)",
                  marginBottom: 8,
                }}
              >
                {t.history.emptyTitle}
              </div>
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 13,
                  color: "var(--vf-text-muted)",
                }}
              >
                {t.history.emptyHint}
              </div>
              {onFirstTraining && (
                <div style={{ marginTop: 20 }}>
                  <ActionButton onClick={onFirstTraining}>
                    {t.history.emptyGuide}
                  </ActionButton>
                </div>
              )}
            </div>
          )}

          {/* Compare panel takes over when 2+ runs selected and comparison was confirmed. */}
          {compareActiveIds && !selectedRunId && (
            <CompareRunsPanel
              runIds={compareActiveIds}
              onBack={() => {
                setCompareActiveIds(null);
                setSelectMode(false);
                setSelection([]);
              }}
            />
          )}

          {/* Detail panel takes over when a run is selected. */}
          {selectedRunId && !compareActiveIds && (
            <RunDetailPanel
              // A page per run: what one started (a test, an export) and is
              // still to answer must not land on the page of the next.
              key={selectedRunId}
              runId={selectedRunId}
              onBack={() => {
                setSelectedRunId(backTo);
                setBackTo(null);
              }}
              onOpenRun={(id) => {
                // Remember where this was opened from, so Back returns to the
                // group (or to the seed) rather than dropping to the list.
                setBackTo(selectedRunId);
                setSelectedRunId(id);
              }}
              knownRunIds={knownRunIds}
              rerun={rerun}
            />
          )}

          {/* Selection-mode tip — states what each count unlocks, because the
              two actions have different thresholds (delete 1+, compare 2+). */}
          {!selectedRunId && !compareActiveIds && selectMode && (
            <div
              style={{
                padding: "10px 14px",
                marginBottom: 12,
                background: "oklch(0.78 0.18 150 / 0.08)",
                border: "1px dashed oklch(0.78 0.18 150 / 0.5)",
                borderRadius: 10,
                fontFamily: "var(--font-mono)",
                fontSize: 13,
                color: "oklch(calc(0.88 - var(--lt-flip, 0) * 0.46) 0.16 150)",
              }}
            >
              {selection.length === 0
                ? t.history.selectModeTip
                : t.history.selectedTip(selection.length)}
            </div>
          )}

          {/* Search + task filter row (only when there's a list to filter) */}
          {!selectedRunId && !compareActiveIds && !loading && error === null && runs.length > 0 && view === "list" && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                marginBottom: 12,
                flexWrap: "wrap",
              }}
            >
              <div style={{ position: "relative", flex: 1, minWidth: 200 }}>
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder={t.history.searchPlaceholder}
                  style={{
                    width: "100%",
                    padding: "9px 36px 9px 12px",
                    background: "rgb(var(--lt-shade, 0 0 0) / 0.35)",
                    border: "1px solid var(--vf-panel-stroke)",
                    borderRadius: 10,
                    color: "var(--vf-text)",
                    fontFamily: "var(--font-mono)",
                    fontSize: 13,
                  }}
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => setQuery("")}
                    title={t.history.clearSearch}
                    style={{
                      position: "absolute",
                      right: 6,
                      top: "50%",
                      transform: "translateY(-50%)",
                      width: 24,
                      height: 24,
                      borderRadius: "50%",
                      background: "rgb(var(--lt-ink, 255 255 255) / 0.06)",
                      border: "1px solid var(--vf-panel-stroke)",
                      color: "var(--vf-text-dim)",
                      fontSize: 13,
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    ×
                  </button>
                )}
              </div>
              {activeFilterCount > 0 && (
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: 13,
                    color: "var(--vf-text-muted)",
                    letterSpacing: "0.08em",
                  }}
                >
                  {filteredEntries.length} / {entries.length}
                </span>
              )}
            </div>
          )}

          {/* Refinements *inside* the active tab. Each dimension is its own
              wrapping row, so a long option list grows downward instead of
              running off the edge, and only dimensions that actually vary in
              this tab are shown — a single-valued filter filters nothing. */}
          {!selectedRunId && !compareActiveIds && !loading && error === null && runs.length > 0 && view === "list" && (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 10,
                marginBottom: 14,
              }}
            >
              {availableSubtypes.length > 1 && (
                <FilterChips
                  label={t.history.filterType}
                  value={subtypeFilter}
                  options={availableSubtypes.map((s) => ({
                    value: s,
                    label: s.startsWith("custom:") ? s.slice(7) : s,
                  }))}
                  onChange={setSubtypeFilter}
                />
              )}
              {availableBlocks.length > 1 && (
                <FilterChips
                  label={t.history.filterBlock}
                  value={blockFilter}
                  options={availableBlocks.map((b) => ({ value: b, label: b }))}
                  onChange={setBlockFilter}
                />
              )}
              {availableStatuses.length > 1 && (
                <FilterChips
                  label={t.history.filterStatus}
                  value={statusFilter}
                  options={availableStatuses.map((s) => ({ value: s, label: s }))}
                  onChange={setStatusFilter}
                />
              )}
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <FilterLabel>{t.history.sortLabel}</FilterLabel>
                <MenuSelect
                  value={sortBy}
                  onChange={(v) => setSortBy(v as SortKey)}
                  options={SORT_KEYS.map((k) => ({
                    value: k,
                    label: t.history.sort[k],
                  }))}
                  minWidth={150}
                />
              </div>
            </div>
          )}

          {/* The same runs as a ranking per task and dataset. The task tabs above still
              scope it; the filters and the sort of the list do not apply. */}
          {!selectedRunId && !compareActiveIds && !loading && error === null && runs.length > 0 && view === "ranking" && (
            <LeaderboardView
              entries={entries}
              taskFilter={taskFilter}
              ticks={rankTicks}
              onToggleTick={(runId) =>
                setRankTicks((prev) =>
                  prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId],
                )
              }
              onCompare={setCompareActiveIds}
              onOpenRun={(runId) => {
                setBackTo(null);
                setSelectedRunId(runId);
              }}
              metricPicks={rankMetrics}
              onPickMetric={(boardId, metric) =>
                setRankMetrics((prev) => ({ ...prev, [boardId]: metric }))
              }
            />
          )}

          {/* Run list */}
          {!selectedRunId && !compareActiveIds && !loading && error === null && runs.length > 0 && view === "list" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {filteredEntries.length === 0 ? (
                <div
                  style={{
                    padding: 24,
                    fontFamily: "var(--font-mono)",
                    fontSize: 13,
                    color: "var(--vf-text-muted)",
                    textAlign: "center",
                    border: "1px dashed var(--vf-panel-stroke)",
                    borderRadius: 10,
                  }}
                >
                  {t.history.noMatch}
                </div>
              ) : (
                filteredEntries.map((entry) => (
                  <GroupedRun
                    key={entry.run.run_id}
                    entry={entry}
                    expandAll={query.trim() !== ""}
                    renderCard={(run) => (
                      <RunCard
                        run={run}
                        onClick={() => {
                          setBackTo(null);
                          setSelectedRunId(run.run_id);
                        }}
                        selectable={selectMode}
                        selected={selection.includes(run.run_id)}
                        onToggleSelect={() => toggleSelect(run.run_id)}
                        onDelete={() => {
                          setDeleteError(null);
                          setPendingDeletes([run]);
                        }}
                        deleting={deletingIds.includes(run.run_id)}
                      />
                    )}
                  />
                ))
              )}
            </div>
          )}
        </div>
      </div>

      {/* Delete confirmation modal — a layer above the history sheet. It sits
          inside the overlay's backdrop, whose onClick closes the history, so
          every click in here must stop propagating: without it, confirming or
          cancelling a delete also closed the whole history. */}
      {pendingDeletes && pendingDeletes.length > 0 && (
        <div
          onClick={(e) => {
            e.stopPropagation();
            if (e.target === e.currentTarget && deletingIds.length === 0) {
              setPendingDeletes(null);
              setDeleteError(null);
            }
          }}
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 200,
            background: "rgb(var(--lt-surface, 2 3 5) / 0.78)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 24,
          }}
        >
          <div
            style={{
              width: "min(440px, 100%)",
              background: "rgb(var(--lt-surface, 12 14 18) / 0.98)",
              border: "1px solid var(--vf-panel-stroke)",
              borderRadius: 16,
              padding: 22,
              display: "flex",
              flexDirection: "column",
              gap: 14,
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                letterSpacing: "0.20em",
                textTransform: "uppercase",
                color: "oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.16 22)",
              }}
            >
              {t.history.confirm.title(pendingDeletes.length)}
            </div>
            {/* Every run is named, however many: "excluir 12 runs" without the
                list is a destructive action taken on trust. Scrolls past ~6. */}
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 4,
                maxHeight: 168,
                overflowY: "auto",
              }}
            >
              {pendingDeletes.map((r) => (
                <div
                  key={r.run_id}
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: 13,
                    color: "var(--vf-text)",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {r.experiment_name}
                  <span style={{ color: "var(--vf-text-muted)", marginLeft: 6 }}>
                    · {r.model_arch}
                  </span>
                </div>
              ))}
            </div>
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 13,
                color: "var(--vf-text-dim)",
                lineHeight: 1.6,
              }}
            >
              {t.history.confirm.body(pendingDeletes.length)}
            </div>
            {/* A group's folder holds only its summary; its seeds are runs of their own. */}
            {pendingDeletes.some(isGroupRun) && (
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 13,
                  color: "oklch(calc(0.86 - var(--lt-flip, 0) * 0.42) 0.12 85)",
                  lineHeight: 1.6,
                }}
              >
                {t.runGroup.deleteNote}
              </div>
            )}
            {deleteError && (
              <div
                style={{
                  padding: "8px 12px",
                  background: "oklch(0.704 0.191 22.216 / 0.10)",
                  border: "1px solid oklch(0.704 0.191 22.216 / 0.4)",
                  borderRadius: 8,
                  fontFamily: "var(--font-mono)",
                  fontSize: 13,
                  color: "oklch(calc(0.85 - var(--lt-flip, 0) * 0.4) 0.14 22)",
                }}
              >
                {deleteError}
              </div>
            )}
            <div style={{ display: "flex", gap: 10, justifyContent: "flex-end", marginTop: 4 }}>
              <button
                type="button"
                onClick={() => {
                  setPendingDeletes(null);
                  setDeleteError(null);
                }}
                disabled={busyDeleting}
                style={{
                  padding: "9px 16px",
                  background: "transparent",
                  border: "1px solid var(--vf-panel-stroke)",
                  borderRadius: 10,
                  color: "var(--vf-text-dim)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  cursor: busyDeleting ? "not-allowed" : "pointer",
                  opacity: busyDeleting ? 0.5 : 1,
                }}
              >
                {deleteError ? t.common.close : t.common.cancel}
              </button>
              <button
                type="button"
                onClick={() => void confirmDelete()}
                disabled={busyDeleting}
                style={{
                  padding: "9px 16px",
                  background: "oklch(0.704 0.191 22.216 / 0.20)",
                  border: "1px solid oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.16 22)",
                  borderRadius: 10,
                  color: "oklch(calc(0.95 - var(--lt-flip, 0) * 0.6) 0.10 22)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  fontWeight: 600,
                  cursor: busyDeleting ? "wait" : "pointer",
                  opacity: busyDeleting ? 0.7 : 1,
                }}
              >
                {busyDeleting
                  ? t.history.confirm.deleting
                  : t.history.confirm.submit(pendingDeletes.length)}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
