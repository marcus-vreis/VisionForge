import { lazy, useEffect, useRef, useState } from "react";
import { useT } from "../i18n/useT";
import { trapTarget } from "../lib/dataset-lab";
import { focusables } from "../lib/focusables";
import { ROUTE, routeOpen, useSession } from "../lib/session";
import { LazySurface } from "./ErrorBoundary";

// The sheet itself stays in the entry, so its tab survives closing it; what it
// holds is fetched the first time it opens (GUI-12).
const DatasetDownloadCard = lazy(() =>
  import("./DatasetDownloadCard").then((m) => ({ default: m.DatasetDownloadCard })),
);
const DatasetExplorer = lazy(() =>
  import("./DatasetExplorer").then((m) => ({ default: m.DatasetExplorer })),
);
const OwnDatasets = lazy(() =>
  import("./OwnDatasets").then((m) => ({ default: m.OwnDatasets })),
);

const OwnTaskFiles = lazy(() =>
  import("./OwnTaskFiles").then((m) => ({ default: m.OwnTaskFiles })),
);

type Tab = "get" | "explore" | "mine" | "tasks";

interface DatasetsOverlayProps {
  open: boolean;
  onClose: () => void;
  /** The person's own task files changed: the app reloads its task tabs. */
  onTasksChanged?: () => void;
}

/** Datasets as a surface of its own, reachable from the bottom bar.
 *
 * The download form used to render at the bottom of every task panel — five
 * copies of one global action, each pushing the panel it belonged to further
 * down. A dataset is not owned by a task: you fetch it once and then point
 * whichever panel you like at the folder. So it lives here, next to History,
 * and the panels are back to being only about their experiment.
 */
export function DatasetsOverlay({ open, onClose, onTasksChanged }: DatasetsOverlayProps) {
  const t = useT();
  const session = useSession();
  // A shared server may offer only one of the two (ADR-219): the tab of the
  // other is absent, and the sheet opens on what there is.
  // "Mine" exists only there: the person's own folder, which counts against
  // their disk quota (ADR-227).
  const tabs = (["get", "explore", "mine", "tasks"] as const).filter((id) =>
    id === "mine"
      ? session.server_mode && routeOpen(session, ROUTE.ownDatasets)
      : id === "tasks"
        ? // Own task files: only where the server runs them (ADR-255).
          session.server_mode && routeOpen(session, ROUTE.customSources)
        : routeOpen(session, id === "get" ? ROUTE.datasetDownload : ROUTE.datasetLab),
  );
  const [chosen, setTab] = useState<Tab>("get");
  const tab = tabs.includes(chosen) ? chosen : (tabs[0] ?? "get");
  const sheetRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  // Focus moves in on open and back to the opener on close.
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    return () => {
      if (opener && opener.isConnected) opener.focus();
    };
  }, [open]);

  // Escape closes and Tab wraps inside. On `window`, after `document`: the
  // Laboratory or a menu open on top listens there and takes the key first.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (e.key === "Escape") {
        e.preventDefault();
        onCloseRef.current();
        return;
      }
      const sheet = sheetRef.current;
      if (e.key !== "Tab" || !sheet) return;
      const active = document.activeElement;
      // A dialog above this one keeps its own focus.
      const dialog = active?.closest('[aria-modal="true"]');
      if (dialog && dialog !== sheet) return;
      const items = focusables(sheet);
      const index = active instanceof HTMLElement ? items.indexOf(active) : -1;
      const target = trapTarget(index, items.length, e.shiftKey);
      if (target !== null) {
        e.preventDefault();
        items[target].focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  if (!open) return null;

  return (
    <div
      onClick={onClose}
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
        ref={sheetRef}
        role="dialog"
        aria-modal="true"
        aria-label={t.datasetsOverlay.title}
        onClick={(e) => e.stopPropagation()}
        style={{
          // The explorer here only chooses a dataset; its lab opens full screen.
          width: "min(760px, 100%)",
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
                fontSize: 10,
                letterSpacing: "0.22em",
                color: "var(--vf-text-muted)",
                fontFamily: "var(--font-mono)",
                textTransform: "uppercase",
                marginBottom: 6,
              }}
            >
              {t.datasetsOverlay.kicker}
            </div>
            <div
              style={{
                fontSize: 22,
                fontWeight: 600,
                letterSpacing: "-0.01em",
                color: "var(--vf-text)",
              }}
            >
              {t.datasetsOverlay.title}
            </div>
            <div
              style={{
                marginTop: 6,
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                color: "var(--vf-text-dim)",
                lineHeight: 1.6,
              }}
            >
              {t.datasetsOverlay.description}
            </div>
          </div>
          <button
            ref={closeRef}
            type="button"
            aria-label={t.common.close}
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
              flexShrink: 0,
            }}
          >
            ×
          </button>
        </div>

        <div
          role="tablist"
          aria-label={t.datasetsOverlay.tabsLabel}
          style={{
            display: "flex",
            gap: 6,
            padding: "10px 24px 0",
            flexShrink: 0,
          }}
        >
          {tabs.map((id) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              style={{
                padding: "7px 14px",
                borderRadius: 8,
                border: `1px solid ${tab === id ? "var(--accent-vf)" : "var(--vf-panel-stroke)"}`,
                background: tab === id ? "var(--accent-soft)" : "transparent",
                color: tab === id ? "var(--vf-text)" : "var(--vf-text-dim)",
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                letterSpacing: "0.10em",
                textTransform: "uppercase",
                cursor: "pointer",
              }}
            >
              {id === "get"
                ? t.datasetsOverlay.tabGet
                : id === "explore"
                  ? t.datasetsOverlay.tabExplore
                  : id === "mine"
                    ? t.datasetsOverlay.tabMine
                    : t.datasetsOverlay.tabTasks}
            </button>
          ))}
        </div>

        <div style={{ flex: 1, overflowY: "auto", padding: "16px 24px 24px" }}>
          <LazySurface>
            {tab === "get" ? (
              <DatasetDownloadCard collapsible={false} />
            ) : tab === "explore" ? (
              <DatasetExplorer />
            ) : tab === "mine" ? (
              <OwnDatasets />
            ) : (
              <OwnTaskFiles onChanged={onTasksChanged ?? (() => {})} />
            )}
          </LazySurface>
        </div>
      </div>
    </div>
  );
}
