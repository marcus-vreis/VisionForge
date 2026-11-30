import { useState } from "react";
import { deleteCustomTask, hideCustomTask } from "../api/client";
import { useT } from "../i18n/useT";
import { ROUTE, routeOpen, useRouteOpen, useSession } from "../lib/session";

interface CustomTaskManageCardProps {
  taskKey: string;
  label: string;
  /** Called after the tab should stop existing, so the app can refetch tabs. */
  onRemoved: () => void;
  /** Start with the options shown (the tests render it without a click). */
  defaultOpen?: boolean;
}

const sectionLabel: React.CSSProperties = {
  fontFamily: "var(--font-mono)",
  fontSize: 10,
  letterSpacing: "0.22em",
  textTransform: "uppercase",
  color: "var(--vf-text-muted)",
};

/** Remove a custom task's tab — reversibly, or for good.
 *
 * Two actions on purpose, because "remove this task" means two different
 * things and only one is recoverable. Hiding answers "my tab bar is full" and
 * leaves the file alone. Deleting removes the Python file the researcher
 * wrote, so it asks them to type the key: a second click is not evidence of
 * intent, typing the name is.
 */
function CustomTaskManageCardInner({
  taskKey,
  label,
  onRemoved,
  defaultOpen = false,
}: CustomTaskManageCardProps) {
  const t = useT();
  const session = useSession();
  // On a server a person deletes the file in "Minhas tarefas", not by key here.
  const canDelete = routeOpen(session, ROUTE.customTaskDelete);
  const [open, setOpen] = useState(defaultOpen);
  const [confirming, setConfirming] = useState(false);
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const hide = async () => {
    setBusy(true);
    setError(null);
    try {
      await hideCustomTask(taskKey);
      onRemoved();
    } catch (e) {
      setError(e instanceof Error ? e.message : t.customTaskManage.hideFailed);
    } finally {
      setBusy(false);
    }
  };

  const remove = async () => {
    setBusy(true);
    setError(null);
    try {
      await deleteCustomTask(taskKey, typed);
      onRemoved();
    } catch (e) {
      setError(e instanceof Error ? e.message : t.customTaskManage.deleteFailed);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      style={{
        marginTop: 18,
        padding: 18,
        background: "rgb(var(--lt-ink, 255 255 255) / 0.02)",
        border: "1px solid var(--vf-panel-stroke)",
        borderRadius: 12,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
        }}
      >
        <div style={sectionLabel}>{t.customTaskManage.heading}</div>
        <button
          type="button"
          onClick={() => {
            setOpen((o) => !o);
            setConfirming(false);
            setTyped("");
            setError(null);
          }}
          style={{
            padding: "6px 12px",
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
          {open ? t.customTaskManage.close : t.customTaskManage.options}
        </button>
      </div>

      {open && (
        <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 12 }}>
          <div
            style={{
              display: "flex",
              gap: 10,
              flexWrap: "wrap",
              alignItems: "center",
            }}
          >
            <button
              type="button"
              onClick={() => void hide()}
              disabled={busy}
              title={
                session.server_mode
                  ? t.customTaskManage.hideTitleServer
                  : t.customTaskManage.hideTitle
              }
              style={{
                padding: "8px 14px",
                background: "rgb(var(--lt-ink, 255 255 255) / 0.04)",
                border: "1px solid var(--vf-panel-stroke)",
                borderRadius: 8,
                color: "var(--vf-text)",
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                letterSpacing: "0.10em",
                textTransform: "uppercase",
                cursor: busy ? "wait" : "pointer",
              }}
            >
              {t.customTaskManage.hide}
            </button>
            <span
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                color: "var(--vf-text-muted)",
              }}
            >
              {t.customTaskManage.hideNote}
            </span>
          </div>

          {canDelete && <div style={{ height: 1, background: "var(--vf-panel-stroke)" }} />}

          {canDelete && (!confirming ? (
            <div
              style={{
                display: "flex",
                gap: 10,
                flexWrap: "wrap",
                alignItems: "center",
              }}
            >
              <button
                type="button"
                onClick={() => setConfirming(true)}
                disabled={busy}
                style={{
                  padding: "8px 14px",
                  background: "oklch(0.704 0.191 22.216 / 0.12)",
                  border: "1px solid oklch(0.78 0.16 22 / 0.6)",
                  borderRadius: 8,
                  color: "oklch(calc(0.88 - var(--lt-flip, 0) * 0.46) 0.14 22)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  letterSpacing: "0.10em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                }}
              >
                {t.customTaskManage.delete}
              </button>
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  color: "var(--vf-text-muted)",
                }}
              >
                {t.customTaskManage.deleteNote}
              </span>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 11.5,
                  color: "var(--vf-text-dim)",
                  lineHeight: 1.6,
                }}
              >
                {t.customTaskManage.confirmBefore} <b>{label}</b>{" "}
                {t.customTaskManage.confirmAfter}{" "}
                <b style={{ color: "var(--vf-text)" }}>{taskKey}</b>
              </div>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <input
                  type="text"
                  value={typed}
                  onChange={(e) => setTyped(e.target.value)}
                  placeholder={taskKey}
                  aria-label={t.customTaskManage.confirmLabel}
                  autoComplete="off"
                  style={{
                    flex: 1,
                    minWidth: 200,
                    padding: "9px 12px",
                    background: "rgb(var(--lt-shade, 0 0 0) / 0.35)",
                    border: "1px solid var(--vf-panel-stroke)",
                    borderRadius: 8,
                    color: "var(--vf-text)",
                    fontFamily: "var(--font-mono)",
                    fontSize: 12,
                  }}
                />
                <button
                  type="button"
                  onClick={() => void remove()}
                  disabled={busy || typed !== taskKey}
                  title={
                    typed !== taskKey ? t.customTaskManage.typeKeyTitle : undefined
                  }
                  style={{
                    padding: "9px 16px",
                    background:
                      typed === taskKey
                        ? "oklch(0.704 0.191 22.216 / 0.24)"
                        : "rgb(var(--lt-ink, 255 255 255) / 0.03)",
                    border: `1px solid ${typed === taskKey ? "oklch(calc(0.78 - var(--lt-flip, 0) * 0.26) 0.16 22)" : "var(--vf-panel-stroke)"}`,
                    borderRadius: 8,
                    color:
                      typed === taskKey ? "oklch(calc(0.95 - var(--lt-flip, 0) * 0.6) 0.10 22)" : "var(--vf-text-muted)",
                    fontFamily: "var(--font-mono)",
                    fontSize: 11,
                    letterSpacing: "0.10em",
                    textTransform: "uppercase",
                    fontWeight: 600,
                    cursor: typed === taskKey && !busy ? "pointer" : "not-allowed",
                  }}
                >
                  {busy ? t.customTaskManage.deleting : t.customTaskManage.deleteForever}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setConfirming(false);
                    setTyped("");
                  }}
                  disabled={busy}
                  style={{
                    padding: "9px 16px",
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
                  {t.common.cancel}
                </button>
              </div>
            </div>
          ))}

          {error && (
            <div
              style={{
                padding: "8px 12px",
                background: "oklch(0.704 0.191 22.216 / 0.10)",
                border: "1px solid oklch(0.704 0.191 22.216 / 0.4)",
                borderRadius: 8,
                fontFamily: "var(--font-mono)",
                fontSize: 11,
                color: "oklch(calc(0.85 - var(--lt-flip, 0) * 0.4) 0.14 22)",
              }}
            >
              {error}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/** Absent on a shared server: a custom task is code, and it is the operator's (ADR-216). */
export function CustomTaskManageCard(props: Parameters<typeof CustomTaskManageCardInner>[0]) {
  return useRouteOpen(ROUTE.customTaskManage) ? <CustomTaskManageCardInner {...props} /> : null;
}
