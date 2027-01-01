import { useEffect, useRef, useState, type CSSProperties } from "react";

import {
  ApiError,
  deleteCustomSource,
  fetchCustomSources,
  refreshSession,
  putCustomSource,
  unhideCustomTask,
  type CustomSources,
} from "../api/client";
import { useI18n } from "../i18n/useT";
import {
  sendTaskFile,
  taskFileLabel,
  tasksOf,
  problemOf,
  type Problem,
} from "../lib/own-task-files";
import { setSession } from "../lib/session";

type Load = "loading" | "ready" | "failed";

/** What the screen says about a send or a delete that did not go through. The
 *  server's `detail` is shown as it came: for a 422 it is the person's own
 *  import error, and rewording it would hide the line they need. */

const BUTTON: CSSProperties = {
  padding: "7px 14px",
  borderRadius: 8,
  border: "1px solid var(--vf-panel-stroke)",
  background: "transparent",
  color: "var(--vf-text)",
  fontFamily: "var(--font-mono)",
  fontSize: 11,
  letterSpacing: "0.10em",
  textTransform: "uppercase",
  cursor: "pointer",
};

interface OwnTaskFilesProps {
  /** Called after a file was kept or deleted, so the app reloads its task tabs. */
  onChanged: () => void;
}

/** The person's own task files on a shared server (ADR-255).
 *
 * A file is imported only in an isolated process on the server; the answer to a
 * send is the new list, and the app is told to reload its tabs so the task
 * appears (or goes) without a page reload.
 */
export function OwnTaskFiles({ onChanged }: OwnTaskFilesProps) {
  const { t } = useI18n();
  const words = t.ownTaskFiles;
  const [load, setLoad] = useState<Load>("loading");
  const [listing, setListing] = useState<CustomSources>({ sources: [], tasks: [] });
  const [sending, setSending] = useState(false);
  const [asking, setAsking] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [restoring, setRestoring] = useState<string | null>(null);
  const [problem, setProblem] = useState<Problem | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let alive = true;
    fetchCustomSources()
      .then((l) => {
        if (!alive) return;
        setListing(l);
        setLoad("ready");
      })
      .catch(() => {
        if (alive) setLoad("failed");
      });
    return () => {
      alive = false;
    };
  }, []);

  const changed = async (next: CustomSources) => {
    setListing(next);
    setLoad("ready");
    onChanged();
    try {
      // The file counts in the profile menu's disk figure.
      setSession(await refreshSession());
    } catch {
      // The list is right; the figure catches up on the next load.
    }
  };

  const pick = async (file: File) => {
    setProblem(null);
    setNotice(null);
    setSending(true);
    try {
      const outcome = await sendTaskFile(file, putCustomSource);
      if (outcome.kind === "sent") {
        setNotice(words.sent(outcome.name));
        await changed(outcome.listing);
      } else {
        setProblem(problemOf(words, file.name, outcome));
      }
    } finally {
      setSending(false);
    }
  };

  const remove = async (name: string) => {
    setDeleting(name);
    setProblem(null);
    setNotice(null);
    try {
      const next = await deleteCustomSource(name);
      setNotice(words.deleted(name));
      await changed(next);
    } catch (e) {
      setProblem({
        headline: words.deleteFailed,
        detail: e instanceof ApiError || e instanceof Error ? e.message : String(e),
      });
    } finally {
      setDeleting(null);
      setAsking(null);
    }
  };

  const restore = async (task: CustomSources["tasks"][number]) => {
    setRestoring(task.key);
    setProblem(null);
    setNotice(null);
    try {
      await unhideCustomTask(task.key);
      const next = await fetchCustomSources();
      setNotice(words.restored(task.label));
      await changed(next);
    } catch (e) {
      setProblem({
        headline: words.restoreFailed,
        detail: e instanceof ApiError || e instanceof Error ? e.message : String(e),
      });
    } finally {
      setRestoring(null);
    }
  };

  return (
    <OwnTaskFilesView
      load={load}
      listing={listing}
      sending={sending}
      asking={asking}
      deleting={deleting}
      restoring={restoring}
      problem={problem}
      notice={notice}
      inputRef={input}
      onPick={(file) => {
        void pick(file);
        // The same file can be sent again after an edit.
        if (input.current) input.current.value = "";
      }}
      onAsk={(name) => {
        setProblem(null);
        setNotice(null);
        setAsking(name);
      }}
      onDelete={(name) => void remove(name)}
      onRestore={(task) => void restore(task)}
    />
  );
}

interface OwnTaskFilesViewProps {
  load: Load;
  listing: CustomSources;
  sending: boolean;
  /** The file whose row is asking "delete for good?", if any. */
  asking: string | null;
  deleting: string | null;
  /** The task whose tab is being restored, if any. */
  restoring?: string | null;
  problem: Problem | null;
  notice: string | null;
  inputRef?: React.Ref<HTMLInputElement>;
  onPick: (file: File) => void;
  onAsk: (name: string | null) => void;
  onDelete: (name: string) => void;
  onRestore?: (task: CustomSources["tasks"][number]) => void;
}

type OwnTask = CustomSources["tasks"][number];

interface TaskLineProps {
  task: OwnTask;
  busy: boolean;
  restoring: boolean;
  onRestore?: (task: OwnTask) => void;
}

/** One task of a file; a hidden one says so and offers its tab back. */
function TaskLine({ task, busy, restoring, onRestore }: TaskLineProps) {
  const { t } = useI18n();
  const words = t.ownTaskFiles;
  return (
    <li
      data-own-task={task.key}
      data-hidden={task.hidden ? "" : undefined}
      style={{
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        gap: 10,
        overflowWrap: "anywhere",
      }}
    >
      <span style={{ color: task.hidden ? "var(--vf-text-dim)" : "var(--vf-text)" }}>
        {task.label}
      </span>
      <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--vf-text-dim)" }}>
        {task.key}
      </span>
      {task.hidden && (
        <>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--vf-text-muted)" }}>
            {words.hiddenTag}
          </span>
          {onRestore && (
            <button
              type="button"
              style={{ ...BUTTON, padding: "4px 10px" }}
              aria-label={words.restoreLabel(task.label)}
              disabled={busy}
              onClick={() => onRestore(task)}
            >
              {restoring ? words.restoring : words.restore}
            </button>
          )}
        </>
      )}
    </li>
  );
}

const LIST: CSSProperties = {
  listStyle: "none",
  margin: 0,
  padding: 0,
  display: "flex",
  flexDirection: "column",
  gap: 8,
};

const HEADING: CSSProperties = {
  fontFamily: "var(--font-mono)",
  fontSize: 10,
  letterSpacing: "0.22em",
  textTransform: "uppercase",
  color: "var(--vf-text-muted)",
};

/** What the sheet shows for a given state; the tests render it without a server. */
export function OwnTaskFilesView({
  load,
  listing,
  sending,
  asking,
  deleting,
  restoring = null,
  problem,
  notice,
  inputRef,
  onPick,
  onAsk,
  onDelete,
  onRestore,
}: OwnTaskFilesViewProps) {
  const { t } = useI18n();
  const words = t.ownTaskFiles;
  const idle = !sending && deleting === null && restoring === null;
  return (
    <section
      data-own-task-files
      aria-label={words.title}
      style={{ display: "flex", flexDirection: "column", gap: 14, fontSize: 14 }}
    >
      <p style={{ margin: 0, lineHeight: 1.55, color: "var(--vf-text-dim)" }}>{words.intro}</p>

      <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
        <input
          ref={inputRef}
          type="file"
          accept=".py"
          aria-label={words.sendLabel}
          disabled={!idle}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onPick(file);
          }}
          style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--vf-text)" }}
        />
        {sending && (
          <span role="status" data-sending style={{ color: "var(--vf-text-dim)" }}>
            {words.sending} {words.sendingNote}
          </span>
        )}
      </div>

      {notice && <div role="status">{notice}</div>}
      {problem && (
        <div role="alert" data-problem style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div>{problem.headline}</div>
          {problem.detail && (
            <pre
              data-problem-detail
              style={{
                margin: 0,
                padding: "10px 12px",
                border: "1px solid var(--vf-panel-stroke)",
                borderRadius: 8,
                fontFamily: "var(--font-mono)",
                fontSize: 12,
                whiteSpace: "pre-wrap",
                overflowWrap: "anywhere",
                maxHeight: 280,
                overflowY: "auto",
              }}
            >
              {problem.detail}
            </pre>
          )}
        </div>
      )}

      {load === "loading" && <div>{words.loading}</div>}
      {load === "failed" && <div role="alert">{words.loadFailed}</div>}
      {load === "ready" && listing.sources.length === 0 && (
        <div style={{ color: "var(--vf-text-dim)" }}>{words.empty}</div>
      )}
      {load === "ready" && listing.sources.length > 0 && (
        <>
          <div style={HEADING}>{words.filesHeading}</div>
          <ul style={LIST}>
            {listing.sources.map((name) => {
              const tasks = tasksOf(listing, name);
              return (
                <li
                  key={name}
                  data-own-task-file={name}
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                    padding: "10px 12px",
                    border: "1px solid var(--vf-panel-stroke)",
                    borderRadius: 10,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
                    <span
                      style={{
                        flex: "1 1 200px",
                        minWidth: 0,
                        fontFamily: "var(--font-mono)",
                        color: "var(--vf-text)",
                        overflowWrap: "anywhere",
                      }}
                    >
                      {taskFileLabel(name)}
                    </span>
                    {asking === name ? (
                      <div
                        style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 8 }}
                      >
                        <span>{words.confirm(name)}</span>
                        <button
                          type="button"
                          style={BUTTON}
                          disabled={!idle}
                          onClick={() => onDelete(name)}
                        >
                          {deleting === name ? words.deleting : words.confirmYes}
                        </button>
                        <button
                          type="button"
                          style={BUTTON}
                          disabled={!idle}
                          onClick={() => onAsk(null)}
                        >
                          {words.confirmNo}
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        style={BUTTON}
                        aria-label={words.deleteLabel(name)}
                        disabled={!idle}
                        onClick={() => onAsk(name)}
                      >
                        {words.delete}
                      </button>
                    )}
                  </div>
                  {tasks.length > 0 && (
                    <ul style={{ ...LIST, gap: 4 }} aria-label={words.tasksOf(taskFileLabel(name))}>
                      {tasks.map((task) => (
                        <TaskLine
                          key={task.key}
                          task={task}
                          busy={!idle}
                          restoring={restoring === task.key}
                          onRestore={onRestore}
                        />
                      ))}
                    </ul>
                  )}
                </li>
              );
            })}
          </ul>
        </>
      )}
    </section>
  );
}
