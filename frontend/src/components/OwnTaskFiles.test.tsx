import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";

import type { CustomSources } from "../api/client";
import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { LOCAL_SESSION, setSession, type Session } from "../lib/session";
import { DatasetsOverlay } from "./DatasetsOverlay";
import { problemOf } from "../lib/own-task-files";
import { OwnTaskFilesView } from "./OwnTaskFiles";

const lang = { lang: "pt" as const, t: pt, locale: "pt-BR", setLang: () => {} };
const noop = () => {};
const SERVER: Session = { ...LOCAL_SESSION, server_mode: true, user: "ana@lab.org", user_code: true };

const LISTING: CustomSources = {
  sources: ["meu_modelo", "outra"],
  tasks: [
    {
      key: "meu_modelo",
      label: "Meu modelo",
      accent: "#fff",
      description: "",
      custom: true,
      metrics: {},
      primary_metric: "acc",
      source: "meu_modelo.py",
    },
  ],
};

function view(fields: Partial<Parameters<typeof OwnTaskFilesView>[0]> = {}): string {
  return renderToStaticMarkup(
    <LanguageContext.Provider value={lang}>
      <OwnTaskFilesView
        load="ready"
        listing={LISTING}
        sending={false}
        asking={null}
        deleting={null}
        problem={null}
        notice={null}
        onPick={noop}
        onAsk={noop}
        onDelete={noop}
        {...fields}
      />
    </LanguageContext.Provider>,
  );
}

afterEach(() => setSession(LOCAL_SESSION));

describe("the person's own task files on a shared server (ADR-255)", () => {
  it("lists each file and the tasks registered, with a delete button per file", () => {
    const markup = view();
    expect(markup).toContain("meu_modelo.py");
    expect(markup).toContain("outra.py");
    expect(markup).toContain("Meu modelo");
    expect(markup).toContain('data-own-task="meu_modelo"');
    expect(markup).toContain(`aria-label="${pt.ownTaskFiles.deleteLabel("outra")}"`);
    expect(markup).toContain('accept=".py"');
    expect(markup).not.toContain(pt.ownTaskFiles.confirm("outra"));
  });

  it("shows each task under the file that registers it, and none under a file with no task", () => {
    const markup = view();
    const [, first = "", second = ""] = markup.split("<li data-own-task-file=");
    expect(first).toContain('data-own-task="meu_modelo"');
    expect(first).toContain(pt.ownTaskFiles.tasksOf("meu_modelo.py"));
    expect(second).not.toContain("data-own-task=");
    expect(second).not.toContain(pt.ownTaskFiles.tasksOf("outra.py"));
  });

  it("says the file is imported in isolation", () => {
    expect(view()).toContain(pt.ownTaskFiles.intro);
    expect(pt.ownTaskFiles.intro).toMatch(/isolado/);
  });

  it("asks before deleting, in the row of the file", () => {
    const markup = view({ asking: "outra" });
    expect(markup).toContain(pt.ownTaskFiles.confirm("outra"));
    expect(markup).not.toContain(pt.ownTaskFiles.confirm("meu_modelo"));
    expect(markup).toContain(pt.ownTaskFiles.confirmYes);
  });

  it("shows the busy state and locks the picker while the server inspects", () => {
    const markup = view({ sending: true });
    expect(markup).toContain(pt.ownTaskFiles.sending);
    expect(markup).toMatch(/<input[^>]*disabled/);
  });

  it("shows the server's detail verbatim in a block that keeps the line breaks", () => {
    const detail = 'a.py:\n  File "a.py", line 3\n    import <foo>\nImportError';
    const problem = problemOf(pt.ownTaskFiles, "a.py", { kind: "refused", status: 422, detail });
    const markup = view({ problem });
    expect(markup).toContain(pt.ownTaskFiles.rejected);
    expect(markup).toContain("data-problem-detail");
    expect(markup).toContain("white-space:pre-wrap");
    expect(markup).toContain("import &lt;foo&gt;");
    expect(markup).toContain("File &quot;a.py&quot;, line 3\n    import");
  });

  it("names the cause for a full folder, a busy server and anything else", () => {
    const of = (status: number) =>
      problemOf(pt.ownTaskFiles, "a.py", { kind: "refused", status, detail: "d" }).headline;
    expect(of(507)).toBe(pt.ownTaskFiles.quotaFull);
    expect(of(429)).toBe(pt.ownTaskFiles.busy);
    expect(of(500)).toBe(pt.ownTaskFiles.failed);
  });

  it("explains a refusal before sending without any server detail", () => {
    const problem = problemOf(pt.ownTaskFiles, "Minha-Tarefa.py", {
      kind: "invalid",
      problem: "name",
      name: "minha-tarefa",
    });
    expect(problem.headline).toContain("minha-tarefa");
    expect(problem.detail).toBeNull();
  });

  it("marks a hidden task and offers its tab back, and leaves a visible one alone", () => {
    const [task] = LISTING.tasks;
    const listing: CustomSources = {
      ...LISTING,
      tasks: [task, { ...task, key: "outra_t", label: "Outra", source: "outra.py", hidden: true }],
    };
    const markup = view({ listing, onRestore: noop });
    const [, first = "", second = ""] = markup.split("<li data-own-task-file=");
    expect(first).not.toContain(pt.ownTaskFiles.hiddenTag);
    expect(first).not.toContain(pt.ownTaskFiles.restore);
    expect(second).toContain('data-own-task="outra_t" data-hidden=""');
    expect(second).toContain(pt.ownTaskFiles.hiddenTag);
    expect(second).toContain(`aria-label="${pt.ownTaskFiles.restoreLabel("Outra")}"`);
  });

  it("shows the restore in progress and locks the other actions", () => {
    const [task] = LISTING.tasks;
    const listing: CustomSources = { ...LISTING, tasks: [{ ...task, hidden: true }] };
    const markup = view({ listing, onRestore: noop, restoring: task.key });
    expect(markup).toContain(pt.ownTaskFiles.restoring);
    expect(markup).toMatch(/<input[^>]*disabled/);
  });

  it("has the same words in English", () => {
    expect(Object.keys(en.ownTaskFiles).sort()).toEqual(Object.keys(pt.ownTaskFiles).sort());
    expect(en.datasetsOverlay.tabTasks).toBeTruthy();
  });
});

describe("where the screen is reached", () => {
  const sheet = () =>
    renderToStaticMarkup(
      <LanguageContext.Provider value={lang}>
        <DatasetsOverlay open onClose={noop} />
      </LanguageContext.Provider>,
    );

  it("is a tab of the datasets sheet on a server that takes own task files", () => {
    setSession(SERVER);
    expect(sheet()).toContain(pt.datasetsOverlay.tabTasks);
  });

  it("is absent on a local install and where the route is closed", () => {
    expect(sheet()).not.toContain(pt.datasetsOverlay.tabTasks);
    setSession({ ...SERVER, closed: ["PUT /api/custom-sources/{name}"] });
    expect(sheet()).not.toContain(pt.datasetsOverlay.tabTasks);
  });
});
