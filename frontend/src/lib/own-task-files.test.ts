import { describe, expect, it, vi } from "vitest";

import { ApiError, type CustomSources } from "../api/client";
import {
  MAX_TASK_FILE_BYTES,
  sendTaskFile,
  taskFileProblem,
  taskFileStem,
  tasksOf,
  type TaskFileLike,
} from "./own-task-files";

const TWIN = {
  key: "",
  label: "Gêmea",
  accent: "#fff",
  description: "",
  custom: true,
  metrics: {},
  primary_metric: "acc",
  source: "",
};

const LISTING: CustomSources = {
  sources: ["meu_modelo", "outra", "vazia"],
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
    { ...TWIN, key: "gemea", source: "outra.py" },
  ],
};

const file = (name: string, text = "x = 1\n", size = text.length): TaskFileLike => ({
  name,
  size,
  text: async () => text,
});

describe("checking a task file before it is sent", () => {
  it("names the file by its stem, lowercased", () => {
    expect(taskFileStem("Meu_Modelo.PY")).toBe("meu_modelo");
  });

  it("accepts the shapes the server accepts", () => {
    expect(taskFileProblem("a.py", 10)).toBeNull();
    expect(taskFileProblem(`a${"b".repeat(39)}.py`, 10)).toBeNull();
    expect(taskFileProblem("a.py", MAX_TASK_FILE_BYTES)).toBeNull();
  });

  it("refuses what the server would refuse", () => {
    expect(taskFileProblem("notas.txt", 10)).toBe("extension");
    expect(taskFileProblem("1tarefa.py", 10)).toBe("name");
    expect(taskFileProblem("minha-tarefa.py", 10)).toBe("name");
    expect(taskFileProblem(`a${"b".repeat(40)}.py`, 10)).toBe("name");
    expect(taskFileProblem("a.py", 0)).toBe("empty");
    expect(taskFileProblem("a.py", MAX_TASK_FILE_BYTES + 1)).toBe("size");
  });
});

describe("sending a task file", () => {
  it("sends nothing for a bad name or a file that is too large", async () => {
    const put = vi.fn();
    const bad = await sendTaskFile(file("Minha-Tarefa.py"), put);
    expect(bad).toMatchObject({ kind: "invalid", problem: "name" });
    const big = await sendTaskFile(file("grande.py", "x", MAX_TASK_FILE_BYTES + 1), put);
    expect(big).toMatchObject({ kind: "invalid", problem: "size" });
    expect(put).not.toHaveBeenCalled();
  });

  it("puts the file's text under its stem and returns the new listing", async () => {
    const put = vi.fn(async () => LISTING);
    const out = await sendTaskFile(file("Meu_Modelo.py", "print(1)\n"), put);
    expect(put).toHaveBeenCalledWith("meu_modelo", "print(1)\n");
    expect(out).toEqual({ kind: "sent", name: "meu_modelo", listing: LISTING });
  });

  it("keeps the server's detail as it came, line breaks included", async () => {
    const detail = 'Traceback (most recent call last):\n  File "a.py", line 3\nNameError: x';
    const out = await sendTaskFile(file("a.py"), async () => {
      throw new ApiError(422, detail);
    });
    expect(out).toEqual({ kind: "refused", status: 422, detail });
  });

  it("reports a failure that is not an answer from the server", async () => {
    const out = await sendTaskFile(file("a.py"), async () => {
      throw new Error("offline");
    });
    expect(out).toEqual({ kind: "failed", detail: "offline" });
  });
});

describe("tasksOf", () => {
  it("returns only the tasks the named file registers", () => {
    expect(tasksOf(LISTING, "meu_modelo").map((t) => t.key)).toEqual(["meu_modelo"]);
    expect(tasksOf(LISTING, "outra").map((t) => t.key)).toEqual(["gemea"]);
  });

  it("returns none for a file that registers nothing", () => {
    expect(tasksOf(LISTING, "vazia")).toEqual([]);
  });
});
