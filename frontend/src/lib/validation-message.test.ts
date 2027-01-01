import { describe, expect, it } from "vitest";

import { validationSummary } from "./validation-message";

describe("validationSummary", () => {
  it("joins the reasons, each once, with no field needed", () => {
    expect(validationSummary([
      { msg: "Value error, escolha um modelo." }, { msg: "falta o dataset" }, { msg: "falta o dataset" },
    ])).toBe("escolha um modelo; falta o dataset");
  });

  it("skips what is not a reason instead of falling over it", () => {
    expect(validationSummary([null, "texto", {}, { msg: 3 }, { msg: " " }, { msg: "falta o dataset" }]))
      .toBe("falta o dataset");
    expect(validationSummary([null])).toBe("");
  });
});
