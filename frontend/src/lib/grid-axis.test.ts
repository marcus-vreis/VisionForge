import { describe, expect, it } from "vitest";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import type { JsonSchema } from "../types/schema";
import {
  canUseLrMultiplier,
  coerceGridValue,
  isGridableField,
  suggestNextGridValue,
  validateGridValue,
  withGridAxis,
  withLrMultiplier,
} from "./grid-axis";

const lrSchema: JsonSchema = { type: "number", exclusiveMinimum: 0 };
const intSchema: JsonSchema = { type: "integer", minimum: 1 };
const enumSchema: JsonSchema = { enum: ["adam", "sgd", "adamw"] };

describe("isGridableField", () => {
  it("accepts number and enum controls", () => {
    expect(isGridableField("learning_rate", "number")).toBe(true);
    expect(isGridableField("optimizer", "segmented")).toBe(true);
    expect(isGridableField("name", "select")).toBe(true);
  });

  it("rejects non-scalar controls", () => {
    expect(isGridableField("pretrained", "toggle")).toBe(false);
    expect(isGridableField("normalize_mean", "array-number")).toBe(false);
  });

  it("rejects excluded fields even when the control qualifies", () => {
    expect(isGridableField("num_classes", "number")).toBe(false);
    expect(isGridableField("seed", "number")).toBe(false);
    expect(isGridableField("task", "select")).toBe(false);
  });
});

describe("coerceGridValue", () => {
  it("parses numeric text to number", () => {
    expect(coerceGridValue("0.001", false)).toBe(0.001);
    expect(coerceGridValue(" 32 ", false)).toBe(32);
  });

  it("reads the decimal comma, like the number fields", () => {
    expect(coerceGridValue("0,5", false)).toBe(0.5);
    expect(coerceGridValue(" 0,0005 ", false)).toBe(0.0005);
  });

  it("keeps non-numeric text as string for inline validation", () => {
    expect(coerceGridValue("abc", false)).toBe("abc");
    // One field holds one value: a list is not read as a number.
    expect(coerceGridValue("0,5, 0,7", false)).toBe("0,5, 0,7");
  });

  it("never coerces enum values", () => {
    expect(coerceGridValue("adam", true)).toBe("adam");
  });
});

describe("validateGridValue", () => {
  it("flags learning_rate <= 0 (exclusiveMinimum)", () => {
    expect(validateGridValue(pt, "learning_rate", lrSchema, 0)).toMatch(/> 0/);
    expect(validateGridValue(pt, "learning_rate", lrSchema, 0.001)).toBeNull();
  });

  it("requires integers for integer fields", () => {
    expect(validateGridValue(pt, "epochs", intSchema, 2.5)).toMatch(/inteiro/);
    expect(validateGridValue(pt, "epochs", intSchema, 10)).toBeNull();
  });

  it("enforces minimum", () => {
    expect(validateGridValue(pt, "epochs", intSchema, 0)).toMatch(/≥ 1/);
  });

  it("enforces power-of-two for batch_size", () => {
    expect(validateGridValue(pt, "batch_size", intSchema, 24)).toMatch(/potência/);
    expect(validateGridValue(pt, "batch_size", intSchema, 32)).toBeNull();
  });

  it("restricts enums to declared options", () => {
    expect(validateGridValue(pt, "optimizer", enumSchema, "rmsprop")).toMatch(
      /fora das opções/,
    );
    expect(validateGridValue(pt, "optimizer", enumSchema, "adam")).toBeNull();
  });

  it("flags empty / NaN entries", () => {
    expect(validateGridValue(pt, "learning_rate", lrSchema, "")).toMatch(/inválido/);
  });

  it("says each problem in the language it is given", () => {
    expect(validateGridValue(en, "learning_rate", lrSchema, 0)).toBe("must be > 0");
    expect(validateGridValue(en, "epochs", intSchema, 2.5)).toBe("must be an integer");
    expect(validateGridValue(en, "epochs", intSchema, 0)).toBe("must be ≥ 1");
    expect(validateGridValue(en, "batch_size", intSchema, 24)).toBe("must be a power of 2");
    expect(validateGridValue(en, "optimizer", enumSchema, "rmsprop")).toBe(
      "not one of the options",
    );
    expect(validateGridValue(en, "learning_rate", lrSchema, "")).toBe("invalid value");
    expect(validateGridValue(pt, "learning_rate", lrSchema, 0)).toBe("precisa ser > 0");
  });
});

describe("suggestNextGridValue", () => {
  it("doubles batch_size to stay on powers of two", () => {
    expect(suggestNextGridValue(16, "batch_size", intSchema)).toBe(32);
  });

  it("halves a free float and increments an integer", () => {
    expect(suggestNextGridValue(0.001, "learning_rate", lrSchema)).toBe(0.0005);
    expect(suggestNextGridValue(10, "epochs", intSchema)).toBe(11);
  });

  it("picks a different enum option", () => {
    expect(suggestNextGridValue("adam", "optimizer", enumSchema)).toBe("sgd");
  });
});

describe("the learning-rate multiplier (ADR-158)", () => {
  const MODEL = "model.name";
  const RATE = "training.learning_rate";
  const on = {
    hyperparameters: { [MODEL]: ["vgg16", "resnet50"], [RATE]: [0.3, 1, 3] },
    lr_mode: "suggested_multiplier",
  };

  it("is offered only with models on the grid", () => {
    expect(canUseLrMultiplier({})).toBe(false);
    expect(canUseLrMultiplier({ [RATE]: [0.1] })).toBe(false);
    expect(canUseLrMultiplier({ [MODEL]: ["vgg16"] })).toBe(true);
  });

  it("replaces absolute rates with factors when turned on", () => {
    const grid = withLrMultiplier({ hyperparameters: { [MODEL]: ["vgg16"], [RATE]: [0.01] } }, true);
    expect(grid["lr_mode"]).toBe("suggested_multiplier");
    expect((grid["hyperparameters"] as Record<string, unknown[]>)[RATE]).toEqual([0.3, 1, 3]);
  });

  it("drops the factors when turned off, so none is read as a rate", () => {
    const grid = withLrMultiplier(on, false);
    expect(grid["lr_mode"]).toBe("absolute");
    expect(grid["hyperparameters"]).toEqual({ [MODEL]: ["vgg16", "resnet50"] });
  });

  it("ends when the model axis goes, taking the factors with it", () => {
    const grid = withGridAxis(on, MODEL, null);
    expect(grid["lr_mode"]).toBe("absolute");
    expect(grid["hyperparameters"]).toEqual({});
  });

  it("ends when the rate axis goes", () => {
    const grid = withGridAxis(on, RATE, null);
    expect(grid["lr_mode"]).toBe("absolute");
    expect(grid["hyperparameters"]).toEqual({ [MODEL]: ["vgg16", "resnet50"] });
  });

  it("survives a change to another axis", () => {
    const grid = withGridAxis(on, "training.batch_size", [8, 16]);
    expect(grid["lr_mode"]).toBe("suggested_multiplier");
    expect((grid["hyperparameters"] as Record<string, unknown[]>)[RATE]).toEqual([0.3, 1, 3]);
  });

  it("leaves an absolute grid alone when axes go", () => {
    const grid = withGridAxis(
      { hyperparameters: { [RATE]: [0.01, 0.1], [MODEL]: ["vgg16"] } },
      MODEL,
      null,
    );
    expect(grid["hyperparameters"]).toEqual({ [RATE]: [0.01, 0.1] });
    expect(grid["lr_mode"]).toBeUndefined();
  });
});
