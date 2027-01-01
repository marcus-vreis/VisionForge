import type { JsonSchema } from "../types/schema";
import { resolveSchema } from "./schema-form";

/** Build default values from a JSON Schema recursively. */
export function buildDefaults(
  schema: JsonSchema,
  defs: Record<string, JsonSchema>,
): unknown {
  if (schema.$ref) {
    const refName = schema.$ref.split("/").pop()!;
    return buildDefaults(defs[refName], defs);
  }
  if (schema.default !== undefined) return schema.default;
  if (schema.anyOf) {
    const nonNull = schema.anyOf.find((s) => s.type !== "null");
    if (nonNull) return buildDefaults(nonNull, defs);
    return null;
  }
  if (schema.type === "object" && schema.properties) {
    const obj: Record<string, unknown> = {};
    for (const [key, prop] of Object.entries(schema.properties)) {
      obj[key] = buildDefaults(prop, defs);
    }
    return obj;
  }
  if (schema.enum) return schema.enum[0];
  if (schema.type === "string") return "";
  if (schema.type === "integer" || schema.type === "number") return 0;
  if (schema.type === "boolean") return false;
  if (schema.type === "array") return [];
  return null;
}

/**
 * The default of every field `data` leaves out, laid under what it holds: the
 * config the backend would train from the same file. A form given the bare file
 * draws an absent number as 0 and an absent switch as off.
 *
 * Only a default the schema states is written. A required field, and one whose
 * default the server computes, stay out for the server to name or to fill; so
 * does a block that could be one of several kinds.
 */
export function fillDefaults(
  data: Record<string, unknown>,
  schema: JsonSchema,
  defs: Record<string, JsonSchema> = {},
): Record<string, unknown> {
  const out = { ...data };
  const { properties = {}, required = [] } = resolveSchema(schema, defs);
  for (const [key, prop] of Object.entries(properties)) {
    const value = data[key];
    if (value === undefined && prop.default !== undefined) {
      out[key] = buildDefaults(prop, defs);
      continue;
    }
    const block = resolveSchema(prop, defs);
    const kinds = prop.anyOf?.filter((s) => s.type !== "null").length ?? 1;
    if (block.type !== "object" || !block.properties || kinds > 1) continue;
    if (isRecord(value)) {
      out[key] = fillDefaults(value, block, defs);
    } else if (value === undefined && (required.includes(key) || !block.required?.length)) {
      out[key] = fillDefaults({}, block, defs);
    }
  }
  return out;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
