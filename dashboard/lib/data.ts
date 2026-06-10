// Typed loader for the static results contract.
//
// Reads `public/results.json` from disk at build/server time, validates it
// against the committed JSON Schema (fail-loud on mismatch), and returns a typed
// `Results`. Partiality is detected from the separate `results.partial.json`
// marker, never from a field inside results.json (the contract is
// additionalProperties:false). Both files are absent in a clean static deploy
// until `report.py` produces them, so the loader returns null gracefully and
// pages fall back to an empty state.

import fs from "node:fs/promises";
import path from "node:path";
import Ajv, { type ValidateFunction } from "ajv";
import schema from "@/schema/results.schema.json";
import type { PartialMeta, Results } from "./results.types";

const PUBLIC_DIR = path.join(process.cwd(), "public");

const ajv = new Ajv({ allowUnionTypes: true, strict: false });
const validateResults: ValidateFunction<Results> = ajv.compile<Results>(
  schema as object,
);

function isENOENT(e: unknown): boolean {
  return typeof e === "object" && e !== null && (e as { code?: string }).code === "ENOENT";
}

export async function getResults(): Promise<Results | null> {
  let raw: string;
  try {
    raw = await fs.readFile(path.join(PUBLIC_DIR, "results.json"), "utf8");
  } catch (e) {
    if (isENOENT(e)) return null;
    throw e;
  }

  const data = JSON.parse(raw);
  if (!validateResults(data)) {
    throw new Error(
      "public/results.json failed contract validation: " +
        ajv.errorsText(validateResults.errors, { separator: "; " }),
    );
  }
  return data;
}

export async function getPartialMeta(): Promise<PartialMeta | null> {
  let raw: string;
  try {
    raw = await fs.readFile(path.join(PUBLIC_DIR, "results.partial.json"), "utf8");
  } catch (e) {
    if (isENOENT(e)) return null;
    throw e;
  }
  const meta = JSON.parse(raw) as PartialMeta;
  return meta && meta.partial ? meta : null;
}
