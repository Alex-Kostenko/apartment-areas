import { fmt } from "../i18n/locales";
import type { PlanResult, Region } from "../types";
import { pythonForm, toPlanResult, type PythonOptions } from "./map";

/** Server-only address of the LSD service (`npm run lsd`); never taken from the request. */
const DEFAULT_URL = "http://127.0.0.1:8765";
const TIMEOUT_MS = 280_000;

export type PythonFailure = "down" | "busy" | "failed";

/** Failure of the Python backend; `kind` picks the localised message, `detail` is the service's own text. */
export class PythonBackendError extends Error {
  constructor(
    readonly kind: PythonFailure,
    readonly detail: string,
  ) {
    super(`LSD service ${kind}: ${detail}`);
  }
}

function serviceUrl(): string {
  const raw = process.env.LSD_API_URL?.trim() || DEFAULT_URL;
  const url = new URL(raw);
  if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("LSD_API_URL must be http(s)");
  return url.origin + url.pathname.replace(/\/+$/, "");
}

async function post(form: FormData): Promise<unknown> {
  let res: Response;
  try {
    res = await fetch(`${serviceUrl()}/analyze`, { method: "POST", body: form, signal: AbortSignal.timeout(TIMEOUT_MS) });
  } catch (e) {
    throw new PythonBackendError("down", (e as Error).message);
  }
  const body: unknown = await res.json().catch(() => null);
  if (res.ok) return body;
  const detail = typeof (body as { detail?: unknown } | null)?.detail === "string" ? (body as { detail: string }).detail : `HTTP ${res.status}`;
  throw new PythonBackendError(res.status === 503 ? "busy" : "failed", detail);
}

/** Analyse one region with the Python LSD/Hough service and map the answer onto PlanResult. */
export async function analyzeRegionPython(
  file: Blob,
  fileName: string,
  region: Region | null,
  index: number,
  opts: PythonOptions,
  prefix: string,
  scaleTemplate: string,
): Promise<PlanResult> {
  const raw = await post(pythonForm(file, fileName, region, opts));
  const scale = (raw as { scale?: { px_per_m?: unknown; source?: unknown } } | null)?.scale;
  const scaleText = fmt(scaleTemplate, { px: Number(scale?.px_per_m ?? 0).toFixed(1), source: String(scale?.source ?? "?") });
  return { ...toPlanResult(raw, index, prefix, scaleText), engine: "python" };
}
