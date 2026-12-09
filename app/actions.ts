"use server";

import { analyzeRegion } from "@/lib/analyze";
import { parseEngine } from "@/lib/engine";
import { openSource } from "@/lib/imageio";
import { DEFAULT_LOCALE, hasLocale, type Locale } from "@/lib/i18n/locales";
import { getUi, ui } from "@/lib/i18n/ui";
import { analyzeRegionPython, PythonBackendError } from "@/lib/python/client";
import { DEFAULT_OPTIONS, type AnalyzeOptions, type PlanResult, type Region } from "@/lib/types";

const MAX_MB = 50;
const MAX_BYTES = MAX_MB * 1024 * 1024;

/** Language from the `locale` form field; an invalid value → the default language. */
function localeOf(formData: FormData): Locale {
  const raw = formData.get("locale");
  return typeof raw === "string" && hasLocale(raw) ? raw : DEFAULT_LOCALE;
}

export interface PreviewResponse {
  ok: boolean;
  error?: string;
  /** data URL (png) */
  image?: string;
  kind?: "pdf" | "image";
  pageMm?: { w: number; h: number } | null;
}

export async function previewAction(formData: FormData): Promise<PreviewResponse> {
  const locale = localeOf(formData);
  try {
    const file = formData.get("file");
    if (!(file instanceof File) || file.size === 0) return { ok: false, error: ui(locale, "errNoFile") };
    if (file.size > MAX_BYTES) return { ok: false, error: ui(locale, "errTooBig", { mb: MAX_MB }) };
    const src = await openSource(Buffer.from(await file.arrayBuffer()), file.name);
    const png = await src.preview(1800);
    return { ok: true, image: `data:image/png;base64,${png.toString("base64")}`, kind: src.kind, pageMm: src.pageMm };
  } catch (e) {
    return { ok: false, error: ui(locale, "errOpen", { msg: (e as Error).message }) };
  }
}

export interface AnalyzeResponse {
  ok: boolean;
  error?: string;
  fileName?: string;
  plans?: PlanResult[];
  seconds?: number;
}

export async function analyzeAction(formData: FormData): Promise<AnalyzeResponse> {
  const t0 = Date.now();
  const locale = localeOf(formData);
  try {
    const file = formData.get("file");
    if (!(file instanceof File) || file.size === 0) return { ok: false, error: ui(locale, "errNoFile") };
    if (file.size > MAX_BYTES) return { ok: false, error: ui(locale, "errTooBig", { mb: MAX_MB }) };

    const num = (k: string, d: number, min: number, max: number) => {
      const v = Number(formData.get(k));
      return Number.isFinite(v) && v >= min && v <= max && formData.get(k) !== "" ? v : d;
    };
    const opts: AnalyzeOptions = {
      ...DEFAULT_OPTIONS,
      locale,
      paperScale: num("paperScale", 100, 10, 5000),
      maxOpeningM: num("maxOpeningM", DEFAULT_OPTIONS.maxOpeningM, 0.6, 3),
      dpi: formData.get("dpi") ? num("dpi", 0, 30, 1200) || undefined : undefined,
      ocr: formData.get("ocr") !== "off",
      commonKeywords: String(formData.get("commonKeywords") ?? "")
        .split(/[,;\n]/)
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean)
        .slice(0, 20),
    };

    let regions: Region[] = [];
    try {
      const raw = JSON.parse(String(formData.get("regions") ?? "[]"));
      if (Array.isArray(raw))
        regions = raw
          .map((r) => ({ x: +r.x, y: +r.y, w: +r.w, h: +r.h }))
          .filter((r) => [r.x, r.y, r.w, r.h].every(Number.isFinite) && r.w > 0.01 && r.h > 0.01)
          .map((r) => ({
            x: Math.min(Math.max(r.x, 0), 0.99),
            y: Math.min(Math.max(r.y, 0), 0.99),
            w: Math.min(r.w, 1),
            h: Math.min(r.h, 1),
          }))
          .slice(0, 8);
    } catch {
      /* ignored: the whole sheet is analysed */
    }

    const list: (Region | null)[] = regions.length ? regions : [null];
    const prefix = (i: number) => (list.length > 1 ? `P${i + 1}-` : "");
    const plans: PlanResult[] = [];
    if (parseEngine(formData.get("engine")) === "python") {
      const scaleText = getUi(locale).scalePython;
      for (let i = 0; i < list.length; i++) {
        plans.push(await analyzeRegionPython(file, file.name, list[i], i + 1, opts, prefix(i), scaleText));
      }
    } else {
      const src = await openSource(Buffer.from(await file.arrayBuffer()), file.name);
      for (let i = 0; i < list.length; i++) {
        plans.push({ ...(await analyzeRegion(src, list[i], i + 1, opts, prefix(i))), engine: "ts" });
      }
    }
    return { ok: true, fileName: file.name, plans, seconds: (Date.now() - t0) / 1000 };
  } catch (e) {
    return { ok: false, error: analyzeError(locale, e) };
  }
}

/** Localised message for a failed analysis; Python backend failures get their own hints. */
function analyzeError(locale: Locale, e: unknown): string {
  const msg = e instanceof Error ? e.message : String(e);
  if (!(e instanceof PythonBackendError)) return ui(locale, "errAnalyze", { msg });
  if (e.kind === "down") return ui(locale, "errPythonDown", { msg: e.detail });
  if (e.kind === "busy") return ui(locale, "errPythonBusy");
  return ui(locale, "errPythonFailed", { msg: e.detail });
}
