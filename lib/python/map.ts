import type { Locale } from "../i18n/locales";
import type { ApartmentResult, PlanResult, Region } from "../types";

/** Options the LSD service understands (subset of AnalyzeOptions). */
export interface PythonOptions {
  locale: Locale;
  paperScale: number;
  dpi?: number;
  maxOpeningM: number;
  ocr: boolean;
}

const CONFIDENCE = new Set<ApartmentResult["confidence"]>(["high", "medium", "low"]);
const GREY: [number, number, number] = [128, 128, 128];
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Multipart body for `POST /analyze` of the LSD service (field names of lsd_plan/service.py). */
export function pythonForm(file: Blob, fileName: string, region: Region | null, opts: PythonOptions): FormData {
  const fd = new FormData();
  fd.set("file", file, fileName);
  fd.set("locale", opts.locale);
  fd.set("region", region ? [region.x, region.y, region.w, region.h].join(",") : "");
  fd.set("paper_scale", String(opts.paperScale));
  fd.set("dpi", opts.dpi ? String(opts.dpi) : "");
  fd.set("max_opening_m", String(opts.maxOpeningM));
  fd.set("ocr", opts.ocr ? "on" : "off");
  return fd;
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const finite = (v: unknown, fallback = 0): number => (typeof v === "number" && Number.isFinite(v) ? v : fallback);
const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((s): s is string => typeof s === "string") : []);

function color(v: unknown): [number, number, number] {
  if (!Array.isArray(v) || v.length !== 3 || !v.every((c) => typeof c === "number" && c >= 0 && c <= 255)) return GREY;
  return [v[0], v[1], v[2]];
}

function pngSize(base64: string): { width: number; height: number } {
  const head = Buffer.from(base64.slice(0, 64), "base64");
  if (head.length < 24 || !head.subarray(0, 8).equals(PNG_SIGNATURE)) throw new Error("LSD service returned no PNG image");
  return { width: head.readUInt32BE(16), height: head.readUInt32BE(20) };
}

function apartment(raw: unknown, prefix: string): ApartmentResult | null {
  if (!isRecord(raw) || typeof raw.id !== "string") return null;
  const confidence = raw.confidence as ApartmentResult["confidence"];
  return {
    id: prefix + raw.id,
    color: color(raw.color),
    areaM2: finite(raw.area_m2),
    rooms: Array.isArray(raw.room_areas) ? raw.room_areas.flatMap((room): ApartmentResult["rooms"] => {
      if (!isRecord(room) || !Number.isInteger(room.id) || typeof room.area_m2 !== "number" ||
          !Number.isFinite(room.area_m2) || room.area_m2 < 0) return [];
      return [{
        id: Number(room.id),
        areaM2: room.area_m2,
        labels: strings(room.labels),
        printedAreaM2: typeof room.printed_area_m2 === "number" && Number.isFinite(room.printed_area_m2)
          ? room.printed_area_m2 : undefined,
        kind: "apartment",
      }];
    }) : [],
    unassignedAreaM2: Math.max(0, finite(raw.unassigned_area_m2)),
    roomCount: Math.max(0, Math.round(finite(raw.rooms))),
    labelX: 0,
    labelY: 0,
    confidence: CONFIDENCE.has(confidence) ? confidence : "low",
    notes: strings(raw.notes),
  };
}

/** Validate the untrusted JSON of the LSD service and turn it into the site's PlanResult. */
export function toPlanResult(raw: unknown, regionIndex: number, prefix: string, scaleText: string): PlanResult {
  if (!isRecord(raw) || raw.ok !== true || typeof raw.colored_png !== "string" || !Array.isArray(raw.apartments)) {
    throw new Error("unexpected LSD service response");
  }
  const scale = isRecord(raw.scale) ? raw.scale : {};
  return {
    regionIndex,
    ...pngSize(raw.colored_png),
    scale: { pxPerMeter: finite(scale.px_per_m), source: "pdf-paper", description: scaleText },
    apartments: raw.apartments.map((a) => apartment(a, prefix)).filter((a): a is ApartmentResult => a !== null),
    excluded: [],
    warnings: strings(raw.warnings),
    coloredPng: raw.colored_png,
  };
}
