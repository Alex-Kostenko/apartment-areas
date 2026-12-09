import type { Engine } from "./engine";
import type { Locale } from "./i18n/locales";

export interface Region {
  /** Normalised 0..1 coordinates relative to the whole page. */
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ScaleInfo {
  pxPerMeter: number;
  source: "pdf-paper" | "image-dpi" | "manual" | "printed-areas";
  description: string;
}

export interface RoomInfo {
  id: number;
  areaM2: number;
  labels: string[];
  printedAreaM2?: number;
  kind: "apartment" | "common" | "outdoor" | "unlabeled";
}

export interface ApartmentResult {
  id: string;
  color: [number, number, number];
  areaM2: number;
  rooms: RoomInfo[];
  /** Room count when the backend does not return the room list (Python LSD). */
  roomCount?: number;
  unassignedAreaM2?: number;
  /** Label position on the image (px in the result's coordinate system). */
  labelX: number;
  labelY: number;
  confidence: "high" | "medium" | "low";
  notes: string[];
}

export interface PlanResult {
  regionIndex: number;
  width: number;
  height: number;
  scale: ScaleInfo;
  apartments: ApartmentResult[];
  excluded: { label: string; areaM2: number; reason: string }[];
  warnings: string[];
  /** Cross-check: median of (geometric area / printed area) over rooms whose label could be read. */
  printedAreaCheck?: { rooms: number; medianRatio: number; consistentRooms: number };
  /** Area calibration from printed room areas (see lib/calibrate.ts). */
  areaCalibration?: { factor: number; used: number; total: number; applied: boolean };
  /** PNG (base64) of the coloured plan. */
  coloredPng: string;
  /** Which analyzer produced the result. */
  engine?: Engine;
}

export interface AnalyzeOptions {
  /** Drawing scale denominator (1:100 → 100). */
  paperScale: number;
  /** DPI for raster images (not needed for PDF). */
  dpi?: number;
  /** Manual px/m in the source image's coordinate system (overrides everything). */
  manualPxPerMeter?: number;
  /** Max opening width (door/arch) that gets closed, m. */
  maxOpeningM: number;
  /** Min room area, m². */
  minRoomM2: number;
  /** Extra keywords for common/outdoor spaces (lower case). */
  commonKeywords: string[];
  ocr: boolean;
  /** Language of analyzer messages (warnings, notes, exclusion reasons). */
  locale: Locale;
  /** Adjust the area scale to room areas printed on the plan. */
  calibrate: boolean;
  /** Find and separately analyse blocks rotated relative to the sheet axes (diagonal wings). */
  detectRotated: boolean;
  /** Detect stairs by their steps and leave the stairwell with its landing unpainted. */
  detectStairs: boolean;
}

export const DEFAULT_OPTIONS: AnalyzeOptions = {
  paperScale: 100,
  maxOpeningM: 1.3,
  minRoomM2: 0.5,
  commonKeywords: [],
  ocr: true,
  locale: "uk",
  calibrate: true,
  detectRotated: true,
  detectStairs: true,
};
