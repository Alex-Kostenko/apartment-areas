import type { Engine } from "./engine";
import type { Locale } from "./i18n/locales";

export interface Region {
  /** Нормалізовані координати 0..1 відносно всієї сторінки. */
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
  /** Кількість приміщень, коли бекенд не віддає їх список (Python LSD). */
  roomCount?: number;
  unassignedAreaM2?: number;
  /** Позиція підпису на зображенні (px у системі координат результату). */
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
  /** Крос-перевірка: медіана (геометрична площа / надрукована площа) за кімнатами, де вдалося прочитати підпис. */
  printedAreaCheck?: { rooms: number; medianRatio: number; consistentRooms: number };
  /** Калібрування площ за надрукованими площами кімнат (див. lib/calibrate.ts). */
  areaCalibration?: { factor: number; used: number; total: number; applied: boolean };
  /** PNG (base64) кольорового плану. */
  coloredPng: string;
  /** Яким аналізатором отримано результат. */
  engine?: Engine;
}

export interface AnalyzeOptions {
  /** Знаменник масштабу креслення (1:100 → 100). */
  paperScale: number;
  /** DPI для растрових зображень (не потрібне для PDF). */
  dpi?: number;
  /** Ручне задання px/м у системі координат вихідного зображення (перекриває все). */
  manualPxPerMeter?: number;
  /** Макс. ширина прорізу (двері/арка), яку закриваємо, м. */
  maxOpeningM: number;
  /** Мін. площа кімнати, м². */
  minRoomM2: number;
  /** Додаткові ключові слова спільних/зовнішніх приміщень (нижній регістр). */
  commonKeywords: string[];
  ocr: boolean;
  /** Мова повідомлень аналізатора (попередження, примітки, причини виключення). */
  locale: Locale;
  /** Підганяти масштаб площ під надруковані на плані площі кімнат. */
  calibrate: boolean;
  /** Шукати й окремо аналізувати блоки, повернуті відносно осей аркуша (діагональні крила). */
  detectRotated: boolean;
  /** Розпізнавати сходи за сходинками й залишати сходову клітку з площадкою порожньою. */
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
