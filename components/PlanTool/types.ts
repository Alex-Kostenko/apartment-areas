import type { Engine } from "@/lib/engine";
import type { Locale } from "@/lib/i18n/locales";
import type { UiText } from "@/lib/i18n/ui";

/** Localised texts passed from the server page. */
export interface WithText {
  text: UiText;
}

export interface WithLocale extends WithText {
  locale: Locale;
}

export interface Params {
  paperScale: string;
  dpi: string;
  opening: string;
  keywords: string;
  ocr: boolean;
  engine: Engine;
}

export const DEFAULT_PARAMS: Params = { paperScale: "100", dpi: "", opening: "1.3", keywords: "", ocr: true, engine: "ts" };
