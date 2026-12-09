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
  dpi: string;
  engine: Engine;
}

export const DEFAULT_PARAMS: Params = { dpi: "", engine: "python" };
