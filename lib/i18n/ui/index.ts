import { fmt, type Locale } from "../locales";
import { en } from "./en";
import { he } from "./he";
import { uk, type UiKey, type UiText } from "./uk";

const CATALOGS: Record<Locale, UiText> = { en, he, uk };

export type { UiKey, UiText };

/** UI texts in the requested language (a plain serialisable object, safe to pass to client components). */
export function getUi(locale: Locale): UiText {
  return CATALOGS[locale];
}

/** A single text with {parameter} substitution. */
export function ui(locale: Locale, key: UiKey, params?: Record<string, string | number>): string {
  return fmt(CATALOGS[locale][key], params);
}
