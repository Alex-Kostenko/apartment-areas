import { fmt, type Locale } from "../locales";
import { en } from "./en";
import { he } from "./he";
import { uk, type MsgKey, type Messages } from "./uk";

const CATALOGS: Record<Locale, Messages> = { en, he, uk };

export type { MsgKey };

/** Analyzer messages in the requested language. */
export function tr(locale: Locale, key: MsgKey, params?: Record<string, string | number>): string {
  return fmt(CATALOGS[locale][key], params);
}
