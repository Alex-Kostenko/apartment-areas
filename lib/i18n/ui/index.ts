import { fmt, type Locale } from "../locales";
import { en } from "./en";
import { he } from "./he";
import { uk, type UiKey, type UiText } from "./uk";

const CATALOGS: Record<Locale, UiText> = { en, he, uk };

export type { UiKey, UiText };

/** Тексти інтерфейсу потрібною мовою (простий серіалізований обʼєкт — можна передавати в клієнтські компоненти). */
export function getUi(locale: Locale): UiText {
  return CATALOGS[locale];
}

/** Один текст із підстановкою {параметрів}. */
export function ui(locale: Locale, key: UiKey, params?: Record<string, string | number>): string {
  return fmt(CATALOGS[locale][key], params);
}
