export const LOCALES = ["en", "he", "uk"] as const;
export type Locale = (typeof LOCALES)[number];
export const DEFAULT_LOCALE: Locale = "en";

/** Назви мов для перемикача — рідною мовою. */
export const LOCALE_NAMES: Record<Locale, string> = { en: "English", he: "עברית", uk: "Українська" };

const RTL: ReadonlySet<Locale> = new Set(["he"]);

export function hasLocale(value: string | undefined | null): value is Locale {
  return !!value && (LOCALES as readonly string[]).includes(value);
}

export function dirOf(locale: Locale): "ltr" | "rtl" {
  return RTL.has(locale) ? "rtl" : "ltr";
}

/** Підставляє {name} у шаблон. Невідомі ключі лишаються як є. */
export function fmt(template: string, params: Record<string, string | number> = {}): string {
  return template.replace(/\{(\w+)\}/g, (m, k: string) => (k in params ? String(params[k]) : m));
}

/** Мова за заголовком Accept-Language (лише підтримувані мови). */
export function pickLocale(acceptLanguage: string | null | undefined): Locale {
  const tags = (acceptLanguage ?? "")
    .split(",")
    .map((part) => {
      const [tag, q] = part.trim().split(";q=");
      return { lang: tag.toLowerCase().split("-")[0], q: q ? Number(q) : 1 };
    })
    .filter((t) => t.lang)
    .sort((a, b) => b.q - a.q);
  for (const t of tags) {
    // iw — застаріла мітка івриту
    const lang = t.lang === "iw" ? "he" : t.lang;
    if (hasLocale(lang)) return lang;
  }
  return DEFAULT_LOCALE;
}
