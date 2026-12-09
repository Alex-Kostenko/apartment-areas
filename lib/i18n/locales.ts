export const LOCALES = ["en", "he", "uk"] as const;
export type Locale = (typeof LOCALES)[number];
export const DEFAULT_LOCALE: Locale = "en";

/** Language names for the switcher, in their own language. */
export const LOCALE_NAMES: Record<Locale, string> = { en: "English", he: "עברית", uk: "Українська" };

const RTL: ReadonlySet<Locale> = new Set(["he"]);

export function hasLocale(value: string | undefined | null): value is Locale {
  return !!value && (LOCALES as readonly string[]).includes(value);
}

export function dirOf(locale: Locale): "ltr" | "rtl" {
  return RTL.has(locale) ? "rtl" : "ltr";
}

/** Substitutes {name} into the template. Unknown keys are left as is. */
export function fmt(template: string, params: Record<string, string | number> = {}): string {
  return template.replace(/\{(\w+)\}/g, (m, k: string) => (k in params ? String(params[k]) : m));
}

/** Language from the Accept-Language header (supported languages only). */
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
    // iw is the legacy Hebrew tag
    const lang = t.lang === "iw" ? "he" : t.lang;
    if (hasLocale(lang)) return lang;
  }
  return DEFAULT_LOCALE;
}
