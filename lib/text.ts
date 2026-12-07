/** Нормалізація й нечіткий пошук ключових слів у підписах кімнат. */

export function normalize(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toUpperCase()
    .replace(/Ё/g, "Е");
}

export function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (!m) return n;
  if (!n) return m;
  let prev = Array.from({ length: n + 1 }, (_, i) => i);
  for (let i = 1; i <= m; i++) {
    const cur = [i];
    for (let j = 1; j <= n; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[n];
}

/** Слово збігається з ключовим, допускаємо кілька помилок OCR (залежно від довжини). */
export function fuzzyMatch(word: string, keyword: string): boolean {
  const w = normalize(word).replace(/[^A-ZА-Я]/g, "");
  const k = normalize(keyword).replace(/[^A-ZА-Я]/g, "");
  if (w.length < 3) return false;
  if (w === k) return true;
  const tol = k.length >= 9 ? 3 : k.length >= 6 ? 2 : k.length >= 4 ? 1 : 0;
  if (tol === 0) return false;
  if (Math.abs(w.length - k.length) > tol) return false;
  return levenshtein(w, k) <= tol;
}

export const KITCHEN_WORDS = ["KUCHE", "KUECHE", "KOCHE", "KUCHEN", "KITCHEN", "КУХНЯ", "КУХНЯ"];

/** Спільні зони: сходи, площадки, ліфт, коридори загального користування. */
export const COMMON_WORDS = [
  "TREPPENHAUS",
  "TREPPE",
  "GESCHOSSPODEST",
  "PODEST",
  "LIFT",
  "AUFZUG",
  "STAIRS",
  "STAIRCASE",
  "ELEVATOR",
  "LOBBY",
  "SCHACHT",
  "ЛІФТ",
  "СХОДИ",
  "СХОДОВА",
];

/** Зовнішні/неопалювані приміщення (не входять у площу квартири). */
export const OUTDOOR_WORDS = ["BALKON", "LOGGIA", "TERRASSE", "TERRACE", "BALCONY", "BALKONE", "СИТПЛАТЦ", "БАЛКОН", "ЛОДЖІЯ", "ТЕРАСА"];

export function matchesAny(word: string, list: string[]): boolean {
  return list.some((k) => fuzzyMatch(word, k));
}

/**
 * Читає надруковану площу виду «13.9 m2», «16.80 m²», «139m2» (кома/крапка могли загубитись у OCR).
 * Повертає м² або undefined.
 */
export function parsePrintedArea(token: string): number | undefined {
  const t = token.replace(/\s+/g, "").replace(",", ".");
  const m = t.match(/^(\d{1,3}(?:\.\d{1,2})?)(?:m|rn|n|m²|m2|mz|m\^2)/i) ?? t.match(/^(\d{1,4})(?:m2|m²|mz|rn2|m)/i);
  if (!m) return undefined;
  let v = m[1];
  if (!v.includes(".")) {
    if (v.length < 2) return undefined;
    v = v.slice(0, -1) + "." + v.slice(-1);
  }
  const x = parseFloat(v);
  return Number.isFinite(x) && x > 0 && x < 500 ? x : undefined;
}
