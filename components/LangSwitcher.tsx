import Link from "next/link";
import { LOCALES, LOCALE_NAMES, type Locale } from "@/lib/i18n/locales";

interface LangSwitcherProps {
  current: Locale;
  label: string;
}

export default function LangSwitcher({ current, label }: LangSwitcherProps) {
  return (
    <nav className="langs" aria-label={label}>
      {LOCALES.map((l) => (
        <Link key={l} href={`/${l}`} hrefLang={l} lang={l} aria-current={l === current ? "true" : undefined}>
          {LOCALE_NAMES[l]}
        </Link>
      ))}
    </nav>
  );
}
