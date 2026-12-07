import { notFound } from "next/navigation";
import LangSwitcher from "@/components/LangSwitcher";
import { PlanTool } from "@/components/PlanTool";
import { hasLocale } from "@/lib/i18n/locales";
import { getUi } from "@/lib/i18n/ui";

export const maxDuration = 300;

export default async function Home({ params }: { params: Promise<{ lang: string }> }) {
  const { lang } = await params;
  if (!hasLocale(lang)) notFound();
  const text = getUi(lang);
  return (
    <main className="wrap">
      <header className="hero">
        <LangSwitcher current={lang} label={text.languageLabel} />
        <h1>{text.pageTitle}</h1>
        <p>{text.heroText}</p>
      </header>
      <PlanTool locale={lang} text={text} />
      <footer className="foot">{text.footer}</footer>
    </main>
  );
}
