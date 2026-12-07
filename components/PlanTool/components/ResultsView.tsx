import type { AnalyzeResponse } from "@/app/actions";
import { fmt } from "@/lib/i18n/locales";
import { dataUrl, toCsv, toJson } from "../export";
import type { WithText } from "../types";
import PlanBlock from "./PlanBlock";

interface ResultsViewProps extends WithText {
  res: AnalyzeResponse;
}

export default function ResultsView({ res, text }: ResultsViewProps) {
  const plans = res.plans ?? [];
  return (
    <section className="card">
      <div className="row">
        <h2>{text.result}</h2>
        <span className="muted">{fmt(text.seconds, { n: (res.seconds ?? 0).toFixed(1) })}</span>
        <span className="grow" />
        <a className="btn" download="apartments.csv" href={dataUrl(toCsv(plans), "text/csv;charset=utf-8")}>
          CSV
        </a>
        <a className="btn" download="apartments.json" href={dataUrl(toJson(plans), "application/json")}>
          JSON
        </a>
      </div>
      {plans.map((p) => (
        <PlanBlock key={p.regionIndex} plan={p} multi={plans.length > 1} text={text} />
      ))}
    </section>
  );
}
