import type { AnalyzeResponse } from "@/app/actions";
import { fmt } from "@/lib/i18n/locales";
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
      </div>
      {plans.map((p) => (
        <PlanBlock key={p.regionIndex} plan={p} multi={plans.length > 1} text={text} />
      ))}
    </section>
  );
}
