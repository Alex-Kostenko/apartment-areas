"use client";

import { useState } from "react";
import { fmt } from "@/lib/i18n/locales";
import type { PlanResult } from "@/lib/types";
import type { WithText } from "../types";
import ApartmentsTable from "./ApartmentsTable";

interface PlanBlockProps extends WithText {
  plan: PlanResult;
  multi: boolean;
}

export default function PlanBlock({ plan, multi, text }: PlanBlockProps) {
  const [open, setOpen] = useState(false);
  const src = `data:image/png;base64,${plan.coloredPng}`;
  const { printedAreaCheck: check, areaCalibration: calib } = plan;
  return (
    <div className="plan">
      {multi && <h3>{fmt(text.regionN, { n: plan.regionIndex })}</h3>}
      <p className="muted">
        <b>{text.scaleLabel}</b> {plan.scale.description}
        {check && (
          <>
            {" "}
            <b>{text.checkLabel}</b>{" "}
            {fmt(text.checkText, { ratio: check.medianRatio, ok: check.consistentRooms, rooms: check.rooms })}
          </>
        )}
        {calib?.applied && (
          <>
            {" "}
            <b>{text.calibrationLabel}</b>{" "}
            {fmt(text.calibrationText, { pct: ((1 / calib.factor - 1) * 100).toFixed(1), n: calib.used })}
          </>
        )}
      </p>
      {plan.warnings.map((w, i) => (
        <p key={i} className="warn">
          ⚠ {w}
        </p>
      ))}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img className="colored" src={src} alt={text.coloredAlt} onClick={() => setOpen(true)} />
      <div className="row">
        <a className="btn" download={`plan_${plan.regionIndex}_colored.png`} href={src}>
          {text.downloadPng}
        </a>
        <span className="muted">{text.zoomHint}</span>
      </div>
      {open && (
        <div className="lightbox" onClick={() => setOpen(false)}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={src} alt={text.coloredAlt} />
        </div>
      )}
      {plan.apartments.length > 0 && <ApartmentsTable plan={plan} text={text} />}
      {plan.excluded.length > 0 && (
        <details className="excl">
          <summary>{fmt(text.excluded, { n: plan.excluded.length })}</summary>
          <ul>
            {plan.excluded.slice(0, 40).map((e, i) => (
              <li key={i}>
                {e.label} — {fmt(text.areaSqm, { n: e.areaM2 })}: <span className="muted">{e.reason}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
