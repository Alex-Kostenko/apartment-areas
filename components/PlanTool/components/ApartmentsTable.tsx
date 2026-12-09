import { fmt } from "@/lib/i18n/locales";
import type { PlanResult } from "@/lib/types";
import type { WithText } from "../types";

interface ApartmentsTableProps extends WithText {
  plan: PlanResult;
}

export default function ApartmentsTable({ plan, text }: ApartmentsTableProps) {
  const total = plan.apartments.reduce((s, a) => s + a.areaM2, 0);
  const confidence = { high: text.confidenceHigh, medium: text.confidenceMedium, low: text.confidenceLow };
  return (
    <table>
      <thead>
        <tr>
          <th>{text.colId}</th>
          <th className="num">{text.colArea}</th>
          <th>{text.colConfidence}</th>
          <th>{text.colRooms}</th>
        </tr>
      </thead>
      <tbody>
        {plan.apartments.map((a) => (
          <tr key={a.id}>
            <td>
              <span className="dot" style={{ background: `rgb(${a.color.join(",")})` }} /> <b>{a.id}</b>
            </td>
            <td className="num">
              <b>{a.areaM2.toFixed(1)}</b>
            </td>
            <td>
              <span className={`badge ${a.confidence}`}>{confidence[a.confidence]}</span>
            </td>
            <td>
              <details>
                <summary>
                  {fmt(text.roomsCount, { n: a.roomCount ?? a.rooms.length })}
                  {a.notes.length ? ` · ${fmt(text.notesCount, { n: a.notes.length })}` : ""}
                </summary>
                <ul>
                  {a.rooms.map((r) => (
                    <li key={`${a.id}-${r.id}`}>
                      {r.labels.length ? r.labels.join(" + ") : text.unlabeled}: {fmt(text.areaSqm, { n: r.areaM2.toFixed(1) })}
                      {r.printedAreaM2 != null && (
                        <span className="muted"> ({fmt(text.printedArea, { n: r.printedAreaM2 })})</span>
                      )}
                    </li>
                  ))}
                  {a.unassignedAreaM2 != null && a.unassignedAreaM2 >= 0.05 && (
                    <li className="muted">
                      {text.unassignedArea} · {fmt(text.areaSqm, { n: a.unassignedAreaM2.toFixed(1) })}
                    </li>
                  )}
                  {a.notes.map((n, i) => (
                    <li key={"n" + i} className="muted">
                      {n}
                    </li>
                  ))}
                </ul>
              </details>
            </td>
          </tr>
        ))}
      </tbody>
      <tfoot>
        <tr>
          <td>{text.total}</td>
          <td className="num">{total.toFixed(1)}</td>
          <td colSpan={2} />
        </tr>
      </tfoot>
    </table>
  );
}
