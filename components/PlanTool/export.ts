import type { PlanResult } from "@/lib/types";

export function toCsv(plans: PlanResult[]): string {
  const rows = ["plan,id,area_m2,confidence,rooms,notes"];
  for (const p of plans)
    for (const a of p.apartments)
      rows.push([p.regionIndex, a.id, a.areaM2, a.confidence, a.roomCount ?? a.rooms.length, `"${a.notes.join(" | ").replace(/"/g, "'")}"`].join(","));
  return rows.join("\n");
}

export function toJson(plans: PlanResult[]): string {
  return JSON.stringify(
    plans.map((p) => ({ ...p, coloredPng: undefined })),
    null,
    2,
  );
}

export function dataUrl(text: string, mime: string): string {
  return `data:${mime},${encodeURIComponent(text)}`;
}
