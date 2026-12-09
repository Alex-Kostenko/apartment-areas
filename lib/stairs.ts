import { label } from "./morph";

export interface StairZone {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  strips: number;
  landingM: number;
}

/**
 * Stairs are recognised by their ladder pattern: a stack of narrow elongated strips of free space between the step lines.
 * The landing (in the stair shaft between the same walls) is added if the side walls continue past the flight.
 * Groups near "Treppenhaus" labels are skipped; OCR classification handles them.
 */
export function detectStairs(
  walls: Uint8Array,
  w: number,
  h: number,
  G: number,
  commonPts: { x: number; y: number }[],
): { mask: Uint8Array; zones: StairZone[] } {
  const inv = new Uint8Array(w * h);
  for (let i = 0; i < inv.length; i++) inv[i] = walls[i] ? 0 : 1;
  const lab = label(inv, w, h, 1);
  type Strip = { x0: number; y0: number; x1: number; y1: number; horiz: boolean };
  const strips: Strip[] = [];
  for (let id = 1; id <= lab.count; id++) {
    const [x0, y0, x1, y1] = lab.boxes[id];
    const bw = (x1 - x0 + 1) / G, bh = (y1 - y0 + 1) / G;
    const area = lab.areas[id] / (G * G);
    const long = Math.max(bw, bh), short = Math.min(bw, bh);
    if (area < 0.05 || area > 1.1 || short < 0.1 || short > 0.6 || long < 0.7 || long > 1.9 || long / short < 1.9) continue;
    // box fill ratio: a step is almost a rectangle
    if (lab.areas[id] / ((x1 - x0 + 1) * (y1 - y0 + 1)) < 0.6) continue;
    strips.push({ x0, y0, x1, y1, horiz: bw > bh });
  }
  const n = strips.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (a: number): number => (parent[a] === a ? a : (parent[a] = find(parent[a])));
  const gapPx = 0.5 * G;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const a = strips[i], b = strips[j];
      if (a.horiz !== b.horiz) continue;
      const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
      const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
      const gx = Math.max(a.x0, b.x0) - Math.min(a.x1, b.x1);
      const gy = Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1);
      if (a.horiz) {
        const along = ox >= 0.5 * Math.min(a.x1 - a.x0, b.x1 - b.x0) && gy <= gapPx; // next step
        const side = oy >= 0.5 * Math.min(a.y1 - a.y0, b.y1 - b.y0) && gx <= 0.9 * G; // adjacent flight
        if (along || side) parent[find(i)] = find(j);
      } else {
        const along = oy >= 0.5 * Math.min(a.y1 - a.y0, b.y1 - b.y0) && gx <= gapPx;
        const side = ox >= 0.5 * Math.min(a.x1 - a.x0, b.x1 - b.x0) && gy <= 0.9 * G;
        if (along || side) parent[find(i)] = find(j);
      }
    }
  const groups = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    (groups.get(r) ?? groups.set(r, []).get(r)!).push(i);
  }
  const mask = new Uint8Array(w * h);
  const zones: StairZone[] = [];
  for (const idxs of groups.values()) {
    if (idxs.length < 5) continue;
    let x0 = w, y0 = h, x1 = 0, y1 = 0;
    const horiz = strips[idxs[0]].horiz;
    for (const i of idxs) {
      const s = strips[i];
      x0 = Math.min(x0, s.x0); y0 = Math.min(y0, s.y0); x1 = Math.max(x1, s.x1); y1 = Math.max(y1, s.y1);
    }
    // stairs with a "Treppenhaus" label nearby are left to OCR
    const near = 4 * G;
    if (commonPts.some((p) => p.x > x0 - near && p.x < x1 + near && p.y > y0 - near && p.y < y1 + near)) continue;
    // landing: extend the shaft along the flight axis while there are walls on both sides
    const sideWall = (cx: number, cy: number) => {
      for (let d = 0; d <= Math.round(0.4 * G); d++) {
        const xx = horiz ? cx + d : cx, yy = horiz ? cy : cy + d;
        const xx2 = horiz ? cx - d : cx, yy2 = horiz ? cy : cy - d;
        if (xx >= 0 && yy >= 0 && xx < w && yy < h && walls[yy * w + xx]) return true;
        if (xx2 >= 0 && yy2 >= 0 && xx2 < w && yy2 < h && walls[yy2 * w + xx2]) return true;
      }
      return false;
    };
    const extent = (dir: 1 | -1): number => {
      const max = Math.round(2.2 * G);
      let miss = 0, last = 0;
      for (let d = 1; d <= max; d++) {
        let ok = true;
        if (horiz) {
          const yy = dir === 1 ? y1 + d : y0 - d;
          ok = sideWall(x0 - 2, yy) && sideWall(x1 + 2, yy);
        } else {
          const xx = dir === 1 ? x1 + d : x0 - d;
          ok = sideWall(xx, y0 - 2) && sideWall(xx, y1 + 2);
        }
        if (ok) { last = d; miss = 0; } else if (++miss > 0.2 * G) break;
      }
      return last;
    };
    const down = extent(1), up = extent(-1);
    const useDown = down >= up;
    const land = useDown ? down : up;
    let zx0 = x0 - 2, zy0 = y0 - 2, zx1 = x1 + 2, zy1 = y1 + 2;
    if (land >= 0.5 * G) {
      if (horiz) { if (useDown) zy1 += land; else zy0 -= land; }
      else { if (useDown) zx1 += land; else zx0 -= land; }
    }
    for (let y = Math.max(0, zy0); y <= Math.min(h - 1, zy1); y++)
      for (let x = Math.max(0, zx0); x <= Math.min(w - 1, zx1); x++) mask[y * w + x] = 1;
    zones.push({ x0: zx0, y0: zy0, x1: zx1, y1: zy1, strips: idxs.length, landingM: land / G });
  }
  return { mask, zones };
}
