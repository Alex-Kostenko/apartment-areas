import type { RgbImage } from "./imageio";
import { inkThreshold, toLum } from "./ink";
import { fwd, inv } from "./rotate";
import { dilate, edtSq, erode, label, open, close } from "./morph";

/**
 * Second pass: refines apartment masks at display resolution (~1.4 cm/px instead of 2.5 cm in the geometry pass).
 *
 * The coarse pass gives the topology (which rooms form one apartment); the fill boundary here comes from the scan itself:
 *  1. structural walls S = large connected lines, closed over the double-line cavity width and cleared of thin lines;
 *  2. apartment wall = an S pixel that is either close to foreign space (neighbour, stairs, street) or separates two rooms
 *     of the same apartment; the rest of S (hatched worktops, bathtubs, columns) is furniture;
 *  3. fill = everything reachable from the apartment core without crossing a wall or foreign nodes.
 */

const WALL_MIN_EXT_M = 1.6;
const WALL_CLOSE_M = 0.2;
const WALL_OPEN_M = 0.032;
/** Closes wall-line gaps when looking for partition ink. */
const WALL_INK_CLOSE_M = 0.03;
/** Ink lines thinner than this are furniture, not a partition. */
const LINE_MIN_THICK_M = 0.03;
const LINE_MAX_THICK_M = 0.2;
const THIN_WALL_M = 0.26;
const LINE_GAP_M = 0.16;
/** Double wall line: length, line thickness, cavity between the lines, distance to painted areas on either side. */
const WALL_PAIR_MIN_LEN_M = 1.2;
/** A short partition segment (branch, L-shaped end) is taken only if it touches a long one. */
const WALL_PAIR_SHORT_LEN_M = 0.4;
const WALL_PAIR_TOUCH_M = 0.06;
const WALL_PAIR_LINE_M = 0.08;
/** Outline lines (bathtubs, wardrobes) thinner than this are not walls. */
const WALL_PAIR_LINE_MIN_M = 0.04;
/** Wall band: maximum thickness (windows are wider) and minimum box fill ratio. */
const WALL_PAIR_MAX_WIDTH_M = 0.34;
const WALL_PAIR_MIN_FILL = 0.5;
const WALL_PAIR_GAP_MIN_M = 0.055;
const WALL_PAIR_GAP_MAX_M = 0.16;
const WALL_PAIR_SIDE_M = 0.25;
const WALL_PAIR_FILL_M = 0.05;
/** More lines in a row than this is a window symbol, not a wall. */
const WALL_PAIR_MAX_LINES = 3;
const LINE_MERGE_M = 0.1;
const LINE_SUPPORT_REACH_M = 0.15;
/** A core patch smaller than (side)² and closer than NICHE_NEAR_M to foreign space is a window niche. */
const NICHE_MAX_SIDE_M = 1.2;
const NICHE_NEAR_M = 0.3;
/** A niche is a narrow strip: its half-thickness is at most this. */
const NICHE_MAX_HALF_M = 0.1;
const NICHE_LINE_MIN_M = 0.015;
const NICHE_LINE_GAP_M = 0.1;
const LINE_MIN_LEN_M = 0.8;
/** An S pixel closer than this to foreign space is a wall (typical wall thickness ≤ 0.36 m, also under a worktop). */
const WALL_THICKNESS_M = 0.36;
/** Thick wall without furniture: sum of distances to foreign and own space. */
const THICK_WALL_M = 0.6;
/** Partition between two rooms of an apartment: own space on both sides within this distance. */
const PARTITION_M = 0.45;
/** Halo around the apartment core (border line thickness) that is always painted. */
const HALO_M = 0.07;
/** A furniture/pocket cluster must touch the core closer than this... */
const ATTACH_M = 0.12;
/** ...and be smaller than this (larger ones are stairs, landings, neighbouring areas). */
const MAX_CLUSTER_M2 = 4;
/** A cluster larger than this must fit tightly against the apartment (furniture/corridor along a long side, a stair flight only at a narrow point). */
const BIG_CLUSTER_M2 = 2.5;
const MIN_CONTACT_FRACTION = 0.07;
const CROP_MARGIN_M = 1.4;
const SMOOTH_M = 0.015;
/** Openings up to this width (doors, windows) are closed when determining the building envelope. */
const SEAL_M = 0.65;
/** Close small frame gaps to recover interior space marked as street. */
const EXTERIOR_LEAK_SEAL_M = 0.5;
/** An unreliable core may not reach deeper than this into the exterior wall (windows with thin frames). */
const WEAK_WALL_BAND_M = 0.26;
/** If a larger share of the core turned out to be street, the apartment really is open and the envelope is not applied. */
const MAX_OUTSIDE_SHARE = 0.3;
/** The boundary with foreign space goes this far into the wall: the reference colouring includes the inner wall line. */
const OUTSET_M = 0.025;
/** How far a fill may be extended to the intersection of two confirmed lines. */
const CORNER_REACH_M = 0.52;
const CORNER_EDGE_M = 0.36;
const CORNER_EDGE_TOLERANCE_M = 0.03;
/** Partition: a wall band thinner than this and longer than PART_MIN_LEN_M (furniture is thicker, so it is not included). */
const HOLE_MAX_M2 = 3;
const HOLE_MIN_M2 = 0.25;
const FURNITURE_FILL_M = 0.2;
const FIXTURE_GAP_M = 1.55;
const PART_MAX_THICK_M = 0.3;
const PART_MIN_LEN_M = 1.0;

export interface RefineInput {
  /** Frame at display resolution. */
  disp: RgbImage;
  /** Size and scale of the coarse grid (px, px/m). */
  gw: number;
  gh: number;
  G: number;
  /** Coarse apartment cores (room nodes + attached cells): apartment index or -1. */
  baseOwner: Int16Array;
  /** All room nodes of the coarse grid (1 = pixel in some node, including foreign ones, stairs, street). */
  nodeMask: Uint8Array;
  /** Coarse nodes excluded as street because they connect to the frame edge. */
  exteriorMask?: Uint8Array;
  /** Room number per core pixel (node position in the apartment's room list); -1 = attached cell without a node. */
  roomIdx: Int16Array;
  /** Number of room nodes per apartment (the attached-cell index equals this number). */
  roomsOf: number[];
  /** Apartments with an unreliable core (a node carved out of exterior space): the building envelope is checked for them. */
  weakCore: boolean[];
  /** Stairs (coarse grid) are never painted. */
  stairMask: Uint8Array;
  count: number;
  /** Residual wall angle in a rotated frame, for double lines only. */
  pairAngle?: number;
  /** Diagonal wing angles in the main frame: partitions along them are also searched in the rotated system. */
  wingAngles?: number[];
}

interface Crop {
  x0: number;
  y0: number;
  w: number;
  h: number;
}

/** Wall structure: large lines closed over the double-line cavity width; thin lines (furniture, text) drop out. */
function structuralWalls(ink: Uint8Array, c: Crop, px: (m: number) => number): Uint8Array {
  const lab = label(ink, c.w, c.h, 1);
  const minExt = px(WALL_MIN_EXT_M);
  const keep = new Uint8Array(lab.count + 1);
  for (let id = 1; id <= lab.count; id++) {
    const [bx0, by0, bx1, by1] = lab.boxes[id];
    const ext = Math.max(bx1 - bx0, by1 - by0);
    const cut = bx0 === 0 || by0 === 0 || bx1 === c.w - 1 || by1 === c.h - 1;
    if (ext >= minExt || (cut && ext >= minExt / 2)) keep[id] = 1;
  }
  const walls = new Uint8Array(ink.length);
  for (let p = 0; p < walls.length; p++) if (keep[lab.labels[p]]) walls[p] = 1;
  return open(close(walls, c.w, c.h, px(WALL_CLOSE_M)), c.w, c.h, px(WALL_OPEN_M));
}

/** Length of the continuous mask run through a pixel along x (dir=x) or y. */
function runLengths(m: Uint8Array, c: Crop, dir: "x" | "y"): Uint16Array {
  const out = new Uint16Array(m.length);
  const outer = dir === "x" ? c.h : c.w, inner = dir === "x" ? c.w : c.h;
  const at = (o: number, i: number) => (dir === "x" ? o * c.w + i : i * c.w + o);
  for (let o = 0; o < outer; o++) {
    let i = 0;
    while (i < inner) {
      if (!m[at(o, i)]) { i++; continue; }
      let j = i;
      while (j < inner && m[at(o, j)]) j++;
      const len = Math.min(65535, j - i);
      for (let k = i; k < j; k++) out[at(o, k)] = len;
      i = j;
    }
  }
  return out;
}

/** Thin long wall bands (internal partitions) + their junction nodes. */
function partitions(S: Uint8Array, c: Crop, px: (m: number) => number): Uint8Array {
  const rx = runLengths(S, c, "x"), ry = runLengths(S, c, "y");
  const T = px(PART_MAX_THICK_M), L = px(PART_MIN_LEN_M);
  const core = new Uint8Array(S.length);
  for (let p = 0; p < core.length; p++) {
    if (!S[p]) continue;
    if ((rx[p] <= T && ry[p] >= L) || (ry[p] <= T && rx[p] >= L)) core[p] = 1;
  }
  const near = dilate(core, c.w, c.h, Math.ceil(T / 2));
  for (let p = 0; p < core.length; p++) if (S[p] && near[p]) core[p] = 1;
  return core;
}

/** Pixels reachable from the crop edge without crossing walls (openings up to 2r closed) are street. */
function outsideOfEnvelope(S: Uint8Array, c: Crop, r: number): Uint8Array {
  const sealed = close(S, c.w, c.h, r);
  const lab = label(sealed, c.w, c.h, 0);
  const border = new Uint8Array(lab.count + 1);
  for (let id = 1; id <= lab.count; id++) {
    const [bx0, by0, bx1, by1] = lab.boxes[id];
    if (bx0 === 0 || by0 === 0 || bx1 === c.w - 1 || by1 === c.h - 1) border[id] = 1;
  }
  const out = new Uint8Array(S.length);
  for (let p = 0; p < out.length; p++) if (border[lab.labels[p]]) out[p] = 1;
  return out;
}

/** For each pixel: whether there is own space on both sides (←→ or ↑↓) within R px. */
function betweenOwn(own: Uint8Array, c: Crop, R: number): Uint8Array {
  const near = (dir: "x" | "y"): [Uint8Array, Uint8Array] => {
    const a = new Uint8Array(own.length), b = new Uint8Array(own.length);
    const outer = dir === "x" ? c.h : c.w, inner = dir === "x" ? c.w : c.h;
    const at = (o: number, i: number) => (dir === "x" ? o * c.w + i : i * c.w + o);
    for (let o = 0; o < outer; o++) {
      let last = -1e9;
      for (let i = 0; i < inner; i++) { const q = at(o, i); if (own[q]) last = i; else if (i - last <= R) a[q] = 1; }
      last = 1e9;
      for (let i = inner - 1; i >= 0; i--) { const q = at(o, i); if (own[q]) last = i; else if (last - i <= R) b[q] = 1; }
    }
    return [a, b];
  };
  const [l, r] = near("x"), [u, d] = near("y");
  const out = new Uint8Array(own.length);
  for (let p = 0; p < out.length; p++) out[p] = (l[p] && r[p]) || (u[p] && d[p]) ? 1 : 0;
  return out;
}

/**
 * Connected parts of the fill that contain the apartment core. The largest always stays; smaller detached pieces touching
 * foreign space (street, neighbour, stairs) are the coarse outline leaking past a wall and are discarded.
 */
function keepComponents(mask: Uint8Array, core: Uint8Array, nearForeign: Uint8Array, c: Crop): { lab: ReturnType<typeof label>; keep: Uint8Array } {
  const lab = label(mask, c.w, c.h, 1);
  const keep = new Uint8Array(lab.count + 1);
  const touches = new Uint8Array(lab.count + 1);
  for (let p = 0; p < mask.length; p++) {
    const id = lab.labels[p];
    if (!id) continue;
    if (core[p]) keep[id] = 1;
    if (nearForeign[p]) touches[id] = 1;
  }
  let largest = 0;
  for (let id = 1; id <= lab.count; id++) if (keep[id] && (!largest || lab.areas[id] > lab.areas[largest])) largest = id;
  for (let id = 1; id <= lab.count; id++) if (id !== largest && touches[id]) keep[id] = 0;
  return { lab, keep };
}

/** Fills narrow strips with worktops and fixtures between areas of the same apartment.
 * Common areas break the strip, and structural partitions stay visible. */
function fillFixtureGaps(
  kept: Uint8Array, before: Uint8Array, nearForeign: Uint8Array, part: Uint8Array, c: Crop, maxGap: number,
): void {
  for (const horizontal of [true, false]) {
    const lines = horizontal ? c.h : c.w;
    const length = horizontal ? c.w : c.h;
    const stride = horizontal ? 1 : c.w;
    for (let line = 0; line < lines; line++) {
      const base = line * (horizontal ? c.w : 1);
      let last = -1;
      for (let pos = 0; pos < length; pos++) {
        const p = base + pos * stride;
        if (nearForeign[p]) { last = -1; continue; }
        if (!before[p]) continue;
        if (last > 0 && pos - last > 1 && pos - last - 1 <= maxGap &&
            before[base + (last - 1) * stride] && pos + 1 < length && before[p + stride]) {
          for (let q = base + (last + 1) * stride; q < p; q += stride) {
            if (!part[q]) kept[q] = 1;
          }
        }
        last = pos;
      }
    }
  }
}

/** Restores interior areas that connected to the street through a frame on the coarse grid. */
function recoverExteriorLeak(
  own: Uint8Array, foreign: Uint8Array, exterior: Uint8Array, walls: Uint8Array, c: Crop, radius: number, P: number,
): void {
  const sealed = close(walls, c.w, c.h, radius);
  const lab = label(sealed, c.w, c.h, 0);
  const blocked = new Uint8Array(lab.count + 1);
  const ownPixels = new Uint32Array(lab.count + 1);
  for (let id = 1; id <= lab.count; id++) {
    const [x0, y0, x1, y1] = lab.boxes[id];
    if (x0 === 0 || y0 === 0 || x1 === c.w - 1 || y1 === c.h - 1) blocked[id] = 1;
  }
  for (let p = 0; p < own.length; p++) {
    const id = lab.labels[p];
    if (foreign[p] && !exterior[p]) blocked[id] = 1;
    if (own[p]) ownPixels[id]++;
  }
  const nearby = dilate(own, c.w, c.h, Math.round(FIXTURE_GAP_M * P));
  for (let p = 0; p < own.length; p++) {
    const id = lab.labels[p];
    if (exterior[p] && id && !blocked[id] && ownPixels[id] >= 0.5 * P * P && nearby[p]) {
      own[p] = 1;
      foreign[p] = 0;
    }
  }
}

/** Restores a convex right angle from long horizontal and vertical fill boundaries. */
function squareCorners(
  mask: Uint8Array, foreign: Uint8Array, exterior: Uint8Array, own: Uint8Array, c: Crop,
  distance: Float32Array, reach: number, run: number, tolerance: number,
): void {
  const { w, h } = c;
  const before = new Uint8Array(mask);
  const recovered = exterior.some((value, p) => value !== 0 && own[p] !== 0)
    ? dilate(exterior.map((value, p) => value && own[p] ? 1 : 0), w, h, reach)
    : undefined;
  const blocked = (p: number) => foreign[p] && !(exterior[p] && recovered?.[p]);
  const supportsEdge = (p: number, along: number, inward: number) => {
    let hits = 0;
    for (let k = 0; k < run; k++, p += along) {
      if (before[p + inward * tolerance] && !before[p - inward * tolerance]) hits++;
    }
    return hits >= 0.9 * run;
  };
  const margin = reach + run + tolerance;
  for (let y = margin; y < h - margin; y++) {
    for (let x = margin; x < w - margin; x++) {
      const p = y * w + x;
      if (before[p] || distance[p] > reach * reach || blocked(p)) continue;
      for (const dx of [-1, 1]) {
        let a = 1;
        while (a <= reach && !before[p + a * dx]) a++;
        if (a > reach) continue;
        for (const dy of [-w, w]) {
          let b = 1;
          while (b <= reach && !before[p + b * dy]) b++;
          if (b > reach || !before[p + a * dx + b * dy]) continue;
          if (!supportsEdge(p + a * dx, dx, dy) || !supportsEdge(p + b * dy, dy, dx)) continue;
          for (let iy = 0; iy < b; iy++) {
            for (let ix = 0; ix < a; ix++) {
              const q = p + ix * dx + iy * dy;
              if (!blocked(q)) mask[q] = 1;
            }
          }
        }
      }
    }
  }
}

/** Closed rectangular furniture sections are found from the original's thin lines. */
function rectangularFixtures(
  ink: Uint8Array, kept: Uint8Array, foreign: Uint8Array, c: Crop, px: (m: number) => number,
): { fixture: Uint8Array; outlines: Uint8Array } {
  const lab = label(close(ink, c.w, c.h, px(0.04)), c.w, c.h, 0);
  const covered = new Uint32Array(lab.count + 1);
  for (let p = 0; p < kept.length; p++) if (kept[p]) covered[lab.labels[p]]++;
  const fixture = new Uint8Array(kept.length);
  const outlines = new Uint8Array(kept.length);
  const rim = px(0.17);
  for (let id = 1; id <= lab.count; id++) {
    const [x0, y0, x1, y1] = lab.boxes[id];
    const width = x1 - x0 + 1, height = y1 - y0 + 1;
    const shorter = Math.min(width, height), longer = Math.max(width, height);
    const longFixture = longer > px(1.25);
    if (shorter < px(0.25) || longer > px(1.55) || lab.areas[id] < 0.7 * width * height ||
        covered[id] < (longFixture ? 0.85 : 0.35) * lab.areas[id]) continue;
    if (longFixture && (shorter < px(0.45) || longer > 2.4 * shorter)) continue;
    let clear = true;
    for (let y = y0; y <= y1 && clear; y++)
      for (let x = x0; x <= x1; x++) if (foreign[y * c.w + x]) { clear = false; break; }
    if (!clear) continue;
    for (let y = y0; y <= y1; y++) fixture.fill(1, y * c.w + x0, y * c.w + x1 + 1);
    if (longFixture) {
      // Long cabinets can have a stepped outline just outside their enclosed body.
      for (let y = Math.max(0, y0 - rim); y <= Math.min(c.h - 1, y1 + rim); y++) {
        outlines.fill(1, y * c.w + Math.max(0, x0 - rim), y * c.w + Math.min(c.w, x1 + rim + 1));
      }
    }
  }
  return { fixture, outlines };
}

/** Restores a closed furniture section that partly fell into the coarse street mask. */
function recoverCornerFixtures(
  ink: Uint8Array, kept: Uint8Array, exterior: Uint8Array, foreign: Uint8Array,
  c: Crop, px: (m: number) => number,
): Uint8Array {
  const lab = label(close(ink, c.w, c.h, px(0.075)), c.w, c.h, 0);
  const owned = new Uint32Array(lab.count + 1);
  const outdoor = new Uint32Array(lab.count + 1);
  const blocked = new Uint8Array(lab.count + 1);
  for (let p = 0; p < kept.length; p++) {
    const id = lab.labels[p];
    if (!id) continue;
    if (kept[p]) owned[id]++;
    if (exterior[p]) outdoor[id]++;
    else if (foreign[p]) blocked[id] = 1;
  }
  const eligible = new Uint8Array(lab.count + 1);
  const reach = px(0.18), minSide = px(0.3), maxSide = px(0.9);
  const floorAlong = (origin: number, along: number, length: number, step: number) => {
    let hits = 0;
    for (let i = 0; i < length; i++) {
      for (let d = 1; d <= reach; d++) {
        if (kept[origin + along * i + step * d]) { hits++; break; }
      }
    }
    return hits >= length * 0.6;
  };
  for (let id = 1; id <= lab.count; id++) {
    if (blocked[id] || !outdoor[id] || owned[id] < 0.12 * lab.areas[id]) continue;
    const [x0, y0, x1, y1] = lab.boxes[id];
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (x0 < reach || y0 < reach || x1 + reach >= c.w || y1 + reach >= c.h ||
        Math.min(w, h) < minSide || Math.max(w, h) > maxSide || lab.areas[id] < 0.66 * w * h) continue;
    const xSide = floorAlong(y0 * c.w + x0, c.w, h, -1) || floorAlong(y0 * c.w + x1, c.w, h, 1);
    const ySide = floorAlong(y0 * c.w + x0, 1, w, -c.w) || floorAlong(y1 * c.w + x0, 1, w, c.w);
    if (xSide && ySide) eligible[id] = 1;
  }
  return Uint8Array.from(lab.labels, (id) => eligible[id]);
}

function bridgeInkRuns(mask: Uint8Array, c: Crop, horizontal: boolean, gap: number): Uint8Array {
  const out = new Uint8Array(mask);
  const lines = horizontal ? c.h : c.w;
  const length = horizontal ? c.w : c.h;
  const stride = horizontal ? 1 : c.w;
  for (let line = 0; line < lines; line++) {
    const base = line * (horizontal ? c.w : 1);
    let last = -1;
    for (let pos = 0; pos < length; pos++) {
      if (!mask[base + pos * stride]) continue;
      if (last >= 0 && pos - last - 1 <= gap)
        for (let i = last + 1; i < pos; i++) out[base + i * stride] = 1;
      last = pos;
    }
  }
  return out;
}

/**
 * Internal partitions (between rooms of the same apartment) that are left as a narrow white strip, as in the reference:
 *  - long straight thick black lines overlapping a candidate partition by at least a third (short scan gaps
 *    do not break the line): only the line itself;
 *  - a thin wall (line + cavity ≤ THIN_WALL_M): the whole strip.
 * Thin furniture lines, worktops and cavities of thicker walls are painted with the room.
 */
function partitionLines(
  S: Uint8Array, ink: Uint8Array, part: Uint8Array, between: Uint8Array, foreign: Uint8Array, c: Crop, px: (m: number) => number,
): Uint8Array {
  const thick = open(ink, c.w, c.h, px(LINE_MIN_THICK_M));
  const line = new Uint8Array(S.length);
  const minLen = px(LINE_MIN_LEN_M), maxThick = px(LINE_MAX_THICK_M), gap = px(LINE_GAP_M);
  const support = new Uint8Array(S.length);
  for (let p = 0; p < support.length; p++) support[p] = (part[p] || between[p]) && !foreign[p] ? 1 : 0;
  // double line: only one of the two lines may be a candidate, so support is taken from the neighbourhood
  const supportNear = dilate(support, c.w, c.h, px(LINE_SUPPORT_REACH_M));
  for (const horizontal of [true, false]) {
    const along = bridgeInkRuns(thick, c, horizontal, gap);
    const across = runLengths(thick, c, horizontal ? "y" : "x");
    const lines = horizontal ? c.h : c.w, length = horizontal ? c.w : c.h, stride = horizontal ? 1 : c.w;
    for (let ln = 0; ln < lines; ln++) {
      const base = ln * (horizontal ? c.w : 1);
      let pos = 0;
      while (pos < length) {
        if (!along[base + pos * stride]) { pos++; continue; }
        const start = pos;
        let hits = 0;
        while (pos < length && along[base + pos * stride]) hits += supportNear[base + pos++ * stride];
        if (pos - start < minLen || hits * 3 < pos - start) continue;
        for (let i = start; i < pos; i++) {
          const q = base + i * stride;
          if (thick[q] && across[q] <= maxThick && !foreign[q]) line[q] = 1;
        }
      }
    }
  }
  // thin partition (line + cavity): the whole strip is white; a thicker wall: only the black line
  const wall = new Uint8Array(S.length);
  for (let p = 0; p < wall.length; p++) wall[p] = S[p] && support[p] ? 1 : 0;
  const wx = runLengths(bridgeInkRuns(wall, c, true, gap), c, "x");
  const wy = runLengths(bridgeInkRuns(wall, c, false, gap), c, "y");
  const thinMax = px(THIN_WALL_M);
  for (let p = 0; p < line.length; p++) {
    if (!wall[p]) continue;
    if ((wx[p] <= thinMax && wy[p] >= minLen) || (wy[p] <= thinMax && wx[p] >= minLen)) line[p] = 1;
  }
  // double lines and scan gaps are merged into one strip
  const merged = close(line, c.w, c.h, px(LINE_MERGE_M));
  for (let p = 0; p < merged.length; p++) if (foreign[p]) merged[p] = 0;
  return merged;
}

/**
 * Small detached core patches near foreign space are window niches in the exterior wall that the coarse grid
 * assigned to a room. The thin black line of the wall's inner edge cuts them off, so they are not part of the fill.
 */
function dropNicheSpecks(own: Uint8Array, foreign: Uint8Array, ink: Uint8Array, c: Crop, px: (m: number) => number): void {
  const lines = close(open(ink, c.w, c.h, px(NICHE_LINE_MIN_M)), c.w, c.h, px(NICHE_LINE_GAP_M));
  const body = new Uint8Array(own.length);
  for (let p = 0; p < body.length; p++) body[p] = own[p] && !lines[p] ? 1 : 0;
  const lab = label(body, c.w, c.h, 1);
  const dF = edtSq(foreign, c.w, c.h), dB = edtSq(body.map((v) => (v ? 0 : 1)), c.w, c.h);
  const near = px(NICHE_NEAR_M) ** 2, maxArea = px(NICHE_MAX_SIDE_M) ** 2, maxHalf = px(NICHE_MAX_HALF_M) ** 2;
  const minD = new Float64Array(lab.count + 1).fill(Infinity), maxIn = new Float64Array(lab.count + 1);
  for (let p = 0; p < own.length; p++) {
    const id = lab.labels[p];
    if (!id) continue;
    if (dF[p] < minD[id]) minD[id] = dF[p];
    if (dB[p] > maxIn[id]) maxIn[id] = dB[p];
  }
  const drop = new Uint8Array(lab.count + 1);
  for (let id = 1; id <= lab.count; id++) if (lab.areas[id] < maxArea && minD[id] <= near && maxIn[id] <= maxHalf) drop[id] = 1;
  for (let p = 0; p < own.length; p++) if (own[p] && drop[lab.labels[p]]) own[p] = 0;
}

/**
 * Double wall line between two painted areas (WC | kitchen, room | room), in any orientation
 * and mirrored: two long thin parallel lines with a narrow cavity between them. The whole strip from the first line to the second
 * stays white, like the partition in the reference. Bathtubs and wardrobes are not included because their outlines are shorter than a wall.
 */
export function doubleLineWalls(
  ink: Uint8Array, kept: Uint8Array, foreign: Uint8Array, c: Crop, px: (m: number) => number,
): Uint8Array {
  const long = pairBands(ink, kept, foreign, c, px, WALL_PAIR_MIN_LEN_M);
  const anchor = dilate(long, c.w, c.h, px(WALL_PAIR_TOUCH_M));
  const short = pairBands(ink, kept, foreign, c, px, WALL_PAIR_SHORT_LEN_M);
  const lab = label(short, c.w, c.h, 1);
  const touches = new Uint8Array(lab.count + 1);
  for (let p = 0; p < short.length; p++) if (short[p] && anchor[p]) touches[lab.labels[p]] = 1;
  return long.map((value, p) => (value || (short[p] && touches[lab.labels[p]]) ? 1 : 0));
}

function pairBands(
  ink: Uint8Array, kept: Uint8Array, foreign: Uint8Array, c: Crop, px: (m: number) => number, minLenM: number,
): Uint8Array {
  const out = new Uint8Array(ink.length);
  const minLen = px(minLenM), maxLine = px(WALL_PAIR_LINE_M), minLine = px(WALL_PAIR_LINE_MIN_M);
  const gapMin = px(WALL_PAIR_GAP_MIN_M), gapMax = px(WALL_PAIR_GAP_MAX_M);
  const scanGap = px(LINE_GAP_M), reach = px(WALL_PAIR_SIDE_M);
  for (const horizontal of [true, false]) {
    const axis = horizontal ? "x" : "y";
    const along = runLengths(bridgeInkRuns(ink, c, horizontal, scanGap), c, axis);
    const across = runLengths(ink, c, horizontal ? "y" : "x");
    const line = ink.map((value, p) => value && along[p] >= minLen && across[p] >= minLine && across[p] <= maxLine ? 1 : 0);
    const band = new Uint8Array(ink.length);
    const lines = horizontal ? c.w : c.h, length = horizontal ? c.h : c.w, stride = horizontal ? c.w : 1;
    for (let ln = 0; ln < lines; ln++) {
      const base = horizontal ? ln : ln * c.w;
      let lastEnd = -1, chainStart = -1, chain = 0;
      const hasRoom = (edge: number, step: number) => {
        for (let d = 1; d <= reach; d++) {
          const i = edge + step * d;
          if (i < 0 || i >= length) break;
          const p = base + i * stride;
          if (foreign[p]) break;
          if (kept[p] && !ink[p]) return true;
        }
        return false;
      };
      const flush = () => {
        if (chain < 2 || chain > WALL_PAIR_MAX_LINES || !hasRoom(chainStart, -1) || !hasRoom(lastEnd, 1)) return;
        for (let i = chainStart; i <= lastEnd; i++) if (foreign[base + i * stride]) return;
        for (let i = chainStart; i <= lastEnd; i++) band[base + i * stride] = 1;
      };
      let pos = 0;
      while (pos < length) {
        if (!line[base + pos * stride]) { pos++; continue; }
        const start = pos;
        while (pos < length && line[base + pos * stride]) pos++;
        const gap = start - lastEnd - 1;
        let clear = lastEnd >= 0 && gap >= gapMin && gap <= gapMax;
        for (let i = lastEnd + 1; clear && i < start; i++) {
          const p = base + i * stride;
          if (ink[p] || foreign[p]) clear = false;
        }
        if (clear) chain++;
        else {
          flush();
          chainStart = start;
          chain = 1;
        }
        lastEnd = pos - 1;
      }
      flush();
    }
    const joined = bridgeInkRuns(band, c, horizontal, scanGap);
    const bandLen = runLengths(joined, c, axis);
    const cand = joined.map((value, p) => value && bandLen[p] >= minLen && !foreign[p] ? 1 : 0);
    const solid = close(cand, c.w, c.h, px(WALL_PAIR_FILL_M));
    for (let p = 0; p < solid.length; p++) if (foreign[p]) solid[p] = 0;
    const lab = label(solid, c.w, c.h, 1);
    const maxWidth = px(WALL_PAIR_MAX_WIDTH_M);
    const ok = new Uint8Array(lab.count + 1);
    for (let id = 1; id <= lab.count; id++) {
      const [bx0, by0, bx1, by1] = lab.boxes[id];
      const width = horizontal ? by1 - by0 + 1 : bx1 - bx0 + 1, long = horizontal ? bx1 - bx0 + 1 : by1 - by0 + 1;
      ok[id] = width <= maxWidth && long >= minLen && lab.areas[id] >= WALL_PAIR_MIN_FILL * width * long ? 1 : 0;
    }
    for (let p = 0; p < out.length; p++) if (ok[lab.labels[p]]) out[p] = 1;
  }
  return out;
}

/** Window frame: two outer lines, side jambs and parallel rails inside. */
export function windowBands(
  ink: Uint8Array, kept: Uint8Array, _foreign: Uint8Array, c: Crop, px: (m: number) => number,
): Uint8Array {
  const result = new Uint8Array(ink.length);
  const minWidth = px(1.55), maxWidth = px(2.7);
  const minDepth = px(0.27), maxDepth = px(0.54), floorReach = px(0.22), jambReach = px(0.10);
  for (const horizontal of [true, false]) {
    const w = horizontal ? c.w : c.h, h = horizontal ? c.h : c.w;
    const at = (x: number, y: number) => horizontal ? y * c.w + x : x * c.w + y;
    const rails = bridgeInkRuns(ink, c, horizontal, px(0.14));
    const prefix = new Uint16Array((w + 1) * h), rawPrefix = new Uint16Array(prefix.length);
    const pitch = w + 1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      prefix[y * pitch + x + 1] = prefix[y * pitch + x] + rails[at(x, y)];
      rawPrefix[y * pitch + x + 1] = rawPrefix[y * pitch + x] + ink[at(x, y)];
    }
    const coverage = (rows: Uint16Array, left: number, right: number, y: number) =>
      (rows[y * pitch + right + 1] - rows[y * pitch + left]) / (right - left + 1);
    for (let y = 0; y < h; y++) {
      let x = 0;
      while (x < w) {
        if (!rails[at(x, y)]) { x++; continue; }
        const left = x;
        while (x < w && rails[at(x, y)]) x++;
        const right = x - 1, width = x - left;
        if (width < minWidth || width > maxWidth || coverage(rawPrefix, left, right, y) < 0.7) continue;
        const inset = Math.round(width * 0.18), innerLeft = left + inset, innerRight = right - inset;
        // Both outer rails must reach both jambs. A short cabinet edge can look
        // like a second rail when most of its ink is clustered at just one end.
        const endSpan = Math.round(width / 3);
        const reachesBothJambs = (yy: number) =>
          coverage(rawPrefix, left, left + endSpan - 1, yy) >= 0.35 &&
          coverage(rawPrefix, right - endSpan + 1, right, yy) >= 0.35;
        if (!reachesBothJambs(y)) continue;
        for (const step of [-1, 1]) {
          for (let depth = minDepth; depth <= maxDepth; depth++) {
            const end = y + step * depth;
            if (end < 0 || end >= h || coverage(prefix, left, right, end) < 0.75 ||
                coverage(rawPrefix, left, right, end) < 0.58 || !reachesBothJambs(end)) continue;
            const top = Math.min(y, end), bottom = Math.max(y, end);
            let tracks = 0, active = false;
            for (let yy = top + 1; yy < bottom; yy++) {
              const rail = coverage(prefix, innerLeft, innerRight, yy) >= 0.61 &&
                           coverage(rawPrefix, innerLeft, innerRight, yy) >= 0.47;
              if (rail && !active) tracks++;
              active = rail;
            }
            if (tracks < 3) continue;
            const jamb = (edge: number) => {
              let support = 0, best = edge;
              for (let xx = Math.max(0, edge - jambReach); xx <= Math.min(w - 1, edge + jambReach); xx++) {
                let hits = 0;
                for (let yy = top; yy <= bottom; yy++) hits += ink[at(xx, yy)];
                if (hits > support) { support = hits; best = xx; }
              }
              return { best, support: support / (depth + 1) };
            };
            const l = jamb(left), r = jamb(right);
            if (l.support < 0.65 || r.support < 0.65) continue;
            let floor = 0;
            for (let x = innerLeft; x <= innerRight; x++) {
              for (let d = 1; d <= floorReach; d++) {
                if ((top >= d && kept[at(x, top - d)]) || (bottom + d < h && kept[at(x, bottom + d)])) {
                  floor++; break;
                }
              }
            }
            if (floor < (innerRight - innerLeft + 1) * 0.66) continue;
            const strokeNear = (x: number, y: number) => {
              for (let dx = -px(0.04); dx <= px(0.04); dx++)
                if (x + dx >= 0 && x + dx < w && ink[at(x + dx, y)]) return true;
              return false;
            };
            // A weak outer sill can sit beyond the last well-read rail. Extend only while
            // both jambs continue and the scan confirms another cross-stroke.
            const edge = (start: number, delta: number) => {
              let last = start;
              for (let d = 1; d <= px(0.13); d++) {
                const yy = start + delta * d;
                if (yy < 0 || yy >= h || !strokeNear(l.best, yy) || !strokeNear(r.best, yy)) break;
                if (coverage(prefix, l.best, r.best, yy) >= 0.82 &&
                    coverage(rawPrefix, l.best, r.best, yy) >= 0.6) last = yy;
              }
              return last;
            };
            const outerTop = edge(top, -1), outerBottom = edge(bottom, 1);
            // In a cabinet run the two long outlines continue together past a divider.
            // A window can meet a continuous wall edge, but its two rails end at the jamb.
            const railContinues = (x: number, y: number, direction: number) => {
              const start = px(0.055), end = px(0.49), tolerance = px(0.055);
              let hits = 0;
              for (let d = start; d <= end; d++) {
                const xx = x + d * direction;
                if (xx < 0 || xx >= w) break;
                for (let dy = -tolerance; dy <= tolerance; dy++) {
                  const yy = y + dy;
                  if (yy >= 0 && yy < h && ink[at(xx, yy)]) { hits++; break; }
                }
              }
              return hits >= (end - start + 1) * 0.8;
            };
            if ((railContinues(l.best, outerTop, -1) && railContinues(l.best, outerBottom, -1)) ||
                (railContinues(r.best, outerTop, 1) && railContinues(r.best, outerBottom, 1))) continue;
            for (let yy = outerTop; yy <= outerBottom; yy++) {
              for (let xx = l.best; xx <= r.best; xx++) result[at(xx, yy)] = 1;
            }
          }
        }
      }
    }
  }
  return result;
}

/** Paired cells next to a large niche. Both belong to the floor on the apartment side. */
export function pairedBays(
  ink: Uint8Array, kept: Uint8Array, blocked: Uint8Array, c: Crop, px: (m: number) => number,
): Uint8Array {
  const lab = label(close(ink, c.w, c.h, px(0.045)), c.w, c.h, 0);
  const result = new Uint8Array(ink.length);
  const tolerance = px(0.06), floorReach = px(0.24), nicheReach = px(0.45);
  const cellMin = px(0.33), cellMax = px(0.77);
  const boxes = lab.boxes.flatMap(([x0, y0, x1, y1], id) => {
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    return id && x0 > 0 && y0 > 0 && x1 < c.w - 1 && y1 < c.h - 1 &&
      Math.min(w, h) >= cellMin && Math.max(w, h) <= px(1.55) && lab.areas[id] >= 0.65 * w * h
      ? [[x0, y0, x1, y1]] : [];
  });
  for (const transpose of [false, true]) {
    const W = transpose ? c.h : c.w, H = transpose ? c.w : c.h;
    const at = (x: number, y: number) => transpose ? x * c.w + y : y * c.w + x;
    const aligned = transpose ? boxes.map(([x0, y0, x1, y1]) => [y0, x0, y1, x1]) : boxes;
    for (const [x0, y0, x1, y1] of aligned) {
      const w = x1 - x0 + 1, h = y1 - y0 + 1;
      if (w > cellMax || h > cellMax || Math.min(w, h) < 0.62 * Math.max(w, h)) continue;
      for (const direction of [-1, 1]) {
        const divider = direction > 0 ? x1 + 1 : x0 - 1;
        const siblingStart = direction > 0 ? divider + 2 : divider - w - 1;
        const siblingEnd = siblingStart + w - 1;
        const left = Math.min(x0, siblingStart), right = Math.max(x1, siblingEnd);
        const outside = direction > 0 ? siblingEnd + 1 : siblingStart - 1;
        if (left <= tolerance || right >= W - tolerance - 1 || y0 <= tolerance || y1 >= H - tolerance - 1) continue;
        const edge = (fixed: number, start: number, end: number, horizontal: boolean) => {
          let hits = 0;
          for (let i = start; i <= end; i++) {
            for (let d = -tolerance; d <= tolerance; d++) {
              const a = fixed + d;
              if (ink[horizontal ? at(i, a) : at(a, i)]) { hits++; break; }
            }
          }
          return hits / (end - start + 1);
        };
        if (edge(divider, y0, y1, false) < 0.7 || edge(outside, y0, y1, false) < 0.7 ||
            edge(y0 - 1, left, right, true) < 0.72 || edge(y1 + 1, left, right, true) < 0.72) continue;
        for (const floor of [-1, 1]) {
          // The substantially larger cavity sits beside the two bays and extends away from the apartment.
          const niche = aligned.some(([a, b, z, t]) => {
            const gap = direction > 0 ? left - z - 1 : a - right - 1;
            return gap >= 0 && gap <= nicheReach && z - a + 1 >= w * 1.25 && t - b + 1 >= h * 1.12 &&
              Math.min(y1, t) - Math.max(y0, b) + 1 >= h * 0.25 &&
              floor * (b + t - y0 - y1) < 0;
          });
          if (!niche) continue;
          const floorEdge = floor > 0 ? y1 : y0;
          const sharesFloor = (a: number, b: number) => {
            let hits = 0;
            for (let x = a; x <= b; x++) for (let d = 1; d <= floorReach; d++) {
              const y = floorEdge + floor * d;
              if (y < 0 || y >= H || blocked[at(x, y)]) break;
              if (kept[at(x, y)]) { hits++; break; }
            }
            return hits >= (b - a + 1) * 0.5;
          };
          if (!sharesFloor(x0, x1) || !sharesFloor(siblingStart, siblingEnd)) continue;
          let clear = true;
          for (let y = y0; y <= y1 && clear; y++) for (let x = left; x <= right; x++) {
            if (blocked[at(x, y)]) { clear = false; break; }
          }
          if (!clear) continue;
          // Preserve the drawn outline and the centre seam; color the interior of each square.
          for (let y = y0; y <= y1; y++) for (let x = left; x <= right; x++) {
            const q = at(x, y);
            if (!ink[q] && (x >= x0 && x <= x1 || x >= siblingStart && x <= siblingEnd)) result[q] = 1;
          }
          break;
        }
      }
    }
  }
  return result;
}

/** Elongated furniture section next to a shorter cell along a wall. */
export function elongatedBayInteriors(
  ink: Uint8Array, kept: Uint8Array, foreign: Uint8Array, c: Crop, px: (m: number) => number,
): Uint8Array {
  const lab = label(close(ink, c.w, c.h, px(0.06)), c.w, c.h, 0);
  const result = new Uint8Array(ink.length);
  const tolerance = px(0.04), reach = px(0.19);
  const minWidth = px(1.65), maxWidth = px(2.65);
  for (const transpose of [false, true]) {
    const w = transpose ? c.h : c.w, h = transpose ? c.w : c.h;
    const at = (x: number, y: number) => transpose ? x * c.w + y : y * c.w + x;
    for (let id = 1; id <= lab.count; id++) {
      const [x0, y0, x1, y1] = lab.boxes[id];
      const [a, b, z, t] = transpose ? [y0, x0, y1, x1] : [x0, y0, x1, y1];
      const width = z - a + 1, depth = t - b + 1;
      if (width < px(0.38) || width > px(0.80) || depth < px(0.25) || depth > px(0.52) ||
          lab.areas[id] < 0.67 * width * depth || !kept[at((a + z) >> 1, (b + t) >> 1)]) continue;
      for (const direction of [-1, 1]) for (const side of [-1, 1]) {
        const near = direction > 0 ? z + 1 : a - 1;
        const edge = side > 0 ? b - 1 : t + 1;
        const stroke = (x: number, y: number, across: boolean) => {
          for (let d = -tolerance; d <= tolerance; d++) {
            const xx = across ? x + d : x, yy = across ? y : y + d;
            if (xx >= 0 && xx < w && yy >= 0 && yy < h && ink[at(xx, yy)]) return 1;
          }
          return 0;
        };
        let best: { far: number; other: number; score: number } | undefined;
        for (let span = minWidth; span <= maxWidth; span++) {
          const far = near + direction * span;
          if (far <= tolerance || far >= w - tolerance - 1) break;
          for (let d = px(0.23); d <= px(0.39); d++) {
            const other = edge + side * d;
            if (Math.min(edge, other) < reach || Math.max(edge, other) >= h - reach) continue;
            let cap = 0;
            for (let k = 1; k < d; k++) cap += stroke(far, edge + side * k, true);
            if (cap < 0.75 * (d - 1)) continue;
            let upper = 0, lower = 0, inside = 0, floor = 0, reverseFloor = 0, blocked = false;
            for (let k = 1; k < span; k++) {
              const x = near + direction * k;
              upper += stroke(x, edge, false);
              lower += stroke(x, other, false);
              const middle = at(x, edge + side * Math.floor(d / 2));
              if (foreign[middle]) { blocked = true; break; }
              inside += kept[middle];
              const beyond = at(x, other + side * reach), behind = at(x, edge - side * reach);
              floor += kept[beyond] && !foreign[beyond] ? 1 : 0;
              reverseFloor += kept[behind] && !foreign[behind] ? 1 : 0;
            }
            if (blocked || Math.min(upper, lower, inside, floor) < 0.78 * (span - 1) ||
                reverseFloor > 0.20 * (span - 1)) continue;
            const score = (upper + lower) / (span - 1) + cap / (d - 1);
            if (!best || score > best.score) best = { far, other, score };
          }
        }
        if (!best) continue;
        for (let x = Math.min(near, best.far) + 1; x < Math.max(near, best.far); x++) {
          for (let y = Math.min(edge, best.other) + 1; y < Math.max(edge, best.other); y++) {
            const p = at(x, y);
            if (!ink[p] && kept[p] && !foreign[p]) result[p] = 1;
          }
        }
      }
    }
  }
  return result;
}

/** Straightens local outlines while keeping room cores and labels in the original coordinate system. */
function deskewMask(
  ink: Uint8Array, kept: Uint8Array, foreign: Uint8Array, c: Crop, px: (m: number) => number, angle: number,
  detect: typeof doubleLineWalls,
): Uint8Array {
  const { w, h } = c;
  const rect = { cx: w / 2, cy: h / 2, w, h, angle };
  const turnedInk = new Uint8Array(ink.length);
  const turnedKept = new Uint8Array(ink.length);
  const turnedForeign = new Uint8Array(ink.length).fill(1);
  for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
    const [x, y] = inv(rect, u + 0.5, v + 0.5);
    if (x < 0 || y < 0 || x >= w || y >= h) continue;
    const source = Math.floor(y) * w + Math.floor(x), target = v * w + u;
    turnedInk[target] = ink[source];
    turnedKept[target] = kept[source];
    turnedForeign[target] = foreign[source];
  }
  const turnedWall = detect(turnedInk, turnedKept, turnedForeign, c, px);
  const wall = new Uint8Array(ink.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (foreign[p]) continue;
    const [u, v] = fwd(rect, x + 0.5, y + 0.5);
    if (u >= 0 && v >= 0 && u < w && v < h) wall[p] = turnedWall[Math.floor(v) * w + Math.floor(u)];
  }
  return wall;
}

/** Returns the owner map (apartment index or -1) at `disp` resolution. */
export function refineOwners(inp: RefineInput): RefineOutput {
  const { disp, gw, gh, G, baseOwner, nodeMask, exteriorMask, weakCore, stairMask, roomIdx, roomsOf, count, pairAngle = 0, wingAngles = [] } = inp;
  const W = disp.width, H = disp.height;
  const kx = W / gw, ky = H / gh;
  const P = G * Math.sqrt(kx * ky);
  const px = (m: number) => Math.max(1, Math.round(m * P));
  const lum = toLum(disp);
  const thr = inkThreshold(lum);
  const owner = new Int16Array(W * H).fill(-1);
  const room = new Int16Array(W * H).fill(-1);
  const cutWallOwner = new Int16Array(W * H).fill(-1);
  const bayInterior = new Uint8Array(W * H);
  const segCoarse: number[][] = Array.from({ length: count }, () => []);

  const boxes: number[][] = Array.from({ length: count }, () => [gw, gh, -1, -1]);
  for (let p = 0; p < baseOwner.length; p++) {
    const o = baseOwner[p];
    if (o < 0) continue;
    const x = p % gw, y = (p - x) / gw, b = boxes[o];
    if (x < b[0]) b[0] = x;
    if (y < b[1]) b[1] = y;
    if (x > b[2]) b[2] = x;
    if (y > b[3]) b[3] = y;
  }

  for (let i = 0; i < count; i++) {
    const b = boxes[i];
    if (b[2] < 0) continue;
    const m = px(CROP_MARGIN_M);
    const x0 = Math.max(0, Math.floor(b[0] * kx) - m), y0 = Math.max(0, Math.floor(b[1] * ky) - m);
    const x1 = Math.min(W, Math.ceil((b[2] + 1) * kx) + m), y1 = Math.min(H, Math.ceil((b[3] + 1) * ky) + m);
    const c: Crop = { x0, y0, w: x1 - x0, h: y1 - y0 };
    const n = c.w * c.h;
    const ink = new Uint8Array(n), own = new Uint8Array(n), other = new Uint8Array(n), stairs = new Uint8Array(n);
    const exterior = new Uint8Array(n);
    const blockedBays = new Uint8Array(n);
    const seedRoom = new Int16Array(n).fill(-1);
    for (let y = 0; y < c.h; y++) {
      const gy = Math.min(gh - 1, Math.floor((y0 + y + 0.5) / ky));
      for (let x = 0; x < c.w; x++) {
        const gx = Math.min(gw - 1, Math.floor((x0 + x + 0.5) / kx));
        const p = y * c.w + x, o = baseOwner[gy * gw + gx];
        ink[p] = lum[(y0 + y) * W + x0 + x] < thr ? 1 : 0;
        if (o === i && !stairMask[gy * gw + gx]) { own[p] = 1; seedRoom[p] = roomIdx[gy * gw + gx] >= 0 ? roomIdx[gy * gw + gx] : roomsOf[i]; }
        else if (o >= 0 || nodeMask[gy * gw + gx]) other[p] = 1;
        if (stairMask[gy * gw + gx]) stairs[p] = 1;
        if (o >= 0 && o !== i) blockedBays[p] = 1;
        if (o < 0 && !stairs[p] && exteriorMask?.[gy * gw + gx]) exterior[p] = 1;
      }
    }

    const S = structuralWalls(ink, c, px);
    const foreign = new Uint8Array(n);
    for (let p = 0; p < n; p++) foreign[p] = stairs[p] || other[p] ? 1 : 0;
    if (!weakCore[i] && exterior.some(Boolean)) {
      recoverExteriorLeak(own, foreign, exterior, S, c, px(EXTERIOR_LEAK_SEAL_M), P);
    }
    // an unreliable core outside the building envelope (the coarse outline leaked past a wall) is foreign space
    if (weakCore[i]) {
      const outside = outsideOfEnvelope(S, c, px(SEAL_M));
      let ownN = 0, ownOut = 0;
      for (let p = 0; p < n; p++) if (own[p]) { ownN++; if (outside[p]) ownOut++; }
      if (ownOut > 0 && ownOut < MAX_OUTSIDE_SHARE * ownN) {
        // and no deeper than WEAK_WALL_BAND_M into the exterior wall (windows with thin frames are not in S)
        const dOut = edtSq(outside, c.w, c.h), band = px(WEAK_WALL_BAND_M) ** 2;
        for (let p = 0; p < n; p++) {
          if (outside[p]) { own[p] = 0; foreign[p] = 1; }
          else if (own[p] && dOut[p] <= band) own[p] = 0;
        }
      }
    }
    dropNicheSpecks(own, foreign, ink, c, px);
    const part = partitions(S, c, px);
    const dF = edtSq(foreign, c.w, c.h), dO = edtSq(own, c.w, c.h);
    const between = betweenOwn(own, c, px(PARTITION_M));
    const tw2 = px(WALL_THICKNESS_M) ** 2, thick = px(THICK_WALL_M);
    const halo = dilate(own, c.w, c.h, px(HALO_M));
    const attach = dilate(own, c.w, c.h, px(ATTACH_M));
    const nearForeign = dilate(foreign, c.w, c.h, 2);
    // the core (coarse grid) may also reach into the exterior wall: window niches, the coarse outline of an open-sided apartment
    // internal partitions (between rooms of the same apartment) are excluded only along the actual ink line: the cavity between
    // double lines is part of the rooms and is painted (as in the reference); next to foreign space, the whole wall
    const wallInk = close(S.map((v, p) => (v && ink[p] ? 1 : 0)), c.w, c.h, px(WALL_INK_CLOSE_M));
    const wallOf = (p: number) =>
      S[p] === 1 &&
      (dF[p] <= tw2 ||
        (!own[p] && Math.sqrt(dF[p]) + Math.sqrt(dO[p]) <= thick) ||
        ((part[p] === 1 || (!own[p] && between[p] === 1)) && wallInk[p] === 1));
    const free = new Uint8Array(n);
    for (let p = 0; p < n; p++) free[p] = foreign[p] || wallOf(p) ? 0 : 1;
    // furniture, cells, thin partitions: clusters of free pixels outside the core halo
    const rest = new Uint8Array(n);
    for (let p = 0; p < n; p++) rest[p] = free[p] && !halo[p] ? 1 : 0;
    const cl = label(rest, c.w, c.h, 1);
    const good = new Uint8Array(cl.count + 1).fill(1);
    const attached = new Uint8Array(cl.count + 1);
    for (let id = 1; id <= cl.count; id++) {
      const [bx0, by0, bx1, by1] = cl.boxes[id];
      if (bx0 === 0 || by0 === 0 || bx1 === c.w - 1 || by1 === c.h - 1 || cl.areas[id] > MAX_CLUSTER_M2 * P * P) good[id] = 0;
    }
    const contactPx = new Float64Array(cl.count + 1);
    for (let p = 0; p < n; p++) {
      const id = cl.labels[p];
      if (!id) continue;
      if (nearForeign[p]) good[id] = 0;
      if (attach[p]) { attached[id] = 1; contactPx[id]++; }
    }
    for (let id = 1; id <= cl.count; id++)
      if (cl.areas[id] > BIG_CLUSTER_M2 * P * P && contactPx[id] / cl.areas[id] < MIN_CONTACT_FRACTION) good[id] = 0;
    const passable = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
      if (own[p]) passable[p] = wallOf(p) ? 0 : 1;
      else if (halo[p]) passable[p] = free[p];
      else if (good[cl.labels[p]] && attached[cl.labels[p]] && cl.labels[p]) passable[p] = 1;
    }
    const smooth = open(passable, c.w, c.h, px(SMOOTH_M));
    const ok = keepComponents(smooth, erode(own, c.w, c.h, px(0.06)), nearForeign, c);
    const lab = ok.lab;
    const kept = new Uint8Array(n);
    for (let p = 0; p < n; p++) kept[p] = lab.labels[p] && ok.keep[lab.labels[p]] ? 1 : 0;
    const keptPre = new Uint8Array(kept);
    // bubbles between furniture (shaft, wardrobes) are merged into a solid fill without entering walls or foreign space
    const sealed = FURNITURE_FILL_M > 0 ? close(kept, c.w, c.h, px(FURNITURE_FILL_M)) : kept;
    // double-line cavities between two areas of an apartment (pockets by a wardrobe, worktops) are furniture too, even next to foreign space
    const bridged = betweenOwn(kept, c, px(FURNITURE_FILL_M));
    for (let p = 0; p < n; p++) {
      if (!sealed[p] || kept[p] || foreign[p] || (part[p] && wallInk[p])) continue;
      if (dF[p] > tw2 || (S[p] && bridged[p])) kept[p] = 1;
    }
    // closed holes (shaft, bathtub, outlined wardrobes): not walls and not foreign space, so furniture, painted
    const holes = label(kept, c.w, c.h, 0);
    const holeBad = new Uint8Array(holes.count + 1);
    for (let id = 1; id <= holes.count; id++) {
      const [bx0, by0, bx1, by1] = holes.boxes[id];
      if (bx0 === 0 || by0 === 0 || bx1 === c.w - 1 || by1 === c.h - 1) holeBad[id] = 1;
      if (holes.areas[id] > HOLE_MAX_M2 * P * P || holes.areas[id] < HOLE_MIN_M2 * P * P) holeBad[id] = 1;
    }
    for (let p = 0; p < n; p++) if (holes.labels[p] && foreign[p]) holeBad[holes.labels[p]] = 1;
    for (let p = 0; p < n; p++) if (holes.labels[p] && !holeBad[holes.labels[p]]) kept[p] = 1;
    fillFixtureGaps(kept, keptPre, nearForeign, part, c, px(FIXTURE_GAP_M));
    const { fixture, outlines } = rectangularFixtures(ink, kept, foreign, c, px);
    const partition = partitionLines(S, ink, part, between, foreign, c, px);
    const pairs = pairAngle
      ? deskewMask(ink, kept, foreign, c, px, pairAngle, doubleLineWalls)
      : doubleLineWalls(ink, kept, foreign, c, px);
    const elongatedBays = new Uint8Array(n);
    for (const angle of wingAngles) {
      const diagonal = deskewMask(ink, kept, foreign, c, px, angle, doubleLineWalls);
      const interiors = deskewMask(ink, kept, foreign, c, px, angle, elongatedBayInteriors);
      for (let p = 0; p < n; p++) {
        if (diagonal[p]) pairs[p] = 1;
        if (interiors[p]) elongatedBays[p] = 1;
      }
    }
    for (let p = 0; p < n; p++) if (pairs[p]) partition[p] = 1;
    // The coarse stairwell mask may cover the edge of these closed cells.
    // Only their outline confirmed by ink and floor is restored, without neighbouring apartments.
    const bays = pairAngle
      ? deskewMask(ink, kept, blockedBays, c, px, pairAngle, pairedBays)
      : pairedBays(ink, kept, blockedBays, c, px);
    const cornerFixtures = exterior.some(Boolean)
      ? recoverCornerFixtures(ink, kept, exterior, foreign, c, px)
      : undefined;
    const windows = pairAngle
      ? deskewMask(ink, kept, new Uint8Array(n), c, px, pairAngle, windowBands)
      : windowBands(ink, kept, foreign, c, px);
    const wallPixels: number[] = [];
    const dKeep = edtSq(kept, c.w, c.h);
    const out2 = px(OUTSET_M) ** 2;
    for (let p = 0; p < n; p++) {
      if (!kept[p] && !foreign[p] && dKeep[p] <= out2 && wallOf(p) && dF[p] <= tw2) kept[p] = 1;
    }
    squareCorners(kept, foreign, exterior, own, c, dKeep,
      px(CORNER_REACH_M), px(CORNER_EDGE_M), px(CORNER_EDGE_TOLERANCE_M));
    for (let y = 0; y < c.h; y++)
      for (let x = 0; x < c.w; x++) {
        const p = y * c.w + x;
        const q = (y0 + y) * W + x0 + x;
        if ((pairs[p] || windows[p]) && cutWallOwner[q] < 0) cutWallOwner[q] = i;
        const cabinetOutline = outlines[p] && !foreign[p] && (own[p] || between[p]);
        if ((kept[p] || fixture[p] || bays[p] || cornerFixtures?.[p] || cabinetOutline) && owner[q] < 0) {
          owner[q] = i;
          if (elongatedBays[p] && !windows[p] && !pairs[p]) bayInterior[q] = 1;
          if (windows[p] || pairs[p] || (partition[p] && !bays[p] && !cabinetOutline)) wallPixels.push(q);
        }
      }
    // Room topology is given by the cores. Walls are excluded after splitting so small gaps do not create new rooms.
    segCoarse[i] = splitRooms(i, owner, room, seedRoom, keptPre, c, W, P);
    for (const q of wallPixels) {
      owner[q] = -1;
      room[q] = -1;
    }
  }
  return { owner, room, cutWallOwner, bayInterior, segCoarse };
}

export interface RefineOutput {
  /** apartment index per frame pixel (display resolution), -1 = none */
  owner: Int16Array;
  /** room segment index within the apartment, -1 = none */
  room: Int16Array;
  /** Apartment for which a partition or window frame was confirmed, or -1. */
  cutWallOwner: Int16Array;
  /** Confirmed interior furniture pixels for merging with rotated blocks. */
  bayInterior: Uint8Array;
  /** for each apartment and segment: index of the most-overlapped coarse room (labels come from it), -1 = none */
  segCoarse: number[][];
}

/** Room core radius: a fill cut by doors (up to ~1 m) splits into rooms. */
const ROOM_CORE_M = 0.45;
const MIN_ROOM_CORE_M2 = 0.2;

/**
 * Splits an apartment fill into rooms: seeds are the eroded fill (door openings break connectivity), then each pixel
 * goes to the seed nearest by path. Room borders follow door openings; furniture and halo belong to the adjacent room.
 */
function splitRooms(apt: number, owner: Int16Array, room: Int16Array, seedRoom: Int16Array, seedMask: Uint8Array, c: Crop, W: number, P: number): number[] {
  const n = c.w * c.h;
  const idxOf = (p: number) => (c.y0 + Math.floor(p / c.w)) * W + c.x0 + (p % c.w);
  const mine = new Uint8Array(n);
  for (let p = 0; p < n; p++) if (owner[idxOf(p)] === apt) mine[p] = 1;
  const seedSrc = new Uint8Array(n);
  for (let p = 0; p < n; p++) seedSrc[p] = mine[p] && seedMask[p] ? 1 : 0;
  const core = erode(seedSrc, c.w, c.h, Math.max(1, Math.round(ROOM_CORE_M * P)));
  const lab = label(core, c.w, c.h, 1);
  const seg = new Int16Array(lab.count + 1).fill(-1);
  const coarse: number[] = [];
  for (let id = 1; id <= lab.count; id++) {
    if (lab.areas[id] < MIN_ROOM_CORE_M2 * P * P) continue;
    seg[id] = coarse.length;
    coarse.push(-1);
  }
  // most-overlapped coarse room per segment
  const votes = coarse.map(() => new Map<number, number>());
  for (let p = 0; p < n; p++) {
    const sg = seg[lab.labels[p]];
    if (sg >= 0 && seedRoom[p] >= 0) votes[sg].set(seedRoom[p], (votes[sg].get(seedRoom[p]) ?? 0) + 1);
  }
  votes.forEach((m, j) => { let best = -1, bc = 0; for (const [k, v] of m) if (v > bc) { best = k; bc = v; } coarse[j] = best; });
  const queue = new Int32Array(n);
  let qh = 0, qt = 0;
  const res = new Int16Array(n).fill(-1);
  for (let p = 0; p < n; p++) {
    const sg = seg[lab.labels[p]];
    if (mine[p] && sg >= 0) { res[p] = sg; queue[qt++] = p; }
  }
  while (qh < qt) {
    const p = queue[qh++];
    const x = p % c.w;
    for (const q of [x > 0 ? p - 1 : -1, x < c.w - 1 ? p + 1 : -1, p >= c.w ? p - c.w : -1, p + c.w < n ? p + c.w : -1]) {
      if (q < 0 || !mine[q] || res[q] >= 0) continue;
      res[q] = res[p];
      queue[qt++] = q;
    }
  }
  const extra = coarse.length;
  for (let p = 0; p < n; p++) if (mine[p]) room[idxOf(p)] = res[p] >= 0 ? res[p] : extra;
  return coarse;
}
