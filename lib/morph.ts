/**
 * Minimal set of binary morphology operations on Uint8Array (1 = pixel set).
 * Everything is hand-written, without OpenCV, so the project runs on plain Node without native builds.
 */

const INF = 1e20;

/** 1D squared-distance transform (Felzenszwalb & Huttenlocher). */
function edt1d(f: Float32Array, n: number, d: Float32Array, v: Int32Array, z: Float32Array) {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s: number;
    while (true) {
      const p = v[k];
      s = (f[q] + q * q - (f[p] + p * p)) / (2 * q - 2 * p);
      if (s <= z[k] && k > 0) k--;
      else break;
    }
    if (s <= z[k]) {
      // k == 0
      v[0] = q;
      z[0] = -INF;
      z[1] = INF;
    } else {
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const p = v[k];
    d[q] = (q - p) * (q - p) + f[p];
  }
}

/**
 * Squared Euclidean distance from each pixel to the nearest source (src[i] == 1).
 */
export function edtSq(src: Uint8Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = src[i] ? 0 : INF;
  const m = Math.max(w, h);
  const f = new Float32Array(m);
  const d = new Float32Array(m);
  const v = new Int32Array(m);
  const z = new Float32Array(m + 1);
  // columns
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = out[y * w + x];
    edt1d(f, h, d, v, z);
    for (let y = 0; y < h; y++) out[y * w + x] = d[y];
  }
  // rows
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) f[x] = out[o + x];
    edt1d(f, w, d, v, z);
    for (let x = 0; x < w; x++) out[o + x] = d[x];
  }
  return out;
}

/** Dilation by a disc of radius r (px). */
export function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const d = edtSq(mask, w, h);
  const r2 = r * r;
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = d[i] <= r2 ? 1 : 0;
  return out;
}

/** Erosion by a disc of radius r (px). Outside the frame counts as 1. */
export function erode(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const inv = new Uint8Array(w * h);
  for (let i = 0; i < inv.length; i++) inv[i] = mask[i] ? 0 : 1;
  const d = edtSq(inv, w, h);
  const r2 = r * r;
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = d[i] > r2 ? 1 : 0;
  return out;
}

/** Closing (closes gaps up to 2r wide). */
export function close(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  return erode(dilate(mask, w, h, r), w, h, r);
}

export interface Labeling {
  labels: Int32Array; // 0 = background (mask == 0), 1..n = components
  count: number;
  areas: number[]; // index = id, areas[0] is unused
  /** Bounding boxes: [minX, minY, maxX, maxY] for each id (index 0 is unused). */
  boxes: number[][];
}

/** Connected components (4-connectivity) for pixels with mask == target. */
export function label(mask: Uint8Array, w: number, h: number, target = 1): Labeling {
  const labels = new Int32Array(w * h);
  const areas: number[] = [0];
  const boxes: number[][] = [[0, 0, 0, 0]];
  const stack = new Int32Array(w * h);
  let count = 0;
  for (let s = 0; s < w * h; s++) {
    if (mask[s] !== target || labels[s] !== 0) continue;
    count++;
    let sp = 0;
    stack[sp++] = s;
    labels[s] = count;
    let area = 0;
    let bx0 = w, by0 = h, bx1 = 0, by1 = 0;
    while (sp > 0) {
      const p = stack[--sp];
      area++;
      const x = p % w;
      const y = (p - x) / w;
      if (x < bx0) bx0 = x;
      if (x > bx1) bx1 = x;
      if (y < by0) by0 = y;
      if (y > by1) by1 = y;
      if (x > 0 && mask[p - 1] === target && labels[p - 1] === 0) {
        labels[p - 1] = count;
        stack[sp++] = p - 1;
      }
      if (x < w - 1 && mask[p + 1] === target && labels[p + 1] === 0) {
        labels[p + 1] = count;
        stack[sp++] = p + 1;
      }
      if (y > 0 && mask[p - w] === target && labels[p - w] === 0) {
        labels[p - w] = count;
        stack[sp++] = p - w;
      }
      if (y < h - 1 && mask[p + w] === target && labels[p + w] === 0) {
        labels[p + w] = count;
        stack[sp++] = p + w;
      }
    }
    areas.push(area);
    boxes.push([bx0, by0, bx1, by1]);
  }
  return { labels, count, areas, boxes };
}

/**
 * Fills holes in the mask: everything not connected to the frame edge through pixels outside the mask.
 * Returns a new mask.
 */
export function fillHoles(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(mask);
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  let sp = 0;
  const push = (p: number) => {
    if (!mask[p] && !seen[p]) {
      seen[p] = 1;
      stack[sp++] = p;
    }
  };
  for (let x = 0; x < w; x++) {
    push(x);
    push((h - 1) * w + x);
  }
  for (let y = 0; y < h; y++) {
    push(y * w);
    push(y * w + w - 1);
  }
  while (sp > 0) {
    const p = stack[--sp];
    const x = p % w;
    const y = (p - x) / w;
    if (x > 0) push(p - 1);
    if (x < w - 1) push(p + 1);
    if (y > 0) push(p - w);
    if (y < h - 1) push(p + w);
  }
  for (let i = 0; i < out.length; i++) if (!mask[i] && !seen[i]) out[i] = 1;
  return out;
}

/** Opening (removes protrusions/strips thinner than 2r). */
export function open(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  return dilate(erode(mask, w, h, r), w, h, r);
}

/**
 * Applies a morphology operation only within the mask's bounding box (with pad margin),
 * much faster than on the whole frame when the object is small.
 */
export function withCrop(
  mask: Uint8Array,
  w: number,
  h: number,
  pad: number,
  op: (m: Uint8Array, cw: number, ch: number) => Uint8Array,
): Uint8Array {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let p = 0; p < mask.length; p++) {
    if (!mask[p]) continue;
    const x = p % w, y = (p - x) / w;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  const out = new Uint8Array(w * h);
  if (x1 < 0) return out;
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad);
  x1 = Math.min(w - 1, x1 + pad); y1 = Math.min(h - 1, y1 + pad);
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
  const sub = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) sub[y * cw + x] = mask[(y + y0) * w + x + x0];
  const res = op(sub, cw, ch);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) if (res[y * cw + x]) out[(y + y0) * w + x + x0] = 1;
  return out;
}
