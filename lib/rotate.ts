import type { RgbImage } from "./imageio";

/** Повернутий прямокутник у «геометричних» пікселях основного кадру. angle — напрямок «осі X» кадру (рад, y вниз). */
export interface Rect {
  cx: number;
  cy: number;
  w: number;
  h: number;
  angle: number;
}

export function fwd(r: Rect, x: number, y: number): [number, number] {
  const dx = x - r.cx, dy = y - r.cy;
  const c = Math.cos(r.angle), s = Math.sin(r.angle);
  return [dx * c + dy * s + r.w / 2, -dx * s + dy * c + r.h / 2];
}
export function inv(r: Rect, u: number, v: number): [number, number] {
  const du = u - r.w / 2, dv = v - r.h / 2;
  const c = Math.cos(r.angle), s = Math.sin(r.angle);
  return [r.cx + du * c - dv * s, r.cy + du * s + dv * c];
}
export function inside(r: Rect, x: number, y: number): boolean {
  const [u, v] = fwd(r, x, y);
  return u >= 0 && v >= 0 && u < r.w && v < r.h;
}

const wrap45 = (a: number) => {
  // у діапазон (−π/4, π/4]
  const q = Math.PI / 2;
  let t = (a + Math.PI / 4) % q;
  if (t < 0) t += q;
  return t - Math.PI / 4;
};

export interface RotatedCluster {
  /** орієнтація стін mod 90°, рад */
  psi: number;
  /** індекси «крайових» пікселів стін, що належать цьому кластеру */
  pts: Int32Array;
}

/**
 * Шукає ділянки плану, стіни яких повернуті відносно осей аркуша (діагональні крила).
 * Орієнтація оцінюється за градієнтом маски стін у плитках ~8 м методом подвоєних кутів (4θ).
 */
export function detectRotatedClusters(walls: Uint8Array, w: number, h: number, G: number): RotatedCluster[] {
  const ang = new Float32Array(w * h).fill(99);
  const T = Math.round(8 * G);
  const tw = Math.ceil(w / T), th = Math.ceil(h / T);
  const C = new Float64Array(tw * th), S = new Float64Array(tw * th), N = new Float64Array(tw * th);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!walls[p]) continue;
      const gx = walls[p + 1] - walls[p - 1];
      const gy = walls[p + w] - walls[p - w];
      if (gx === 0 && gy === 0) continue;
      const th4 = Math.atan2(gy, gx);
      ang[p] = wrap45(th4);
      const t = Math.floor(y / T) * tw + Math.floor(x / T);
      C[t] += Math.cos(4 * th4);
      S[t] += Math.sin(4 * th4);
      N[t]++;
    }
  }
  const phi = new Float64Array(tw * th).fill(NaN);
  const rot = new Uint8Array(tw * th);
  for (let t = 0; t < tw * th; t++) {
    if (N[t] < 300) continue;
    const R = Math.hypot(C[t], S[t]) / N[t];
    if (R < 0.3) continue;
    phi[t] = Math.atan2(S[t], C[t]) / 4;
    if (Math.abs(phi[t]) >= (9 * Math.PI) / 180) rot[t] = 1;
  }
  // групуємо суміжні повернуті плитки зі схожим кутом
  const group = new Int32Array(tw * th).fill(-1);
  const clusters: RotatedCluster[] = [];
  let gid = 0;
  for (let t0 = 0; t0 < tw * th; t0++) {
    if (!rot[t0] || group[t0] >= 0) continue;
    const members: number[] = [];
    const st = [t0];
    group[t0] = gid;
    while (st.length) {
      const t = st.pop()!;
      members.push(t);
      const tx = t % tw, ty = (t - tx) / tw;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const nx = tx + dx, ny = ty + dy;
          if (nx < 0 || ny < 0 || nx >= tw || ny >= th) continue;
          const q = ny * tw + nx;
          if (!rot[q] || group[q] >= 0) continue;
          if (Math.abs(wrap45(phi[q] - phi[t])) > (10 * Math.PI) / 180) continue;
          group[q] = gid;
          st.push(q);
        }
    }
    gid++;
    if (members.length < 3) continue;
    let sc = 0, ss = 0;
    for (const t of members) { sc += Math.cos(4 * phi[t]) * N[t]; ss += Math.sin(4 * phi[t]) * N[t]; }
    const psi = Math.atan2(ss, sc) / 4;
    const set = new Set(members);
    const pts: number[] = [];
    const tol = (7 * Math.PI) / 180;
    for (let p = 0; p < ang.length; p++) {
      const a = ang[p];
      if (a > 90) continue;
      const x = p % w, y = (p - x) / w;
      if (!set.has(Math.floor(y / T) * tw + Math.floor(x / T))) continue;
      if (Math.abs(wrap45(a - psi)) <= tol) pts.push(p);
    }
    if (pts.length >= 600) clusters.push({ psi, pts: Int32Array.from(pts) });
  }
  return clusters;
}

/** Уточнює кут крила за спільною проєкцією довгих стін. Піксельний градієнт дає грубий кут. */
export function refineClusterAngle(cluster: RotatedCluster, w: number, h: number): number {
  const { pts, psi } = cluster;
  const radius = Math.ceil(Math.hypot(w, h));
  const vertical = new Uint32Array(2 * radius + 1), horizontal = new Uint32Array(vertical.length);
  let best = psi, bestScore = -1;
  for (let step = -32; step <= 32; step++) {
    const angle = psi + step * Math.PI / 720;
    const cos = Math.cos(angle), sin = Math.sin(angle);
    vertical.fill(0);
    horizontal.fill(0);
    let score = 0;
    for (const p of pts) {
      const x = p % w, y = (p - x) / w;
      const u = radius + Math.round(x * cos + y * sin);
      const v = radius + Math.round(-x * sin + y * cos);
      score += vertical[u]++ + horizontal[v]++;
    }
    if (score > bestScore) { best = angle; bestScore = score; }
  }
  return best;
}

/** Прямокутник, що охоплює точки кластера в системі координат, повернутій на angle. */
export function rectFromPoints(pts: Int32Array, w: number, angle: number, marginPx: number): Rect {
  const n = pts.length;
  let ox = 0, oy = 0;
  for (let i = 0; i < n; i++) { ox += pts[i] % w; oy += Math.floor(pts[i] / w); }
  ox /= n; oy /= n;
  const c = Math.cos(angle), s = Math.sin(angle);
  const us = new Float32Array(n), vs = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const dx = (pts[i] % w) - ox, dy = Math.floor(pts[i] / w) - oy;
    us[i] = dx * c + dy * s;
    vs[i] = -dx * s + dy * c;
  }
  us.sort(); vs.sort();
  const lo = Math.floor(n * 0.01), hi = Math.min(n - 1, Math.ceil(n * 0.99));
  const u0 = us[lo] - marginPx, u1 = us[hi] + marginPx, v0 = vs[lo] - marginPx, v1 = vs[hi] + marginPx;
  const um = (u0 + u1) / 2, vm = (v0 + v1) / 2;
  return { cx: ox + um * c - vm * s, cy: oy + um * s + vm * c, w: u1 - u0, h: v1 - v0, angle };
}

/** Білінійна вибірка RGB. */
function bilinear(img: RgbImage, X: number, Y: number, out: number[]) {
  const x0 = Math.floor(X - 0.5), y0 = Math.floor(Y - 0.5);
  const fx = X - 0.5 - x0, fy = Y - 0.5 - y0;
  for (let ch = 0; ch < 3; ch++) {
    const g = (x: number, y: number) => {
      if (x < 0 || y < 0 || x >= img.width || y >= img.height) return 255;
      return img.data[(y * img.width + x) * 3 + ch];
    };
    out[ch] = (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy;
  }
}

/**
 * Вирівняний кадр: вирізає повернутий прямокутник r з зображення src (src = k пікселів на 1 геометричний піксель).
 * outScale — пікселів вихідного кадру на 1 геометричний піксель; при outScale=1 береться мінімум із 3×3 підвибірок
 * (зберігає тонкі лінії).
 */
export function sampleFrame(src: RgbImage, k: number, r: Rect, outScale: number): RgbImage {
  const W = Math.max(8, Math.round(r.w * outScale)), H = Math.max(8, Math.round(r.h * outScale));
  const data = new Uint8Array(W * H * 3);
  const tmp = [0, 0, 0];
  const c = Math.cos(r.angle), s = Math.sin(r.angle);
  const toSrc = (u: number, v: number): [number, number] => {
    const du = u - r.w / 2, dv = v - r.h / 2;
    return [(r.cx + du * c - dv * s) * k, (r.cy + du * s + dv * c) * k];
  };
  for (let V = 0; V < H; V++) {
    for (let U = 0; U < W; U++) {
      const o = (V * W + U) * 3;
      if (outScale <= 1.001) {
        let m0 = 255, m1 = 255, m2 = 255;
        for (const oy of [-1 / 3, 0, 1 / 3])
          for (const ox of [-1 / 3, 0, 1 / 3]) {
            const [X, Y] = toSrc((U + 0.5 + ox) / outScale, (V + 0.5 + oy) / outScale);
            const xi = Math.floor(X), yi = Math.floor(Y);
            if (xi < 0 || yi < 0 || xi >= src.width || yi >= src.height) continue;
            const q = (yi * src.width + xi) * 3;
            if (src.data[q] < m0) m0 = src.data[q];
            if (src.data[q + 1] < m1) m1 = src.data[q + 1];
            if (src.data[q + 2] < m2) m2 = src.data[q + 2];
          }
        data[o] = m0; data[o + 1] = m1; data[o + 2] = m2;
      } else {
        const [X, Y] = toSrc((U + 0.5) / outScale, (V + 0.5) / outScale);
        bilinear(src, X, Y, tmp);
        data[o] = tmp[0]; data[o + 1] = tmp[1]; data[o + 2] = tmp[2];
      }
    }
  }
  return { width: W, height: H, data };
}
