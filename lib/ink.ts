import type { RgbImage } from "./imageio";

function otsu(lum: Uint8Array): number {
  const hist = new Float64Array(256);
  for (let i = 0; i < lum.length; i++) hist[lum[i]]++;
  const tot = lum.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sB = 0,
    wB = 0,
    best = -1,
    thr = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = tot - wB;
    if (!wF) break;
    sB += t * hist[t];
    const mB = sB / wB;
    const mF = (sum - sB) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > best) {
      best = v;
      thr = t;
    }
  }
  return thr;
}

/**
 * «Темнота» пікселя: мінімум із каналів. Чорні, сірі й кольорові (червоні/сині) лінії дають малі значення,
 * а блідий папір — високі. Так бачимо й тонкі червоні лінії планів «новобудови».
 */
export function toLum(img: RgbImage): Uint8Array {
  const n = img.width * img.height;
  const lum = new Uint8Array(n);
  const d = img.data;
  for (let i = 0; i < n; i++) lum[i] = Math.min(d[3 * i], d[3 * i + 1], d[3 * i + 2]);
  return lum;
}

/** Рівень паперу: 85-й перцентиль яскравості. */
export function paperLevel(lum: Uint8Array): number {
  const hist = new Uint32Array(256);
  for (let i = 0; i < lum.length; i += 7) hist[lum[i]]++;
  let tot = 0;
  for (let i = 0; i < 256; i++) tot += hist[i];
  let acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= tot * 0.85) return i;
  }
  return 255;
}

/** Поріг «чорнила» (значення «темноти» нижче порога = лінія). Той самий для будь-якої роздільності. */
export function inkThreshold(lum: Uint8Array): number {
  const paper = paperLevel(lum);
  return Math.max(100, Math.min(paper - 28, Math.max(110, otsu(lum))));
}
