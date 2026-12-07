/**
 * Калібрування масштабу за надрукованими на плані площами кімнат («B.F. 9.20 m²»).
 *
 * Для кожної кімнати з рівно одним підписом і надрукованою площею беремо відношення виміряної площі до надрукованої.
 * Хибно розрізані/склеєні кімнати дають викиди, тому шукаємо найщільніший кластер (±TOL) і беремо його медіану:
 * це системна похибка масштабу (папір, DPI, усадка скану), на яку множимо площі.
 */

export interface AreaSample {
  measured: number;
  printed: number;
}

export interface AreaCalibration {
  /** відношення виміряної площі до надрукованої (кластерна медіана) */
  factor: number;
  used: number;
  total: number;
}

const TOL = 0.05;
const MIN_USED = 4;
const MIN_AGREEMENT = 0.6;
/** Далі від 1 — це не усадка/округлення, а хибний масштаб: калібрування не застосовуємо (лише попередження вище). */
export const MAX_DEVIATION = 0.05;

export function estimateAreaFactor(samples: readonly AreaSample[]): AreaCalibration | null {
  const ratios = samples.filter((s) => s.printed > 3 && s.measured > 1).map((s) => s.measured / s.printed);
  if (ratios.length < MIN_USED) return null;
  let bestF = 1, bestN = 0;
  for (let f = 0.7; f <= 1.4; f *= 1.002) {
    const n = ratios.filter((r) => Math.abs(r / f - 1) < TOL).length;
    if (n > bestN) { bestN = n; bestF = f; }
  }
  const cluster = ratios.filter((r) => Math.abs(r / bestF - 1) < TOL).sort((a, b) => a - b);
  if (cluster.length < Math.max(MIN_USED, Math.ceil(ratios.length * MIN_AGREEMENT))) return null;
  const factor = (cluster[Math.floor((cluster.length - 1) / 2)] + cluster[Math.floor(cluster.length / 2)]) / 2;
  return { factor, used: cluster.length, total: ratios.length };
}

/** Множник на площі, що компенсує систематичне відхилення; 1, якщо калібрування не надійне. */
export function areaCorrection(cal: AreaCalibration | null): number {
  if (!cal || Math.abs(cal.factor - 1) > MAX_DEVIATION) return 1;
  return 1 / cal.factor;
}
