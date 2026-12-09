/**
 * Scale calibration from room areas printed on the plan ("B.F. 9.20 m²").
 *
 * For every room with exactly one label and a printed area, take the ratio of measured to printed area.
 * Wrongly split/merged rooms give outliers, so we find the densest cluster (±TOL) and take its median:
 * this is the systematic scale error (paper, DPI, scan shrinkage) that areas are multiplied by.
 */

export interface AreaSample {
  measured: number;
  printed: number;
}

export interface AreaCalibration {
  /** ratio of measured to printed area (cluster median) */
  factor: number;
  used: number;
  total: number;
}

const TOL = 0.05;
const MIN_USED = 4;
const MIN_AGREEMENT = 0.6;
/** Further from 1 than this is not shrinkage/rounding but a wrong scale: calibration is not applied (only the warning above). */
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

/** Area multiplier compensating for the systematic deviation; 1 if calibration is unreliable. */
export function areaCorrection(cal: AreaCalibration | null): number {
  if (!cal || Math.abs(cal.factor - 1) > MAX_DEVIATION) return 1;
  return 1 / cal.factor;
}
