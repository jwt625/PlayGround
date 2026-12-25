// Light through moving water, out along one tube and back along the other. SI units.
export const C = 299792458, N = 1.3368, LAMBDA = 526e-9, L = 1.4875;
export const BORE = 5.3e-3, DIVISIONS = 5;   // tube diameter; micrometer divisions per fringe
export const SLOPE = -3.8e4;                 // dn/dlambda of water near 526 nm, per metre (assumed, from common tables)

/** Speed of light along water that moves at u: relativistic addition of speeds. */
export const speedIn = (u, n = N) => (C / n + u) / (1 + u / (n * C));

/** Share of the water's speed that light takes up, with dispersion (Lorentz) or without (Fresnel). */
export const share = (dispersion = true, n = N) => 1 - 1 / (n * n) - (dispersion ? (LAMBDA / n) * SLOPE : 0);

/** Fringe shift when light takes up the part f of the water speed u, against water at rest. */
export const shift = (u, f, n = N) => (4 * L * u * f * n * n) / (C * LAMBDA);

/** The same from transit times, without the first-order formula (no dispersion). */
export const exactShift = (u, n = N) => (2 * L * (1 / speedIn(-u, n) - 1 / speedIn(u, n)) * C) / LAMBDA;

/** Readings [[signed mean speed in m/s, position in fringes]]. Slope of the line gives the share; `axis` = speed on the axis over the mean. */
export function shareFrom(readings, axis = 1) {
  const n = readings.length, mu = readings.reduce((s, r) => s + r[0], 0) / n, mp = readings.reduce((s, r) => s + r[1], 0) / n;
  const suu = readings.reduce((s, r) => s + (r[0] - mu) ** 2, 0), k = readings.reduce((s, r) => s + (r[0] - mu) * (r[1] - mp), 0) / suu;
  const rss = readings.reduce((s, r) => s + (r[1] - mp - k * (r[0] - mu)) ** 2, 0), one = shift(1, 1) * axis;
  return { share: k / one, err: n > 2 ? Math.sqrt(rss / (n - 2) / suu) / one : null, slope: k, zero: mp - k * mu };
}
