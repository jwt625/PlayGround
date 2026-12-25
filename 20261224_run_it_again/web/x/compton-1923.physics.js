// Compton scattering seen with a calcite crystal. Wavelengths in angstrom, glancing angles in degrees unless named otherwise.
export const H = 6.62607015e-34, ME = 9.1093837e-31, C = 299792458, HMC = (H / (ME * C)) * 1e10;
export const D = 3.029;                              // spacing of calcite planes (standard value)
export const KA1 = 0.7093, KA2 = 0.71359, KB = 0.63229; // molybdenum lines, modern values
export const KA = (2 * KA1 + KA2) / 3;               // centre of the K-alpha pair, strengths 2 to 1
export const RANGE = [5.8, 7.6], STEP = 0.02;        // crystal settings
// Assumed, since the paper does not give them:
export const SLIT = 0.025;                           // spread of glancing angle let through by the slits, rms
export const ACCEPT = 2;                             // spread of scattering angle, rms
export const MOTION = 0.6 / 137.036;                 // rms momentum of the electrons in graphite along one direction, over mc
export const UNSHIFTED = { 0: 1, 45: 0.35, 90: 0.3, 135: 0.25 }; // share of the line that keeps its wavelength
export const FLAT = 0.08;                            // even background, share of the peak

const rad = Math.PI / 180;
export const glancing = (l) => Math.asin(l / (2 * D)) / rad;
export const wavelength = (g) => 2 * D * Math.sin(g * rad);
export const shift = (angle) => HMC * (1 - Math.cos(angle * rad));
export const keV = (l) => 12.39842 / l;
/** Direction of the struck electron, degrees from the beam. */
export const recoil = (l, angle) => Math.atan(1 / ((1 + keV(l) / 510.999) * Math.tan((angle * rad) / 2))) / rad;

/** Extra spread, in angstrom rms, of the shifted line: motion of the electrons and range of angles. */
export function spread(l, angle) {
  if (!angle) return 0;
  return Math.hypot(2 * l * Math.sin((angle * rad) / 2) * MOTION, HMC * Math.sin(angle * rad) * ACCEPT * rad);
}
/** Shape of one line with its centre at wavelength l, height about 1, at crystal setting g. */
function shape(g, l, extra) {
  const c = glancing(l), wide = extra / (2 * D * Math.cos(c * rad)) / rad, s = Math.hypot(SLIT, wide);
  return (SLIT / s) * Math.exp(-((g - c) ** 2) / (2 * s * s));
}
/** The K-alpha pair with its centre moved to l. */
export const pair = (g, l, angle) => { const e = angle ? spread(l, angle) : 0; return (2 * shape(g, l + KA1 - KA, e) + shape(g, l + KA2 - KA, e)) / 2; };

/** Relative intensity in the chamber at crystal setting g; angle 0 is the direct beam. */
export function intensity(g, angle) {
  const u = UNSHIFTED[angle], s = shift(angle), beta = (l, a) => 0.2 * shape(g, l, a ? spread(l, a) : 0) * 1.5;
  let v = FLAT + u * (pair(g, KA, 0) + beta(KB, 0));
  if (angle) v += (1 - u) * (pair(g, KA + s, angle) + beta(KB + s, angle));
  return v;
}

/**
 * Heights of an unshifted line at l0 and a shifted one at l1, on an even background, that fit the data best.
 * bins: [g, sum, exposure]. Returns a function of g, and the misfit.
 */
export function fitLines(bins, l0, l1, angle) {
  const from = glancing(KA) - 0.24, use = bins.filter((b) => b[2] > 0 && b[0] > from), f = angle ? [() => 1, (g) => pair(g, l0, 0), (g) => pair(g, l1, angle)] : [() => 1, (g) => pair(g, l1, 0)], n = f.length;
  if (use.length < n + 2) return null;
  const A = Array.from({ length: n }, () => Array(n + 1).fill(0));
  for (const [g, sum, t] of use) { const y = sum / t, w = (t * t) / (sum + 4), v = f.map((q) => q(g)); for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i][j] += w * v[i] * v[j]; A[i][n] += w * v[i] * y; } }
  for (let i = 0; i < n; i++) { let p = i; for (let k = i; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; if (Math.abs(A[i][i]) < 1e-9) return null; for (let k = 0; k < n; k++) if (k !== i) { const m = A[k][i] / A[i][i]; for (let j = i; j <= n; j++) A[k][j] -= m * A[i][j]; } }
  const h = A.map((r, i) => Math.max(0, r[n] / r[i])), at = (g) => h.reduce((t, q, i) => t + q * f[i](g), 0);
  return { at, heights: h, misfit: use.reduce((t, [g, sum, e]) => t + ((sum / e - at(g)) ** 2 * e * e) / (sum + 4), 0) };
}

export const SETTING = 0.0005; // angstrom; how well a line can be placed
/** Shift for 1 - cos(angle) = 1, i.e. at 90 degrees, from points [angle, shift]: a line through the origin. */
export function slope(points) {
  let a = 0, b = 0, m = 0; for (const [q, s] of points) { const x = 1 - Math.cos(q * rad); a += x * s; b += x * x; m += x; }
  const k = a / b, n = points.length, ss = points.reduce((t, [q, s]) => t + (s - k * (1 - Math.cos(q * rad))) ** 2, 0);
  return { value: k, err: Math.hypot(Math.max(SETTING / Math.sqrt(b), n > 1 ? Math.sqrt(ss / (n - 1) / b) : 0), (SETTING * m) / b) }; // last term: the unshifted line is common to all shifts
}
