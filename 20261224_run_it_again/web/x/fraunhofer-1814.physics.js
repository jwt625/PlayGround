// Slit, prism and theodolite telescope. Angles in radians, wavelengths in nm, lengths in mm.
import { sunlight, observer } from './young-1804.physics.js';
export const DEG = Math.PI / 180, SEC = DEG / 3600, APEX = 60 * DEG;
export const FAR = 24 * 304.8, APERTURE = 29.3; // slit to theodolite; telescope opening (13 lines)

/** Lead glass F2 (Schott, dispersion formula), standing in for his flint. */
export const index = (nm) => { const q = (nm / 1000) ** 2; return Math.sqrt(1 + (1.34533359 * q) / (q - 0.00997743871) + (0.209073176 * q) / (q - 0.0470450767) + (0.937357162 * q) / (q - 111.886764)); };
export const bend = (i, n) => i + Math.asin(n * Math.sin(APEX - Math.asin(Math.sin(i) / n))) - APEX;
export const evenIncidence = (n) => Math.asin(n * Math.sin(APEX / 2));
export function indexFrom(d, i) { let a = 1.3, b = 2; for (let k = 0; k < 50; k++) { const m = (a + b) / 2, s = m * Math.sin(APEX - Math.asin(Math.sin(i) / m)); if (s < 1 && bend(i, m) < d) a = m; else b = m; } return (a + b) / 2; }

/** Strong dark lines: name, wavelength, assumed full width at half depth (nm) and depth. */
export const LINES = [['B', 686.719, 0.5, 0.85], ['C', 656.281, 0.45, 0.92], ['a', 627.661, 0.4, 0.4], ['D', 589.592, 0.3, 0.94], ['D', 588.995, 0.33, 0.95], ['E', 527.039, 0.2, 0.88], ['b', 518.362, 0.18, 0.85], ['b', 517.27, 0.16, 0.82], ['b', 516.891, 0.1, 0.6], ['b', 516.733, 0.14, 0.75], ['', 495.761, 0.1, 0.5], ['F', 486.134, 0.2, 0.88], ['', 466.814, 0.09, 0.5], ['', 438.355, 0.1, 0.6], ['', 434.047, 0.18, 0.75], ['G', 430.79, 0.25, 0.85], ['', 410.175, 0.18, 0.75], ['H', 396.847, 1.1, 0.92], ['H', 393.366, 1.4, 0.94]];
export const LAMP = [589.592, 588.995];
/** Share of sunlight left by the lines. */
export function left(nm) { let t = 1; for (const [, at, w, d] of LINES) { const u = (2 * (nm - at)) / w; if (Math.abs(u) < 12) t *= 1 - d / (1 + u * u); } return t; }

/** Blur in the telescope besides the slit: the lens opening, and a prism off the equal-angle place, which shifts the focus of the slit 24 feet away. */
export const lensBlur = (nm) => (1.22 * nm * 1e-6) / APERTURE;
export function focusBlur(i, n) { const r = Math.asin(Math.sin(i) / n), s = APEX - r, o = Math.asin(n * Math.sin(s)), m = (Math.cos(i) * Math.cos(s)) / (Math.cos(r) * Math.cos(o)); return (APERTURE / FAR) * Math.abs(1 - 1 / (m * m)); }

/**
 * Light in the telescope against angle: `count` samples from bending `from`, `step` apart.
 * Returns {nm, rgb} with rgb linear, three values per sample.
 */
export function view({ i, slit, from, step, count, lamp = false }) {
  const pad = Math.ceil((slit / 2 + 60 * SEC + 700 * SEC) / step), n = count + 2 * pad, nm = new Float64Array(n), raw = new Float32Array(3 * n);
  // bending against wavelength, then turned round
  const L = [], B = []; for (let w = 380; w <= 720; w += 1) { L.push(w); B.push(bend(i, index(w))); }
  let k = L.length - 2; // bending falls with wavelength: walk from the red end
  for (let q = 0; q < n; q++) {
    const d = from + (q - pad) * step; while (k > 0 && B[k] < d) k--;
    const f = (d - B[k + 1]) / (B[k] - B[k + 1]), w = L[k + 1] + (L[k] - L[k + 1]) * f; nm[q] = f < -0.001 || f > 1.001 ? NaN : w; if (Number.isNaN(nm[q])) continue;
    const slope = (L[k + 1] - L[k]) / (B[k] - B[k + 1]) / 5000; let s = sunlight(w) * left(w) * slope;
    if (lamp) { s = 0; for (const at of LAMP) { const e = Math.abs(d - bend(i, index(at))) / step; if (e < 1) s += (1 - e) * 60 * SEC / step * 0.3; } }
    const [X, Y, Z] = observer(w); raw[3 * q] = s * Math.max(0, 3.2406 * X - 1.5372 * Y - 0.4986 * Z); raw[3 * q + 1] = s * Math.max(0, -0.9689 * X + 1.8758 * Y + 0.0415 * Z); raw[3 * q + 2] = s * Math.max(0, 0.0557 * X - 0.204 * Y + 1.057 * Z);
  }
  // three running means: slit, focus, lens
  const mid = nm[pad + (count >> 1)] || 550, sum = new Float64Array(n + 1);
  for (const width of [slit, focusBlur(i, index(mid)), 0.8 * lensBlur(mid)]) { const h = Math.min(pad - 1, width / step / 2); if (h < 0.3) continue;
    for (let c = 0; c < 3; c++) { for (let q = 0; q < n; q++) sum[q + 1] = sum[q] + raw[3 * q + c]; const at = (x) => { x = Math.max(0, Math.min(n - 1e-6, x)); const j = x | 0; return sum[j] + (x - j) * (sum[j + 1] - sum[j]); }; for (let q = 0; q < n; q++) raw[3 * q + c] = (at(q + 0.5 + h) - at(q + 0.5 - h)) / (2 * h); } }
  return { nm: nm.subarray(pad, pad + count), rgb: raw.subarray(3 * pad, 3 * (pad + count)) };
}
