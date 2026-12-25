// Near field of a line grating lit by a distant point of light. Lengths in mm unless a name says nm.
export const FAR = 6096;        // twenty feet, grating to point of light
export const OPEN = 0.35;       // open part of each period, assumed
export const ORDERS = 12;       // diffraction orders on each side that the lens gathers, assumed
export const HALF = 24;         // samples in half a period; the pattern is symmetric about each slit
const PI = Math.PI;

// Light from a near point spreads the pattern: the field at z equals that of parallel light at this shorter distance, enlarged by (FAR + z) / FAR.
export const parallel = (z, far = FAR) => z * far / (z + far);
export const order = (m, open = OPEN) => (m ? Math.sin(PI * m * open) / (PI * m) : open);

/** Intensity over half a period from the middle of a slit (index 0) to the middle of a bar (HALF).
 *  Every order is propagated with its own phase and the complex amplitudes are added. Full light = 1. */
const COS = new Map();
function cosines(M, H) {
  const k = `${M},${H}`; if (!COS.has(k)) COS.set(k, Float64Array.from({ length: (M + 1) * (H + 1) }, (_, i) => Math.cos(PI * Math.floor(i / (H + 1)) * (i % (H + 1)) / H)));
  return COS.get(k);
}
export function near(z, nm, period, { orders = ORDERS, half = HALF, far = FAR, open = OPEN } = {}) {
  const l = nm * 1e-6, zp = parallel(z, far), C = cosines(orders, half), re = new Float64Array(half + 1), im = new Float64Array(half + 1);
  for (let m = 0; m <= orders; m++) {
    const s2 = (m * l / period) ** 2, ph = -2 * PI * zp / l * s2 / (1 + Math.sqrt(1 - s2)), a = order(m, open) * (m ? 2 : 1), c = a * Math.cos(ph), s = a * Math.sin(ph);
    for (let j = 0, k = m * (half + 1); j <= half; j++, k++) { re[j] += c * C[k]; im[j] += s * C[k]; }
  }
  return re.map((v, j) => v * v + im[j] * im[j]);
}
/** A source of width `size` smears the pattern by size z / FAR. Returns the smeared half period. */
export function smear(I, z, size, period, far = FAR) {
  const w = size * z / (period * (z + far)); if (w < 1e-3) return I; // in periods
  const H = I.length - 1, C = cosines(H, H), out = new Float64Array(H + 1);
  for (let n = 0; n <= H; n++) {
    let a = 0; for (let j = 0; j <= H; j++) a += I[j] * C[n * (H + 1) + j] * (j % H ? 1 : 0.5);
    a *= (n % H ? 2 : 1) / H * Math.sin(PI * n * w) / (PI * n * w || 1); if (!n) { a = 0; for (let j = 0; j <= H; j++) a += I[j] * (j % H ? 1 : 0.5) / H; }
    for (let j = 0; j <= H; j++) out[j] += a * C[n * (H + 1) + j];
  }
  return out;
}

// Eye: CIE 1931 colour matching, fitted by Wyman, Sloan and Shirley (2013)
const lobe = (x, a, m, s, t) => a * Math.exp(-0.5 * ((x - m) / (x < m ? s : t)) ** 2);
export const eye = (l) => [lobe(l, 1.056, 599.8, 37.9, 31) + lobe(l, 0.362, 442, 16, 26.7) + lobe(l, -0.065, 501.1, 20.4, 26.2), lobe(l, 0.821, 568.8, 46.9, 40.5) + lobe(l, 0.286, 530.9, 16.3, 31.1), lobe(l, 1.217, 437, 11.8, 36) + lobe(l, 0.681, 459, 26, 13.8)];
const screen = ([X, Y, Z]) => [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.204 * Y + 1.057 * Z];
export const sun = (l) => (560 / l) ** 5 * (Math.exp(14387768.8 / (560 * 5778)) - 1) / (Math.exp(14387768.8 / (l * 5778)) - 1);
const BANDS = Array.from({ length: 31 }, (_, i) => 400 + 10 * i).map((l) => ({ l, w: screen(eye(l)).map((v) => v * sun(l)) }));
const WHITE = [0, 1, 2].map((c) => BANDS.reduce((s, b) => s + b.w[c], 0));
/** Colours over half a period as linear red, green, blue; full sunlight = 1, 1, 1. */
export function colours(z, period, size) {
  const out = [0, 1, 2].map(() => new Float64Array(HALF + 1));
  for (const { l, w } of BANDS) { const I = near(z, l, period); for (let c = 0; c < 3; c++) for (let j = 0; j <= HALF; j++) out[c][j] += w[c] / WHITE[c] * I[j]; }
  return out.map((v) => smear(v, z, size, period));
}

// Reading: lens distance z at the n-th return, as a multiple of period squared over wavelength
export const ratio = (z, n, nm, period) => parallel(z) / n * nm * 1e-6 / period ** 2;
export const repeat = (nm, period) => { const l = nm * 1e-6; return l / (1 - Math.sqrt(1 - (l / period) ** 2)); }; // parallel light, exact
export function mean(v, setting = 0.01) { // error: scatter, or one percent setting error per reading if that is larger
  const n = v.length, m = v.reduce((a, b) => a + b, 0) / n, sd = n > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (n - 1)) : 0;
  return { m, err: Math.max(sd, setting * m) / Math.sqrt(n) };
}
