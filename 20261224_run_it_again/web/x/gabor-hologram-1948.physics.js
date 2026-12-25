// Waves in a beam of parallel light, on a square grid. Lengths in mm.
export const LAMBDA = 546.1e-6, N = 512, FIELD = 1.6, STEP = FIELD / N;  // green mercury line (assumed); width of the grid
export const OBJECT = 9, SPECK = 6.8;                                     // distance to the plate of the lettering and of the speck
export const SPECK_RADIUS = 0.009, SPECK_AT = [0.36, 0.42], COHERENCE = 0.1;

// in-place Fourier transform of rows or columns, radix 2; re and im hold n x n values
const cache = {};
function plan(n) {
  if (cache[n]) return cache[n]; const bits = Math.log2(n), rev = new Uint32Array(n), c = new Float64Array(n / 2), s = new Float64Array(n / 2);
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
  for (let i = 0; i < n / 2; i++) { c[i] = Math.cos((2 * Math.PI * i) / n); s[i] = Math.sin((2 * Math.PI * i) / n); }
  return (cache[n] = { rev, c, s, a: new Float64Array(n), b: new Float64Array(n) });
}
export function fft2(re, im, n, back = false) {
  const { rev, c, s, a, b } = plan(n), sign = back ? 1 : -1;
  for (const [step, jump] of [[1, n], [n, 1]]) for (let q = 0; q < n; q++) {
    const o = q * jump; for (let i = 0; i < n; i++) { const k = o + rev[i] * step; a[i] = re[k]; b[i] = im[k]; }
    for (let h = 1; h < n; h *= 2) { const t = n / (2 * h); for (let i = 0; i < n; i += 2 * h) for (let j = 0; j < h; j++) {
      const wr = c[j * t], wi = sign * s[j * t], p = i + j, r = p + h, x = a[r] * wr - b[r] * wi, y = a[r] * wi + b[r] * wr; a[r] = a[p] - x; b[r] = b[p] - y; a[p] += x; b[p] += y; } }
    for (let i = 0; i < n; i++) { const k = o + i * step; re[k] = a[i]; im[k] = b[i]; }
  }
  if (back) { const f = 1 / (n * n); for (let i = 0; i < n * n; i++) { re[i] *= f; im[i] *= f; } }
}
/** Spectrum of a wave moved on by z (negative: back). The common phase of the undisturbed beam is left out. */
export function carry(re, im, z, n = N, field = FIELD, out = [new Float64Array(n * n), new Float64Array(n * n)]) {
  const k = 1 / LAMBDA, q = new Float64Array(n); for (let i = 0; i < n; i++) q[i] = ((i < n / 2 ? i : i - n) / field) ** 2;
  for (let j = 0, o = 0; j < n; j++) for (let i = 0; i < n; i++, o++) { const f2 = q[i] + q[j], p = -2 * Math.PI * z * (f2 / (k + Math.sqrt(k * k - f2))), c = Math.cos(p), s = Math.sin(p); out[0][o] = re[o] * c - im[o] * s; out[1][o] = re[o] * s + im[o] * c; }
  return out;
}
/** A round opaque speck with soft edges: what it lets through. */
export function speck(n = N, field = FIELD, at = SPECK_AT, r = SPECK_RADIUS) {
  const t = new Float64Array(n * n).fill(1), d = field / n;
  for (let j = 0, o = 0; j < n; j++) for (let i = 0; i < n; i++, o++) { const q = Math.hypot((i - n / 2) * d - at[0], (j - n / 2) * d - at[1]); t[o] = Math.min(1, Math.max(0, (q - r) / d + 0.5)); }
  return t;
}
/** The wave at the plate: parallel light through the object, then past the speck. */
export function atPlate(object, dust, n = N, field = FIELD, z = OBJECT, zs = SPECK) {
  let re = Float64Array.from(object), im = new Float64Array(n * n); fft2(re, im, n);
  [re, im] = carry(re, im, z - zs, n, field); fft2(re, im, n, true);
  for (let i = 0; i < n * n; i++) { re[i] *= dust[i]; im[i] *= dust[i]; }
  fft2(re, im, n); [re, im] = carry(re, im, zs, n, field); fft2(re, im, n, true); return [re, im];
}
const jinc = (x) => { if (x < 1e-6) return 1; let s = 0; for (let k = 0; k < 24; k++) { const u = (k + 0.5) / 24; s += Math.sqrt(1 - u * u) * Math.cos(x * u); } return (s / 24) * (4 / Math.PI); };
/**
 * Brightness recorded on the plate. source: width of the light source as it smears the plate; the short coherence of the lamp
 * fades fine fringes, whose light has gone a longer way (path difference z lambda^2 f^2 / 2).
 */
export function expose([re, im], { source = 0.0027, coherence = COHERENCE, grain = null, n = N, field = FIELD, z = OBJECT } = {}) {
  const a = new Float64Array(n * n), b = new Float64Array(n * n); for (let i = 0; i < n * n; i++) a[i] = re[i] ** 2 + im[i] ** 2;
  fft2(a, b, n); const m = 2048, top = n / field, tab = new Float64Array(m + 1);
  for (let i = 0; i <= m; i++) { const f = (i / m) * top, path = (z * LAMBDA ** 2 * f * f) / 2; tab[i] = jinc(Math.PI * source * f) * Math.exp(-((path / coherence) ** 2)); }
  for (let j = 0, o = 0; j < n; j++) { const y = (j < n / 2 ? j : j - n) / field; for (let i = 0; i < n; i++, o++) { const w = tab[Math.round((Math.hypot((i < n / 2 ? i : i - n) / field, y) / top) * m)]; a[o] *= w; b[o] *= w; } }
  fft2(a, b, n, true); if (grain) for (let i = 0; i < n * n; i++) a[i] = Math.max(0, a[i] * (1 + grain[i])); return a;
}
/** Spectrum of the plate (a positive print, its transparency following the brightness), ready for `look`. */
export function print(I, n = N) { const re = Float64Array.from(I), im = new Float64Array(n * n); fft2(re, im, n); return [re, im]; }
/** Brightness seen when the relit plate is viewed in focus at depth z behind it (negative: in front). */
export function look([re, im], z, n = N, field = FIELD, work) { const w = carry(re, im, -z, n, field, work); fft2(w[0], w[1], n, true); const r = new Float32Array(n * n); for (let i = 0; i < n * n; i++) r[i] = w[0][i] ** 2 + w[1][i] ** 2; return r; }
/** Distance from ring radii [[number, radius]]: radius squared grows by 2 x wavelength x distance from ring to ring. */
export function fromRings(p) {
  const n = p.length, mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1] ** 2, 0) / n, xx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0);
  const slope = p.reduce((s, q) => s + (q[0] - mx) * (q[1] ** 2 - my), 0) / xx, cut = my - slope * mx, rest = p.reduce((s, q) => s + (q[1] ** 2 - cut - slope * q[0]) ** 2, 0);
  return { z: slope / (2 * LAMBDA), slope, cut, err: n > 2 ? Math.sqrt(rest / (n - 2) / xx) / (2 * LAMBDA) : null };
}
