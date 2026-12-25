// Image of a transparent specimen in a microscope with a phase strip, by Fourier transform. Lengths in micrometres.
export const N = 256, WIDTH = 100, WAVE = 0.55, APERTURE = 0.3;  // grid, field, wavelength, numerical aperture
export const CUT = APERTURE / WAVE * WIDTH;                      // edge of the objective, in steps of the grid of frequencies
export const HALF = 1.5, SLIT = 20;                              // half width of the strip, half length of the slit image, same steps
export const STEP_MM = 16 * WAVE / WIDTH;                        // one step in the focal plane of a 16 mm objective, mm

/** In-place Fourier transform of one line; sign -1 forward, +1 back (not scaled). */
const COS = Float64Array.from({ length: N / 2 }, (_, i) => Math.cos(2 * Math.PI * i / N)), SIN = COS.map((_, i) => Math.sin(2 * Math.PI * i / N));
function fft(re, im, o, d, sign) {
  for (let i = 1, j = 0; i < N; i++) { let b = N >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { const p = o + i * d, q = o + j * d; let t = re[p]; re[p] = re[q]; re[q] = t; t = im[p]; im[p] = im[q]; im[q] = t; } }
  for (let len = 2; len <= N; len <<= 1) { const h = len >> 1, s = N / len; for (let i = 0; i < N; i += len) for (let k = 0; k < h; k++) { const c = COS[k * s], w = sign * SIN[k * s], a = o + (i + k) * d, b = a + h * d, x = re[b] * c - im[b] * w, y = re[b] * w + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } }
}
export function transform(re, im, sign) { for (let j = 0; j < N; j++) fft(re, im, j * N, 1, sign); for (let i = 0; i < N; i++) fft(re, im, i, N, sign); if (sign > 0) for (let i = 0; i < N * N; i++) { re[i] /= N * N; im[i] /= N * N; } }
export const freq = (i) => (i < N / 2 ? i : i - N);

/** Light just behind the specimen has brightness 1 everywhere and delay phi (radians). Returns its Fourier transform. */
export function spectrum(phi) { const re = Float64Array.from(phi, Math.cos), im = Float64Array.from(phi, Math.sin); transform(re, im, -1); return { re, im }; }

/**
 * The image. strip: null or {at, pass, turn}: place in the focal plane, share of the light it lets through, delay of that light
 * in radians. focus in micrometres. Returns the light that went through the strip's place and the light that went beside it.
 */
export function image(F, { strip = null, focus = 0 } = {}) {
  const a = { re: new Float64Array(N * N), im: new Float64Array(N * N) }, b = { re: new Float64Array(N * N), im: new Float64Array(N * N) };
  const t = strip ? Math.sqrt(strip.pass) : 1, tr = t * Math.cos(strip?.turn ?? 0), ti = t * Math.sin(strip?.turn ?? 0), at = strip?.at ?? 0;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const x = freq(i), y = freq(j), q = x * x + y * y; if (q > CUT * CUT) continue;
    const k = j * N + i, p = -Math.PI * WAVE * focus * q / (WIDTH * WIDTH), c = Math.cos(p), s = Math.sin(p); let r = F.re[k] * c - F.im[k] * s, m = F.re[k] * s + F.im[k] * c;
    const inside = Math.abs(x - at) <= HALF; if (inside && strip) [r, m] = [r * tr - m * ti, r * ti + m * tr];
    const o = inside ? a : b; o.re[k] = r; o.im[k] = m;
  }
  transform(a.re, a.im, 1); transform(b.re, b.im, 1);
  const I = new Float64Array(N * N); for (let k = 0; k < N * N; k++) I[k] = (a.re[k] + b.re[k]) ** 2 + (a.im[k] + b.im[k]) ** 2;
  return { strip: a, beside: b, I };
}
/** Brightness of an empty place, for a strip at `at`. */
export const empty = (strip) => (strip && Math.abs(strip.at) <= HALF ? strip.pass : 1);
/** Exact brightness against the background for a small detail of delay phi. sign +1: direct light held back a quarter wave. */
export const relative = (phi, t = 1, sign = 1) => ((Math.cos(phi) - 1) ** 2 + (Math.sin(phi) + sign * t) ** 2) / (t * t);
/** Mean of a map in a disk, position and radius in micrometres. */
export function probe(map, x, y, r = 1.2) { const s = N / WIDTH, R = r * s, cx = x * s, cy = y * s; let n = 0, q = 0; for (let j = Math.ceil(cy - R); j <= cy + R; j++) for (let i = Math.ceil(cx - R); i <= cx + R; i++) if ((i - cx) ** 2 + (j - cy) ** 2 <= R * R) { q += map[((j + N) % N) * N + (i + N) % N]; n++; } return q / n; }

/** Specimens as maps of the delay in radians. */
export function cell(rnd) {
  const m = new Float64Array(N * N), s = WIDTH / N, soft = (d, w) => 1 / (1 + Math.exp(d / w));
  const blob = (x, y, r, h, w = 0.35) => { for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const d = Math.hypot(i * s - x, j * s - y) - r; if (d < 6 * w) m[j * N + i] += h * soft(d, w); } };
  const body = (cx, cy, R, turn, h) => { for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const x = i * s - cx, y = j * s - cy, a = Math.atan2(y, x) + turn, q = R * (1 + 0.20 * Math.cos(2 * a) + 0.07 * Math.cos(3 * a + 1) + 0.04 * Math.cos(5 * a)), d = Math.hypot(x, y); m[j * N + i] += h * soft(d - q, 0.3) * (0.55 + 0.45 * Math.sqrt(Math.max(0, 1 - (d / q) ** 2))) + 0.35 * h * Math.exp(-(((d - q + 0.7) / 0.55) ** 2)); } };
  const hair = (x, y, a, len, bend) => { for (let k = 0; k < len / 0.4; k++) { x += 0.4 * Math.cos(a); y += 0.4 * Math.sin(a); a += bend; const ci = x / s, cj = y / s; for (let j = Math.floor(cj - 3); j <= cj + 3; j++) for (let i = Math.floor(ci - 3); i <= ci + 3; i++) if (i >= 0 && j >= 0 && i < N && j < N) m[j * N + i] = Math.max(m[j * N + i], 0.09 * Math.exp(-((i - ci) ** 2 + (j - cj) ** 2) / 1.6)); } };
  for (let k = 0; k < 34; k++) { const a = k / 34 * 6.283; hair(43 + 25 * Math.cos(a) * (1 + 0.2 * Math.cos(2 * a - 0.8)), 47 + 25 * Math.sin(a) * (1 + 0.2 * Math.cos(2 * a - 0.8)), a, 4 + 3 * rnd(), 0.05 * (rnd() - 0.5)); }
  body(43, 47, 23, -0.4, 0.10); body(82, 80, 8.5, 1, 0.09);
  blob(47, 44, 6.5, 0.09); blob(49, 43, 1.9, 0.11); blob(82, 80, 2.8, 0.09);
  for (let k = 0; k < 46; k++) { const a = rnd() * 6.283, d = 17 * Math.sqrt(rnd()), x = 43 + d * 1.1 * Math.cos(a), y = 47 + d * 0.95 * Math.sin(a); if (Math.hypot(x - 47, y - 44) > 8.5) blob(x, y, 0.8 + 0.9 * rnd() ** 2, 0.08 + 0.05 * rnd(), 0.25); }
  blob(33, 57, 3.6, -0.07); blob(30, 40, 2.6, -0.06);  // two clear drops, thinner than their surroundings
  return m;
}
/** Polishing marks one thousandth of a wavelength high. */
export function polished(rnd) {
  const m = new Float64Array(N * N), top = 2 * Math.PI / 1000, L = Array.from({ length: 26 }, () => { const a = 0.35 + 0.5 * (rnd() - 0.5) + (rnd() < 0.25 ? 1.3 : 0); return [Math.cos(a), Math.sin(a), (rnd() - 0.5) * 140, 0.7 + 1.6 * rnd(), (0.4 + 0.6 * rnd()) * (rnd() < 0.5 ? -1 : 1)]; });
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const x = (i - N / 2) * WIDTH / N, y = (j - N / 2) * WIDTH / N; let v = 0; for (const [c, s, d, w, h] of L) v += h * Math.exp(-(((x * c + y * s - d) / w) ** 2)); m[j * N + i] = top * Math.max(-1, Math.min(1, v)); }
  return m;
}
