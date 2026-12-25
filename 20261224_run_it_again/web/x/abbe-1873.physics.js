// Image formation in a microscope, narrow coherent light. Lengths in micrometres, `na` = sine of half the opening angle.
export const WAVE = 0.55, OPEN = 0.35;       // green light; clear share of the ruled gratings (assumed)
export const N = 512, FIELD = 24, K = 48, SHOWN = 171; // samples; field = 24/na um; spectrum -K..K; samples across the eyepiece view

const cosT = Float64Array.from({ length: N / 2 }, (_, i) => Math.cos(2 * Math.PI * i / N)), sinT = Float64Array.from({ length: N / 2 }, (_, i) => Math.sin(2 * Math.PI * i / N));
const REV = Uint16Array.from({ length: N }, (_, i) => { let r = 0; for (let b = 1, j = i; b < N; b <<= 1, j >>= 1) r = (r << 1) | (j & 1); return r; });
/** Fourier transform of length N in place, without scaling. sign -1 forward, +1 back. */
export function fft(re, im, sign) {
  for (let i = 0; i < N; i++) { const j = REV[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= N; len <<= 1) for (let h = len >> 1, st = N / len, i = 0; i < N; i += len) for (let j = 0, k = 0; j < h; j++, k += st) {
    const c = cosT[k], s = sign * sinT[k], a = i + j, b = a + h, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
  }
}

const clear = (u, a, px) => { const d = Math.abs(u - a * Math.round(u / a)); return Math.max(0, Math.min(1, (OPEN * a / 2 - d) / px + 0.5)); };
let r0 = 7; const rnd = () => { r0 = (r0 * 16807) % 2147483647; return r0 / 2147483647; };
const GRAINS = Array.from({ length: 1500 }, () => [rnd() - 0.5, rnd() - 0.5, 0.5 + rnd()]);

/** Transmission of the object: lines, cross, dots (a honeycomb of holes) or powder (grains of about a/2). Spacing a. */
export function object(kind, a, na) {
  const F = FIELD / na, px = F / N, t = new Float64Array(N * N);
  if (kind === 'powder') {
    t.fill(1);
    for (const [x, y, s] of GRAINS) { const r = s * a / 4 / px, cx = (x + 0.5) * N, cy = (y + 0.5) * N; for (let j = Math.max(0, Math.floor(cy - r - 1)); j <= Math.min(N - 1, cy + r + 1); j++) for (let i = Math.max(0, Math.floor(cx - r - 1)); i <= Math.min(N - 1, cx + r + 1); i++) t[j * N + i] = Math.min(t[j * N + i], Math.max(0, Math.min(1, Math.hypot(i - cx, j - cy) - r + 0.5))); }
    return t;
  }
  const line = Float64Array.from({ length: N }, (_, i) => clear((i - N / 2) * px, a, px));
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    if (kind === 'lines') t[j * N + i] = line[i]; else if (kind === 'cross') t[j * N + i] = line[i] * line[j];
    else { // rows a apart in three directions
      const p = a * 2 / Math.sqrt(3), y = (j - N / 2) * px, x = (i - N / 2) * px; let d = 9e9;
      for (const o of [0, 1]) { const q = y - o * a, m = 2 * a * Math.round(q / (2 * a)), n = x - o * p / 2, l = p * Math.round(n / p); d = Math.min(d, Math.hypot(q - m, n - l)); }
      t[j * N + i] = Math.max(0, Math.min(1, (0.33 * p - d) / px + 0.5));
    }
  }
  return t;
}
const WINDOW = (() => { const w = new Float64Array(N * N); for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const r = Math.hypot(i - N / 2, j - N / 2) / N; w[j * N + i] = r < 0.17 ? 1 : r > 0.5 ? 0 : 0.5 + 0.5 * Math.cos(Math.PI * (r - 0.17) / 0.33); } return w; })();
const AREA = WINDOW.reduce((a, b) => a + b, 0), M = 2 * K + 1;

/** Light in the back focal plane, (2K+1)^2 samples; the lens reaches out to FIELD / WAVE samples. tilt: sine of the angle of the light over na. */
export function spectrum(t, tilt = 0) {
  const re = new Float64Array(N), im = new Float64Array(N), A = new Float64Array(M * N), B = new Float64Array(M * N), R = new Float64Array(M * M), I = new Float64Array(M * M);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) { const v = t[j * N + i] * WINDOW[j * N + i], p = 2 * Math.PI * tilt * FIELD / WAVE * (i - N / 2) / N; re[i] = v * Math.cos(p); im[i] = v * Math.sin(p); }
    fft(re, im, -1); for (let k = 0; k < M; k++) { const q = (k - K + N) % N; A[k * N + j] = re[q]; B[k * N + j] = im[q]; }
  }
  for (let k = 0; k < M; k++) {
    const a = A.subarray(k * N, k * N + N), b = B.subarray(k * N, k * N + N); fft(a, b, -1);
    for (let l = 0; l < M; l++) { const q = (l - K + N) % N, s = ((k + l) & 1 ? -1 : 1) / AREA; R[l * M + k] = a[q] * s; I[l * M + k] = b[q] * s; }
  }
  return { re: R, im: I };
}
/** Position in the focal plane, in units of the lens radius, of sample k. */
export const place = (k) => (k - K) * WAVE / FIELD;

/** What the diaphragm lets through at (x, y) in units of the lens radius. */
export function passes(x, y, { iris = 1, covers = [], slit = null } = {}) {
  if (x * x + y * y > iris * iris) return false;
  if (slit) { const u = -(x - slit.x) * Math.sin(slit.angle) + y * Math.cos(slit.angle); if (Math.abs(u) > slit.half) return false; }
  return !covers.some((c) => (x - c.x) ** 2 + (y - c.y) ** 2 < c.r * c.r);
}

/** Brightness in the middle of the field, SHOWN^2 samples, from the light that the diaphragm lets through. */
export function image(sp, stop = {}) {
  const A = new Float64Array(M * N), B = new Float64Array(M * N), out = new Float64Array(SHOWN * SHOWN), o = (N - SHOWN + 1) / 2, used = [];
  for (let k = 0; k < M; k++) {
    const a = A.subarray(k * N, k * N + N), b = B.subarray(k * N, k * N + N); let any = false;
    for (let l = 0; l < M; l++) if (passes(place(k), place(l), stop)) { const q = (l - K + N) % N, s = (k + l) & 1 ? -1 : 1; a[q] = sp.re[l * M + k] * s; b[q] = sp.im[l * M + k] * s; any = true; }
    if (any) { fft(a, b, 1); used.push(k); }
  }
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let j = 0; j < SHOWN; j++) {
    re.fill(0); im.fill(0); for (const k of used) { const q = (k - K + N) % N; re[q] = A[k * N + j + o]; im[q] = B[k * N + j + o]; }
    fft(re, im, 1); for (let i = 0; i < SHOWN; i++) out[j * SHOWN + i] = re[i + o] ** 2 + im[i + o] ** 2;
  }
  return out;
}
/** Micrometres per image sample. */
export const pixel = (na) => FIELD / na / N;

/** Finest spacing resolved, light tilted by `tilt` times the reach of the lens. */
export const finest = (na, tilt = 0) => WAVE / (na * (1 + tilt));
/** A spacing as a share of the wavelength, reduced to a lens that takes in the full half circle. */
export const reduced = (a, na) => a * na / WAVE;
