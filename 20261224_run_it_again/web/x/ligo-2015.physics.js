// GW150914: filtering of the recorded strain, arrival delay, and the chirp mass from zero crossings.
export const RATE = 2048, T0 = 1126259454;                 // samples per second; GPS second of the first sample
export const EVENT = 8.42;                                 // seconds after T0, near the strongest part
export const GM_C3 = 4.925490947e-6;                       // G x solar mass / c^3, in s
export const LINES = [[35.9, 0.5], [36.7, 0.5], [37.3, 0.5], [40.9, 0.4], [60, 1], [120, 0.6], [180, 0.6], [300, 2], [302.2, 1], [303.3, 1], [331.9, 0.6], [508, 14]]; // Hz, half width; the last one covers the suspension wires, 499 to 517

export function fft(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (inverse ? 2 : -2) * Math.PI / len, h = len >> 1, cs = new Float64Array(h), sn = new Float64Array(h);
    for (let k = 0; k < h; k++) { cs[k] = Math.cos(a * k); sn[k] = Math.sin(a * k); }
    for (let i = 0; i < n; i += len) for (let k = 0; k < h; k++) {
      const p = i + k, q = p + h, xr = re[q] * cs[k] - im[q] * sn[k], xi = re[q] * sn[k] + im[q] * cs[k];
      re[q] = re[p] - xr; im[q] = im[p] - xi; re[p] += xr; im[p] += xi;
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

/** Spectrum of the record with soft ends (half a second), ready for filtering. */
export function spectrum(x) {
  const n = x.length, re = new Float64Array(n), im = new Float64Array(n), e = RATE / 2;
  for (let i = 0; i < n; i++) { const d = Math.min(i, n - 1 - i); re[i] = x[i] * (d < e ? 0.5 - 0.5 * Math.cos(Math.PI * d / e) : 1); }
  fft(re, im); return { re, im };
}

/** Gain at frequency f: fourth-order band-pass run both ways (no delay), optional notches at the known instrument lines. */
export function gain(f, lo, hi, notch) {
  if (!f) return lo > 0 ? 0 : 1;
  let g = 1;
  if (lo > 0) g /= 1 + (lo / f) ** 8;
  if (hi < RATE / 2) g /= 1 + (f / hi) ** 8;
  if (notch) for (const [c, w] of LINES) { const u = ((f - c) / w) ** 4; g *= u / (1 + u); }
  return g;
}

export function filter({ re, im }, lo, hi, notch) {
  const n = re.length, a = new Float64Array(n), b = new Float64Array(n);
  for (let k = 0; k <= n / 2; k++) { const g = gain(k * RATE / n, lo, hi, notch), q = (n - k) % n; a[k] = re[k] * g; b[k] = im[k] * g; a[q] = re[q] * g; b[q] = im[q] * g; }
  fft(a, b, true); return a;
}

/** Amplitude spectrum per root hertz, averaged over frequency bins `per` Hz wide. Same unit as x. */
export function density({ re, im }, per = 0.5) {
  const n = re.length, df = RATE / n, m = Math.max(1, Math.round(per / df)), out = [];
  for (let k = Math.round(10 / df); k + m < n / 2; k += m) { let s = 0; for (let j = k; j < k + m; j++) s += re[j] ** 2 + im[j] ** 2; out.push([(k + m / 2) * df, Math.sqrt(2 * s / m / (n * RATE))]); }
  return out;
}

/** Correlation of a with b, b read `shift` seconds earlier, between t1 and t2 (seconds from the start). */
export function match(a, b, shift, t1, t2) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = Math.round(t1 * RATE); i < t2 * RATE; i++) { const p = i - shift * RATE, k = Math.floor(p), v = b[k] + (b[k + 1] - b[k]) * (p - k); ab += a[i] * v; aa += a[i] ** 2; bb += v * v; }
  return ab / Math.sqrt(aa * bb);
}

export function crossings(x, t1, t2) {
  const r = [];
  for (let i = Math.round(t1 * RATE); i < t2 * RATE; i++) if ((x[i] < 0) !== (x[i + 1] < 0)) r.push((i + x[i] / (x[i] - x[i + 1])) / RATE);
  return r;
}

/** Neighbouring zero crossings are half a period apart: [time, frequency] at the middle of each pair. */
export const frequencies = (z) => z.slice(1).map((t, i) => [(t + z[i]) / 2, 0.5 / (t - z[i])]);

/** Straight line through f^(-8/3) against time gives the chirp mass in solar masses (detector frame) and the merger time. */
export function chirpMass(tf) {
  const p = tf.map(([t, f]) => [t, f ** (-8 / 3)]), n = p.length;
  const mt = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n;
  const sxx = p.reduce((s, q) => s + (q[0] - mt) ** 2, 0), k = p.reduce((s, q) => s + (q[0] - mt) * (q[1] - my), 0) / sxx;
  const rss = p.reduce((s, q) => s + (q[1] - my - k * (q[0] - mt)) ** 2, 0), ek = n > 2 ? Math.sqrt(rss / (n - 2) / sxx) : NaN;
  const mass = (-k * 5 / (8 * Math.PI) ** (8 / 3)) ** 0.6 / GM_C3;
  return { mass, err: mass * 0.6 * ek / Math.abs(k), merger: mt - my / k, slope: k, mean: [mt, my] };
}
/** Frequency of the wave `tau` seconds before the merger, leading order. */
export const chirp = (tau, mass) => ((5 / 256 / tau) ** 0.375 * (GM_C3 * mass) ** -0.625) / Math.PI;
