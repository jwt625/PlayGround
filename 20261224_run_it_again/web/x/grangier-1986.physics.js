// Pairs of photons from calcium atoms: the first opens a gate, the second meets a beam splitter. Rates per second, times in ns.
export const GATE = 9, LIFE = 4.7, DARK_GATES = 300, VIS = 0.987, STEPS = 256;
// Figure 2 of the paper: 70 000 gates a second go with one cascade per 9 ns gate, which gives the efficiency for the first photon
export const EFF1 = 70000 * GATE * 1e-9;
const SHAPE = 1 / (1 - Math.exp(-GATE / LIFE)); // from the angle between the photons; set so that f(9 ns) = 1 ("very close to 1")
export const inGate = (w) => SHAPE * (1 - Math.exp(-w / LIFE));
export const others = (rate, w) => (rate - DARK_GATES) / EFF1 * w * 1e-9; // photons of other atoms per gate
const dark = (w) => 0.02 / 8800 * w / GATE;
// Efficiency for the second photon on each side, from 5 counts a second at 8800 gates a second
export const EFF2 = (() => { const m = others(8800, GATE); return (5 - 0.02) / (8500 * (1 + m) + 300 * m); })();
// Equation 8 of the paper
export const formula = (m, f = 1) => (2 * f * m + m * m) / (f + m) ** 2;

/** Mean rates per second: gates, transmitted, reflected, both. source: 'atoms' or 'diode' */
export function rates(source, rate, w) {
  const m = others(rate, w), f = inGate(w), d = dark(w), e = EFF2, real = rate - DARK_GATES;
  const one = real * (e * (f + m) + d) + DARK_GATES * (e * m + d);
  // two photons can fire both sides, one cannot: the term f squared is missing
  const pair = (g) => e * e * (2 * g * m + m * m) + 2 * d * e * (g + m) + d * d;
  return { gates: rate, t: one, r: one, both: source === 'diode' ? one * one / rate : real * pair(f) + DARK_GATES * pair(0) };
}
export const chance = (n) => (n.gates ? n.t * n.r / n.gates : 0);
export function ratio(n) { const c = chance(n); return c ? { a: n.both / c, err: Math.sqrt(Math.max(1, n.both)) / c } : { a: NaN, err: NaN }; }
/** Counts for s seconds, each with its own Poisson noise */
export function count(n, source, rate, w, s, rnd) {
  const r = rates(source, rate, w), out = { ...n, T: n.T + s };
  for (const k of ['gates', 't', 'r', 'both']) out[k] += rnd.poisson(r[k] * s);
  return out;
}
export const empty = () => ({ T: 0, gates: 0, t: 0, r: 0, both: 0 });
/** Expected counts between delays a and a + 1 ns after the first photon, both detectors, in s seconds */
export function delay(source, rate, a, s) {
  const real = rate - DARK_GATES;
  if (source === 'diode') { const m = others(rate, GATE); return real * 2 * EFF2 * (1 + m) * Math.exp(-((a + 0.5 - 3) ** 2) / 2) / Math.sqrt(2 * Math.PI) * s; }
  const own = a >= 0 ? SHAPE * (Math.exp(-a / LIFE) - Math.exp(-(a + 1) / LIFE)) : 0;
  return (real * own + rate * others(rate, 1)) * 2 * EFF2 * s;
}
/** Interferometer: mean counts a second at the two outputs. d is the path difference in wavelengths.
 *  Output 1 collects the two paths with one reflection and one passage each, so it is bright at zero. */
export function outputs(rate, w, d) {
  const all = 17 * rates('atoms', rate, w).t / rates('atoms', 8800, GATE).t; // about 250 counts in 15 s at the peak, read from figure 4
  const v = VIS * Math.cos(2 * Math.PI * d);
  return [all * (1 + v) / 2, all * (1 - v) / 2];
}
export const path = (k) => (k - STEPS / 2) / 50;
/** Contrast of counts y at path differences x: least squares with mean, cosine and sine */
export function visibility(x, y) {
  const M = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  x.forEach((d, i) => { const b = [1, Math.cos(2 * Math.PI * d), Math.sin(2 * Math.PI * d)]; for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) M[r][c] += b[r] * b[c]; M[r][3] += b[r] * y[i]; } });
  for (let i = 0; i < 3; i++) for (let r = 0; r < 3; r++) if (r !== i) { const q = M[r][i] / M[i][i]; for (let c = i; c < 4; c++) M[r][c] -= q * M[i][c]; }
  const [a, b, c] = M.map((r, i) => r[3] / r[i]), sum = y.reduce((s, v) => s + v, 0), v = Math.hypot(b, c) / a;
  return { v, err: Math.sqrt(Math.max(0.02, 2 - v * v) / sum) };
}
