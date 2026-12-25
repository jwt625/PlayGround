// Gamma rays up and down a tower. Speeds in um/s, shifts as parts in 10^15 unless noted.
export const C = 299792458, G = 9.80665, HEIGHT = 74 * 0.3048; // m/s, m/s2, m
export const PER_SHIFT = C * 1e-15 * 1e6;  // source speed that makes one part in 10^15, um/s: 0.29979
export const GRAVITY = G * HEIGHT / C ** 2 * 1e15; // one way
export const PER_KELVIN = 2.21;            // a source warmer by 1 K is redder by this much (Debye 420 K, at 300 K)
export const OFFSET = -17.6;               // source against absorber, mean of the two averages in the 1960 table
export const HALF = 97;                    // half the line width, um/s: twice the natural width of the line, the ideal minimum
export const DEPTH = 0.2;                  // share of all counts lost at the centre of the line: assumed
export const SWING = 70;                   // top speed of the oscillation, um/s: assumed, on the steep part of the line

/** Transmitted share when the source moves at v. */
export const transmitted = (v) => 1 - DEPTH / (1 + (v / HALF) ** 2);
/** Mean transmission over the quarter of the cycle around the top speed, sign +1 towards the absorber, -1 away. */
export function quarter(sign, shift) {
  let s = 0; const n = 24; for (let i = 0; i < n; i++) s += transmitted(sign * SWING * Math.cos(((i + 0.5) / n - 0.5) * Math.PI / 2) + shift); return s / n;
}
/** (towards - away) / (towards + away) for a line displaced by `v` um/s. */
export const imbalance = (v) => { const a = quarter(1, v), b = quarter(-1, v); return (a - b) / (a + b); };
export const SLOPE = (imbalance(0.5) - imbalance(-0.5));

// Counting rate, both counters together, chosen so that two days give the 0.8 parts in 10^15 of the 1960 table.
export const RATE = 1 / (SLOPE * 0.8 * PER_SHIFT) ** 2 / (2 * 86400);

/** Total shift in parts in 10^15 before the source is given a slow speed. up: the rays climb. warm: source minus absorber, K. */
export const shift = ({ up, warm = 0, offset = OFFSET }) => offset + (up ? -1 : 1) * GRAVITY - PER_KELVIN * warm;

/** Counts of the two counters after `hours`, the source moving slowly at v. */
export function count(hours, v, state, rnd) {
  const d = v + shift(state) * PER_SHIFT, n = RATE * hours * 3600, a = quarter(1, d), b = quarter(-1, d);
  return [rnd.poisson(n * a / (a + b)), rnd.poisson(n * b / (a + b))];
}
export const reading = ([a, b]) => ({ value: (a - b) / (a + b), err: 1 / Math.sqrt(a + b) });
/** Speed equivalent to a temperature difference, to be added to the slow speed. */
export const warmSpeed = (warm) => -PER_KELVIN * warm * PER_SHIFT;

/**
 * Parallel straight lines through readings [{v, value, err, up}]: the speeds at which the counters balance, rays up and down.
 * Returns null without two speeds. up, down: {zero, err}; two way shift in parts in 10^15.
 */
export function fit(points) {
  const sets = [true, false].map((u) => {
    const q = points.filter((p) => p.up === u), W = q.reduce((a, p) => a + p.err ** -2, 0), m = (f) => q.reduce((a, p) => a + f(p) * p.err ** -2, 0) / W;
    if (!q.length) return null; const v = m((p) => p.v), y = m((p) => p.value);
    return { W, v, y, vv: W * m((p) => (p.v - v) ** 2), vy: W * m((p) => (p.v - v) * (p.value - y)) };
  });
  const vv = sets.reduce((a, s) => a + (s?.vv ?? 0), 0), vy = sets.reduce((a, s) => a + (s?.vy ?? 0), 0), k = vy / vv, sk = 1 / Math.sqrt(vv);
  if (!(vv > 0) || !(k > 3 * sk)) return null;
  const [up, down] = sets.map((s) => s && { zero: s.v - s.y / k, arm: s.y / k, var: 1 / s.W / k ** 2, err: Math.hypot(1 / Math.sqrt(s.W) / k, s.y / k * sk / k) });
  const r = { slope: k, up, down };
  if (up && down) { r.value = (up.zero - down.zero) / PER_SHIFT; r.err = Math.sqrt(up.var + down.var + ((up.arm - down.arm) * sk / k) ** 2) / PER_SHIFT; }
  return r;
}
