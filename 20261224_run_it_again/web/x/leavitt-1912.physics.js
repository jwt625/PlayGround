// Leavitt and Pickering 1912, Table I: Harvard number, magnitude at maximum and at minimum, epoch and period in days
export const TABLE = [[1505, 14.8, 16.1, 0.02, 1.25336], [1436, 14.8, 16.4, 0.02, 1.6637], [1446, 14.8, 16.4, 1.38, 1.7620], [1506, 15.1, 16.3, 1.08, 1.87502], [1413, 14.7, 15.6, 0.35, 2.17352], [1460, 14.4, 15.7, 0, 2.913], [1422, 14.7, 15.9, 0.6, 3.501], [842, 14.6, 16.1, 2.61, 4.2897], [1425, 14.3, 15.3, 2.8, 4.547], [1742, 14.3, 15.5, 0.95, 4.9866], [1646, 14.4, 15.4, 4.3, 5.311], [1649, 14.3, 15.2, 5.05, 5.323], [1492, 13.8, 14.8, 0.6, 6.2926], [1400, 14.1, 14.8, 4, 6.650], [1355, 14.0, 14.8, 4.8, 7.483], [1374, 13.9, 15.2, 6, 8.397], [818, 13.6, 14.7, 4, 10.336], [1610, 13.4, 14.6, 11, 11.645], [1365, 13.8, 14.8, 9.6, 12.417], [1351, 13.4, 14.4, 4, 13.08], [827, 13.4, 14.3, 11.6, 13.47], [822, 13.0, 14.6, 13, 16.75], [823, 12.2, 14.1, 2.9, 31.94], [824, 11.4, 12.8, 4, 65.8], [821, 11.2, 12.1, 97, 127]]
  .map(([h, max, min, epoch, period]) => ({ h, max, min, epoch, period }));
export const PICK = [842, 822, 1400, 821, 818, 823, 1460, 824].map((h) => TABLE.find((s) => s.h === h)); // spread evenly over the logarithm of the period, none too short to follow from night to night
export const GUESS = 0.08; // assumed scatter of one estimate by eye, magnitudes
// Assumed nights: one plate a night for 45 nights, then one about every 4 nights to day 280; hour of the night varies
export const NIGHTS = [...Array.from({ length: 45 }, (_, i) => i), ...Array.from({ length: 59 }, (_, i) => 46 + 4 * i)].map((d, i) => d + 0.25 * Math.sin(i * 2.4));
export const phase = (t, period, epoch = 0) => ((((t - epoch) / period) % 1) + 1) % 1;
// Shape after the words of the paper: slow fading, long near minimum, very quick rise to a brief maximum. 1 at maximum (phase 0), 0 at minimum
export const shape = (p) => { const e = Math.exp(-0.86 / 0.25); return p > 0.86 ? (1 - Math.cos(Math.PI * (p - 0.86) / 0.14)) / 2 : (Math.exp(-p / 0.25) - e) / (1 - e); };
export const magnitude = (s, t) => s.min - (s.min - s.max) * shape(phase(t, s.period, s.epoch));
// Roughness of the folded curve: sum of squared steps between neighbours in phase
export function rough(t, m, period) { const o = t.map((x, i) => [phase(x, period), m[i]]).sort((a, b) => a[0] - b[0]); return o.reduce((s, p, i) => s + (p[1] - o[(i + 1) % o.length][1]) ** 2, 0); }
/** Smoothest fold within 5 per cent of a trial period */
export function sharpen(t, m, trial) { let best = [Infinity, trial]; const step = 0.01 * trial / 280; for (let k = -0.05; k <= 0.05; k += step) { const p = trial * (1 + k), r = rough(t, m, p); if (r < best[0]) best = [r, p]; } return best[1]; }
/** Straight line log10(period) = a + b * magnitude through [period, magnitude] */
export function line(points) {
  const n = points.length, p = points.map(([d, m]) => [m, Math.log10(d)]), mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n;
  const xx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0), b = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / xx, a = my - b * mx;
  return { a, b, err: n > 2 ? Math.sqrt(p.reduce((s, q) => s + (q[1] - a - b * q[0]) ** 2, 0) / (n - 2) / xx) : NaN };
}
