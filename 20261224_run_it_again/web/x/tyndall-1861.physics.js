// Radiant heat through a tube of gas, balanced on a thermopile against a second source. Numbers printed by Tyndall, Phil. Trans. 151, 1 (1861).
// Galvanometer: [degrees, units of heat]. One unit moves the needle from 0 to 1 degree; equal steps up to 36 degrees (p. 7), pairs above from pp. 8, 9, 11 and 26.
export const CALIBRATION = [[0, 0], [36, 36], [41, 45], [42.5, 48], [56, 90], [58.2, 123], [59.3, 142], [60, 157], [60.5, 168], [61, 177], [61.4, 182], [61.7, 186], [62, 190], [62.2, 192], [66, 227], [70.3, 290], [71.5, 308], [75, 360]];
export const TOTAL = 308; // units through the empty tube, p. 8
export const FULL = 30; // inches of mercury, one atmosphere
// Absorption in units against pressure in inches: Table I, Table XX and the lines below it. The first olefiant point is the end of Table II.
export const OLEFIANT = [[15 * 30 / 11000, 33], [1, 90], [2, 123], [3, 142], [4, 157], [5, 168], [6, 177], [7, 182], [8, 186], [9, 190], [10, 192], [20, 227]];
export const CARBONIC = [[0.5, 5], [1, 7.5], [1.5, 10.5], [2, 14], [2.5, 17.8], [3, 21.8], [3.5, 24.5], [5, 25], [10, 36], [15, 48]];
const line = (t, x, f = (v) => v) => { let i = 1; while (i < t.length - 1 && x > t[i][0]) i++; const [a, b] = [t[i - 1], t[i]]; return a[1] + (b[1] - a[1]) * (f(x) - f(a[0])) / (f(b[0]) - f(a[0])); };
const END = 14.86; // units per degree in the last printed step; above 75 degrees the needle nears its stops at 90
export function units(deg) { const a = Math.min(89.9, Math.abs(deg)), u = a <= 75 ? line(CALIBRATION, a) : 360 - 15 * END * Math.log(1 - (a - 75) / 15); return Math.sign(deg) * u; }
export function degrees(u) { const a = Math.abs(u), d = a <= 360 ? line(CALIBRATION.map(([p, q]) => [q, p]), a) : 90 - 15 * Math.exp(-(a - 360) / (15 * END)); return Math.sign(u) * d; }
// Units cut off by a gas at a pressure in inches. Between and beyond printed points: straight on a logarithmic pressure scale.
export function absorbed(gas, p) {
  if (!(p > 0)) return 0;
  if (gas === 'air') return p / FULL; // one degree for a full tube, p. 7; taken as proportional
  const t = gas === 'olefiant' ? OLEFIANT : CARBONIC;
  return p < t[0][0] ? t[0][1] * p / t[0][0] : line(t, p, Math.log);
}
// Heat on the tube face minus heat on the other face, in units. open: share of the second source left free by the screen.
export const SECOND = 480;
export const net = ({ gas, p, open, plate }) => TOTAL - absorbed(gas, p) - (plate ? 0 : SECOND * open);
// Needle: damped swing towards where the current would hold it
export function swing(s, target, dt, w = 3.2, z = 0.42) { const n = Math.ceil(dt / 0.01); for (let i = 0; i < n; i++) { const h = dt / n; s.v += (w * w * (target - s.a) - 2 * z * w * s.v) * h; s.a += s.v * h; if (Math.abs(s.a) > 90) { s.a = 90 * Math.sign(s.a); s.v *= -0.3; } } return s; }
export const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
// Percent of the whole heat with its error: scatter of the readings, at least 0.2 degree in each, and 0.3 unit for the balance
export function percent(gas, whole) {
  const e = (v) => { const m = mean(v), floor = Math.hypot((units(degrees(m) + 0.2) - units(degrees(m) - 0.2)) / 2, 0.3), s = v.length > 1 ? Math.sqrt(v.reduce((q, x) => q + (x - m) ** 2, 0) / (v.length - 1)) : 0; return [m, Math.max(floor, s) / Math.sqrt(v.length)]; };
  const [a, da] = e(gas), [b, db] = e(whole); return { value: 100 * a / b, err: 100 * a / b * Math.hypot(da / a, db / b) };
}
