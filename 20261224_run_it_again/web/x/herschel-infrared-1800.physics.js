// Heat along a prism's spectrum. Wavelengths in nm, distances on the paper in inches from the end of the visible red, positive into the dark.
export const DEG = Math.PI / 180, L = 52, APEX = 60, SUN = 5772, RED = 700, CUT = 2500, BALL = 0.25; // distance to the paper, prism angle, K, last visible red, glass opaque beyond, radius of the ball
const B = [1.03961212, 0.231792344, 1.01046945], C = [0.00600069867, 0.0200179144, 103.560653];
/** Index of crown glass (Schott N-BK7). */
export const index = (nm) => { const q = (nm / 1000) ** 2; return Math.sqrt(1 + B.reduce((s, b, i) => s + b * q / (q - C[i]), 0)); };
/** Angle on the first face, set for the least turning of yellow-green light, degrees. */
export const ENTRY = Math.asin(index(550) * Math.sin(APEX / 2 * DEG)) / DEG;
/** Angles inside the prism and out of it, and the whole turn, degrees. */
export function prism(nm, entry = ENTRY) {
  const n = index(nm), r1 = Math.asin(Math.sin(entry * DEG) / n) / DEG, r2 = APEX - r1, out = Math.asin(n * Math.sin(r2 * DEG)) / DEG; return { r1, r2, out, turn: entry + out - APEX };
}
const red = prism(RED).turn;
export const place = (nm) => -L * (prism(nm).turn - red) * DEG;
/** Wavelength that falls on a place, or null where no light goes. */
export function colourAt(x) { let lo = 300, hi = 4000; if (x < place(lo) || x > place(hi)) return null; for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (place(m) < x) lo = m; else hi = m; } return (lo + hi) / 2; }
export const planck = (nm, T = SUN) => { const l = nm / 1000; return 1 / l ** 5 / (Math.exp(14387.77 / (l * T)) - 1); };
/** Sunlight fades out in the near ultraviolet: air, and dark lines of the Sun. Straight fall from 420 to 320 nm, an estimate. */
export const violetEnd = (nm) => Math.max(0, Math.min(1, (nm - 320) / 100));
/** Heat per inch of paper, relative units. */
export const heat = (nm) => (nm > CUT || nm < 320 ? 0 : violetEnd(nm) * planck(nm) / ((place(nm + 1) - place(nm - 1)) / 2));
/** Heat on a ball centred at x: sum over its width, wider in the middle. */
export function ball(x, r = BALL) {
  let s = 0, w = 0; for (let k = -10; k <= 10; k++) { const u = k / 10.5, c = Math.sqrt(1 - u * u), nm = colourAt(x + u * r); s += c * (nm ? heat(nm) : 0); w += c; } return s / w;
}
export const TOP = (() => { let m = 0; for (let x = 0; x < 0.6; x += 0.01) m = Math.max(m, ball(x)); return m; })();
/** Rise of the thermometer left long enough, degrees, if the best place gives `top`. */
export const rise = (x, top = 9) => (top * ball(x)) / TOP;
/** One step of a thermometer towards its final temperature. Minutes. */
export const settle = (T, goal, dt, tau) => goal + (T - goal) * Math.exp(-dt / tau);
/** Greatest rise by a parabola through the readings [[x, rise]] around the highest. Null when the highest is at an end or there are fewer than three places. */
export function peak(r, reach = 0.4) {
  const at = new Map(); for (const [x, y] of r) { const q = at.get(x) ?? []; q.push(y); at.set(x, q); }
  const m = [...at].map(([x, y]) => [x, y.reduce((p, q) => p + q, 0) / y.length]).sort((a, b) => a[0] - b[0]); if (m.length < 3) return null;
  const k = m.reduce((b, v, i) => (v[1] > m[b][1] ? i : b), 0); if (!k || k === m.length - 1) return null;
  const x0 = m[k][0], p = r.filter(([x]) => Math.abs(x - x0) <= Math.max(reach, x0 - m[k - 1][0], m[k + 1][0] - x0) + 1e-9).map(([x, y]) => [x - x0, y]);
  const S = [0, 1, 2, 3, 4].map((e) => p.reduce((s, [x]) => s + x ** e, 0)), Y = [0, 1, 2].map((e) => p.reduce((s, [x, y]) => s + y * x ** e, 0));
  const det = (a, b, c) => a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  const R = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]], d = det(...R), put = (j) => det(...R.map((q, i) => q.map((v, z) => (z === j ? Y[i] : v)))) / d, b = put(1), a = put(2);
  if (!(a < 0)) return null; const x = -b / (2 * a); return Math.abs(x) > 0.5 ? null : x0 + x;
}
