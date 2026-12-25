// A star's radial velocity from many lines at once, and the orbit that follows from a series of nights.
export const G = 6.6743e-11, SUN = 1.98841e30, JUPITER = 1.89813e27, DAY = 86400, C = 299792.458; // SI, km/s
// Circular orbit of Table 1 in the paper of 1995; mean velocity read from its Figure 3
export const ORBIT = { period: 4.2293, swing: 59, top: 2449797.773, mean: -33.255 }; // days, m/s, Julian date of greatest velocity, km/s
export const START = 2449899.5, NIGHTS = 60; // 1995-07-01, 0 h universal time
export const LINES = 5000, WIDTH = 4.7, DEPTH = 0.27, SCATTER = 13; // lines used; dip read from Figure 1: standard width in km/s, depth; m/s
export const LIGHT = 50, HALF = 30, CENTRE = -33; // signal to noise in one sample; the mask is tried from CENTRE - HALF to CENTRE + HALF, km/s
export const velocity = (jd, o = ORBIT) => o.mean * 1000 + o.swing * Math.cos(2 * Math.PI * (jd - o.top) / o.period); // m/s, positive when receding
export const shifted = (nm, kms) => nm * (1 + kms / C);
// Light left in the spectrum at a distance (km/s) from the middle of a line
export const line = (d, depth) => 1 - depth * Math.exp(-d * d / (2 * WIDTH * WIDTH));
// Mean light at all mask lines for each trial velocity. Every sample of every line has its own noise.
export function correlate(kms, r) {
  const out = [], n = 2 * HALF + 1, sum = new Float64Array(n);
  for (let k = 0; k < LINES; k++) { const depth = DEPTH * (0.2 + 1.6 * r()); for (let i = 0; i < n; i++) { const f = line(CENTRE - HALF + i - kms, depth); sum[i] += f + Math.sqrt(f) / LIGHT * r.normal(); } }
  for (let i = 0; i < n; i++) out.push([CENTRE - HALF + i, sum[i] / LINES]);
  return out;
}
export function solve(A, b) { // Gauss elimination; b may hold several columns
  const n = A.length, M = A.map((q, i) => [...q, ...[b[i]].flat()]);
  for (let i = 0; i < n; i++) { let p = i; for (let j = i + 1; j < n; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j; [M[i], M[p]] = [M[p], M[i]]; for (let j = 0; j < n; j++) if (j !== i) { const f = M[j][i] / M[i][i]; for (let k = i; k < M[i].length; k++) M[j][k] -= f * M[i][k]; } }
  return M.map((q, i) => q.slice(n).map((v) => v / q[i]));
}
const normal = (rows) => rows[0].map((_, i) => rows[0].map((_, j) => rows.reduce((s, q) => s + q[i] * q[j], 0)));
// Least-squares Gauss curve through the dip: level, depth, middle, width
export function dip(points) {
  const low = points.reduce((a, p) => (p[1] < a[1] ? p : a)); let q = [1, 1 - low[1], low[0], 5];
  for (let it = 0; it < 12; it++) {
    const J = [], e = []; for (const [v, y] of points) { const u = (v - q[2]) / q[3], g = Math.exp(-u * u / 2); J.push([1, -g, -q[1] * g * u / q[3], -q[1] * g * u * u / q[3]]); e.push(y - q[0] + q[1] * g); }
    const d = solve(normal(J), J[0].map((_, i) => J.reduce((s, w, k) => s + w[i] * e[k], 0))); q = q.map((v, i) => v + d[i][0]);
  }
  return { level: q[0], depth: q[1], middle: q[2], width: q[3] };
}
// One exposure. The noise of the light gives about 2 m/s; the rest of the 13 m/s is put in as a shift of the whole spectrum.
export function observe(jd, r) {
  const rest = Math.sqrt(SCATTER ** 2 - 2.4 ** 2), points = correlate((velocity(jd) + rest * r.normal()) / 1000, r), fit = dip(points);
  return { jd, points, fit, v: fit.middle * 1000 };
}
// Hand-set curve against the readings. top: time of greatest velocity. The mean velocity is the one that fits best.
export function judge(obs, period, swing, top) {
  const n = obs.length, c = obs.map((o) => Math.cos(2 * Math.PI * (o.jd - top) / period)), mean = obs.reduce((s, o, i) => s + o.v - swing * c[i], 0) / n;
  const sq = obs.reduce((s, o, i) => s + (o.v - mean - swing * c[i]) ** 2, 0), scatter = n > 4 ? Math.sqrt(sq / (n - 4)) : NaN; let dP = NaN, dK = NaN, dm = NaN;
  if (n > 5 && swing > 0) {
    const w = 2 * Math.PI / period, J = obs.map((o, i) => { const s = Math.sin(w * (o.jd - top)); return [1, c[i], swing * s, swing * s * w * (o.jd - top) / period]; });
    const V = solve(normal(J), [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
    const s = Math.max(scatter, SCATTER); dK = s * Math.sqrt(V[1][1]); dP = s * Math.sqrt(V[3][3]); /* a lucky set of nights is not trusted beyond the known error */ dm = leastMass(period, swing) * Math.hypot(dK / swing, dP / period / 3);
  }
  return { mean, scatter, dP, dK, dm };
}
// Least mass of the companion in Jupiter masses, circular orbit, companion much lighter than the star (star in solar masses)
export const leastMass = (days, ms, star = 1) => ms * Math.cbrt(days * DAY / (2 * Math.PI * G)) * Math.cbrt(star * SUN) ** 2 / JUPITER;
export const distance = (days, star = 1) => Math.cbrt(G * star * SUN * (days * DAY / (2 * Math.PI)) ** 2) / 1.495978707e11; // astronomical units
