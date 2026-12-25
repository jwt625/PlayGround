// A graduated disc, half in water or with a half-cylinder of glass below. Disc radius 1, centre at the origin, y up. Angles from the vertical in degrees.
export const DEG = Math.PI / 180;
export const N = { water: 1.333, glass: 1.5 };
export const SET = [10, 20, 30, 40, 50, 60, 70, 80];
export const TABLE = { water: [8, 15.5, 22.5, 29, 35, 40.5, 45.5, 50], glass: [7, 13.5, 19.5, 25, 30, 34.5, 38.5, 42] };
export const EYE = 1.9, GLASS = 0.72; // distance of the eye, radius of the half-cylinder
/** Sine law. */
export const bend = (i, n) => Math.asin(Math.sin(i * DEG) / n) / DEG;
/** The rule that reproduces his columns. */
export const rule = (i, a) => a * i - 0.0025 * i * i;
export const steps = (r) => r.slice(1).map((v, k) => v - r[k]);

const refract = ([x, y], [nx, ny], q) => { // unit direction, unit normal against it, q = n before / n after
  const c = -(x * nx + y * ny), k = 1 - q * q * (1 - c * c); if (k < 0) return null; const s = q * c - Math.sqrt(k); return [q * x + s * nx, q * y + s * ny];
};
const hit = ([x, y], [u, v], R) => { const b = x * u + y * v; return -b + Math.sqrt(Math.max(0, b * b - (x * x + y * y - R * R))); };
/** Line of sight leaving the eye at a small angle off (rad) from the line through the centre, marker set at i. h: height of the flat surface. Points down to the arc and the arc angle reached. */
export function sight(i, off, kind, h = 0) {
  const a = i * DEG, e = [-EYE * Math.sin(a), EYE * Math.cos(a)], d = [Math.sin(a + off), -Math.cos(a + off)];
  const t = (h - e[1]) / d[1], s = [e[0] + t * d[0], h], pts = [e, s]; let q = refract(d, [0, 1], 1 / N[kind]), p = s;
  if (kind === 'glass') { if (Math.hypot(...s) >= GLASS) return null; const l = hit(s, q, GLASS); p = [s[0] + l * q[0], s[1] + l * q[1]]; pts.push(p); q = refract(q, [-p[0] / GLASS, -p[1] / GLASS], N.glass); if (!q) return null; }
  const l = hit(p, q, 1), z = [p[0] + l * q[0], p[1] + l * q[1]]; pts.push(z); return { pts, arc: Math.atan2(z[0], -z[1]) / DEG };
}
/** Direction in which the eye sees a rod standing at arc angle rho: angle off the line through the centre, rad. */
export function seenAt(i, rho, kind, h = 0) {
  let lo = -0.45, hi = Math.min(0.45, (89.5 - i) * DEG); for (let k = 0; k < 40; k++) { const m = (lo + hi) / 2, s = sight(i, m, kind, h); if (s ? s.arc < rho : m < 0) lo = m; else hi = m; }
  return (lo + hi) / 2;
}
/** Share of light crossing the surface, mean of both polarisations. */
export function through(i, n) { const a = i * DEG, r = Math.asin(Math.sin(a) / n), c = Math.cos(a), d = Math.cos(r); return 1 - (((c - n * d) / (c + n * d)) ** 2 + ((n * c - d) / (n * c + d)) ** 2) / 2; }
/** Ratio of sines from readings [[i, r]]: straight line through zero of sin i against sin r, and its error. */
export function ratio(q) {
  const p = q.map(([i, r]) => [Math.sin(r * DEG), Math.sin(i * DEG)]), s = p.reduce((m, [x]) => m + x * x, 0), k = p.reduce((m, [x, y]) => m + x * y, 0) / s;
  return { k, err: p.length > 1 ? Math.sqrt(p.reduce((m, [x, y]) => m + (y - k * x) ** 2, 0) / (p.length - 1) / s) : null };
}
