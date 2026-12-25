// Calcite rhomb seen from straight above. Lengths in mm, angles in radians unless named otherwise.
export const DEG = Math.PI / 180;
export const FACE = (101 + 52 / 60) * DEG; // obtuse angle of every face, Huygens article 4
export const PIECES = [12, 20, 30, 40];
// refractive indices of calcite, Ghosh 1999, wavelength in nm
const ghosh = (c) => (nm) => { const s = (nm / 1000) ** 2; return Math.sqrt(1 + c[0] + c[1] * s / (s - c[2]) + c[3] * s / (s - c[4])); };
export const nOrd = ghosh([0.73358749, 0.96464345, 1.94325203e-2, 1.82831454, 120]);
export const nExt = ghosh([0.35859695, 0.8242783, 1.06689543e-2, 0.14429128, 120]);
/** Rhomb with three equal obtuse angles at the corner C. x runs in the upper face from C along the bisector, z up.
 *  axis: unit vector of the optic axis; edge: unit vector of the edge going down from C. */
export function rhomb(face = FACE) {
  const cb = Math.cos(face / 2), ce = Math.cos(face), sinE = Math.sqrt((1 - ce) * 2 / 3), cosE = Math.sqrt(1 - sinE ** 2);
  const ax = cosE / cb, ex = ce / cb; // the axis is equally inclined to the three edges
  return { axis: [ax, 0, -Math.sqrt(1 - ax * ax)], edge: [ex, 0, -Math.sqrt(1 - ex * ex)] };
}
/** Direction of the extraordinary ray for a wave travelling along unit vector k: normal to the index surface k.e.k = 1. */
export function rayOf(k, axis, no, ne) {
  const d = k[0] * axis[0] + k[1] * axis[1] + k[2] * axis[2], a = 1 / ne ** 2, b = 1 / no ** 2;
  const s = k.map((q, i) => a * (q - d * axis[i]) + b * d * axis[i]), l = Math.hypot(...s); return s.map((q) => q / l);
}
/** Sideways shift per mm of height for light going straight up out of the upper face (away from the corner C is positive). */
export function slope(nm = 589.3, face = FACE) { const s = rayOf([0, 0, 1], rhomb(face).axis, nOrd(nm), nExt(nm)); return s[0] / s[2]; }
export const bend = (nm, face) => Math.atan(slope(nm, face)) / DEG;
/** Images of a point: [x, y, share of the light]. A second rhomb may lie on the first. Angles in degrees. */
export function images(t1, a1, t2 = 0, a2 = 0, k = slope()) {
  const v = (t, a) => [t * k * Math.cos(a * DEG), t * k * Math.sin(a * DEG)], p = v(t1, a1); if (!t2) return [[0, 0, 0.5], [...p, 0.5]];
  const q = v(t2, a2), c = Math.cos((a2 - a1) * DEG) ** 2, s = 1 - c;
  return [[0, 0, c / 2], [...q, s / 2], [...p, s / 2], [p[0] + q[0], p[1] + q[1], c / 2]];
}
/** Line through the origin: rows of [thickness, separation]. Angle and its standard error in degrees. sd: least error of one reading, mm. */
export function fit(rows, sd = 0.07) {
  const xx = rows.reduce((s, r) => s + r[0] ** 2, 0), m = rows.reduce((s, r) => s + r[0] * r[1], 0) / xx, n = rows.length;
  const s = n > 1 ? Math.sqrt(rows.reduce((q, r) => q + (r[1] - m * r[0]) ** 2, 0) / (n - 1)) : 0;
  return { m, angle: Math.atan(m) / DEG, err: Math.max(s, sd) / Math.sqrt(xx) / (1 + m * m) / DEG };
}
