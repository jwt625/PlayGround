// Michelson and Morley's interferometer. SI units; readings in divisions of the micrometer screw head.
export const C = 299792458, ORBIT = 29780;   // m/s; mean orbital speed of the Earth
export const PATH = 11, LAMBDA = 5.5e-7;     // m; arm unfolded by the mirrors; with 550 nm the arm is the 2 x 10^7 wavelengths of the paper
export const MARKS = 16, FRINGE = 50;        // marks round the float; divisions per fringe

/** Difference of the two round-trip light paths, in fringes, with one arm at angle a to an ether wind v. Zero without wind. */
export function pathDifference(a, v, d = PATH, lambda = LAMBDA) {
  const b2 = (v / C) ** 2, g = 1 / (1 - b2);
  // light time along an arm at angle q to the wind: 2 d sqrt(1 - b2 sin^2 q) / (1 - b2), in units of 1/c
  // sqrt(1 - e) - 1 is written as -e / (1 + sqrt(1 - e)), else rounding eats the effect
  const f = (e) => -e / (1 + Math.sqrt(1 - e));
  return (2 * d * g * (f(b2 * Math.sin(a) ** 2) - f(b2 * Math.cos(a) ** 2))) / lambda;
}

/** Fringe displacement on turning the stone through 90 degrees. */
export const expected = (v, d = PATH, lambda = LAMBDA) => pathDifference(0, v, d, lambda) - pathDifference(Math.PI / 2, v, d, lambda);

/** Wind speed that would give a displacement s (fringes). */
export const windFor = (s, d = PATH, lambda = LAMBDA) => C * Math.sqrt((s * lambda) / (2 * d));

/** Angle of the stone at mark m (0 to 16). */
export const angle = (m) => (2 * Math.PI * m) / MARKS;

/**
 * One turn: 17 readings (the first mark is read again at the end) in divisions.
 * Least squares for: constant + drift * mark + (s / 2) * cos(2 a). Returns the displacement s in fringes, its
 * standard error, the drift in divisions a turn, and the readings without constant and drift, in fringes.
 */
export function fitTurn(r) {
  const n = r.length, A = [], q = [];
  for (let m = 0; m < n; m++) A.push([1, m - (n - 1) / 2, Math.cos(2 * angle(m)) / 2]);
  const M = [0, 1, 2].map((i) => [0, 1, 2].map((j) => A.reduce((t, a) => t + a[i] * a[j], 0)));
  for (let i = 0; i < 3; i++) q.push(A.reduce((t, a, m) => t + a[i] * r[m], 0));
  const V = inv3(M), p = V.map((v) => v[0] * q[0] + v[1] * q[1] + v[2] * q[2]);
  const ss = A.reduce((t, a, m) => t + (r[m] - a[0] * p[0] - a[1] * p[1] - a[2] * p[2]) ** 2, 0) / (n - 3);
  return { shift: p[2] / FRINGE, err: Math.sqrt(ss * V[2][2]) / FRINGE, drift: p[1] * MARKS, start: p[0] - (p[1] * (n - 1)) / 2,
    left: A.map((a, m) => (r[m] - p[0] - a[1] * p[1]) / FRINGE) };
}
function inv3([[a, b, c], [d, e, f], [g, h, i]]) {
  const D = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  return [[e * i - f * h, c * h - b * i, b * f - c * e], [f * g - d * i, a * i - c * g, c * d - a * f], [d * h - e * g, b * g - a * h, a * e - b * d]].map((r) => r.map((v) => v / D));
}

/** All turns together: opposite marks see the same effect, so 16 marks fold onto 8 directions. [mark, mean, standard error]. */
export function fold(turns) {
  const out = [];
  for (let k = 0; k < 8; k++) {
    const v = turns.flatMap((t) => (k ? [t.left[k], t.left[k + 8]] : [(t.left[0] + t.left[16]) / 2, t.left[8]]));
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    out.push([k, m, Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length)]);
  }
  return out;
}

/** Mean displacement of several turns and its standard error. */
export function combine(turns) {
  const n = turns.length, m = turns.reduce((a, t) => a + t.shift, 0) / n;
  const inner = Math.sqrt(turns.reduce((a, t) => a + t.err ** 2, 0)) / n;
  const outer = n > 2 ? Math.sqrt(turns.reduce((a, t) => a + (t.shift - m) ** 2, 0) / (n - 1) / n) : 0;
  return { shift: m, err: Math.max(inner, outer) };
}

/** Brightness at a distance x (fringes of yellow light) from the central dark fringe, for one wavelength in metres. */
export const fringe = (x, lambda) => (1 - Math.cos((2 * Math.PI * x * LAMBDA) / lambda)) / 2;

// Printed mean readings of 1887 (six turns each), in fringes, at marks 16, 1, 2, ... 16.
export const PRINTED = {
  noon: [0.862, 0.832, 0.824, 0.788, 0.754, 0.762, 0.758, 0.756, 0.706, 0.692, 0.686, 0.688, 0.688, 0.678, 0.672, 0.628, 0.616],
  evening: [1.026, 1.038, 1.050, 1.078, 1.076, 1.082, 1.086, 1.074, 1.068, 1.086, 1.076, 1.084, 1.100, 1.136, 1.144, 1.154, 1.172],
};
/** Scatter of a single reading, in divisions: scatter of the printed means about their fit, times the root of six turns. */
export const SCATTER = Math.sqrt([PRINTED.noon, PRINTED.evening].reduce((t, r) => {
  const f = fitTurn(r.map((x) => x * FRINGE));
  return t + r.reduce((a, _, m) => a + (f.left[m] * FRINGE - (f.shift * FRINGE / 2) * Math.cos(2 * angle(m))) ** 2, 0) / 14;
}, 0) / 2 * 6);

/** What the fringe does during one turn: 17 positions in divisions. v is the ether wind, 0 in our world. */
export function turnOfFringe(rnd, v, start = 100) {
  const drift = 10 * rnd.normal(); // divisions a turn; the printed means drift by -12 and +7
  return Array.from({ length: 17 }, (_, m) => start + (drift * m) / MARKS + SCATTER * rnd.normal() + FRINGE * pathDifference(angle(m), v));
}
