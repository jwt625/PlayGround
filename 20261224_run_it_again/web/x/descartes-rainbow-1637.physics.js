// Light through a round drop. Angles in degrees unless named rad; offsets as a share of the radius.
export const DEG = Math.PI / 180;
export const N_PAPER = 250 / 187;   // his ratio for water
export const SUN_HALF = 17 / 60;    // his half width of the Sun
export const RED = 700, VIOLET = 400;
/** Index of water, Cauchy form through 1.331 at 700 nm and 1.339 at 400 nm (approximate between). */
const B = (1.339 - 1.331) / (1 / 0.4 ** 2 - 1 / 0.7 ** 2), A = 1.331 - B / 0.7 ** 2;
export const nWater = (nm) => A + B / (nm / 1000) ** 2;
/** Angle in and angle inside, in radians. */
export const inside = (b, n) => [Math.asin(b), Math.asin(b / n)];
/** Turn of a ray after k reflections inside, radians. */
export const turn = (b, n, k) => { const [i, r] = inside(b, n); return 2 * (i - r) + k * (Math.PI - 2 * r); };
/** Angle between the leaving ray, followed back from the eye, and the line from the Sun through the eye. */
export const bow = (b, n, k) => (k === 1 ? Math.PI - turn(b, n, 1) : turn(b, n, 2) - Math.PI) / DEG;
/** Offset at which the angle turns round, and the angle there. */
export const edgeOffset = (n, k) => Math.sqrt(((k + 1) ** 2 - n * n) / ((k + 1) ** 2 - 1));
export const edge = (n, k) => bow(edgeOffset(n, k), n, k);
/** Share of the light left after two crossings and k reflections, mean of both polarisations. */
export function share(b, n, k) {
  const [i, r] = inside(b, n), ci = Math.cos(i), cr = Math.cos(r);
  const s = ((ci - n * cr) / (ci + n * cr)) ** 2, p = ((n * ci - cr) / (n * ci + cr)) ** 2;
  return ((1 - s) ** 2 * s ** k + (1 - p) ** 2 * p ** k) / 2;
}
/** Path of one ray in a drop of radius 1 at the origin, light going right: points, then leaving direction. b > 0 enters above the middle. */
export function path(b, n, k) {
  const s = Math.sign(b) || 1, [i, r] = inside(Math.abs(b), n), pts = [];
  let a = Math.PI - i; for (let q = 0; q <= k + 1; q++) { pts.push([Math.cos(a), s * Math.sin(a)]); a -= Math.PI - 2 * r; }
  const d = -turn(Math.abs(b), n, k); return { pts, dir: [Math.cos(d), s * Math.sin(d)] };
}
/** Brightness seen from an eye at the origin along unit vector u, flask centre c, radius R; the Sun shines along +x. w: spread of the Sun's disc and flask, rad. */
export function seen(u, c, R, n, k, w) {
  const t = c[0] * u[0] + c[1] * u[1] + c[2] * u[2], m = [c[0] - t * u[0], c[1] - t * u[1], c[2] - t * u[2]], l = Math.hypot(...m), p = l / R;
  if (p >= 1) return 0;
  const D = turn(p, n, k), miss = 1 + u[0] * Math.cos(D) + (l ? m[0] / l : 0) * Math.sin(D); // 1 - cos of the distance from the Sun
  return Math.exp(-miss / (w * w)) * share(p, n, k);
}
export const mean = (a) => a.reduce((p, q) => p + q, 0) / a.length;
export const spread = (a) => (a.length > 1 ? Math.sqrt(a.reduce((p, q) => p + (q - mean(a)) ** 2, 0) / (a.length - 1) / a.length) : null);
