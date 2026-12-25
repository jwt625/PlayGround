// Two glass plates, one after the other, each reflecting at the same angle of incidence. Angles in degrees.
export const N = 1.5, CONE = 1, STRAY = 0.002; // index, half-width of the cone of light, stray light: assumed
const rad = (d) => (d * Math.PI) / 180;

/** Fresnel: share of light reflected by one surface, vibrating across (s) and in (p) the plane of incidence. */
export function fresnel(deg, n = N) {
  if (Math.abs(deg) < 1e-6) { const r = ((n - 1) / (n + 1)) ** 2; return { s: r, p: r }; }
  const i = rad(deg), r = Math.asin(Math.sin(i) / n);
  return { s: (Math.sin(i - r) / Math.sin(i + r)) ** 2, p: (Math.tan(i - r) / Math.tan(i + r)) ** 2 };
}
/** Share of ordinary light left after both plates, the second turned by phi about the beam. */
export function twice(deg, phi, n = N) {
  const { s, p } = fresnel(deg, n), c = Math.cos(rad(phi)) ** 2, q = 1 - c;
  return 0.5 * (s * (s * c + p * q) + p * (s * q + p * c));
}
export const brewster = (n = N) => (Math.atan(n) * 180) / Math.PI;
const FULL = twice(brewster(), 0);
/** What reaches the eye: averaged over the cone, with stray light; 1 is the full light at the special angle. */
export const seen = (deg, phi) => [-1, -0.5, 0, 0.5, 1].reduce((q, k) => q + twice(deg + k * CONE, phi), 0) / 5 / FULL + STRAY;
/** Angle between the two plates themselves when the second is turned by phi. */
export const between = (deg, phi) => { const c = Math.cos(rad(deg)), s = Math.sin(rad(deg)); return (Math.acos(c * c + s * s * Math.cos(rad(phi))) * 180) / Math.PI; };

/** Fit of brightness = a cos(phi)^k through readings [[phi, brightness]], on logarithms. */
export function power(readings) {
  const q = readings.filter(([f, b]) => b > 0 && Math.cos(rad(f)) > 0.05).map(([f, b]) => [Math.log(Math.cos(rad(f))), Math.log(b)]);
  const m = q.length, mx = q.reduce((s, v) => s + v[0], 0) / m, my = q.reduce((s, v) => s + v[1], 0) / m;
  const sxx = q.reduce((s, v) => s + (v[0] - mx) ** 2, 0); if (m < 2 || sxx < 1e-6) return null;
  const k = q.reduce((s, v) => s + (v[0] - mx) * (v[1] - my), 0) / sxx, a = my - k * mx;
  const rss = q.reduce((s, v) => s + (v[1] - a - k * v[0]) ** 2, 0);
  return { k, a: Math.exp(a), err: m > 2 ? Math.sqrt(rss / (m - 2) / sxx) : null };
}
