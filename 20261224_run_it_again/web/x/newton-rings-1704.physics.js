// Air between a flat glass and a telescope glass. Lengths in mm unless named otherwise.
import { spectrum } from './young-1804.physics.js';
export const INCH = 25.4, SPHERE = 182 * INCH, RADIUS = SPHERE / 2; // diameter of the sphere the glass was ground to
export const SHRINK = 79 / 80;                                       // rings look smaller when measured on top of the glass
export const TILT = 4;                                               // degrees, the eye nearly overhead

/**
 * Thickness of air at distance r from the middle. gap: space left at the middle (dust, no pressure);
 * spot: radius of the flattened contact when pressed hard (Hertz's solution for a ball on a flat).
 */
export function thickness(r, { gap = 0, spot = 0 } = {}) {
  if (!spot) return gap + (r * r) / SPHERE;
  if (r <= spot) return gap;
  const q = r / spot;
  return gap + ((spot * spot) / (Math.PI * RADIUS)) * (Math.sqrt(q * q - 1) + (q * q - 2) * Math.acos(1 / q));
}
/** Share of the largest reflection for thickness t (mm), wavelength in nm, light inclined by `tilt` degrees in the air film. */
export const reflected = (t, nm, tilt = 0) => Math.sin((2 * Math.PI * t * Math.cos((tilt * Math.PI) / 180)) / (nm * 1e-6)) ** 2;
/** Red, green, blue (linear) and brightness of the film in daylight, or in one colour of the spectrum. */
const DAY = spectrum(5);
export function colour(t, tilt = 0, one = null) {
  if (one) { const s = reflected(t, one.nm, tilt); return [one.rgb[0] * s, one.rgb[1] * s, one.rgb[2] * s, s]; }
  const o = [0, 0, 0, 0]; for (const w of DAY) { const s = reflected(t, w[0], tilt); o[0] += w[1] * s; o[1] += w[2] * s; o[2] += w[3] * s; o[3] += w[4] * s; } return o;
}
/** Diameter at the film of dark ring m for one wavelength and glasses that just touch. */
export const darkRing = (m, nm, tilt = 0) => 2 * Math.sqrt((m * nm * 1e-6 * RADIUS) / Math.cos((tilt * Math.PI) / 180));
/** Straight line of diameter squared against ring number: [m, d on the upper surface]. Gives the step of air per dark ring in nm, for upright light. */
export function step(points, tilt = TILT) {
  const k = Math.cos((tilt * Math.PI) / 180) / (4 * SPHERE) * 1e6, p = points.map(([m, d]) => [m, (d / SHRINK) ** 2]), n = p.length;
  const mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n, xx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0);
  const slope = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / xx, cut = my - slope * mx, rest = p.reduce((s, q) => s + (q[1] - cut - slope * q[0]) ** 2, 0);
  return { air: slope * k, err: n > 2 ? Math.sqrt(rest / (n - 2) / xx) * k : null, slope, cut };
}
