// Reflection from clear bodies in air. Angles in degrees from the upright.
export const RAD = Math.PI / 180;
const dm = (d, m) => d + m / 60;
/** Brewster's table: [name, calculated angle, observed angle]. The index is recovered from the calculated angle, which he got from the index. */
export const TABLE = [
  ['Water', dm(53, 11), dm(52, 45)], ['Fluor spar', dm(55, 9), dm(54, 50)], ['Rock crystal', dm(56, 58), dm(57, 22)],
  ['Orange glass', dm(59, 28), dm(59, 12)], ['Zircon', dm(63, 0), dm(63, 8)], ['Diamond', dm(68, 1), dm(68, 2)],
].map(([name, calc, seen]) => ({ name, n: Math.tan(calc * RAD), seen }));
export const refracted = (i, n) => Math.asin(Math.sin(i * RAD) / n) / RAD;
/** Reflected share of light vibrating across (s) and in (p) the upright plane that holds the rays (Fresnel). */
export function reflect(i, n) {
  const c = Math.cos(i * RAD), t = Math.cos(refracted(i, n) * RAD);
  return { s: ((c - n * t) / (c + n * t)) ** 2, p: ((n * c - t) / (n * c + t)) ** 2 };
}
/** Angle between the reflected and the refracted ray. */
export const between = (i, n) => 180 - i - refracted(i, n);
/** Mean of values and its standard error; least: smallest error allowed for one value. */
export function mean(v, least = 0.35) {
  const m = v.reduce((a, b) => a + b, 0) / v.length, s = v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)) : 0;
  return { m, err: Math.max(s, least) / Math.sqrt(v.length) };
}
/** Screen brightness 0..1 of the image that fades. LAMP sets how much light is needed to be seen. */
export const LAMP = 120;
export const seen = (p) => { const v = Math.max(0, Math.min(1, p * LAMP) - 0.004); return v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055; };
