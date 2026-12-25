// Two prisms and two boards. Angles in radians, lengths in mm, wavelengths in nm.
import { spectrum } from './young-1804.physics.js';
export const DEG = Math.PI / 180, ARCMIN = DEG / 60, FOOT = 304.8, INCH = 25.4;
export const APEX = (63 + 12 / 60) * DEG, SUN = 31 * ARCMIN;                    // refracting angle and the Sun's width, 1672
export const TO_BOARD = 12 * FOOT, TO_WALL = 10 * FOOT, HOLE = INCH / 4;        // second board 12 feet away; the other two are assumed

/** Refractive index: two-term law through his extremes, 77/50 for red and 78/50 for violet (placed at 680 and 410 nm, assumed). */
const Q = 0.02 / (1 / 0.41 ** 2 - 1 / 0.68 ** 2), P0 = 1.54 - Q / 0.68 ** 2;
export const index = (nm) => P0 + Q / (nm / 1000) ** 2;

/** Bending of a ray that meets a prism at incidence i. */
export const bend = (i, n, A = APEX) => { const r = Math.asin(Math.sin(i) / n), s = n * Math.sin(A - r); return Math.abs(s) >= 1 ? NaN : i + Math.asin(s) - A; };
/** Incidence of equal angles on both sides, and the bending there (the least). */
export const evenIncidence = (n, A = APEX) => Math.asin(n * Math.sin(A / 2));
export const leastBend = (n, A = APEX) => 2 * evenIncidence(n, A) - A;
/** Index from the least bending, and from the bending at any known incidence. */
export const indexFromLeast = (d, A = APEX) => Math.sin((A + d) / 2) / Math.sin(A / 2);
export function indexFrom(d, i, A = APEX) { let a = 1.2, b = 1.8; for (let k = 0; k < 50; k++) { const m = (a + b) / 2, q = bend(i, m, A); if (q < d) a = m; else b = m; } return (a + b) / 2; }

const MID = index(550);
export const REST = evenIncidence(MID);                    // both prisms start at equal angles for the middle colour
export const LINE = leastBend(index(415)) + 4 * ARCMIN;    // direction from the first hole to the second one
export const FIXED = bend(REST, MID);                      // bending of the middle colour in the second prism, the zero of the wall scale

/** Direction of colour nm after the first prism, turned by `turn`, for light from the middle of the Sun; relative to the hole line. */
export const sideways = (nm, turn) => bend(REST + turn, index(nm)) - LINE;

/** Width of the Sun's image after the first prism, as a share of its height. A ray tilted towards the bent side meets the prism at a smaller incidence. */
export const squeeze = (nm, turn) => 1 - (bend(REST + turn + 1e-5, index(nm)) - bend(REST + turn - 1e-5, index(nm))) / 2e-5;

const COLOURS = spectrum(5, 400, 700), W = COLOURS.map((c) => c[4]);
/**
 * Light through both holes: list of {nm, off, share}: off is the angle to the hole line, share the part of the full beam.
 * turn = null: first prism taken away and the boards in line with the Sun.
 */
export function selected(turn, hole = HOLE) {
  const open = (2 * hole) / TO_BOARD, out = [], n = 9;
  for (const [k, c] of COLOURS.entries()) for (let j = 0; j < n; j++) {
    const off = ((j + 0.5) / n - 0.5) * open, pass = 1 - Math.abs(off) / (open / 2);
    let s = off; // place on the Sun that sends this colour in this direction
    if (turn !== null) for (let q = 0; q < 4; q++) { const n = index(c[0]), e = bend(REST + turn - s, n) + s - LINE - off, d = 1 - (bend(REST + turn - s + 1e-5, n) - bend(REST + turn - s, n)) / 1e-5; s -= e / d; }
    const u = s / (SUN / 2); if (Math.abs(u) >= 1) continue;
    out.push({ k, nm: c[0], off, share: pass * Math.sqrt(1 - u * u) * 2 / n });
  }
  return out;
}
/** Place on the wall (mm, larger is more bent) of a ray leaving the holes at angle off. */
export const landing = (nm, off) => TO_WALL * Math.tan(bend(REST - off, index(nm)) + off - FIXED);
/** Bending in the second prism that belongs to a place on the wall. */
export const bendAt = (y) => FIXED + Math.atan(y / TO_WALL);
/** Middle (weighted by brightness to the eye) and full length of the patch, in mm. */
export function patch(rays) {
  let t = 0, m = 0; const q = rays.map((r) => { const w = r.share * W[r.k], y = landing(r.nm, r.off); t += w; m += w * y; return [y, w]; }); m /= t;
  const y = q.map((v) => v[0]); return { light: t, middle: m, length: Math.max(...y) - Math.min(...y) + HOLE };
}
export { COLOURS };
