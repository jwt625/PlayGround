// Polarisation correlations of photon pairs seen by two two-channel polarimeters. Angles in degrees.
export const CUBE_I = { pass: 0.950, leak: 0.007 }, CUBE_II = { pass: 0.930, leak: 0.007 }; // measured, each +/- 0.005
export const APERTURE = 0.984;           // loss of correlation because the lenses collect light from a finite cone
export const RATE = 80;                  // true coincidences per second, all four channels together
export const WINDOW = 20e-9;             // coincidence window, s
export const SINGLES = 22360;            // counts per second on each tube; gives about 10 accidentals per second and channel
export const ACCIDENTAL = SINGLES * SINGLES * WINDOW;
const eff = ({ pass, leak }) => (pass - leak) / (pass + leak);
export const CONTRAST = APERTURE * eff(CUBE_I) * eff(CUBE_II);

/** Angle between two polariser axes, folded to 0..90. */
export const between = (a, b) => { const d = Math.abs(a - b) % 180; return d > 90 ? 180 - d : d; };
/** Expected correlation: quantum theory with these cubes, and photons that carry a common hidden direction. */
export const quantum = (t, v = CONTRAST) => v * Math.cos(2 * t * Math.PI / 180);
export const carried = (t) => 1 - between(t, 0) / 45;

/** One pair with instructions: both photons know the same direction L, each cube decides by itself. */
export const obey = (angle, L) => (Math.cos(2 * (angle - L) * Math.PI / 180) >= 0 ? 1 : -1);

/** Probabilities of ++, +-, -+, -- */
export const chances = (E) => [(1 + E) / 4, (1 - E) / 4, (1 - E) / 4, (1 + E) / 4];

/** Raw coincidences in the four channels during T seconds, accidentals included. */
export const count = (rnd, E, T) => chances(E).map((p) => rnd.poisson((RATE * p + ACCIDENTAL) * T));

/** Correlation and its counting error from raw counts. */
export function correlation(n, T, subtract = true) {
  const back = subtract ? ACCIDENTAL * T : 0, same = n[0] + n[3] - 2 * back, diff = n[1] + n[2] - 2 * back, all = same + diff;
  if (!(all > 0)) return { E: NaN, err: NaN };
  const E = (same - diff) / all;
  return { E, err: Math.sqrt((1 - E) ** 2 * (n[0] + n[3]) + (1 + E) ** 2 * (n[1] + n[2])) / all };
}
/** S = E(a,b) - E(a,b') + E(a',b) + E(a',b'). */
export const SIGN = [1, -1, 1, 1];
export const combine = (list) => ({ S: list.reduce((s, q, i) => s + SIGN[i] * q.E, 0), err: Math.hypot(...list.map((q) => q.err)) });
