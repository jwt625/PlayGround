// Harmonics of an 800 nm laser, electrons they free from argon, and the pulses they add up to. Femtoseconds, electronvolts, radians.
export const LASER = 800, PERIOD = LASER / 299.792458, W = 2 * Math.PI / PERIOD, QUANTUM = 1239.84198 / LASER, ARGON = 15.76;
export const ODD = [11, 13, 15, 17, 19], SIDE = [12, 14, 16, 18];
/** Assumed: strength of each harmonic (light power), its phase steps, and the phase the atom adds to each sideband. */
export const POWER = [1, 0.95, 0.85, 0.7, 0.5], STEP = [0.6, 0.78, 0.96, 1.14], ATOM = [0.5, 0.3, 0.2, 0.15];
export const electron = (q) => q * QUANTUM - ARGON;
/** Sideband strength against delay, mean 1. CONTRAST: washing out over the focus. */
export const CONTRAST = 0.7;
export const side = (k, delay) => 1 + CONTRAST * Math.cos(2 * W * delay - STEP[k] - ATOM[k]);
/** Phases of the five harmonics from four sideband phases, first harmonic 0. */
export const chain = (side, atom = ATOM) => side.reduce((p, v, k) => [...p, p[k] + v - atom[k]], [0]);
/** Light power of the sum at time t, against all in step = 1. */
export function burst(t, phase, power = POWER) { let c = 0, s = 0, m = 0; ODD.forEach((q, k) => { const a = Math.sqrt(power[k]), x = -q * W * t + phase[k]; c += a * Math.cos(x); s += a * Math.sin(x); m += a; }); return (c * c + s * s) / (m * m); }
/** Time of the highest burst within half a laser period around 0, and its full width at half height in attoseconds. */
export function pulse(phase, power = POWER) {
  let b = [0, 0]; for (let t = -PERIOD / 4; t < PERIOD / 4; t += 0.002) { const v = burst(t, phase, power); if (v > b[1]) b = [t, v]; }
  const go = (d) => { let t = b[0]; while (burst(t, phase, power) > b[1] / 2 && Math.abs(t - b[0]) < PERIOD) t += d * 0.0005; return t; }; return { at: b[0], top: b[1], width: (go(1) - go(-1)) * 1000 };
}
/** Phase and contrast of a cosine at twice the laser frequency through [[delay, value]], least squares. */
export function cosine(r) {
  const m = r.reduce((s, q) => s + q[1], 0) / r.length; let cc = 0, ss = 0, cs = 0, yc = 0, ys = 0; for (const [t, y] of r) { const c = Math.cos(2 * W * t), s = Math.sin(2 * W * t); cc += c * c; ss += s * s; cs += c * s; yc += (y - m) * c; ys += (y - m) * s; }
  const d = cc * ss - cs * cs, a = (yc * ss - ys * cs) / d, b = (ys * cc - yc * cs) / d; return { mean: m, size: Math.hypot(a, b), phase: Math.atan2(b, a) };
}
