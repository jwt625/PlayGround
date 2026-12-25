// Sodium atoms in six crossed beams, and their flight when the light is off. Lengths in cm, speeds in cm/s, times in ms, temperatures in microkelvin.
const HBAR = 1.054571817e-34, KB = 1.380649e-23, U = 1.6605390666e-27;
export const MASS = 22.99 * U, WIDTH = 10e6, WAVE = 589e-9, G = 981;     // line width in Hz as given by the group of 1988
export const VOLUME = 0.2, RADIUS = Math.cbrt((3 * VOLUME) / (4 * Math.PI)); // about 0.2 cubic centimetres, taken as a ball
export const LIFE = 100;                                                  // ms, decay of the glow

/** Temperature reached by Doppler cooling; tune: distance from the line in line widths, below it negative. Infinity on or above the line. */
export const doppler = (tune) => (tune >= 0 ? Infinity : ((HBAR * 2 * Math.PI * WIDTH) / (4 * KB)) * (2 * -tune + 1 / (2 * -tune)) * 1e6);
/** Spread of speed along one direction. */
export const spread = (T) => Math.sqrt((KB * T * 1e-6) / MASS) * 100;
export const recoil = () => { const v = (2 * Math.PI * HBAR) / WAVE / MASS; return { speed: v * 100, T: (MASS * v * v) / KB * 1e6 }; };
/** Light scattered by an atom, 1 on the line. */
export const glow = (tune) => 1 / (1 + 4 * tune * tune);
/** Force of one pair of beams on an atom at speed v (cm/s), in units of (photon momentum x line width / 2 x strength). */
export const drag = (v, tune) => { const s = v / 100 / WAVE / WIDTH, f = (d) => 1 / (1 + 4 * d * d); return f(tune - s) - f(tune + s); };

/** Fixed, even sample of starts in the ball and of speeds (unit spread), for a smooth curve. */
const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
const SAMPLE = Array.from({ length: 12000 }, (_, k) => { const i = k + 20, r = Math.cbrt(halton(i, 2)), c = 2 * halton(i, 3) - 1, p = 2 * Math.PI * halton(i, 5), s = Math.sqrt(1 - c * c), n = (a, b) => { const q = Math.sqrt(-2 * Math.log(1 - halton(i, a))), w = 2 * Math.PI * halton(i, b); return [q * Math.cos(w), q * Math.sin(w)]; }, [u, v] = n(7, 11), [w] = n(13, 17); return [r * s * Math.cos(p), r * c, r * s * Math.sin(p), u, v, w]; });
/** Share of the atoms still inside the ball after t ms in the dark. */
export function kept(t, T) { const s = (spread(T) * t) / 1000 / RADIUS, d = (G * (t / 1000) ** 2) / 2 / RADIUS; let n = 0; for (const [x, y, z, u, v, w] of SAMPLE) if ((x + s * u) ** 2 + (y + s * v - d) ** 2 + (z + s * w) ** 2 < 1) n++; return n / SAMPLE.length; }
/** Misfit of readings [t, share, error] to a temperature. */
export const misfit = (p, T) => p.reduce((s, [t, f, e]) => s + ((f - kept(t, T)) / e) ** 2, 0);
/** How far the temperature can move from T before the misfit grows by one. */
export function margin(p, T) { const m = misfit(p, T); let a = 1; while (a < 6 && misfit(p, T * a) < m + 1) a *= 1.02; return T * (a - 1); }
