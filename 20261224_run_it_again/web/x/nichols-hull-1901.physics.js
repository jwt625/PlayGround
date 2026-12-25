// A torsion balance pushed by light. Forces in dyne, lengths in cm unless named, deflections in mm on the scale, power in watt.
export const C = 2.99792458e10, REFLECT = 0.92, PERIOD = 24, KEEP = 0.783; // keep: one swing against the one before to the same side (read so because it comes near their factor 1.357)
export const FIBRE = 0.363e-5, ARM = 0.78;                                // dyne cm per mm of scale; arm worked out from their force and deflection
export const POWER = 0.164, EXPOSE = 6;                                    // beam that gives their force of 1901; seconds
export const DISC = { grams: 4.8, heat: 0.235, cool: 110 };                // blackened silver disc; heat in J/(g K); cooling time in s, assumed

export const push = (watt, r = REFLECT) => ((1 + r) * watt * 1e7) / C;
export const steady = (force, arm = ARM) => (force * arm) / FIBRE;
const DAMP = -Math.log(KEEP) / PERIOD, W2 = (2 * Math.PI / PERIOD) ** 2 + DAMP ** 2;
/** One step of the balance: s = [deflection, speed], drive = the deflection the forces would hold for ever. */
export function swing(s, drive, dt) { const n = Math.max(1, Math.ceil(dt / 0.02)), h = dt / n; for (let k = 0; k < n; k++) { s[1] += h * (W2 * (drive - s[0]) - 2 * DAMP * s[1]); s[0] += h * s[1]; } return s; }
/** First turning point, as a multiple of the steady deflection, when the light is on for t seconds. */
export function throwFactor(t) { const s = [0, 0]; let top = 0; for (let q = 0; q < 14; q += 0.005) { swing(s, q < t ? 1 : 0, 0.005); if (s[0] < top) break; top = s[0]; } return top; }
/** Push of the warmed gas after a long time, as a multiple of the push of light, for the silver face. An illustrative curve. */
export const gasShare = (mmHg) => { const l = Math.log10(mmHg); return 6 * Math.exp(-(((l + 1.5) / 0.75) ** 2)) - 1.1 * Math.exp(-(((l - 0.2) / 0.5) ** 2)); };
export const GAS_TIME = 60;
/** One step of the gas push: g in units of its final value. */
export const warm = (g, on, dt) => g + ((on ? 1 : 0) - g) * (1 - Math.exp(-dt / GAS_TIME));
/** Force from a first throw in mm. */
export const forceFrom = (mm, t = EXPOSE) => ((mm / throwFactor(t)) * FIBRE) / ARM;
/** Warming of the disc in the beam, and the power from the first slope (K/s). */
export const warming = (watt, t) => (watt * DISC.cool) / (DISC.grams * DISC.heat) * (1 - Math.exp(-t / DISC.cool));
export const powerFrom = (slope) => slope * DISC.grams * DISC.heat;
