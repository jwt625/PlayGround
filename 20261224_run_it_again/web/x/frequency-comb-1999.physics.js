// A pulsed laser as a ruler between two continuous lasers. All frequencies in MHz.
export const REFERENCE = 4 * 88376182.599976; // fourth harmonic of the helium-neon reference
export const CAESIUM = 670231932.8899 / 2; // middle of the two caesium lines, 2006 value, used as the truth of this model
export const BASE = 335115000; // results are quoted above this
export const GAP = REFERENCE - CAESIUM;
// Beat of a laser with the comb: distance to the nearest line, and the side the laser is on (+1 above the line)
export function beat(f, rate, offset) { const r = (((f - offset) / rate) % 1 + 1) % 1; return r <= 0.5 ? { at: r * rate, side: 1 } : { at: (1 - r) * rate, side: -1 }; }
// Part of the gap that is not a whole number of lines. The offset of the comb drops out.
export const rest = (q) => q.sideRef * q.beatRef - q.sideCs * q.beatCs;
export const lines = (q) => Math.round((GAP - rest(q)) / q.rate); // true whole number for a correct reading
// Caesium frequency if there are n lines between the lasers
export const caesium = (q, n) => REFERENCE - n * q.rate - rest(q);
// For a reading at another pulse rate: the value nearest to a trial frequency
export const nearest = (q, trial) => caesium(q, Math.round((REFERENCE - trial - rest(q)) / q.rate));
// Rows agree only if they lie closer than any wrong whole number could bring them: one line too many shifts a row by the difference of the pulse rates
export const MEET = 0.3, WIDE = 0.6;
export const wide = (q) => Math.max(...q.map((x) => x.rate)) - Math.min(...q.map((x) => x.rate)) > WIDE - 1e-6;
export function mean(v) { const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, err: v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length) : NaN }; }
