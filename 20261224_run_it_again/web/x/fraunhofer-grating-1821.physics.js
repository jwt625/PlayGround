// Sunlight through a frame of parallel wires, seen in the telescope of a theodolite. Angles in arc minutes unless said otherwise.
export const INCH = 27.070; // Paris inch, mm
export const MIN = Math.PI / 180 / 60;
// opening between wires and wire thickness, Paris inches (as he printed them)
export const GRATINGS = { fine: { gap: 0.000628, wire: 0.001324 }, coarse: { gap: 0.003862, wire: 0.002021 } };
export const period = (k) => (GRATINGS[k].gap + GRATINGS[k].wire) * INCH; // mm
export const WIDTH = 260 * period('coarse'); // mm of wires: 260 in the first grating; the same width is assumed for the other
export const SLIT = 0.01 / 463.5 / MIN; // width of the slit seen from the grating
// Dark lines, modern wavelengths in air, nm; second number: equivalent width in nm, assumed, stronger than in the Sun so that they show
export const LINES = [['C', 656.3, 2], ['D', 589.0, 1.5], ['D', 589.6, 1.5], ['E', 527.0, 1.8], ['F', 486.1, 2], ['G', 430.8, 2.2], ['H', 396.8, 2.2], ['H', 393.4, 2.2]];
export const NAMED = { C: 656.3, D: 589.3, E: 527.0, F: 486.1, G: 430.8, H: 395.1 }; // middle of a pair for D and H
export const angle = (nm, m, k) => Math.asin(m * nm * 1e-6 / period(k)) / MIN;
export const length = (min, m, k) => period(k) * Math.sin(min * MIN) / m * 1e6; // nm
// Light sent into spectrum m by one opening, 1 in the middle
export const envelope = (m, k) => { const v = Math.PI * m * GRATINGS[k].gap / period(k) * INCH; return v ? (Math.sin(v) / v) ** 2 : 1; };
export const blur = (nm) => Math.hypot(SLIT, 0.886 * nm * 1e-6 / WIDTH / MIN); // width at half height of a line
// Part of the light left at wavelength nm in spectrum m, dark lines blurred by slit and grating
export function sun(nm, m, k) {
  const w = blur(nm) * MIN * period(k) / m * 1e6; let t = 1; // blur in nm
  for (const [, l, e] of LINES) { const d = (nm - l) / w; if (Math.abs(d) < 2.5) t *= 1 - (1 - Math.exp(-e / (1.064 * w))) * Math.exp(-4 * Math.LN2 * d * d); }
  return t;
}
// Weighted mean of [length, error] pairs
export function mean(v) {
  const s = v.reduce((a, [, e]) => a + 1 / e ** 2, 0), m = v.reduce((a, [x, e]) => a + x / e ** 2, 0) / s;
  const chi = v.length > 1 ? v.reduce((a, [x, e]) => a + ((x - m) / e) ** 2, 0) / (v.length - 1) : 1;
  return { m, err: Math.sqrt(Math.max(1, chi) / s) };
}
export const POINT = 3 / 60; // error allowed for one half angle: reading and setting the wire
export const READ = 2 / 60; // assumed scatter of one circle reading
export const error = (m, k) => period(k) / m * 1e6 * POINT * MIN;
