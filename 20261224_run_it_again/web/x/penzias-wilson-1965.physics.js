// Horn antenna compared with a load in liquid helium at 4080 Mc/s. Temperatures in kelvin.
export const HELIUM = 4.22, GUIDE = 0.38, ROOM = 290;      // load and the warm part of its waveguide (Wilson 1979, Fig. 10); attenuator at room temperature
export const TOTAL = 6.7, AIR = 2.3, LOSS = 0.8, LOBE = 0.1; // the letter: zenith total, atmosphere, ohmic loss, back lobes
export const ERR = { load: 0.3, loss: 0.4 };
export const AIR_TEMP = 260;                               // mean temperature of the absorbing air, assumed
const TAU = -Math.log(1 - AIR / AIR_TEMP);
export const path = (deg) => 1 / Math.sin(deg * Math.PI / 180);
// Emission of a thin absorbing layer, flat Earth
export const air = (deg) => AIR_TEMP * (1 - Math.exp(-TAU * path(deg)));
// What the horn delivers: the part that does not depend on elevation is fixed by the printed zenith total
export const antenna = (deg) => TOTAL - AIR + air(deg);
// Load seen through the room-temperature attenuator
export const load = (dB, guide = GUIDE) => { const t = 10 ** (-dB / 10); return (HELIUM + guide) * t + ROOM * (1 - t); };
export const balance = (T, guide = GUIDE) => -10 * Math.log10((ROOM - T) / (ROOM - HELIUM - guide));
// Straight line y = a + b x; errors from the scatter, but not less than the error floor of one reading
export function line(p, floor = 0.07) {
  const n = p.length, mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n, sxx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0);
  if (n < 2 || sxx < 0.05) return null;
  const b = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / sxx, a = my - b * mx, ss = p.reduce((s, q) => s + (q[1] - a - b * q[0]) ** 2, 0);
  const e = Math.max(floor, n > 2 ? Math.sqrt(ss / (n - 2)) : 0); return { a, b, err: e / Math.sqrt(sxx), at: a + b };
}
// Total at the zenith minus air, loss and back lobes; errors added directly, as the authors did
export const rest = (f) => ({ value: f.at - f.b - LOSS - LOBE, err: ERR.load + ERR.loss + f.err });
