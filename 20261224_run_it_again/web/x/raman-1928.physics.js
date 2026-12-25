// Light scattered with a changed colour. Wavelengths in angstrom in air, shifts in cm^-1.
export const AIR = 1.00028, HCK = 1.438777; // vacuum over air wavelength; h c / k in cm K
export const ARC = [[4046.56, 0.45], [4358.33, 1], [5460.7, 0.7]]; // mercury lines and relative strengths (strengths assumed)
/** Shifts from NIST; relative strengths of the lines are assumed. */
export const LIQUIDS = {
  benzene: [[606, 0.16], [992, 1], [1178, 0.2], [3062, 0.6]],
  tetra: [[217, 0.8], [314, 0.8], [459, 1], [762, 0.25], [790, 0.25]],
};
export const SHARE = 0.01;   // strongest new line against ordinary scattering: assumed, the whole being a few hundredths
export const WIDTH = 4;      // line width on the plate, angstrom: assumed
export const LO = 4000, HI = 5200;

export const wavenumber = (air) => 1e8 / (air * AIR);
export const airWave = (nu) => 1e8 / nu / AIR;
/** New wavelength; a positive shift is towards the red. */
export const moved = (air, shift) => airWave(wavenumber(air) - shift);
export const shiftOf = (exciting, line) => wavenumber(exciting) - wavenumber(line);
/** Strength of the violet line against the red one. */
export const violetRatio = (air, shift, T = 293) => { const n = wavenumber(air); return ((n + shift) / (n - shift)) ** 4 * Math.exp(-HCK * shift / T); };

/** All lines of the scattered light, [wavelength, strength]. */
export function lines(liquid, T = 293) {
  const r = ARC.map((a) => [...a]);
  for (const [w, s] of ARC) for (const [v, q] of LIQUIDS[liquid]) { const red = s * q * SHARE * (1 - v / wavenumber(w)) ** 4; r.push([moved(w, v), red], [moved(w, -v), red * violetRatio(w, v, T)]); }
  return r;
}
/** Light at a place on the plate: lines blurred by the slit, faint wings, a weak even background. */
export function light(x, set, { glow = 0, ground = 1.5e-4 } = {}) {
  let s = ground + glow * Math.exp(-(((x - 4850) / 280) ** 2));
  for (const [w, q] of set) { const d = (x - w) / WIDTH; if (Math.abs(d) < 60) s += q * (Math.exp(-4 * Math.LN2 * d * d) + 4e-4 / (1 + d * d)); }
  return s;
}
/** Blackening of the plate, 0 to 1. */
export const black = (exposure) => 1 - Math.exp(-exposure);

/** Two settings on lines from different exciting lines whose shifts agree. rows: [{from, shift}], latest last. */
export function agreement(rows, within = 15) {
  for (let i = rows.length - 1; i > 0; i--) for (let j = i - 1; j >= 0; j--) if (rows[i].from !== rows[j].from && Math.abs(rows[i].shift - rows[j].shift) < within) {
    const m = (rows[i].shift + rows[j].shift) / 2, same = rows.filter((r) => Math.abs(r.shift - m) < within).map((r) => r.shift);
    return { value: same.reduce((a, b) => a + b, 0) / same.length, err: Math.max(2, (Math.max(...same) - Math.min(...same)) / 2) };
  }
  return null;
}
