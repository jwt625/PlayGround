// Residual rays of black bodies. Wavelengths in micrometres, temperatures in kelvin, deflections in mm.
export const C2 = 14387.77, ROOM = 293;
export const CRYSTALS = {
  salt: { bands: [[51.2, 1]], full: 6, reflect: 0.82, name: 'Rock salt' },
  fluorite: { bands: [[24.0, 1], [31.6, 2.0]], full: 4, reflect: 0.8, name: 'Fluorite' },
};
export const planck = (L, T, c2 = C2) => L ** -5 / Math.expm1(c2 / (L * T));
export const wien = (L, T, c2 = C2) => L ** -5 * Math.exp(-c2 / (L * T));
export const rayleigh = (L, T, c2 = C2) => L ** -4 * T * Math.exp(-c2 / (L * T));
const band = (law, crystal, T, c2) => CRYSTALS[crystal].bands.reduce((s, [L, w]) => s + w * law(L, T, c2), 0);

/** Deflection against a body at room temperature, scaled so that 1000 C gives `at`. */
export function curve(law, crystal, T, at = 132, c2 = C2, T0 = 1273) {
  const z = band(law, crystal, ROOM, c2);
  return (at * (band(law, crystal, T, c2) - z)) / (band(law, crystal, T0, c2) - z);
}
/** Ordinary heat that leaks through, about 8 percent of the signal at 1474 C with all faces in place, four times more per missing face. */
export function leak(crystal, T, faces) {
  const c = CRYSTALS[crystal], k = 0.08 * curve(planck, crystal, 1747) / (1747 ** 4 - ROOM ** 4);
  return k * (T ** 4 - ROOM ** 4) * 4 ** (c.full - faces);
}
/** What the galvanometer shows. */
export const signal = (crystal, T, faces) => curve(planck, crystal, T) * CRYSTALS[crystal].reflect ** (faces - CRYSTALS[crystal].full);

/** Best constant of a law for readings [[T, mm]] of one crystal; the height is fitted too. Returns c2 and the rms misfit in mm. */
export function fit(law, crystal, pts, lo = 4000, hi = 40000) {
  const miss = (c2) => { const m = pts.map(([T]) => curve(law, crystal, T, 1, c2)), a = pts.reduce((s, p, i) => s + p[1] * m[i], 0) / m.reduce((s, v) => s + v * v, 0); return [Math.sqrt(pts.reduce((s, p, i) => s + (p[1] - a * m[i]) ** 2, 0) / pts.length), a]; };
  const g = (Math.sqrt(5) - 1) / 2; let a = lo, b = hi;
  for (let i = 0; i < 60; i++) { const c = b - g * (b - a), d = a + g * (b - a); if (miss(c)[0] < miss(d)[0]) b = d; else a = c; }
  const c2 = (a + b) / 2, [rms, height] = miss(c2), d = 200;
  const bend = (miss(c2 + d)[0] ** 2 + miss(c2 - d)[0] ** 2 - 2 * rms ** 2) * pts.length / d ** 2; // curvature of the summed squares
  return { c2, rms, height, err: pts.length > 2 && bend > 0 ? Math.sqrt((2 * rms ** 2 * pts.length) / (pts.length - 2) / bend) : null };
}
