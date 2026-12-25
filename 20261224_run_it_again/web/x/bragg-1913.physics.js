// X-ray spectrometer with rock salt. Angles in degrees, measured from the crystal face; lengths in angstrom.
export const HC = 12.398419843;                                   // keV angstrom
// palladium lines: photon energy in keV (X-ray Data Booklet) and strength (the last one assumed)
export const LINES = [[21.1771, 2 / 3], [21.0201, 1 / 3], [23.8187, 0.2]].map(([e, k]) => ({ L: HC / e, k }));
export const MEAN = (2 * LINES[0].L + LINES[1].L) / 3;              // the strong pair, not separated here
export const D_TRUE = 2.82, D_BOOK = 2.81;                           // spacing of the layers along the cube face
export const FACES = { cube: 1, corner: 2 / Math.sqrt(3) };          // spacing relative to the cube face
const ORDER = [0, 1, 0.2, 0.07, 0.03, 0.01], rad = Math.PI / 180;   // strengths of the orders in a simple crystal

/** Spacing in angstrom from density in g/cm^3: half a molecule to each small cube. */
export const spacing = (rho, half = 29.25, hydrogen = 1.64e-24) => Math.cbrt((half * hydrogen) / rho) * 1e8;
export const angle = (n, L, d) => { const s = (n * L) / (2 * d); return s <= 1 ? Math.asin(s) / rad : NaN; };
export const wavelength = (deg, n, d) => (2 * d * Math.sin(deg * rad)) / n;
/** Strength of order n: on the corner face layers of sodium and chlorine alternate and work against each other in odd orders. */
export const strength = (n, face) => (ORDER[n] ?? 0) * (face === 'corner' && n % 2 ? ((17 - 11) / (17 + 11)) ** 2 : 1);

export const SPREAD = 0.1;                                          // slits and crystal together, degrees: assumed
const peaks = {}; for (const face in FACES) { peaks[face] = []; for (const { L, k } of LINES) for (let n = 1; n <= 5; n++) { const a = angle(n, L, D_TRUE * FACES[face]); if (a < 30) peaks[face].push([a, 17 * k * strength(n, face)]); } }
/** Speed of the electroscope leaf in divisions per second at a true glancing angle. */
export const rate = (deg, face = 'cube') => peaks[face].reduce((s, [a, h]) => s + h * Math.exp(-((deg - a) ** 2) / (2 * SPREAD ** 2)), 0.25 + 1.1 * Math.exp(-(((deg - 5) / 8) ** 2)));

/** Mean wavelength from peaks [{deg, n, face}] and its error from their scatter. Angles from the two sides of one order are averaged first. */
export function mean(r, d = D_BOOK) {
  const g = new Map(); for (const q of r) { const k = q.face + q.n; g.set(k, [...(g.get(k) ?? []), q]); }
  const v = [...g.values()].map((s) => { const m = (w) => { const t = s.filter((q) => q.side === w); return t.length ? t.reduce((a, q) => a + q.deg, 0) / t.length : null; }, a = m('left'), b = m('right'); return wavelength(a === null ? b : b === null ? a : (a + b) / 2, s[0].n, d * FACES[s[0].face]); });
  const m = v.reduce((a, b) => a + b, 0) / v.length; return { L: m, err: v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length) : null, orders: v.length };
}
