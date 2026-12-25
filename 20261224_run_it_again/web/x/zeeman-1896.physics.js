// Sodium D lines in a magnetic field, seen with a concave grating. Lengths on the eyepiece scale in mm, wavelengths in angstrom.
export const C = 299792458, D2 = 5889.95, D1 = 5895.92, GAP = D1 - D2; // angstrom
export const RADIUS = 3048, PITCH = 25.4 / 14438;                        // grating: 10 feet, lines per inch, both in mm
export const DISPERSION = RADIUS / (PITCH * 1e7);                        // mm per angstrom, first order, seen square to the grating
export const ANGLE = Math.asin(5893e-7 / PITCH);                         // between slit and eyepiece at the grating, radians
export const WIDTH = 0.13;                                               // spread of each line, angstrom: assumed
const LORENTZ = 46.686;                                                  // per metre and tesla, modern

/** Shift of a simple line in angstrom at B tesla. */
export const shift = (B, L = 5893) => (L * 1e-10) ** 2 * LORENTZ * B * 1e10;
/** Field in tesla for a current in ampere: 1 tesla at 27 A, levelling off (assumed curve). */
export const field = (amp) => Math.tanh(amp / 27) / Math.tanh(1);

// parts of each line as [shift in units of the simple one, share]. Across the field all parts are seen; along it only
// the circular ones, and an analyser leaves those with one sense of turning.
const ACROSS = { D1: [[-4 / 3, 1 / 4], [-2 / 3, 1 / 4], [2 / 3, 1 / 4], [4 / 3, 1 / 4]], D2: [[-5 / 3, 1 / 16], [-1, 3 / 16], [-1 / 3, 1 / 4], [1 / 3, 1 / 4], [1, 3 / 16], [5 / 3, 1 / 16]] };
const ONE = { D1: [[4 / 3, 1]], D2: [[1, 3 / 4], [5 / 3, 1 / 4]] };
/** Brightness at offset x (angstrom) from the middle of a line. B in tesla. facing: null across the field; along it +1 when the field
 *  points to the observer, -1 away, behind an analyser that passes light turning anticlockwise as the observer sees it. */
export function profile(line, x, B, facing = null) {
  const s = shift(B), parts = facing === null ? ACROSS[line] : ONE[line];
  let v = 0;
  // negative charge: with the field towards the observer the anticlockwise light is the faster one, so its wavelength is shorter
  for (const [d, w] of parts) { const q = x - (facing === null ? d : -facing * d) * s; v += w * Math.exp(-q * q / (2 * WIDTH * WIDTH)); }
  return v;
}
/** Charge over mass in 10^7 electromagnetic units per gram, from a wavelength shift in angstrom at B tesla. */
export const chargeToMass = (dL, B, L = 5893) => (4 * Math.PI * C * dL * 1e-10) / ((L * 1e-10) ** 2 * B) / 1e11;

/** Notebook readings [{line, side, amp, mm}] to the result. Each line needs both edges without field; the shift needs both edges with it. */
export function result(r) {
  const mean = (line, side, amp) => { const v = r.filter((q) => q.line === line && q.side === side && q.amp === amp).map((q) => q.mm); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; };
  const mid = (l) => (mean(l, 'left', 0) + mean(l, 'right', 0)) / 2, gap = mid('D1') - mid('D2'), out = [];
  for (const line of ['D2', 'D1']) for (const amp of new Set(r.filter((q) => q.amp).map((q) => q.amp))) {
    const w = (mean(line, 'right', amp) - mean(line, 'left', amp) - mean(line, 'right', 0) + mean(line, 'left', 0)) / 2;
    if (Number.isFinite(w)) out.push({ w, amp });
  }
  const res = { gap, shift: out.length ? out.reduce((a, q) => a + q.w, 0) / out.length : NaN, value: NaN, err: null };
  if (!Number.isFinite(gap) || !out.length) return res;
  const e = out.map((q) => chargeToMass((q.w / gap) * GAP, field(q.amp))); res.value = e.reduce((a, b) => a + b, 0) / e.length;
  if (e.length > 1) res.err = Math.sqrt(e.reduce((a, b) => a + (b - res.value) ** 2, 0) / (e.length - 1) / e.length);
  return res;
}
