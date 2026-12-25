// Stellar interferometer on the 100-inch telescope. Lengths in metres, angles in radians unless named otherwise.
export const INCH = 0.0254, ARCSEC = Math.PI / 648000, WAVE = 575e-9;
export const FOCAL = 40.84, INNER = 45 * INCH, OPENING = 6 * INCH; // focal length, inner mirror spacing, mirror width
export const FRINGE = WAVE * FOCAL / INNER;                        // fringe spacing at the focus
export const PATH_PER_TURN = 45e-6;                                // change of air path for one turn of the wedge rod
export const DIAMETER = 0.047;                                     // arcsec; the star of this model, see the notes on the page
export const COHERENCE = 5.5e-6;                                   // with this the fringes last about a third of a turn

/** Bessel function J1 (Abramowitz and Stegun 9.4.4 and 9.4.6). */
export function J1(x) {
  const a = Math.abs(x); let v;
  if (a < 3) { const t = (a / 3) ** 2; v = a * (0.5 + t * (-0.56249997 + t * (0.21093573 + t * (-0.03954289 + t * (0.00443319 + t * (-0.00031761 + t * 0.00001109)))))); }
  else { const t = 3 / a, f = 0.79788456 + t * (0.00000156 + t * (0.01659667 + t * (0.00017105 + t * (-0.00249511 + t * (0.00113653 - t * 0.00020033))))), p = a - 2.35619449 + t * (0.12499612 + t * (0.0000565 + t * (-0.00637879 + t * (0.00074348 + t * (0.00079824 - t * 0.00029166))))); v = f * Math.cos(p) / Math.sqrt(a); }
  return x < 0 ? -v : v;
}
const jinc = (x) => (Math.abs(x) < 1e-6 ? 1 : 2 * J1(x) / x);
/** Fringe contrast of an evenly bright disk (signed: beyond the first zero bright and dark change places). */
export const contrast = (arcsec, spacing, wave = WAVE) => jinc(Math.PI * arcsec * ARCSEC * spacing / wave);
/** Brightness of the star image of one round opening, r in metres from its centre. */
export const airy = (r, wave = WAVE) => jinc(Math.PI * OPENING * r / (wave * FOCAL)) ** 2;
/** Fringes in white light fade when the two paths differ. */
export const envelope = (path) => Math.exp(-((path / COHERENCE) ** 2));
/** Diameter in arcsec from the spacing at which the fringes vanish. */
export const diameter = (spacing, wave = WAVE) => 1.21967 * wave / spacing / ARCSEC;
