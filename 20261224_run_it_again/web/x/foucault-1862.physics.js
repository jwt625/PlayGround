// Foucault's turning mirror. Lengths in m, n in turns per second, speeds in m/s.
export const C = 299792458, N_AIR = 1.0003, AIR = C / N_AIR;
export const PATH = 20.24;       // turning mirror to last concave mirror, along the folded path
export const RATE = 400;         // teeth of the clock-driven disc passing each second
export const RULING = 1e-4;      // spacing of the lines on the target
export const ABERRATION = 20.45; // arcsec, the value Foucault used

/** Turn of the mirror while light goes to the last mirror and back, in rad. The beam turns by twice as much. */
export const turned = (n, l = PATH, v = AIR) => (2 * Math.PI * n * 2 * l) / v;
/** Shift of the returned image at the distance r of the target from the turning mirror. */
export const shift = (n, r, l = PATH, v = AIR) => 2 * turned(n, l, v) * r;
export const speed = (n, r, d, l = PATH) => (8 * Math.PI * n * l * r) / d;

/** The mirror lights the toothed disc once a turn. Apparent step of the teeth from flash to flash, in teeth, -0.5 to 0.5. */
export function toothStep(n) { const s = RATE / n; return s - Math.round(s); }
/** Apparent drift in teeth per second. */
export const drift = (n) => toothStep(n) * n;

/** Distance to the Sun in m from the speed of light and the aberration of the stars, for a circular orbit. */
export const sunDistance = (v) => (v * Math.tan(ABERRATION / 3600 * Math.PI / 180) * 365.256 * 86400) / (2 * Math.PI);
export const parallax = (v) => Math.asin(6378100 / sunDistance(v)) * 180 / Math.PI * 3600;
