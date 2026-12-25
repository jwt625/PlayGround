// Stretch, amplify, compress. Times in ps, lengths in mm and nm, energies in mJ, powers in MW.
export const NM = 1064, BAND = 4, STRETCHED = 300, REST = 1.5, CAMERA = 2; // wavelength, spectral width, width after the fibre, shortest reached, camera limit
export const BEST = 250, ANGLE = 65 * Math.PI / 180; // grating distance, incidence
export const GROOVES = 1708.87; // per mm; not in the sources, chosen so that 25 cm undoes the stretch
export const BREAK = 50; // peak power that breaks the amplifier glass here, MW; assumed
const C = 0.299792458; // mm per ps
// Delay per nm of a grating pair passed twice; red comes later
export function delay(distance, grooves = GROOVES) { const d = 1 / grooves, l = NM * 1e-6, s = l / d - Math.sin(ANGLE), c = Math.sqrt(1 - s * s); return 2 * distance * l / (d * d * C * c ** 3) * 1e-6; }
export const CHIRP = STRETCHED / BAND; // ps per nm out of the fibre, red first
export const squeezed = (distance) => Math.hypot(REST, BAND * (CHIRP - delay(distance)));
export const seen = (width) => Math.hypot(width, CAMERA);
export const peak = (mJ, ps) => mJ * 1000 / ps; // MW
export const limit = (nm = BAND) => 0.441 * NM ** 2 * 1e-6 / (C * nm); // shortest Gaussian pulse for a spectrum, ps
// Widest point of light on glass: pulse width inside the amplifier for the two orders of the set-up
export const inside = (first, distance) => (first === 'amplify' ? STRETCHED : squeezed(distance));
export function mean(v) { const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, err: v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length) : 0 }; }
