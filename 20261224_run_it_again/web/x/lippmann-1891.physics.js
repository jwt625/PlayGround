// Standing light waves written into a clear layer in front of a mercury mirror. Lengths in nm.
import { sunlight, observer } from './young-1804.physics.js';
export const N_LAYER = 1.5, LAYER = 6000;                       // refractive index and thickness of the layer, assumed
export const WAVES = Array.from({ length: 76 }, (_, i) => 370 + 5 * i);

/** Distance between silver planes for light of one wavelength (in air), and the wavelength from the distance. */
export const spacing = (nm, n = N_LAYER) => nm / (2 * n);
export const waveFrom = (d, n = N_LAYER) => 2 * n * d;
/** Silver density at distance z from the mirror, for one wavelength, 0 to 1; dark plane at the mirror. */
export const planes = (z, nm, n = N_LAYER) => Math.sin((2 * Math.PI * n * z) / nm) ** 2;
/** What is left of the planes when the grains are `grain` nm across. */
export const kept = (nm, grain) => { const x = (Math.PI * grain) / spacing(nm); return Math.exp(-(x * x) / 6); };

// the three exposures: how fast the plate answers to a colour (1 / minutes) and what the liquid filters pass
const smooth = (x) => 1 / (1 + Math.exp(-x));
export const speed = (nm) => { const p = [[380, 12], [450, 6], [550, 0.25], [650, 1 / 45], [700, 1 / 80]]; let i = 0; while (i < p.length - 2 && nm > p[i + 1][0]) i++; const f = (nm - p[i][0]) / (p[i + 1][0] - p[i][0]); return Math.exp(Math.log(p[i][1]) * (1 - f) + Math.log(p[i + 1][1]) * f); };
export const FILTERS = { red: (nm) => smooth((nm - 600) / 6), green: (nm) => smooth((nm - 512) / 5), blue: () => 1 };
/** Exposure at a wavelength for times in minutes; 1 is right. */
export const dose = (nm, t) => speed(nm) * (t.red * FILTERS.red(nm) + t.green * FILTERS.green(nm) + t.blue);
/** Silver from the exposure: grows, is best at 1, and falls again when overdone. */
export const silver = (h) => h * Math.exp(1 - h);

/** Wave thrown back at `out` nm by the planes written at `made` nm: [real, imaginary], 1 for full planes. stretch: swelling x cosine of the angle in the layer. */
export function echo(out, made, stretch = 1, depth = LAYER, loss = 0.00012) {
  const a = (4 * Math.PI * N_LAYER) / made, b = (4 * Math.PI * N_LAYER * stretch) / out; let re = 0, im = 0;
  for (const q of [b - a, b + a]) { const e = Math.exp(-loss * depth), c = e * Math.cos(q * depth) - 1, s = e * Math.sin(q * depth), m = loss * loss + q * q; re += (-loss * c + q * s) / m; im += (-loss * s - q * c) / m; }
  return [re / depth, im / depth];
}
/** Spectrum of the light thrown back, for a list of [wavelength, strength of its planes]. */
export function reflected(made, stretch = 1, waves = WAVES) { return waves.map((w) => { let re = 0, im = 0; for (const [m, a] of made) { const e = echo(w, m, stretch); re += a * e[0]; im += a * e[1]; } return re * re + im * im; }); }
/** Cosine of the angle inside the layer for light tilted by `deg` in air. */
export const inside = (deg) => Math.sqrt(1 - (Math.sin((deg * Math.PI) / 180) / N_LAYER) ** 2);
/** Colour (linear red, green, blue) of such a spectrum in daylight; white for a perfect mirror. */
const W = WAVES.map((w) => { const s = sunlight(w), [X, Y, Z] = observer(w); return [s * (3.2406 * X - 1.5372 * Y - 0.4986 * Z), s * (-0.9689 * X + 1.8758 * Y + 0.0415 * Z), s * (0.0557 * X - 0.204 * Y + 1.057 * Z)]; }), T = [0, 1, 2].map((k) => W.reduce((s, w) => s + w[k], 0));
export const colour = (r) => [0, 1, 2].map((k) => r.reduce((s, v, i) => s + v * W[i][k], 0) / T[k]);
export const peak = (r, waves = WAVES) => { const i = Math.max(1, Math.min(r.length - 2, r.indexOf(Math.max(...r)))), a = r[i - 1], b = r[i], c = r[i + 1]; return waves[i] + ((a - c) / (a - 2 * b + c) / 2) * (waves[1] - waves[0]); };
/** The two stained glasses: broad bands (assumed shapes). */
export const GLASS = { blue: (nm) => Math.exp(-(((nm - 462) / 32) ** 2)), green: (nm) => Math.exp(-(((nm - 538) / 30) ** 2)) };
/** Planes written by light of a broad colour, sharing one layer. */
export function mixed(pass, t, grain) { const w = WAVES.filter((_, i) => i % 2 === 0), h = w.map((nm) => (dose(nm, t) * pass(nm)) / 8), all = h.reduce((a, b) => a + b, 0), f = all ? silver(all) / all : 0; return w.map((nm, i) => [nm, h[i] * f * kept(nm, grain)]); }
