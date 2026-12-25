// Red light of a ruby laser doubled in quartz, sorted by a quartz prism onto a photographic plate.
export const RED = 694.3, FULL = 3; // nm, joules
const DEG = Math.PI / 180;
// Ordinary index of crystal quartz, Ghosh 1999
export const index = (nm) => { const l = (nm / 1000) ** 2; return Math.sqrt(1.28604141 + 1.07044083 * l / (l - 0.0100585997) + 1.10202242 * l / (l - 100)); };
// Where a wavelength lands: 60 degree prism near least deviation, camera lens of 300 mm; mm from the 550 nm line, blue to the left
export const FOCAL = 300;
const bend = (nm) => 2 * Math.asin(index(nm) * Math.sin(30 * DEG));
export const place = (nm) => FOCAL * (bend(550) - bend(nm));
export function wavelengthAt(mm) { let a = 220, b = 1200; for (let i = 0; i < 60; i++) { const m = (a + b) / 2; if (place(m) < mm) a = m; else b = m; } return (a + b) / 2; }
// Harmonic exposure at the plate, 1 for a full pulse through quartz. A crystal with a centre of symmetry, or glass, gives none.
export const harmonic = (joules, sample) => (sample === 'quartz' ? (joules / FULL) ** 2 : 0);
// Blackening of a plate for an exposure: nothing below a threshold, then rising to a limit
export const black = (e) => Math.max(0, 1 - Math.exp(-(e - 0.012) * 2.2));
// Length over which red and ultraviolet stay in step, micrometres
export const coherence = (nm = RED) => nm / 1000 / (4 * (index(nm / 2) - index(nm)));
export const photons = (joules, nm = RED) => joules * nm * 1e-9 / (6.62607015e-34 * 299792458);
export function power(points) { // slope of log y against log x
  const p = points.filter(([x, y]) => x > 0 && y > 0).map(([x, y]) => [Math.log(x), Math.log(y)]), n = p.length, mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n;
  const sxx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0); return n > 1 && sxx > 0.02 ? p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / sxx : NaN;
}
export function mean(v) { const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, err: v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length) : NaN }; }
