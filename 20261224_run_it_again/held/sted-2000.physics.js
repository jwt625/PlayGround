// A focused spot, a second beam with a dark centre laid over it, and a fluorescent bead moved through both.
export const NA = 1.4, HALF = 67.3 * Math.PI / 180, INDEX = NA / Math.sin(HALF), BEAD = 48; // nm
export const GREEN = 560, RED = 765, EMIT = 700; // nm; emission: middle of 650 to 800 nm band, rounded
export const FULL = 2.8, SATURATION = 0.75 / Math.log(10); // GW/cm2: 10 percent left at 0.75
const M = 160;
function j0(x) { // Bessel function, polynomial fits of Abramowitz and Stegun 9.4.1 and 9.4.3
  x = Math.abs(x);
  if (x < 3) { const t = (x / 3) ** 2; return 1 + t * (-2.2499997 + t * (1.2656208 + t * (-0.3163866 + t * (0.0444479 + t * (-0.0039444 + t * 0.00021))))); }
  const t = 3 / x, f = 0.79788456 + t * (-0.00000077 + t * (-0.0055274 + t * (-0.00009512 + t * (0.00137237 + t * (-0.00054125 + t * 0.00013558))))), a = x - 0.78539816 + t * (-0.04166397 + t * (-0.00003954 + t * (0.00262573 + t * (-0.00054125 + t * (-0.00029333 + t * 0.00013558))))); return f * Math.cos(a) / Math.sqrt(x);
}
const weight = (a) => Math.sin(a) * Math.sqrt(Math.cos(a));
// Edge of the plate's disc, as an angle: light through the disc and around it cancels in the centre
export const DISC = (() => { const sum = (b) => { let s = 0; for (let i = 0; i < 2000; i++) s += weight((i + 0.5) / 2000 * b); return s * b / 2000; }; const all = sum(HALF); let a = 0, b = HALF; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; if (sum(m) < all / 2) a = m; else b = m; } return (a + b) / 2; })();
// Intensity near the focus of the lens, scalar waves. r sideways, z in depth, nm. Not normalised.
function raw(nm, r, z, plate) {
  const k = 2 * Math.PI * INDEX / nm; let re = 0, im = 0;
  for (const [a, b, s] of [[0, DISC, plate ? -1 : 1], [DISC, HALF, 1]]) for (let i = 0; i < M / 2; i++) { const t = a + (i + 0.5) / (M / 2) * (b - a), q = s * weight(t) * j0(k * r * Math.sin(t)) * (b - a), p = k * z * Math.cos(t); re += q * Math.cos(p); im += q * Math.sin(p); }
  return (re * re + im * im) * 4 / M / M;
}
const top = (nm) => raw(nm, 0, 0, false), GREEN0 = top(GREEN), EMIT0 = top(EMIT), RED0 = top(RED);
export const RING = (() => { let m = 0; for (let z = 0; z < 1200; z += 5) m = Math.max(m, raw(RED, 0, z, true)); return m; })();
export const green = (r, z) => raw(GREEN, r, z, false) / GREEN0;
export const seen = (r, z) => raw(EMIT, r, z, false) / EMIT0; // what the pinhole lets through
export const red = (r, z, plate = true) => raw(RED, r, z, plate) / (plate ? RING : RED0); // brightest point = 1
export const left = (gw) => Math.exp(-gw / SATURATION); // fraction of the excited dye still able to glow
export const spot = (r, z, gw, plate = true) => green(r, z) * seen(r, z) * (gw > 0 ? left(gw * red(r, z, plate)) : 1);
// Signal from a round bead centred at depth z: the spot averaged over slices of a sphere, on the axis
export function bead(z, gw, plate = true) { let s = 0, w = 0; const R = BEAD / 2; for (let i = -5; i <= 5; i++) { const d = i / 5.5 * R, a = R * R - d * d; s += a * spot(0, z + d, gw, plate); w += a; } return s / w; }
export function width(f, reach = 700) { const h = f(0) / 2; let b = 0; while (b < reach && f(b) > h) b += 1; const y0 = f(b - 1), y1 = f(b); return 2 * (b - 1 + (y0 - h) / (y0 - y1)); }
export function mean(v) { const n = v.length, m = v.reduce((a, b) => a + b, 0) / n; return { m, err: n > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (n - 1) / n) : NaN }; }
