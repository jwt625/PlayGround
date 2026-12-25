// Red light of a ruby crystal under a lamp flash: level populations and spectrum. Lengths in cm, times in s.
export const R1 = 694.3, R2 = 692.9; // nm, at 300 K
export const N = 1.58e19, SIGMA = 2.5e-20, TAU = 3e-3, INDEX = 1.76, LENGTH = 1, WIDTH = 11; // ions per cm3, cm2, s, -, cm, cm^-1
// Assumed: reflection of each silvered face, share of the glow that runs along the axis, flash length, strongest pumping rate, how much better the spectrograph collects axial light than the glow
export const MIRROR = 0.9, AXIAL = 1e-3, FLASH = 1e-3, PUMP = 3200, WEIGHT = 6.5;
const V = 2.998e10 / INDEX, KT = 208.5, gap = 1e7 / R2 - 1e7 / R1;
export const splitting = gap;
export const lower = 1 / (1 + Math.exp(-gap / KT)), upper = 1 - lower; // thermal shares of the two close upper levels
const S2 = SIGMA * lower / (2 * upper); // makes the ordinary glow two to one in height
export const mirrorLoss = -Math.log(MIRROR) / LENGTH;

const STEP = 0.04, HALF = 62;
export const GRID = Array.from({ length: 2 * HALF + 1 }, (_, i) => R1 - 0.6 + (i - HALF) * STEP); // nm
const bell = (nm, c) => 1 / (1 + (2 * (1e7 / nm - 1e7 / c) / WIDTH) ** 2);
const G1 = GRID.map((l) => SIGMA * bell(l, R1)), G2 = GRID.map((l) => S2 * bell(l, R2));
const raw = GRID.map((_, i) => lower * G1[i] + upper * G2[i]), total = raw.reduce((a, b) => a + b, 0);
export const GLOW = raw.map((v) => v / total);
// Gain per cm at grid point i with n ions excited; both kinds of level counted per state
export const gain = (i, n) => G1[i] * (2 * lower * n - (N - n)) + G2[i] * (2 * upper * n - (N - n));
const PEAK = GRID.reduce((b, l, i) => (Math.abs(l - R1) < Math.abs(GRID[b] - R1) ? i : b), 0);
export const threshold = (() => { let a = 0, b = N; for (let k = 0; k < 60; k++) { const m = (a + b) / 2; if (gain(PEAK, m) < mirrorLoss) a = m; else b = m; } return a / N; })();

/** One flash. power 0..1. Returns the exposure at each grid point, the light against time, and the largest excited share. */
export function flash(power, { dt = 1e-5, end = 8e-3 } = {}) {
  const out = new Float64Array(GRID.length), time = []; let n = 0, top = 0;
  const limit = threshold * N * (1 - 1e-12);
  const drain = (x) => { let s = 0; const q = AXIAL * x / TAU; for (let i = 0; i < GRID.length; i++) { const g = gain(i, x); s += g * q * GLOW[i] / Math.max(1e-15, mirrorLoss - g); } return s; };
  for (let t = 0; t < end; t += dt) {
    const w = t < FLASH ? power * PUMP * Math.sin(Math.PI * (t + dt / 2) / FLASH) : 0;
    // light between the mirrors follows the ions at once, so each step is solved for the new number of excited ions
    let a = 0, b = limit; for (let k = 0; k < 42; k++) { const m = (a + b) / 2; if (m + dt * (m / TAU + drain(m) - w * (N - m)) < n) a = m; else b = m; }
    n = (a + b) / 2; top = Math.max(top, n); let sum = 0;
    for (let i = 0; i < GRID.length; i++) { const s = n / TAU / N * GLOW[i] * (1 + WEIGHT * AXIAL * mirrorLoss / Math.max(1e-15, mirrorLoss - gain(i, n))); out[i] += s * dt; sum += s; }
    time.push([(t + dt) * 1e3, sum]);
  }
  return { spectrum: blur(out), time, top: top / N };
}
export const RESOLUTION = 0.12; // nm, full width at half height, assumed
function blur(v) { const s = RESOLUTION / 2.355 / STEP, r = 6, k = Array.from({ length: 2 * r + 1 }, (_, j) => Math.exp(-(((j - r) / s) ** 2) / 2)), t = k.reduce((a, b) => a + b, 0); return Array.from(v, (_, i) => k.reduce((a, q, j) => a + q * v[Math.max(0, Math.min(v.length - 1, i + j - r))], 0) / t); }
export function at(spectrum, nm) { const f = (nm - GRID[0]) / STEP, i = Math.max(0, Math.min(GRID.length - 2, Math.floor(f))), u = Math.max(0, Math.min(1, f - i)); return spectrum[i] * (1 - u) + spectrum[i + 1] * u; }
export const ratio = (spectrum) => at(spectrum, R1) / at(spectrum, R2);
/** Time in ms for the light to fall from its highest value to 1/e of it. */
export function fall(time) { let j = 0; time.forEach((p, i) => { if (p[1] > time[j][1]) j = i; }); const k = time.findIndex((p, i) => i > j && p[1] < time[j][1] / Math.E); return k < 0 ? NaN : time[k][0] - time[j][0]; }
export function mean(v) { const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, err: v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length) : NaN }; }
