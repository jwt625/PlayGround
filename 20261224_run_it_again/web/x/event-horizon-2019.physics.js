// An Earth-sized radio telescope looking at M87. Angles on the sky in microarcseconds (uas), baselines in billions of wavelengths (Gl).
export const LAMBDA = 1.3e-3, UAS = Math.PI / 180 / 3600e6, EARTH = 6.371e6, DEC = 12.39 * Math.PI / 180; // wavelength, m; radian per uas; mean radius, m; declination of M87
export const G = 6.6743e-11, C = 299792458, SUN = 1.98847e30, MPC = 3.0857e22;
export const ALPHA = 11.0, DISTANCE = 16.8; // ring diameter over GM/Dc^2, calibrated by the collaboration on simulated images; Mpc
// Positions in the Earth, m (x to Greenwich, y to 90 degrees east, z to the north pole). Chile and Hawaii each had two stations.
export const SITES = {
  chile: { name: 'Chile', at: [2225061.3, -5440061.7, -2481681.2], two: true }, mexico: { name: 'Mexico', at: [-768715.6, -5988507.1, 2063354.9] },
  spain: { name: 'Spain', at: [5088967.8, -301681.2, 3825012.2] }, arizona: { name: 'Arizona', at: [-1828796.2, -5054406.8, 3427865.2] },
  hawaii: { name: 'Hawaii', at: [-5464584.7, -2493001.2, 2150654.0], two: true }, pole: { name: 'South Pole', at: [809.8, -816.9, -6359568.7] },
};
export const START = 60, HOURS = 16, SCAN = 1 / 6, LOWEST = 15; // longitude facing M87 at the start, degrees; hours; hours per point; lowest usable height, degrees
export const facing = (hour) => START - 15 * hour; // longitude that faces M87
// A point of the Earth as seen from M87: x to the right (east), y up (north), z towards M87, same unit as the input
export function seen([x, y, z], hour) {
  const a = facing(hour) * Math.PI / 180, n = x * Math.cos(a) + y * Math.sin(a), e = -x * Math.sin(a) + y * Math.cos(a);
  return [e, z * Math.cos(DEC) - n * Math.sin(DEC), n * Math.cos(DEC) + z * Math.sin(DEC)];
}
export const height = (site, hour) => { const p = SITES[site].at, r = Math.hypot(...p); return Math.asin(seen(p, hour)[2] / r) * 180 / Math.PI; };
export const canSee = (site, hour) => height(site, hour) >= LOWEST;
export function baseline(a, b, hour) { const p = seen(SITES[a].at, hour), q = seen(SITES[b].at, hour), k = 1e9 * LAMBDA; return [(q[0] - p[0]) / k, (q[1] - p[1]) / k]; }

export function bessel(n, x) { let s = 0; const N = 48; for (let k = 0; k < N; k++) { const t = Math.PI * (k + 0.5) / N; s += Math.cos(n * t - x * Math.sin(t)); } return s / N; }
// A ring of diameter d whose brightness falls off on both sides of the ridge as a Gaussian of full width w. order 0: even part, 1: part brighter on one side.
export function ring(u, d, w, order = 0) {
  const s = w / 2.3548; let a = 0, b = 0;
  for (let r = 0.75; r < d / 2 + 4 * s; r += 1.5) { const f = r * Math.exp(-((r - d / 2) ** 2) / (2 * s * s)); a += f * bessel(order, 2 * Math.PI * r * UAS * u * 1e9); b += f; }
  return a / b;
}
export const thinRing = (u) => 2.404826 / (Math.PI * u * 1e9 * UAS); // diameter of a line-thin ring whose first zero lies at u

// The source used here. Diameter: published. Width: assumed, set so that the minimum lies near 3.4 Gl as published. Lopsidedness: assumed.
export const SKY = { d: 42, w: 20, side: 0.4 };
const table = [0, 1].map((n) => Array.from({ length: 201 }, (_, i) => ring(i / 20, SKY.d, SKY.w, n)));
const look = (n, u) => { const q = Math.min(199.99, u * 20), i = Math.floor(q); return table[n][i] + (q - i) * (table[n][i + 1] - table[n][i]); };
// Complex visibility: share of the total light, for a ring brightest in the south
export function visibility(u, v) { const q = Math.hypot(u, v); return [look(0, q), q ? SKY.side * look(1, q) * v / q : 0]; }

export const GAIN = { chile: 0.04, mexico: 0.1, spain: 0.04, arizona: 0.04, hawaii: 0.04, pole: 0.04 }, NOISE = 0.007; // assumed station scale errors and receiver noise
export const night = (rnd) => Object.fromEntries(Object.keys(SITES).map((s) => [s, 1 + GAIN[s] * rnd.normal()]));
export function record(a, b, hour, gains, rnd) {
  if (!canSee(a, hour) || !canSee(b, hour)) return null;
  const [u, v] = a === b ? [160 / LAMBDA / 1e9, 0] : baseline(a, b, hour), V = visibility(u, v), k = gains[a] * gains[b], re = k * V[0] + NOISE * rnd.normal(), im = k * V[1] + NOISE * rnd.normal();
  return { a, b, hour, u, v, q: Math.hypot(u, v), re, im, amp: Math.hypot(re, im), flat: Math.abs(u) > 1.7 * Math.abs(v) };
}
// All points between two times for the chosen sites
export function scans(sites, from, to, gains, rnd) {
  const out = []; for (let k = Math.ceil(from / SCAN - 1e-9); k * SCAN <= to + 1e-9; k++) for (let i = 0; i < sites.length; i++) for (let j = i; j < sites.length; j++) if (i !== j || (SITES[sites[i]].two && k % 3 === 0)) { const p = record(sites[i], sites[j], k * SCAN, gains, rnd); if (p) out.push({ ...p, key: `${sites[i]}|${sites[j]}|${k}` }); } return out;
}
// Mass in billions of suns from the ring diameter in uas
export const mass = (d, alpha = ALPHA, mpc = DISTANCE) => d * UAS / alpha * mpc * MPC * C * C / G / SUN / 1e9;
export const shadow = (m, mpc = DISTANCE) => 2 * Math.sqrt(27) * G * m * 1e9 * SUN / (mpc * MPC * C * C) / UAS;

// Image from the samples: start from an even patch, brighten each pixel where the data ask for it. Pixels never go dark below zero.
export function imager(points, N = 40, pixel = 3) {
  const use = points.length > 380 ? points.filter((_, i) => i % Math.ceil(points.length / 380) === 0) : points, M = use.length, P = N * N, c = new Float32Array(M * P), s = new Float32Array(M * P), I = new Float32Array(P), g = new Float32Array(P);
  let sum = 0; const at = (i) => (i - (N - 1) / 2) * pixel;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) sum += I[y * N + x] = Math.exp(-(at(x) ** 2 + at(y) ** 2) / (2 * 28 ** 2));
  for (let i = 0; i < P; i++) I[i] /= sum;
  // x of the picture runs to the west (east is left on the sky), y downwards (south)
  use.forEach((p, m) => { for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const f = 2 * Math.PI * UAS * 1e9 * (-p.u * at(x) - p.v * at(y)); c[m * P + y * N + x] = Math.cos(f); s[m * P + y * N + x] = -Math.sin(f); } });
  const self = { N, pixel, I, steps: 0, step(rate = 14) {
    g.fill(0); for (let m = 0; m < M; m++) { let re = 0, im = 0; const o = m * P; for (let i = 0; i < P; i++) { re += I[i] * c[o + i]; im += I[i] * s[o + i]; } re = use[m].re - re; im = use[m].im - im; for (let i = 0; i < P; i++) g[i] += re * c[o + i] + im * s[o + i]; }
    let t = 0; for (let i = 0; i < P; i++) t += I[i] *= Math.exp(Math.max(-1, Math.min(1, rate * g[i] / M))); for (let i = 0; i < P; i++) I[i] /= t; self.steps++;
  } };
  return self;
}
// Smallest mismatch over diameter and width, for the tests: pairs lying east to west only
export function fit(points) {
  const p = points.filter((q) => q.flat && q.q > 0.5); let best = { miss: 1e9 };
  for (let w = 8; w <= 32; w += 2) for (let d = 30; d <= 56; d += 1) { const t = Array.from({ length: 101 }, (_, i) => Math.abs(ring(i / 10, d, w))); let m = 0; for (const q of p) { const x = q.q * 10, i = Math.floor(x); m += (q.amp - t[i] - (x - i) * (t[i + 1] - t[i])) ** 2; } if (m < best.miss) best = { d, w, miss: m }; }
  return best;
}
