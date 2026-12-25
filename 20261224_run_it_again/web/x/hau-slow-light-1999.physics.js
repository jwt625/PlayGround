// A light pulse in a cloud of ultracold sodium, made transparent by a second beam. Times in us, lengths in um, so speeds in um/us = m/s.
export const C = 299792458, A = 63, PULSE = 2.5, DEPHASE = 9; // m/s; decay rate of the upper level, 1/us; pulse length at half height; dephasing time
export const TC = 435, SHOWN = { T: 450, I: 12, L: 229, delay: 7.05, N: 3.3 }; // condensation, nK; the pulse shown in the paper: nK, mW/cm2, um, us, 1e12 per cm3
export const OPAQUE = 63; // without the coupling beam the cloud lets through exp(-63)
// One constant, fixed by the pulse shown in the paper: speed = K x coupling intensity / density
export const K = SHOWN.L / SHOWN.delay * SHOWN.N / SHOWN.I;
export const speed = (I, N) => K * I / N;
// Density, 1e12 per cm3. Reported: 5 at condensation, 3.3 at 450 nK. The value at 50 nK is the one that goes with the slowest reported pulse; the curve between is assumed.
const COLD = K * 12 / 17;
export function density(T) {
  if (T <= TC) return 5 + (COLD - 5) * (TC - T) / (TC - 50);
  if (T <= SHOWN.T) return 5 + (SHOWN.N - 5) * (T - TC) / (SHOWN.T - TC);
  return SHOWN.N * (SHOWN.T / T) ** 1.5;
}
// Length of the cloud: 229 um at 450 nK; elsewhere assumed (gas: square root of the temperature; condensate: shrinks evenly to 120 um)
export const cloudLength = (T) => (T > TC ? SHOWN.L * Math.sqrt(T / SHOWN.T) : 120 + (SHOWN.L * Math.sqrt(TC / SHOWN.T) - 120) * (T - 50) / (TC - 50));
export const rabi = (I) => 0.56 * A * Math.sqrt(I / 12); // 1/us
export const S0 = PULSE / 2.3548; // width of the pulse in intensity, us
// What leaves the cloud after a delay: height and width of the pulse (1 and S0 without atoms).
export function through(delay, I) {
  if (!I) return { height: Math.exp(-OPAQUE), s: S0 };
  const s = Math.sqrt(S0 * S0 + 2 * A * delay / rabi(I) ** 2);
  return { height: (S0 / s) ** 2 * Math.exp(-2 * delay / DEPHASE), s };
}
export const pulse = (t, { height, s }, delay = 0) => height * Math.exp(-((t - delay) ** 2) / (2 * s * s));
// A fresh cloud: density and length differ a little each time (assumed 2 percent each)
export function cloud(T, I, rnd) {
  const N = density(T) * (1 + 0.02 * rnd.normal()), L = cloudLength(T) * (1 + 0.02 * rnd.normal()), delay = I ? L / speed(I, N) : 0;
  return { T, I, N, L, delay, out: through(delay, I) };
}
export const NOISE = 0.006; // of the full reference pulse; assumed
export const trace = (c, rnd, from = -5, to = 22, step = 0.1) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => { const t = from + i * step; return [t, pulse(t, c.out, c.delay) + NOISE * rnd.normal()]; });
// Share of the whole delay gathered between the front of the cloud and z (um from its middle), for a Gaussian cloud with length L at half height
export function gathered(z, L) { const x = z / (L / 2.3548) / Math.SQRT2, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a), e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-a * a); return 0.5 * (1 + Math.sign(x) * e); }
