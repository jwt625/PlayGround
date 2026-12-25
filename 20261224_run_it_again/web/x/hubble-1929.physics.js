// Hubble 1929: line shifts, distances from the brightest stars, straight-line fit. Wavelengths in angstrom (air).
export const C = 299792.458, K = 3933.66, H = 3968.47, HELIUM = [3888.65, 3964.73, 4009.27, 4026.19];
export const BRIGHTEST = -6.3; // absolute photographic magnitude of the brightest stars, Hubble's value
// His table 1: name, photographic magnitude of the brightest stars (null: none printed), distance in million parsecs, velocity in km/s
export const TABLE = [
  ['NGC 1068', 18.7, 1.0, 920], ['NGC 3031', 18.5, 0.9, -30], ['NGC 3627', 18.5, 0.9, 650], ['NGC 4151', 20.0, 1.7, 960],
  ['NGC 4214', 18.3, 0.8, 300], ['NGC 4258', 19.5, 1.4, 500], ['NGC 4449', 17.8, 0.63, 200], ['NGC 4736', 17.3, 0.5, 290],
  ['NGC 4826', 18.5, 0.9, 150], ['NGC 5055', 19.0, 1.1, 450], ['NGC 5194', 17.3, 0.5, 270], ['NGC 5236', 18.5, 0.9, 500],
  ['NGC 5457', 17.0, 0.45, 200], ['NGC 7331', 19.0, 1.1, 500],
  ['Small Magellanic Cloud', null, 0.032, 170], ['Large Magellanic Cloud', null, 0.034, 290], ['NGC 221', null, 0.275, -185], ['NGC 224', null, 0.275, -220],
  ['NGC 598', null, 0.263, -70], ['NGC 4382', null, 2.0, 500], ['NGC 4472', null, 2.0, 850], ['NGC 4486', null, 2.0, 800], ['NGC 4649', null, 2.0, 1090], ['NGC 6822', null, 0.214, -130],
].map(([name, ms, r, v]) => ({ name, ms, r, v }));
export const velocity = (shiftK) => C * shiftK / K;
export const shift = (v, line = K) => line * v / C;
export const distance = (m, M = BRIGHTEST) => 10 ** ((m - M + 5) / 5) / 1e6;
/** Least squares for v against r, equal weights. Through zero, or with a free starting value. Error from the scatter. */
export function fit(p, free = false) {
  const n = p.length, S = (f) => p.reduce((a, q) => a + f(q), 0);
  const mr = free ? S((q) => q[0]) / n : 0, mv = free ? S((q) => q[1]) / n : 0;
  const rr = S((q) => (q[0] - mr) ** 2), k = S((q) => (q[0] - mr) * (q[1] - mv)) / rr, v0 = mv - k * mr;
  const s = Math.sqrt(S((q) => (q[1] - v0 - k * q[0]) ** 2) / (n - (free ? 2 : 1)));
  return { k, v0, err: s / Math.sqrt(rr), scatter: s };
}
