// Sagnac's turning interferometer. Areas in m^2, turns per second, wavelength in m.
export const C = 299792458, LAMBDA = 436e-9, AREA = 0.0866, SIDE = 0.5;
/** Time by which one beam arrives later than the other. */
export const delay = (turns, area = AREA) => (4 * area * 2 * Math.PI * turns) / C ** 2;
/** Fringe shift against the table at rest. */
export const shift = (turns, area = AREA, lambda = LAMBDA) => (delay(turns, area) * C) / lambda;
/** Offset between a picture taken turning one way and one turning the other way. */
export const offset = (turns, area = AREA, lambda = LAMBDA) => 2 * shift(turns, area, lambda);
/** Slope of offset against turns per second, line through the origin: readings [[turns, offset]]. */
export function slope(r) {
  const s = r.reduce((q, [x]) => q + x * x, 0), k = r.reduce((q, [x, y]) => q + x * y, 0) / s;
  const rss = r.reduce((q, [x, y]) => q + (y - k * x) ** 2, 0);
  return { k, err: r.length > 1 ? Math.sqrt(rss / (r.length - 1) / s) : null };
}
/** Offset per turn per second that a light speed (and nothing else) of c would give: the slope turned into km/s. */
export const lightSpeed = (k, area = AREA, lambda = LAMBDA) => (16 * Math.PI * area) / (lambda * k) / 1000;
