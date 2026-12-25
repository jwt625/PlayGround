// Light of the sky against sunlight from white paper, compared line by line in a spectroscope.
export const LINES = { C: 656.28, D: 589.3, b: 517.2, F: 486.13 }; // nm
export const PRINTED = { C: 25, D: 41, b: 71, F: 90 }; // observed, scaled to 25 at C (Strutt 1871)
export const THEORY = { C: 25, D: 40, b: 63, F: 80 }; // as printed in the same paper
// Scattering by particles much smaller than a wavelength, for unpolarised light, relative to 656.28 nm at a right angle
export const scatter = (nm, theta = Math.PI / 2) => (1 + Math.cos(theta) ** 2) * (LINES.C / nm) ** 4;
// Sky light divided by paper light, as the opening in percent that makes them equal. Haze adds the sun's own colour.
export const WANDER = 0.015; // assumed change of the sky from match to match, and the least error of one match
export const OPEN_C = 22, HAZE = 0.6;
export const match = (nm, hazy = false) => OPEN_C * (scatter(nm) + (hazy ? HAZE : 0));
// Brightness on a screen: share of full light to display level, 0 to 1
export const level = (light) => Math.max(0, Math.min(1, light)) ** (1 / 2.2);
// Straight line through log(ratio) against log(wavelength): the power, its standard error, and the ratio at C
export function power(readings) {
  const p = readings.map(([l, y]) => [Math.log(l / LINES.C), Math.log(y)]), n = p.length;
  if (n < 2) return { n: NaN, err: NaN, c: NaN };
  const mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n, sxx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0);
  if (sxx < 1e-6) return { n: NaN, err: NaN, c: NaN };
  const k = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / sxx, a = my - k * mx, rss = p.reduce((s, q) => s + (q[1] - a - k * q[0]) ** 2, 0);
  return { n: k, err: n > 2 ? Math.sqrt(Math.max(rss / (n - 2), WANDER ** 2) / sxx) : NaN, c: Math.exp(a) };
}
