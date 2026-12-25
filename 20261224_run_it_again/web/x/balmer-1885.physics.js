// Balmer 1885. All wavelengths in units of 10^-7 mm, as printed in the paper (measured in air).
export const VISIBLE = [6562.10, 4860.74, 4340.10, 4101.2]; // Angstrom's measurements, as Balmer lists them
export const PLATE = [3969, 3887, 3834, 3795, 3769]; // Vogel's measurements, as Balmer lists them (the last is misprinted 6769)
export const SETTING = 0.2; // assumed scatter of one setting and scale reading
export const factor = (m, n) => m * m / (m * m - n * n);
// Length given by each line when the lines, from the red, are numbered m, m + 1, ...
export const lengths = (lines, m, n) => lines.map((l, i) => l / factor(m + i, n));
export function mean(v) { const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, err: v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length) : NaN }; }
export const spread = (v) => (Math.max(...v) - Math.min(...v)) / mean(v).m;
export const COMMON = 1e-3; // lengths closer than this, as a fraction, count as common
// Settings on the same line are averaged; lines returned from the red
export function group(readings, near = 25) {
  const g = []; for (const x of [...readings].sort((a, b) => b - a)) { const l = g.at(-1); if (l && l[0] - x < near) l.push(x); else g.push([x]); }
  return g.map((l) => mean(l).m);
}
// Present value: 4 / Rydberg constant for hydrogen, brought into air
export function modern() {
  const vac = 4 / (10973731.568157 / (1 + 1 / 1836.152673)) * 1e10, k = (1e4 / vac) ** 2;
  return vac / (1 + 0.05792105 / (238.0185 - k) + 0.00167917 / (57.362 - k));
}
