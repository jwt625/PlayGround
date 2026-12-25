// Flame spectra through a hollow prism filled with carbon disulphide, read on a scale.
const DEG = Math.PI / 180;
// Lines a flame brings out, nm (NIST), with a rough strength; bands of calcium and strontium compounds are approximate
export const SALTS = {
  sodium: { name: 'Sodium', lines: [[588.995, 1], [589.592, 0.7]] },
  lithium: { name: 'Lithium', lines: [[670.79, 1], [610.354, 0.08]] },
  potassium: { name: 'Potassium', lines: [[766.49, 0.9], [769.896, 0.7], [404.5, 0.35]] },
  calcium: { name: 'Calcium', lines: [[422.673, 0.35]], bands: [[554, 5, 0.5], [622, 5, 0.7]] },
  strontium: { name: 'Strontium', lines: [[460.733, 0.6]], bands: [[606, 4, 0.7], [648, 6, 0.4], [672, 7, 0.45]] },
  caesium: { name: 'New metal', lines: [[455.528, 0.75], [459.317, 0.45]] },
};
export const REFERENCE = { sodium: [589.3], lithium: [670.8], potassium: [404.5, 767.6], calcium: [422.7], strontium: [460.7] }; // lines that can be used to rule the scale
// Refractive index of carbon disulphide at 20 C, Chemnitz and others 2017
export const index = (nm) => { const q = (nm / 1000) ** 2; return Math.sqrt(1 + 1.499426 * q / (q - 0.178763 ** 2) + 0.089531 * q / (q - 6.591946 ** 2)); };
const IN = Math.asin(index(589.3) * Math.sin(30 * DEG)); // prism set for even passage of the sodium line
export function deviation(nm) { const n = index(nm), r1 = Math.asin(Math.sin(IN) / n), r2 = 60 * DEG - r1; return (IN + Math.asin(n * Math.sin(r2)) - 60 * DEG) / DEG; }
export const PER_DEGREE = 20, SODIUM = 50; // scale divisions; the sodium line is set to 50
export const division = (nm) => SODIUM + PER_DEGREE * (deviation(nm) - deviation(589.3));
export function wavelength(d) { let a = 380, b = 800; for (let i = 0; i < 50; i++) { const m = (a + b) / 2; if (division(m) > d) a = m; else b = m; } return (a + b) / 2; }
// Light in the telescope at a scale division: flame lines and bands, and an optional white lamp behind, dimmed by the flame at its own lines
export function light(d, salts, width, lamp = 0) {
  let glow = 0, tau = 0;
  for (const [s, amount] of salts) { const q = SALTS[s]; for (const [nm, k] of q.lines) { const g = Math.exp(-(((d - division(nm)) / width) ** 2) / 2) * k * amount; glow += g; tau += 3 * g; } for (const [nm, w, k] of q.bands ?? []) { const c = division(nm), sd = Math.abs(division(nm - w) - c); glow += 0.55 * k * amount * Math.exp(-(((d - c) / sd) ** 2) / 2); } }
  const own = Math.max(0.12, 1 - lamp * 0.88 / 0.12); // the eye adapts to the lamp: at full strength the flame's own light looks 0.12 as bright
  return lamp > 0 ? lamp * Math.exp(-tau) + (1 - Math.exp(-tau)) * own + own * (glow - tau / 3) : glow;
}
// Wavelength from the scale by lines of known metals: a + b / (division + c), least squares
export function rule(points) {
  if (new Set(points.map((p) => p[1])).size < 3) return null;
  let best = null;
  for (let c = 20; c < 900; c *= 1.01) { const u = points.map((p) => 1 / (p[0] + c)), n = u.length, mu = u.reduce((s, v) => s + v, 0) / n, ml = points.reduce((s, p) => s + p[1], 0) / n, uu = u.reduce((s, v) => s + (v - mu) ** 2, 0), b = points.reduce((s, p, i) => s + (u[i] - mu) * (p[1] - ml), 0) / uu, a = ml - b * mu, rms = Math.sqrt(points.reduce((s, p, i) => s + (p[1] - a - b * u[i]) ** 2, 0) / n); if (!best || rms < best.rms) best = { a, b, c, rms }; }
  return { ...best, at: (d) => best.a + best.b / (d + best.c) };
}
