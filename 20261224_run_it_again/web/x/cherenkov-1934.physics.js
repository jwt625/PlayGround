// Light from fast electrons in a clear liquid. Angles in degrees, measured from the direction of the gamma rays.
const DEG = Math.PI / 180;
export const LIQUIDS = { water: { name: 'Water', n: 1.3371 }, cyclohexane: { name: 'Cyclohexane', n: 1.4367 }, benzene: { name: 'Benzene', n: 1.5133 }, cinnamate: { name: 'Ethyl cinnamate', n: 1.58043 }, dye: { name: 'Water with a dye', n: 1.3371, dye: true } };
export const BETA = 0.847, REST = 0.510999; // speed of the electrons from radium over c, as used in the Nobel lecture; rest energy of the electron, MeV
export const MEASURED = { water: 28, cyclohexane: 34.5, benzene: 38.5, cinnamate: 41 }; // published angles with radium
export const angle = (n, beta = BETA) => (beta * n > 1 ? Math.acos(1 / (beta * n)) / DEG : NaN);
export const threshold = (n) => REST * (1 / Math.sqrt(1 - 1 / (n * n)) - 1); // kinetic energy, MeV
export const photonsPerCm = (n, beta, l1, l2) => 2 * Math.PI / 137.036 * (1 - 1 / (beta * n) ** 2) * (1 / l1 - 1 / l2) * 1e7; // wavelengths in nm
export const SPREAD = 9, GLOW = 0.12; // assumed: scatter of the electrons in direction, degrees; ordinary glow, share of the brightest part
// Brightness round the mirror at an angle a from the beam. Straight tracks give two lines; scattering widens them.
export function round(a, liquid) {
  const q = LIQUIDS[liquid]; if (q.dye) return 0.75; const t = angle(q.n), w = (x) => { const d = ((x + 540) % 360) - 180; return Math.exp(-d * d / (2 * SPREAD * SPREAD)); };
  return GLOW + (1 - GLOW) * (w(a - t) + w(a + t));
}
export const blackening = (light, exposure) => 1 - Math.exp(-light * exposure); // the plate saturates
// Speed from [n, angle] pairs: cos(angle) = (1/beta)(1/n), a line through zero
export function speed(points) {
  const p = points.map(([n, a]) => [1 / n, Math.cos(a * DEG)]), xx = p.reduce((s, q) => s + q[0] ** 2, 0), k = p.reduce((s, q) => s + q[0] * q[1], 0) / xx;
  const e = p.length > 1 ? Math.sqrt(p.reduce((s, q) => s + (q[1] - k * q[0]) ** 2, 0) / (p.length - 1) / xx) : NaN;
  return { beta: 1 / k, err: e / (k * k), k };
}
