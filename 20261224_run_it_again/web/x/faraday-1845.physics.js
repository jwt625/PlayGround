// Turning of the plane of polarisation along a magnetic force. Angles in degrees, clockwise as the observer sees it.
export const DEG = Math.PI / 180, FIELD = 0.1, PIECE = 0.0508, V_WATER = 13.1, LAMP = 1900; // tesla, metres (2 inches), rad per tesla metre at 589 nm, K; field and water constant assumed
/** Turning for equal lengths, water = 1, from Faraday's table; air showed nothing. */
export const RELATIVE = { heavy: 6.0, flint: 2.8, salt: 2.2, water: 1.0, air: 0 };
export const NM = [430, 460, 490, 520, 550, 580, 610, 640, 670];
const planck = (nm) => { const l = nm / 1000; return 1 / l ** 5 / (Math.exp(14387.77 / (l * LAMP)) - 1); };
export const GLOW = NM.map((l) => planck(l) / planck(580));
const EYE = NM.map((l, i) => GLOW[i] * Math.exp(-(((l - 555) / 45) ** 2) / 2)), SUM = EYE.reduce((p, q) => p + q, 0);
/** Turning by a substance; way: +1 with the north pole nearest the observer, -1 reversed, 0 off. */
export const turn = (kind, pieces, way, nm = 589) => (RELATIVE[kind] * V_WATER * (589 / nm) ** 2 * FIELD * PIECE * pieces * way) / DEG;
/** Light passed by the eyepiece, share of the open light, eyepiece set `a` from the dark position without the magnet. FLOOR: stray light. */
export const FLOOR = 0.0004;
export const passed = (theta, a) => Math.sin((theta - a) * DEG) ** 2;
export const bright = (kind, pieces, way, a) => FLOOR + NM.reduce((s, l, i) => s + EYE[i] * passed(turn(kind, pieces, way, l), a), 0) / SUM;
/** Eyepiece setting where the lamp looks darkest. */
export function dark(kind, pieces, way) { let s = 0, c = 0; NM.forEach((l, i) => { const t = 2 * turn(kind, pieces, way, l) * DEG; s += EYE[i] * Math.sin(t); c += EYE[i] * Math.cos(t); }); return Math.atan2(s, c) / 2 / DEG; }
/** Least squares over notes {kind, pieces, way, dial}: one common zero of the dial and one turning per piece for each substance. Null for what the notes do not settle. */
export function solve(notes) {
  const kinds = [...new Set(notes.filter((n) => n.way && n.kind !== 'air').map((n) => n.kind))], m = kinds.length + 1; if (!notes.length) return null;
  const row = (n) => [1, ...kinds.map((k) => (k === n.kind ? n.pieces * n.way : 0))], A = Array.from({ length: m }, () => Array(2 * m).fill(0)), y = Array(m).fill(0);
  for (const n of notes) { const r = row(n); r.forEach((a, i) => { y[i] += a * n.dial; r.forEach((b, j) => { A[i][j] += a * b; }); }); }
  for (let i = 0; i < m; i++) A[i][m + i] = 1;
  for (let i = 0; i < m; i++) { let p = i; for (let r = i; r < m; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r; if (Math.abs(A[p][i]) < 1e-9) return null; [A[i], A[p]] = [A[p], A[i]]; const d = A[i][i]; A[i] = A[i].map((v) => v / d); for (let r = 0; r < m; r++) if (r !== i) { const f = A[r][i]; A[r] = A[r].map((v, c) => v - f * A[i][c]); } }
  const inv = A.map((r) => r.slice(m)), x = inv.map((r) => r.reduce((s, v, j) => s + v * y[j], 0)), rss = notes.reduce((s, n) => s + (n.dial - row(n).reduce((p, a, i) => p + a * x[i], 0)) ** 2, 0);
  const sd = notes.length > m ? Math.max(0.5, Math.sqrt(rss / (notes.length - m))) : 0.7; // never better than half a degree of dial, a guess when nothing is repeated
  return { zero: x[0], sd, by: Object.fromEntries(kinds.map((k, i) => [k, { turn: x[i + 1], err: sd * Math.sqrt(inv[i + 1][i + 1]) }])) };
}
/** Heavy glass against water, with error. */
export function against(s, kind = 'heavy') { const a = s?.by[kind], w = s?.by.water; if (!a || !w || w.turn <= 0) return null; const v = a.turn / w.turn; return { v, err: Math.abs(v) * Math.hypot(a.err / a.turn, w.err / w.turn) }; }
