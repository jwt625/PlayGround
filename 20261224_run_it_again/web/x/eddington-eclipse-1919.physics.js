// Star positions near the eclipsed Sun, Sobral, 1919. Field coordinates in units of 50 arcminutes, displacements in arcseconds.
export const UNIT = 50, SUN_RADIUS = 15.8;               // arcminutes
export const GM = 1.327124e20, C = 299792458, R_SUN = 6.957e8;
export const ARCSEC = Math.PI / 648000;
export const EINSTEIN = 4 * GM / (C * C * R_SUN) / ARCSEC, NEWTON = EINSTEIN / 2;
export const FOCUS = { small: 19 * 0.3048, astro: 3.43 }; // m
// number in the 1920 paper, x (east), y (north), photographic magnitude, displacement printed there
export const STARS = [
  { n: 3, x: 0.348, y: 0.360, mag: 5.5, printed: [-0.12, 0.87] }, { n: 2, x: 1.079, y: -0.328, mag: 5.8, printed: [0.85, -0.09] },
  { n: 4, x: 0.334, y: 0.472, mag: 4.5, printed: [-0.10, 0.73] }, { n: 5, x: -0.160, y: -1.107, mag: 6.0, printed: [-0.31, -0.43] },
  { n: 6, x: 0.587, y: 1.099, mag: 4.5, printed: [0.04, 0.40] }, { n: 10, x: 0.860, y: 1.321, mag: 5.5, printed: [0.09, 0.32] },
  { n: 11, x: -1.261, y: -0.160, mag: 5.5, printed: [-0.32, 0.02] }];
export const SUN = { x: 0.435, y: -0.262 };              // centre of the Sun, found from the printed displacements

/** Direction away from the Sun times (solar radius / distance): multiply by the deflection at the limb. */
export const pull = (s) => { const dx = s.x - SUN.x, dy = s.y - SUN.y, r2 = dx * dx + dy * dy, k = SUN_RADIUS / UNIT / r2; return [k * dx, k * dy]; };
export const closeness = (s) => Math.hypot(...pull(s));  // solar radius / distance

/** Displacement of a star between two plates: shift, turn, change of scale (arcsec at one unit), deflection at the limb. */
export const displace = (s, { sx = 0, sy = 0, turn = 0, scale = 0, limb = 0 }) => { const [ex, ey] = pull(s); return [sx - turn * s.y + scale * s.x + limb * ex, sy + turn * s.x + scale * s.y + limb * ey]; };

function solve(A, b) {                                    // Gauss-Jordan; returns solution and inverse
  const n = b.length, M = A.map((r, i) => [...r, b[i], ...r.map((_, j) => +(i === j))]);
  for (let i = 0; i < n; i++) {
    let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; [M[i], M[p]] = [M[p], M[i]];
    const d = M[i][i]; M[i] = M[i].map((v) => v / d);
    for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i]; if (f) M[k] = M[k].map((v, j) => v - f * M[i][j]); }
  }
  return { x: M.map((r) => r[n]), inv: M.map((r) => r.slice(n + 1)) };
}

/** Least squares for shift, turn, scale and deflection. Any of `scale` and `limb` given in `held` keeps that value. */
export function fit(stars, moved, held = {}) {
  const names = ['sx', 'sy', 'turn', 'scale', 'limb'].filter((k) => held[k] === undefined), rows = [], y = [];
  stars.forEach((s, i) => { const base = displace(s, held); for (const c of [0, 1]) { rows.push(names.map((k) => displace(s, { [k]: 1 })[c])); y.push(moved[i][c] - base[c]); } });
  const A = names.map((_, i) => names.map((_, j) => rows.reduce((q, r) => q + r[i] * r[j], 0))), b = names.map((_, i) => rows.reduce((q, r, k) => q + r[i] * y[k], 0));
  const { x, inv } = solve(A, b), par = { sx: 0, sy: 0, turn: 0, scale: 0, limb: 0, ...held }; names.forEach((k, i) => { par[k] = x[i]; });
  const ss = y.reduce((q, v, k) => q + (v - rows[k].reduce((p, r, i) => p + r * x[i], 0)) ** 2, 0), free = y.length - names.length, s = Math.sqrt(ss / free), i = names.indexOf('limb');
  return { ...par, rms: Math.sqrt(ss / y.length), err: i < 0 ? null : s * Math.sqrt(inv[i][i]) };
}

/** Error of a star image on one plate, and the part shared by all plates of an instrument, in arcseconds per coordinate (assumed). */
export const NOISE = { small: 0.2, astro: 0.4 }, SHARED = { small: 0, astro: 0.25 };
export const PLATES = { small: 7, astro: 19 };
/** One pair of plates: true shift, turn and scale unknown to the visitor. Light is bent as general relativity says. */
export function setup(rnd, kind) {
  const u = (a, b) => (a + (b - a) * rnd()) * (rnd() < 0.5 ? -1 : 1);
  return { kind, sx: u(0.3, 1), sy: u(0.3, 1), turn: u(0.05, 0.3), scale: kind === 'astro' ? u(0.8, 1.1) : u(0.2, 0.45), limb: EINSTEIN, common: STARS.map(() => [SHARED[kind] * rnd.normal(), SHARED[kind] * rnd.normal()]) };
}
export const plate = (rnd, set) => STARS.map((s, i) => displace(s, set).map((v, c) => v + set.common[i][c] + NOISE[set.kind] * rnd.normal()));
