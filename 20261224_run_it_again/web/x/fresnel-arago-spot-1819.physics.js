// Light behind a small disc or a round opening, scalar theory in the Fresnel approximation.
// Lengths across the beam in mm, wavelength in nm, distances along it in m. K is in rad per mm^2.
export const RED = 638;             // Fresnel's red glass
export const OPENING = 2.01;        // diameter of the round opening, mm
export const K = (nm, a, b) => (Math.PI / nm) * (1 / a + 1 / b) * 1e3; // pi / (lambda L), L = ab / (a + b)

/** Outline of the disc: n corner points. `rough` is the root mean square height of the edge errors in mm. */
export function outline(R, rough = 0, n = 720, random = Math.random) {
  const modes = rough ? Array.from({ length: 28 }, (_, m) => [m + 3, random() * 2 * Math.PI]) : [];
  const x = new Float64Array(n + 1), y = new Float64Array(n + 1), amp = rough * Math.sqrt(2 / 28);
  for (let i = 0; i <= n; i++) {
    const t = (2 * Math.PI * (i % n)) / n; let r = R;
    for (const [m, p] of modes) r += amp * Math.cos(m * t + p);
    r = Math.max(0.1 * R, r); x[i] = r * Math.cos(t); y[i] = r * Math.sin(t);
  }
  return { x, y, n };
}

/**
 * Brightness at (x, y) in the plane of the eye lens; 1 is open light. The surface integral of the wave over any outline
 * reduces to a sum round its edge: S = (1 / 2 pi) * integral of exp(i K q^2) d(angle), seen from the projected point,
 * q being the distance to the edge. Behind a disc U = 1 - w + S, behind an opening U = w - S, w = 1 inside the outline.
 */
export function brightness(x, y, e, k, a, b, opening = false, step = 1) {
  const s = a / (a + b), px = x * s, py = y * s; let re = 0, im = 0, turn = 0;
  let ux = e.x[0] - px, uy = e.y[0] - py;
  for (let i = step; i <= e.n; i += step) {
    const vx = e.x[i] - px, vy = e.y[i] - py, cr = ux * vy - uy * vx, dt = ux * vx + uy * vy;
    let d = cr / dt; d = dt > 0 && d < 0.1 && d > -0.1 ? d - d * d * d / 3 : Math.atan2(cr, dt);
    const mx = (ux + vx) / 2, my = (uy + vy) / 2, f = k * (mx * mx + my * my);
    re += Math.cos(f) * d; im += Math.sin(f) * d; turn += d; ux = vx; uy = vy;
  }
  const w = Math.round(turn / (2 * Math.PI)); re /= 2 * Math.PI; im /= 2 * Math.PI;
  const u = opening ? w - re : 1 - w + re;
  return u * u + im * im;
}

/** Points evenly spread over a round source of the given diameter (mm), as offsets of the pattern (mm). */
export function sourceShifts(diameter, a, b, n = 48) {
  const r = (diameter / 2) * (b / a); if (r < 0.004) return [[0, 0]];
  return Array.from({ length: n }, (_, i) => { const q = r * Math.sqrt((i + 0.5) / n), t = i * 2.399963; return [q * Math.cos(t), q * Math.sin(t)]; });
}

/** Brightness against distance from the centre for a smooth round edge: Float64Array, step dr, blurred by the source. */
export function profile({ R, nm, a, b, opening = false, source = 0, rmax, n = 420 }) {
  const e = outline(R), k = K(nm, a, b), dr = rmax / (n - 1), p = new Float64Array(n);
  for (let i = 0; i < n; i++) p[i] = brightness(i * dr, 0, e, k, a, b, opening);
  const sh = sourceShifts(source, a, b); if (sh.length === 1) return { p, dr };
  const at = (r) => { const q = Math.min(n - 1.001, r / dr), j = q | 0; return p[j] + (p[j + 1] - p[j]) * (q - j); };
  return { p: p.map((_, i) => sh.reduce((s, [x, y]) => s + at(Math.hypot(i * dr - x, y)), 0) / sh.length), dr };
}

export const onAxisOpening = (R, nm, a, b) => 4 * Math.sin((K(nm, a, b) * R * R) / 2) ** 2;
/** Radius of the first dark ring, mm, deep in the shadow; and the wavelength in nm from a measured radius. */
export const ringRadius = (R, nm, b) => (2.405 * nm * b) / (2 * Math.PI * R) * 1e-3;
export const lambdaFromRing = (R, r, b) => (2 * Math.PI * R * r) / (2.405 * b) * 1e3;
/** Wavelength in nm from the distance b at which the centre behind the opening first turns black, coming from afar. */
export const lambdaFromBlack = (R, a, b) => (R * R * (a + b)) / (2 * a * b) * 1e3;
