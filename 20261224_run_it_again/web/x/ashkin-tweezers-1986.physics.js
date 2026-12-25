// A glass bead much smaller than the wavelength in a focused beam, in water. SI units.
export const C = 299792458, KT = 1.380649e-23 * 295, ETA = 1.0e-3;                 // water at 295 K
export const WATER = 1.33, SILICA = 1.46, WAVE = 514.5e-9, WAIST = 0.25e-6, NA0 = 1.25; // assumed for this page
const beta = (m) => (m * m - 1) / (m * m + 2);

/** Everything that depends on bead diameter d, power P and aperture na. */
export function trap(d, P, na = NA0, bead = SILICA) {
  const a = d / 2, w0 = WAIST * NA0 / na, zR = Math.PI * w0 * w0 * WATER / WAVE, I0 = 2 * P / (Math.PI * w0 * w0), b = beta(bead / WATER);
  const depth = 2 * Math.PI * WATER * a ** 3 / C * b * I0, k = 2 * Math.PI * WATER / WAVE, cross = 8 * Math.PI / 3 * k ** 4 * a ** 6 * b * b;
  const drag = 6 * Math.PI * ETA * a;
  return { a, w0, zR, I0, depth, push: WATER * cross * I0 / C, drag, D: KT / drag, stiff: 4 * depth / (w0 * w0), stiffZ: 2 * depth / (zR * zR), tau: drag * w0 * w0 / (4 * depth) };
}
/** Relative intensity at distance r from the axis and z beyond the focus, squared waist growth. */
export const intensity = (t, r2, z) => { const g = 1 + (z / t.zR) ** 2; return Math.exp(-2 * r2 / (t.w0 * t.w0 * g)) / g; };
/** Force on the bead: gradient of the intensity plus the push along the beam. Writes into out. */
export function force(t, x, y, z, out) {
  const g = 1 + (z / t.zR) ** 2, w2 = t.w0 * t.w0 * g, r2 = x * x + y * y, u = Math.exp(-2 * r2 / w2) / g, f = -4 * t.depth * u / w2;
  out[0] = f * x; out[1] = f * y; out[2] = t.depth * u * (4 * r2 / w2 - 2) * z / (t.zR * t.zR * g) + t.push * u; return out;
}
/** Power that makes the well `n` thermal energies deep. */
export const powerFor = (d, n, bead = SILICA) => n * KT / trap(d, 1, NA0, bead).depth;

/** Strongest pull back along the beam, against the push. */
export function restBeyond(t) { let best = null; const F = [0, 0, 0]; for (let z = 0; z < 4 * t.zR; z += t.zR / 400) { force(t, 0, 0, z, F); if (F[2] < 0) { best = z; break; } } return best; } // null: pushed away

/** Moves bead p = [x, y, z] (relative to the focus) for the time dt, in water flowing along x with speed v. Returns the time actually covered. */
const F = [0, 0, 0];
export function move(rnd, t, p, dt, v = 0, most = 5000) {
  const deep = t.depth / KT, rest = deep > 25 ? restBeyond(t) : null, bend = rest === null ? 0 : 1 / (1 + (rest / t.zR) ** 2);
  // very deep well: escape by jitter alone is out of reach, so the exact law for a spring is used
  if (rest !== null && rest < 0.45 * t.zR && Math.abs(v) * t.drag < 0.35 * t.stiff * t.w0 * bend * bend && Math.hypot(p[0], p[1]) < 0.5 * t.w0 && Math.abs(p[2] - rest) < 0.6 * t.zR) {
    const at = [v * t.drag / (t.stiff * bend * bend), 0, rest], ks = [t.stiff * bend * bend, t.stiff * bend * bend, t.stiffZ * bend * bend * (1 - (rest / t.zR) ** 2)];
    for (let i = 0; i < 3; i++) { const e = Math.exp(-dt * ks[i] / t.drag); p[i] = at[i] + (p[i] - at[i]) * e + Math.sqrt(KT / ks[i] * (1 - e * e)) * rnd.normal(); }
    return dt;
  }
  const n = Math.min(most, Math.max(1, Math.ceil(dt / Math.min(t.tau / 6, 0.01 * t.w0 * t.w0 / t.D)))), h = Math.min(dt / n, t.tau / 4), s = Math.sqrt(2 * t.D * h), m = h / t.drag;
  for (let i = 0; i < n; i++) { force(t, p[0], p[1], p[2], F); p[0] += F[0] * m + v * h + s * rnd.normal(); p[1] += F[1] * m + s * rnd.normal(); p[2] += F[2] * m + s * rnd.normal(); if (p[0] * p[0] + p[1] * p[1] > 9 * t.w0 * t.w0 || Math.abs(p[2]) > 4 * t.zR) return h * (i + 1); }
  return h * n;
}
export const inside = (t, p) => p[0] * p[0] + p[1] * p[1] < 9 * t.w0 * t.w0 && Math.abs(p[2]) < 4 * t.zR;
