// Two silvered plates with an air gap. Lengths in millimetres, angles in radians.
export const SODIUM = [{ wave: 588.995e-6, share: 2 / 3 }, { wave: 589.592e-6, share: 1 / 3 }]; // the two D lines; shares assumed
export const MERCURY = [{ wave: 546.1e-6, share: 1 }];
export const MEAN = (SODIUM[0].wave + SODIUM[1].wave) / 2;
export const GLASS = 0.04, LOSS = 0.045;                                 // bare glass; absorption of silver, assumed

/** Sharpness factor F of the rings for reflecting power f. */
export const sharpness = (f) => 4 * f / (1 - f) ** 2;
export const finesse = (f) => Math.PI * Math.sqrt(f) / (1 - f);
/** Light let through at the top of a ring; the silver absorbs some. */
export const peak = (f) => ((1 - f - LOSS * Math.max(0, f - GLASS)) / (1 - f)) ** 2;
/** Transmission for a path difference given in wavelengths. */
export const through = (order, f) => peak(f) / (1 + sharpness(f) * Math.sin(Math.PI * order) ** 2);
export const order = (gap, wave, angle = 0) => 2 * gap * Math.cos(angle) / wave;
/** Change of gap between two coincidences of the ring systems of two waves. */
export const between = (a, b) => a * b / (2 * Math.abs(b - a));
/** Number of fringes, and the difference of the waves, from that spacing. */
export const fringes = (spacing, wave = MEAN) => 2 * spacing / wave;
export const splitting = (spacing, wave = MEAN) => wave * wave / (2 * spacing);

/** Brightness against angle. `spread`: gap differences seen at once through plates that are not parallel. */
export function rings(lines, gap, f, spread, angles) {
  const F = sharpness(f), top = peak(f), q = Math.sqrt(1 + F), out = new Float64Array(angles.length);
  const area = (x) => (Math.atan(q * Math.tan(x)) + Math.PI * Math.round(x / Math.PI)) / q; // integral of 1 / (1 + F sin^2 x)
  for (let i = 0; i < angles.length; i++) {
    const c = Math.cos(angles[i]); let s = 0;
    for (const { wave, share } of lines) { const x = 2 * Math.PI * gap * c / wave, d = 2 * Math.PI * spread * c / wave; s += share * (d > 1e-4 ? (area(x + d) - area(x - d)) / (2 * d) : 1 / (1 + F * Math.sin(x) ** 2)); }
    out[i] = top * s;
  }
  return out;
}

/** Spacing of coincidences from positions noted on the scale; the visitor may skip some. */
export function fit(list) {
  const p = [...list].sort((a, b) => a - b), gaps = p.slice(1).map((v, i) => v - p[i]); if (!gaps.length) return null;
  const unit = [...gaps].sort((a, b) => a - b)[Math.floor((gaps.length - 1) / 2)], near = gaps.filter((g) => Math.abs(g / unit - 1) < 0.4), d = near.reduce((a, b) => a + b, 0) / near.length, k = [0]; gaps.forEach((g) => k.push(k.at(-1) + Math.max(1, Math.round(g / d))));
  const mk = k.reduce((a, b) => a + b) / k.length, mp = p.reduce((a, b) => a + b) / p.length, S = k.reduce((a, v) => a + (v - mk) ** 2, 0), slope = k.reduce((a, v, i) => a + (v - mk) * (p[i] - mp), 0) / S;
  const ss = k.reduce((a, v, i) => a + (p[i] - mp - slope * (v - mk)) ** 2, 0); return { slope, err: p.length > 2 ? Math.sqrt(ss / (p.length - 2) / S) : null, p, k };
}
