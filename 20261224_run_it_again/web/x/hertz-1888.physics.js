// Standing electric waves in front of a metal wall. Lengths in m from the wall, times in s.
export const C = 299792458;
export const HALF_PERIOD = 1.4e-8;             // Hertz's calculation from the size of the sender
export const FREQUENCY = 1 / (2 * HALF_PERIOD);
export const WAVELENGTH = C / FREQUENCY;
export const SENDER = 13, ROOM = 15, HEIGHT = 6; // m
export const RING = 0.35;                      // radius of the ring, m
export const FADE = 3 * WAVELENGTH;            // the reflected wave comes from an earlier, or later and weaker, swing: assumed
export const LOOP = 0.5, SCALE = 20;           // magnetic against electric action on the ring, and divisions of the micrometer: assumed
export const SCATTER = 1.5;                    // scatter of one setting, divisions: assumed

/** Longest spark, in divisions, with the gap on the side of the wall (+1) or of the sender (-1). */
export function spark(x, side, lambda = WAVELENGTH) {
  const k = 2 * Math.PI / lambda, r = Math.exp(-2 * x / FADE), c = Math.cos(k * x), s = Math.sin(k * x);
  // incoming wave e^{ikx}, reflected -r e^{-ikx} for the electric and +r e^{-ikx} for the magnetic part; induction adds a factor i
  const er = (1 - r) * c, ei = (1 + r) * s, br = (1 + r) * c, bi = (1 - r) * s;
  return SCALE * Math.hypot(er - side * LOOP * bi, ei + side * LOOP * br);
}
/** Electric field standing in the room at time phase p, 1 for the incoming wave alone. */
export const field = (x, p, lambda = WAVELENGTH) => { const k = 2 * Math.PI / lambda, r = Math.exp(-2 * x / FADE); return Math.cos(k * x + p) - r * Math.cos(-k * x + p); };
export const setting = (x, side, rnd) => Math.max(0, spark(x, side) + SCATTER * rnd.normal());

/** Marks at places where both sides spark alike, neighbours a quarter wave apart. Straight line through them. */
export function fromMarks(marks) {
  const m = [...marks].sort((a, b) => a - b), n = m.length; if (n < 2) return null;
  const mi = (n - 1) / 2, mx = m.reduce((a, b) => a + b, 0) / n; let sxx = 0, sxy = 0;
  m.forEach((x, i) => { sxx += (i - mi) ** 2; sxy += (i - mi) * (x - mx); });
  const step = sxy / sxx, rest = m.reduce((a, x, i) => a + (x - mx - step * (i - mi)) ** 2, 0), sd = Math.max(0.1, n > 2 ? Math.sqrt(rest / (n - 2)) : 0);
  return { quarter: step, wavelength: 4 * step, err: 4 * sd / Math.sqrt(sxx) };
}
