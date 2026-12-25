// Fizeau's toothed wheel. Speeds in m/s, lengths in m, wheel speed f in turns per second.
export const C = 299792458, N_AIR = 1.000277; // air at 15 C, sea level, visible light
export const TEETH = 720, DISTANCE = 8633;    // Fizeau 1849

/** How far the wheel moves during the round trip, in periods of one tooth and one gap. */
export const lag = (f, c = C / N_AIR, teeth = TEETH, d = DISTANCE) => (2 * d / c) * f * teeth;

/**
 * Light returned to the eye, as a share of what the wheel lets out at rest.
 * Teeth and gaps are equally wide: light leaves through a gap and comes back `s` periods later, so the overlap of
 * the gap pattern with its shifted self is a triangle wave. `edge` (0 to 0.5) blurs the tooth edges, in periods.
 */
export function returned(s, edge = 0) {
  const tri = (x) => { const u = x - Math.floor(x); return Math.abs(1 - 2 * u); };
  if (!edge) return tri(s);
  let sum = 0; const n = 24;
  for (let i = 0; i < n; i++) sum += tri(s + edge * ((i + 0.5) / n - 0.5) * 2);
  return sum / n;
}

/** Wheel speed of the k-th darkness (k = 1, 2, ...). */
export const darkSpeed = (k, c = C / N_AIR) => ((k - 0.5) * c) / (2 * DISTANCE * TEETH);

/** Speed of light from the wheel speed at the k-th darkness. */
export const speedFrom = (f, k) => (2 * DISTANCE * TEETH * f) / (k - 0.5);
