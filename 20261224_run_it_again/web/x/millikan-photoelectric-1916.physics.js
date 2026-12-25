// Millikan's photoelectric tube, sodium. Volts, hertz, millimetres of electrometer deflection in 30 s.
export const C = 299792458, E = 1.602176634e-19, H = 6.62607015e-34, SLOPE = H / E;
export const F0 = 43.9e13, CONTACT = 2.51;   // threshold of his sodium surface; contact potential to the collector
export const LINES = [5461, 4339.4, 4046.8, 3650.2, 3125.5, 2534.7]; // mercury, angstrom
export const FOOT = 1, READ = 0.2;            // mm; stray-light deflection is assumed; reading limit from the paper
export const TAU = 30 / Math.log(3.5);        // minutes; the current falls to a third or a quarter in half an hour

export const frequency = (angstrom) => C / (angstrom * 1e-10);
/** Largest energy of the electrons, in electronvolts, on leaving the metal. */
export const energy = (f) => Math.max(0, SLOPE * (f - F0));
/** Voltage on the collector at which the current ends: the contact potential already opposes the electrons. */
export const stopping = (f, k = CONTACT) => SLOPE * (f - F0) - k;

// Table I of 1916, sodium: volts with the sign they were applied, deflection in mm. Two misprints as in the paper are left out.
export const PRINTED = {
  5461: [[-2.257, 28], [-2.205, 14], [-2.152, 7], [-2.1, 3]],
  4339.4: [[-1.629, 20], [-1.576, 10], [-1.524, 4]],
  4046.8: [[-1.576, 82], [-1.524, 55], [-1.471, 36], [-1.419, 24]],
  3650.2: [[-1.157, 67.5], [-1.105, 36], [-1.0525, 19], [-1.0002, 11], [-0.9478, 4]],
  3125.5: [[-0.5812, 52], [-0.5288, 29], [-0.4765, 12], [-0.4242, 5], [-0.3718, 2.5]],
  2534.7: [[-0.0576, 68], [0.0576, 38], [0.162, 26], [0.267, 16.5], [0.372, 8]],
};

/** Strength S of a line, in mm per volt squared, from the printed points: the middle value of deflection / (distance to the stop)^2. */
export const STRENGTH = Object.fromEntries(LINES.map((l) => {
  const s = PRINTED[l].filter((p) => p[1] > 3).map(([v, d]) => d / (stopping(frequency(l)) - v) ** 2).sort((a, b) => a - b);
  return [l, s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2];
}));

/** Share of the emitted electrons that reach the collector at voltage v: a square law down to the stopping voltage. */
export function share(l, v, k = CONTACT) {
  const top = energy(frequency(l)), u = Math.max(0, v + k);
  return top <= u ? 0 : ((top - u) / top) ** 2;
}

/** Mean deflection after 30 s of light. light 0 to 1; age of the surface in minutes since shaving. */
export function deflection(l, v, light = 1, age = 0, k = CONTACT) {
  const f = frequency(l), top = energy(f);
  return light * (STRENGTH[l] * top ** 2 * share(l, v, k) * Math.exp(-age / TAU) + FOOT);
}
/** One reading with scatter: 0.2 mm, and 2 percent for the unsteady lamp (assumed). */
export const reading = (rnd, ...a) => { const d = deflection(...a); return Math.max(0, Math.round((d * (1 + 0.02 * rnd.normal()) + READ * rnd.normal()) * 5) / 5); };

/** Height of the square-law curve that ends at v0 and fits the points [v, d] best. Points under 3 mm are left out, as Millikan did. */
export function curveThrough(points, v0) {
  let a = 0, b = 0;
  for (const [v, d] of points) if (d >= 3 && v < v0) { const u = (v0 - v) ** 2; a += u * d; b += u * u; }
  return b ? a / b : 0;
}
/** Sum of squares of the misfit, for tests: weights as for readings with a relative and a fixed scatter. */
export const misfit = (points, v0, s = curveThrough(points, v0)) => points.filter((p) => p[1] >= 3).reduce((t, [v, d]) => t + ((d - s * Math.max(0, v0 - v) ** 2) ** 2) / (1 + (0.04 * d) ** 2), 0);

export const SETTING = 0.01;                  // V; how well a stopping voltage can be placed; Millikan put his error at 0.02 V at most
/** Straight line through [x, y]: slope, intercept, error of the slope: from the scatter, but not less than SETTING on each point permits. */
export function line(p) {
  const n = p.length, mx = p.reduce((a, q) => a + q[0], 0) / n, my = p.reduce((a, q) => a + q[1], 0) / n;
  const xx = p.reduce((a, q) => a + (q[0] - mx) ** 2, 0), slope = p.reduce((a, q) => a + (q[0] - mx) * (q[1] - my), 0) / xx, at = my - slope * mx;
  const ss = p.reduce((a, q) => a + (q[1] - at - slope * q[0]) ** 2, 0);
  return { slope, at, err: Math.max(n > 2 ? Math.sqrt(ss / (n - 2) / xx) : 0, SETTING / Math.sqrt(xx)) };
}
