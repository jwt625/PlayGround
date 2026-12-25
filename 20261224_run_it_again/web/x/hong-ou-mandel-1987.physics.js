// Two photons at a beam splitter. Lengths in micrometres of splitter travel, times in fs.
export const C = 0.299792458;            // um per fs
export const RT = 0.95;                  // reflectance over transmittance, measured in 1987
export const BAND = 0.03;                // filter bandwidth dw, rad/fs (3e13 rad/s)
export const OVERLAP = 0.9;              // how well the two beams match on the splitter
export const WINGS = 850;                // coincidences in 10 minutes far from the dip
export const SINGLES = 3000;             // counts per second at each detector: assumed, not in the paper
export const WINDOW = 7.5e-9, LATE = 45e-9, RUN = 600; // s

const R = RT / (1 + RT), T = 1 - R;
export const BALANCE = 2 * R * T / (R * R + T * T);

/** Share of the pairs that leave by different sides, x um from equal paths, polarisations `deg` apart. */
export const splitShare = (x, { band = BAND, deg = 0, overlap = OVERLAP } = {}) =>
  (R * R + T * T) * dip(x, { band, deg, overlap });

/** Coincidences relative to their level far away (1987 paper, equation 11). */
export const dip = (x, { band = BAND, deg = 0, overlap = OVERLAP } = {}) =>
  1 - overlap * Math.cos(deg * Math.PI / 180) ** 2 * BALANCE * Math.exp(-((band * x / C) ** 2));

/** Full width at half depth, um of splitter travel. */
export const width = (band = BAND) => 2 * C * Math.sqrt(Math.LN2) / band;

/** The splitter moves by w, the mirror image by twice that. */
export const packetTime = (w) => 2 * w / C;

/** Chance coincidences expected in 10 minutes. */
export const accidentals = SINGLES * SINGLES * WINDOW * RUN;

/** One 10 minute run: raw coincidences, chance ones estimated from late pairs, and the difference. */
export function run(x, opt, rnd) {
  const raw = rnd.poisson(WINGS * dip(x, opt) + accidentals);
  const late = rnd.poisson(accidentals * LATE / WINDOW), chance = late * WINDOW / LATE;
  return { raw, chance, net: raw - chance, err: Math.sqrt(raw + late * (WINDOW / LATE) ** 2) };
}

/** Levels from a visitor's readings [[x, net], ...]: wings, bottom, and halfway. Null until there is a dip. */
export function levels(points) {
  if (points.length < 5) return null;
  const n = points.map((p) => p[1]).sort((a, b) => a - b), top = n.filter((v) => v > 0.85 * n[n.length - 2]);
  const wings = top.reduce((a, b) => a + b, 0) / top.length, bottom = (n[0] + n[1]) / 2;
  return n[0] < 0.7 * wings ? { wings, bottom, half: (wings + bottom) / 2 } : null;
}

/** Uncertainty in um of the width between two marks: count noise over the slope there, and the spacing of readings. */
export function widthError(points, a, b) {
  const l = levels(points); if (!l) return NaN;
  const slope = 2 * Math.LN2 * (l.wings - l.bottom) / Math.abs(b - a), near = (m) => {
    const d = points.map((p) => p[0] - m), lo = Math.min(...d.filter((v) => v >= 0)), hi = Math.min(...d.filter((v) => v < 0).map((v) => -v));
    return Math.hypot(Math.sqrt(l.half) / slope, (lo + hi) / Math.sqrt(12));
  };
  return Math.hypot(near(a), near(b));
}
