// Star size from correlated light. Baselines in m, angles in milliarcseconds, observing time in minutes.
export const MAS = Math.PI / 180 / 3600 / 1000;
export const WAVE = 430e-9;              // effective blue wavelength: assumed
export const SIRIUS = 5.936;             // uniform disc, Kervella et al. 2003
export const MIRROR = 1.56;              // diameter of each searchlight mirror, m
/** Signal over noise of a point source after one minute. Mean of the four values the 1956 table implies. */
export const PER_ROOT_MINUTE = [[10.15, 345], [5.63, 285], [5.06, 280], [4.40, 170]].reduce((a, [c, t]) => a + c / Math.sqrt(t) / 4, 0);

/** Bessel function J1, by its integral. */
export function j1(x) { let s = 0; const n = 48; for (let i = 0; i < n; i++) { const t = Math.PI * (i + 0.5) / n; s += Math.cos(t - x * Math.sin(t)); } return s / n; }

/** Coherence of the light of a uniform disc between two points `d` apart. */
export const coherence = (d, mas = SIRIUS, wave = WAVE) => { const x = Math.PI * d * mas * MAS / wave; return Math.abs(x) < 1e-6 ? 1 : 2 * j1(x) / x; };
/** Correlation of the intensities, 1 for a point source. */
export const correlation = (d, mas, wave) => coherence(d, mas, wave) ** 2;
/** First baseline without correlation. */
export const nullBaseline = (mas = SIRIUS, wave = WAVE) => 1.2196698912665045 * wave / (mas * MAS);

/** The integrating motor: `sum` grows with the correlation and wanders with the noise. */
export const integrate = (sum, dt, corr, rnd) => sum + PER_ROOT_MINUTE * corr * dt + Math.sqrt(dt) * rnd.normal();
/** Correlation in units of its own noise, as quoted in 1956. */
export const inNoise = (sum, t) => sum / Math.sqrt(t);
/** Correlation relative to a point source, and its standard error. */
export const normalised = (sum, t) => ({ value: sum / (PER_ROOT_MINUTE * t), err: 1 / (PER_ROOT_MINUTE * Math.sqrt(t)) });

/** Sum of squared distances of readings [[d, value, err], ...] from the curve of a disc, in units of their errors. */
export const misfit = (points, mas) => points.reduce((a, [d, v, e]) => a + ((v - correlation(d, mas)) / e) ** 2, 0);
/** Standard error of a fitted diameter. */
export function fitError(points, mas) {
  const s = points.reduce((a, [d, , e]) => a + ((correlation(d, mas + 0.01) - correlation(d, mas - 0.01)) / 0.02 / e) ** 2, 0);
  return s > 0 ? 1 / Math.sqrt(s) : NaN;
}
