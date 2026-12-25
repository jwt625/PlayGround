// Yearly wander of a star near the pole of the ecliptic, from the finite speed of light. Angles in arcsec, time in days.
export const KAPPA = 20.49;                 // constant of aberration, modern
export const SIN_LAT = Math.sin(74.92 * Math.PI / 180); // ecliptic latitude of gamma Draconis
export const YEAR = 365.25, YEAR_S = 365.256 * 86400;
export const AU_KM = 149597870.7;
const RAD = Math.PI / 180 / 3600;

/** Angle of the Earth on its orbit, from day 0 = 7 September 1727 in the calendar of the letter: the star stands farthest north. */
export const phase = (day) => (2 * Math.PI * day) / YEAR;
/** Shape of the wander in declination, north positive, for a half range of 1. Parallax would put this star farthest south in December, when the Sun is on its side of the sky, and farthest north in June. */
export const shape = (day, cause = 'motion') => (cause === 'motion' ? Math.cos(phase(day)) : -Math.sin(phase(day)));
/** Declination shift, north positive. */
export const shift = (day, kappa = KAPPA) => kappa * SIN_LAT * shape(day);

/** From the half range on the scale: tilt, speed of light over speed of the Earth, light time from the Sun in s. */
export function result(half) {
  const kappa = half / SIN_LAT, t = Math.tan(kappa * RAD);
  return { kappa, ratio: 1 / t, time: (YEAR_S / (2 * Math.PI)) * t };
}
/** Best zero for a curve of the given half range, and the scatter of the readings about it. readings: [[day, arcsec]]. */
export function compare(readings, half, cause) {
  const d = readings.map(([t, y]) => y - half * shape(t, cause)), zero = d.reduce((a, b) => a + b, 0) / d.length;
  return { zero, rms: Math.sqrt(d.reduce((a, b) => a + (b - zero) ** 2, 0) / d.length) };
}
/** Uncertainty of the half range for these dates, given the scatter of one reading. */
export function halfError(readings, rms, cause = 'motion') {
  const s = readings.map(([t]) => shape(t, cause)), m = s.reduce((a, b) => a + b, 0) / s.length;
  return rms * Math.sqrt(s.length / Math.max(1, s.length - 2)) / Math.sqrt(s.reduce((a, b) => a + (b - m) ** 2, 0));
}
