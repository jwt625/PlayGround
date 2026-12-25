// Echoes of a ruby laser from the reflector left by Apollo 11, counted in twelve time channels (Lick Observatory, 1 August 1969).
export const C = 299.792458; // metres per microsecond
export const SITE = { lon: 23.4731, lat: 0.6734 }, KM_PER_DEG = 2 * Math.PI * 1737.4 / 360;
export const SPOT = 3.2;      // km across on the Moon, "approximately 2 miles"
export const MEAN = 1.6;      // photoelectrons per shot when well aimed, as estimated in the report
export const SPILL = 0.1;     // us: a pulse this close to the end of a channel is counted in the next one too
// Range on the night at 12:03 UT, from JPL Horizons (telescope 662 to the reflector), km
export const RANGE = 365669.94;
// Printed log: run, counts in 12 channels, shots, minutes after 10:00 UT, channel width and start of channel 1 (us), channels where the return was expected
export const LOG = [
  [10, [12, 8, 16, 18, 12, 14, 10, 17, 13, 27, 12, 12], 20, 21, 2, -20, [10]], [11, [12, 12, 12, 11, 11, 6, 13, 11, 14, 26, 10, 14], 14, 32, 2, -20, [10]],
  [13, [13, 8, 8, 12, 7, 18, 11, 5, 6, 7, 8, 12], 13, 64, 2, -10, [6]], [15, [4, 3, 3, 5, 4, 17, 6, 8, 10, 5, 6, 8], 18, 83, 1, -5, [6]],
  [16, [1, 1, 2, 2, 6, 3, 3, 1, 2, 1, 3, 2], 10, 96, 0.5, -1, [5]], [17, [6, 3, 4, 2, 11, 9, 2, 7, 2, 4, 2, 5], 16, 105, 0.5, -1, [5, 6]],
  [18, [3, 1, 3, 5, 3, 19, 3, 3, 4, 1, 0, 4], 22, 123, 0.5, -1, [6]], [19, [3, 3, 3, 10, 4, 3, 5, 2, 5, 5, 8, 5], 22, 139, 0.5, -1, []],
  [20, [2, 1, 1, 0, 3, 4, 6, 2, 4, 2, 2, 4], 10, 143, 0.5, -1, [7]], [21, [5, 2, 2, 3, 2, 1, 12, 11, 3, 4, 5, 2], 22, 165, 0.5, -1, [7, 8]],
].map(([run, counts, shots, min, width, start, hit]) => ({ run, counts, shots, min, width, start, hit }));
// Background per microsecond of open channel and per shot, from all channels without an expected return
export const BACKGROUND = (() => { let n = 0, t = 0; for (const r of LOG) r.counts.forEach((c, i) => { if (!r.hit.includes(i + 1)) { n += c; t += r.shots * (r.width + SPILL); } }); return n / t; })();
export const printedSignal = () => { let n = 0, s = 0; for (const r of LOG) { if (!r.hit.length) continue; s += r.shots; for (const k of r.hit) n += r.counts[k - 1] - BACKGROUND * r.shots * (r.width + SPILL); } return { n, s }; };
// Azimuth (from north through east) and height of the Moon at Lick, degrees, JPL Horizons; minutes after 10:00 UT
export const SKY = [[90, 188.551, 50.024], [100, 192.327, 49.717], [110, 196.046, 49.285], [120, 199.690, 48.733], [130, 203.244, 48.064], [140, 206.698, 47.285], [150, 210.043, 46.402], [160, 213.273, 45.422], [170, 216.385, 44.351]];
// The telescope stood 524 m east of the place used for the prediction. With the Moon in the west the true path is longer: extra round trip, us
export const eastError = (az, el, east = 524) => -2 * east * Math.sin(az * Math.PI / 180) * Math.cos(el * Math.PI / 180) / C;
export function eastAt(min) { let i = SKY.findIndex((s) => s[0] >= min); i = Math.max(1, i < 0 ? SKY.length - 1 : i); const [a, b] = [SKY[i - 1], SKY[i]], f = (min - a[0]) / (b[0] - a[0]); return eastError(a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])); }
// Delay of the echo at 12:03: runs 17 and 21 fell in two channels at once, so they are timed to 0.1 us (middle 1.45 and 2.45); both carried to 12:03 by the curve above
export const DELAY = ((1.45 - eastAt(105)) + (2.45 - eastAt(165))) / 2 + eastAt(123);
export const PREDICTED = 2 * RANGE * 1000 / C - DELAY; // us
export const distance = (late) => (PREDICTED + late) * C / 2000; // km, one way
export const offAim = (lon, lat) => Math.hypot((lon - SITE.lon) * Math.cos(SITE.lat * Math.PI / 180), lat - SITE.lat) * KM_PER_DEG;
// Spot with a Gaussian profile, SPOT across between the points of 1/e^2
export const signal = (km) => MEAN * Math.exp(-2 * (km / (SPOT / 2)) ** 2);
// One shot: counts added to the twelve channels. Photoelectrons of one 0.06 us pulse cannot be told apart and make one count.
export function shot(r, { lon, lat, start, width }) {
  const n = new Array(12).fill(0), put = (t) => { const x = (t - start) / width, k = Math.floor(x); if (k >= 0 && k < 12) n[k]++; if (k >= -1 && k < 11 && (k + 1) * width - (t - start) <= SPILL) n[k + 1]++; };
  if (r.poisson(signal(offAim(lon, lat))) > 0) put(DELAY + 0.03 * r.normal());
  for (let k = r.poisson(BACKGROUND * (12 * width + SPILL)); k > 0; k--) put(start - SPILL + r() * (12 * width + SPILL));
  return n;
}
// Time span named by a note: a whole channel, or the last 0.1 us of a channel when the next one fills too
export const span = (ch, start, width, split) => (split ? [start + ch * width - SPILL, start + ch * width] : [start + (ch - 1) * width, start + ch * width]);
export function combine(spans) { if (!spans.length) return null; const a = Math.max(...spans.map((s) => s[0])), b = Math.min(...spans.map((s) => s[1])); return b - a > 1e-9 ? { t: (a + b) / 2, err: Math.max(0.05, (b - a) / 2) } : { clash: true }; }
