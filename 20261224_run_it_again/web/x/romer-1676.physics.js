// Io's eclipses seen from the Earth. Angles in degrees unless named otherwise, times in days (Julian date) or seconds.
const D = Math.PI / 180, sin = (a) => Math.sin(a * D), cos = (a) => Math.cos(a * D), mod = (a, m = 360) => ((a % m) + m) % m;
export const C = 299792458, AU = 149597870700;
export const LIGHT_PER_AU = AU / C;              // s, light time for the Earth's mean distance from the Sun
export const IO_MOTION = 203.488955790;          // degrees per day against the stars
export const IO = { orbit: 421800, radius: 1821.6, jupiter: 71492, sunRadius: 695700 }; // km

/** Julian date of a Gregorian calendar date; h in hours. */
export function julian(y, m, d, h = 0) {
  const a = Math.floor((14 - m) / 12), Y = y + 4800 - a, M = m + 12 * a - 3;
  return d + Math.floor((153 * M + 2) / 5) + 365 * Y + Math.floor(Y / 4) - Math.floor(Y / 100) + Math.floor(Y / 400) - 32045 - 0.5 + h / 24;
}
export function calendar(jd) {
  const z = Math.floor(jd + 0.5), a = z + 32044, b = Math.floor((4 * a + 3) / 146097), c = a - Math.floor((146097 * b) / 4);
  const d = Math.floor((4 * c + 3) / 1461), e = c - Math.floor((1461 * d) / 4), m = Math.floor((5 * e + 2) / 153);
  return { y: 100 * b + d - 4800 + Math.floor(m / 10), m: m + 3 - 12 * Math.floor(m / 10), d: e - Math.floor((153 * m + 2) / 5) + 1, h: mod(jd + 0.5, 1) * 24 };
}

// Mean orbits, fitted for 3000 BC to 3000 AD (Standish and Williams, JPL): value and change per century, ecliptic of 2000
const EARTH = { a: [1.00000018, -3e-8], e: [0.01673163, -0.00003661], i: [-0.00054346, -0.01337178], L: [100.46691572, 35999.37306329], w: [102.93005885, 0.3179526], o: [-5.11260389, -0.24123856] };
const JUPITER = { a: [5.20248019, -0.00002864], e: [0.0485359, 0.00018026], i: [1.29861416, -0.00322699], L: [34.33479152, 3034.90371757], w: [14.27495244, 0.18199196], o: [100.29282654, 0.13024619], x: [-0.00012452, 0.0606406, -0.35635438, 38.35125] };
function place(p, jd) {
  const T = (jd - 2451545) / 36525, at = (k) => p[k][0] + p[k][1] * T, e = at('e'), a = at('a'), x = p.x;
  const M = at('L') - at('w') + (x ? x[0] * T * T + x[1] * cos(x[3] * T) + x[2] * sin(x[3] * T) : 0);
  let E = mod(M) * D; const m = E; for (let k = 0; k < 8; k++) E -= (E - e * Math.sin(E) - m) / (1 - e * Math.cos(E));
  const X = a * (Math.cos(E) - e), Y = a * Math.sqrt(1 - e * e) * Math.sin(E), w = at('w') - at('o'), o = at('o'), i = at('i');
  const u = X * cos(w) - Y * sin(w), v = X * sin(w) + Y * cos(w);
  return [u * cos(o) - v * cos(i) * sin(o), u * sin(o) + v * cos(i) * cos(o), v * sin(i)];
}
export const earth = (jd) => place(EARTH, jd), jupiter = (jd) => place(JUPITER, jd);

/** Places, distance (in Earth-Sun distances) and the angle Sun-Jupiter-Earth, positive when the Earth recedes. */
export function geometry(jd) {
  const e = earth(jd), j = jupiter(jd), d = j.map((v, k) => v - e[k]), dist = Math.hypot(...d), rj = Math.hypot(...j);
  const lj = Math.atan2(j[1], j[0]) / D, ld = Math.atan2(d[1], d[0]) / D;
  return { e, j, dist, rj, phase: mod(lj - ld + 180) - 180, lj: mod(lj), lead: mod(Math.atan2(e[1], e[0]) / D - lj + 180) - 180 };
}

/** The light time from Jupiter to the Earth, in s. */
export const lightTime = (dist) => dist * LIGHT_PER_AU;

/** Eclipse ends, as they happen at Jupiter: Io returns to the same place against the shadow, which turns with Jupiter. */
export function eclipses(anchor, from, to) {
  const l0 = geometry(anchor).lj, out = [], near = 360 / (IO_MOTION - 0.083);
  for (let n = Math.ceil((from - anchor) / near) - 1; n <= (to - anchor) / near + 1; n++) {
    let t = anchor + n * near;
    for (let k = 0; k < 6; k++) { const turned = 0.083 * (t - anchor); t = anchor + (n * 360 + turned + mod(geometry(t).lj - l0 - turned + 180) - 180) / IO_MOTION; }
    if (t >= from && t <= to) out.push(t);
  }
  return out;
}

/** Height above the horizon at a place, for a direction in ecliptic coordinates of 2000. */
function height(v, jd, lat, lon) {
  const T = (jd - 2451545) / 36525, l = Math.atan2(v[1], v[0]) / D + 1.397 * T, b = Math.asin(v[2] / Math.hypot(...v)) / D, ob = 23.439 - 0.013 * T;
  const ra = Math.atan2(sin(l) * cos(ob) - Math.tan(b * D) * sin(ob), cos(l)) / D, dec = Math.asin(sin(b) * cos(ob) + cos(b) * sin(ob) * sin(l)) / D;
  const H = 280.46062 + 360.98564737 * (jd - 2451545) + lon - ra;
  return Math.asin(sin(lat) * sin(dec) + cos(lat) * cos(dec) * cos(H)) / D;
}
export const PARIS = { lat: 48.836, lon: 2.337 };
export function visible(jd, { lat, lon } = PARIS) {
  const g = geometry(jd);
  return { sun: height(g.e.map((v) => -v), jd, lat, lon), jupiter: height(g.j.map((v, k) => v - g.e[k]), jd, lat, lon) };
}

/** Share of Io's light, s seconds after its centre crosses the edge of the shadow. The edge is soft because the Sun is a disc. */
export function brightness(s, sunDist = 5.2) {
  const speed = (IO.orbit * 2 * Math.PI) / (360 / IO_MOTION * 86400), x = s * speed / IO.radius;
  const half = (IO.sunRadius / (sunDist * AU / 1000)) * IO.orbit / IO.radius, seg = (u) => (u <= -1 ? 0 : u >= 1 ? 1 : 0.5 + (u * Math.sqrt(1 - u * u) + Math.asin(u)) / Math.PI);
  let sum = 0; for (let k = -4; k <= 4; k++) sum += seg(x + (half * k) / 4.5);
  return sum / 9;
}

/** Io as seen from the Earth, s seconds after leaving the shadow: distance east of Jupiter's centre in Jupiter radii. */
export function ioPlace(s, phase) {
  const r = IO.orbit / IO.jupiter, a = Math.asin(1 / r) + s / 86400 * IO_MOTION * D;
  return r * Math.sin(a + phase * D);
}

/** Straight line through points [x, y]: slope, intercept and the slope's standard error (null under three points). */
export function line(p) {
  const n = p.length, mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n;
  const xx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0), slope = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / xx, cut = my - slope * mx;
  const rest = p.reduce((s, q) => s + (q[1] - cut - slope * q[0]) ** 2, 0);
  return { slope, cut, err: n > 2 ? Math.sqrt(rest / (n - 2) / xx) : null };
}

/** Equation of time in s: time by the Sun minus time by an even clock. */
export function sundial(jd) {
  const T = (jd - 2451545) / 36525, e = earth(jd), l = Math.atan2(-e[1], -e[0]) / D + 1.397 * T, ob = 23.439 - 0.013 * T;
  const mean = 280.46646 + 36000.76983 * T, ra = Math.atan2(sin(l) * cos(ob), cos(l)) / D;
  return (mod(mean - ra + 180) - 180) * 240;
}
/** Local mean time at Paris as a Julian date, from universal time, and back. */
export const toParis = (jd) => jd + PARIS.lon / 360, fromParis = (jd) => jd - PARIS.lon / 360;

/** The eclipse seen at Paris on 1676-11-09 at 5 h 35 min 45 s by the Sun: when it happened at Jupiter. */
export function anchor1676() {
  const sun = fromParis(julian(1676, 11, 9, 17 + 35 / 60 + 45 / 3600)), seen = sun - sundial(sun) / 86400;
  return seen - lightTime(geometry(seen).dist) / 86400;
}
/** Ends of eclipses of the 1676 season that could be seen from Paris: Sun well down, Jupiter up, Io clear of the disc. */
export function season() {
  return eclipses(anchor1676(), julian(1676, 7, 10), julian(1677, 1, 10)).map((at) => {
    const g = geometry(at), seen = at + lightTime(g.dist) / 86400, v = visible(seen);
    return { at, seen, ...g, height: v.jupiter, sun: v.sun };
  }).filter((q) => q.sun < -8 && q.height > 6 && ioPlace(0, q.phase) > 1.1);
}
