// Diffraction of sunlight by a narrow object. Lengths in mm, wavelengths in nm in the interface of each function.
export const INCH = 25.4;
export const CARD = { width: INCH / 30, from: 2000 };                                  // the slip of card; its distance from the hole is assumed
export const WIRE = { width: 0.083 * INCH, from: 32 * INCH, wall: (250 - 32) * INCH }; // Young's Experiment 4
export const HOLE = 0.2;                                                               // needle hole, assumed
export const EDGE = [1.8725, 2.739, 3.3913];                                           // dark lines of a straight edge, in Fresnel's variable

// Fresnel integrals C, S (scaled by pi/2) on a fine grid by Simpson's rule, with the asymptotic form beyond it
const STEP = 1 / 256, MAX = 12, TC = new Float64Array(MAX / STEP + 2), TS = new Float64Array(MAX / STEP + 2);
for (let i = 1; i < TC.length; i++) {
  const a = (i - 1) * STEP, f = (x) => (Math.PI / 2) * x * x, m = a + STEP / 2, b = a + STEP;
  TC[i] = TC[i - 1] + (STEP / 6) * (Math.cos(f(a)) + 4 * Math.cos(f(m)) + Math.cos(f(b)));
  TS[i] = TS[i - 1] + (STEP / 6) * (Math.sin(f(a)) + 4 * Math.sin(f(m)) + Math.sin(f(b)));
}
export function fresnel(v, out = [0, 0]) {
  const a = Math.abs(v), s = v < 0 ? -1 : 1;
  if (a < MAX) { const q = a / STEP, i = q | 0, f = q - i; out[0] = s * (TC[i] + f * (TC[i + 1] - TC[i])); out[1] = s * (TS[i] + f * (TS[i + 1] - TS[i])); } else { const p = (Math.PI / 2) * a * a, k = 1 / (Math.PI * a); out[0] = s * (0.5 + k * Math.sin(p)); out[1] = s * (0.5 - k * Math.cos(p)); }
  return out;
}
const tmp = [0, 0];
/** Share of the undisturbed wave that arrives through the half plane below v, as [real, imaginary]. */
export function below(v, out = [0, 0]) { fresnel(v, tmp); const p = 0.5 + tmp[0], q = 0.5 + tmp[1]; out[0] = (p + q) / 2; out[1] = (q - p) / 2; return out; }

/**
 * The wave behind the object along the line x0 (points in the object's plane): open: past both sides, strip: what the object removes.
 * from: hole to object, on: object to wall, cut: edge of the little screen coming in from the left (-Infinity: away).
 */
export function wave(x0, nm, { width, from, on, cut = -Infinity }) {
  const k = Math.sqrt((2 * (from + on)) / (nm * 1e-6 * from * on)), b = width / 2, l = below(k * (-b - x0)), r = below(k * (b - x0));
  const c = cut === -Infinity ? [0, 0] : below(k * (cut - x0));
  const L = cut < -b ? [l[0] - c[0], l[1] - c[1]] : [0, 0], q = cut > b ? c : r;
  const S = cut < b ? [r[0] - (cut > -b ? c[0] : l[0]), r[1] - (cut > -b ? c[1] : l[1])] : [0, 0];
  return { open: [L[0] + 1 - q[0], L[1] - q[1]], strip: S, k };
}
export const intensity = (x0, nm, g) => { const { open: o } = wave(x0, nm, g); return o[0] ** 2 + o[1] ** 2; };

// Colour: CIE 1931 observer (fits by Wyman, Sloan and Shirley), sunlight as a 5800 K black body, white where nothing is in the way
const lobe = (x, m, a, b) => Math.exp(-0.5 * ((x - m) / (x < m ? a : b)) ** 2);
export const observer = (nm) => [1.056 * lobe(nm, 599.8, 37.9, 31) + 0.362 * lobe(nm, 442, 16, 26.7) - 0.065 * lobe(nm, 501.1, 20.4, 26.2), 0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1), 1.217 * lobe(nm, 437, 11.8, 36) + 0.681 * lobe(nm, 459, 26, 13.8)];
export const sunlight = (nm) => (560 / nm) ** 5 * (Math.exp(14387769 / 560 / 5800) - 1) / (Math.exp(14387769 / nm / 5800) - 1);
/** Wavelengths with their linear red, green, blue and brightness weights; each column adds up to one. */
export function spectrum(step = 10, a = 400, b = 700) {
  const r = []; for (let nm = a; nm <= b; nm += step) { const s = sunlight(nm), [X, Y, Z] = observer(nm); r.push([nm, s * (3.2406 * X - 1.5372 * Y - 0.4986 * Z), s * (-0.9689 * X + 1.8758 * Y + 0.0415 * Z), s * (0.0557 * X - 0.204 * Y + 1.057 * Z), s * Y]); }
  for (let k = 1; k < 5; k++) { const t = r.reduce((q, w) => q + w[k], 0); for (const w of r) w[k] /= t; }
  return r;
}

/** Simple rule for the dark pair number n inside the shadow: two edges as sources, (2n - 1) spaces of wavelength x distance / width. */
export const simpleInside = (X, n, { width, on }) => ((X / (2 * n - 1)) * width) / on * 1e6;
/** Half the distance between the dark pair number n, counted from the middle, for one wavelength by the full theory of the strip. */
export function insideLine(nm, n, g) {
  const D = g.from + g.on, h = (nm * 1e-6 * g.on) / g.width / 60, f = (i) => intensity((i * h * g.from) / D, nm, g);
  let a = f(0), b = f(1), k = 0; for (let i = 2; i < 60 * (n + 2); i++) { const c = f(i); if (b < a && b <= c && ++k === n) return (i - 1 + (a - c) / (a - 2 * b + c) / 2) * h; a = b; b = c; }
  return NaN;
}
/** Wavelength in nm that puts that pair `X` mm apart by the full theory; NaN if none between 300 and 1000 nm does. */
export function fromInside(X, n, g) {
  let a = 300, b = 1000; if (!(insideLine(a, n, g) < X / 2) || !(insideLine(b, n, g) > X / 2)) return NaN;
  for (let i = 0; i < 18; i++) { const m = (a + b) / 2; if (insideLine(m, n, g) < X / 2) a = m; else b = m; } return (a + b) / 2;
}
/** Wavelength in nm from the distance between the two dark lines number n on either side of the shadow, by the wave theory of an edge. */
export const fromOutside = (X, n, { width, from, on }) => { const D = from + on; return ((X - (width * D) / from) / (2 * EDGE[n - 1])) ** 2 * ((2 * from) / (D * on)) * 1e6; };
/** Path difference in mm for such a line, and the wavelength in nm that Young's rule gives: 1, 3, 5 half waves. */
export const pathGap = (X, { width, from, on }) => { const D = from + on, b = width / 2; return Math.hypot(from, b) + Math.hypot(on, X / 2 - b) - Math.hypot(D, X / 2); };
export const byYoung = (X, n, g) => (2 * pathGap(X, g)) / (2 * n - 1) * 1e6;

/** Brightness across the wall at x (mm on the wall), blurred by the needle hole. */
export function profile(xs, g, spec = spectrum(), hole = HOLE) {
  const D = g.from + g.on, blur = (hole * g.on) / g.from;
  return xs.map((x) => { let s = 0; for (let j = -4; j <= 4; j++) { const q = j / 4.5, w = Math.sqrt(1 - q * q), x0 = ((x + q * blur / 2) * g.from) / D; for (const c of spec) s += w * c[4] * intensity(x0, c[0], g); } return s / 6.98; });
}
/** Places of the dark lines (minima of a profile). */
export function darkLines(xs, p) { const r = []; for (let i = 1; i < p.length - 1; i++) if (p[i] < p[i - 1] && p[i] <= p[i + 1]) { const a = p[i - 1], b = p[i], c = p[i + 1]; r.push(xs[i] + ((a - c) / (a - 2 * b + c) / 2) * (xs[1] - xs[0])); } return r; }
