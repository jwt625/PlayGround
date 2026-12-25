// Three photographs through three coloured solutions. All curves are smooth illustrations, not measurements. Wavelengths in nm.
export const NM = Array.from({ length: 37 }, (_, i) => 340 + 10 * i);
const up = (l, at, w) => 1 / (1 + Math.exp(-(l - at) / w)), bell = (l, at, w) => Math.exp(-(((l - at) / w) ** 2) / 2);
/** Share of light let through by each solution; the red one leaks a little ultraviolet. */
export const FILTER = { red: (l) => 0.8 * up(l, 595, 6) + 0.1 * bell(l, 365, 14), green: (l) => 0.6 * bell(l, 527, 24), blue: (l) => 0.7 * bell(l, 445, 26) };
/** Response of the plate: of the time, almost only to blue and shorter; or to all colours alike. */
export const PLATE = { old: (l) => Math.max(0.001, Math.min(1, 10 ** (-(l - 440) / 42))), all: () => 1 };
/** Ribbon colours: share of light thrown back. */
export const DYE = {
  red: (l) => 0.02 + 0.76 * up(l, 602, 7) + 0.42 * bell(l, 360, 18), yellow: (l) => 0.02 + 0.78 * up(l, 512, 8), green: (l) => 0.02 + 0.55 * bell(l, 528, 26), white: (l) => 0.55 + 0.3 * up(l, 395, 8),
  blue: (l) => 0.02 + 0.6 * bell(l, 450, 30), purple: (l) => 0.05 + 0.5 * bell(l, 430, 26) + 0.45 * up(l, 625, 9), black: () => 0.002,
};
/** Light recorded by a plate: sum over the spectrum of daylight (taken as flat) x dye x solution x plate. cut: nothing below 400 nm. */
export const record = (dye, filter, plate, cut = false) => NM.reduce((s, l) => s + (cut && l < 400 ? 0 : dye(l) * filter(l) * plate(l) * 10), 0);
/** Transparency of the finished slide for exposure h, white well exposed at h = 1. */
export const slide = (h) => 1 - Math.exp(-2.3 * h);
/** Exposure of the k picture against the blue one that makes white equally strong in both, for one plate. */
export const need = (k, plate, cut = false) => record(DYE.white, FILTER.blue, PLATE[plate], cut) / record(DYE.white, FILTER[k], PLATE[plate], cut);
/** Slide strength of a dye when the picture through filter k gets `times` the blue exposure; blue itself is set right for white. */
export const strength = (dye, k, plate, cut, times, shade = 1) => slide((shade * times * record(DYE[dye], FILTER[k], PLATE[plate], cut)) / record(DYE.white, FILTER.blue, PLATE[plate], cut));
/** Lantern light on the screen, linear red, green, blue; the three together make white. */
export const LANTERN = { red: [0.86, 0.09, 0.02], green: [0.12, 0.81, 0.12], blue: [0.02, 0.1, 0.86] };
export const screen = (r, g, b) => [0, 1, 2].map((c) => r * LANTERN.red[c] + g * LANTERN.green[c] + b * LANTERN.blue[c]);
export const shown = (v) => 255 * Math.min(1, Math.max(0, v)) ** (1 / 2.2);
