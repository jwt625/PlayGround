// Silver chloride on paper laid across a prism's spectrum. Places in inches from the end of the violet: positive outside the colours, negative towards the red.
export const BEST = 0.5, NONE = 1.5; // strongest blackening and its end, as Ritter gave them (read in a later account)
export const RED = -3, FROM = -4, TO = 3, STEP = 0.0625; // assumed: colours 3 inches long; paper 7 inches in the picture, in slices of 1/16 inch
export const SPEED = 0.16; // assumed: blackening per minute at the best place
/** Speed of blackening, 1 at the best place. The fall towards the colours is an assumed bell curve. */
export const speed = (x) => (x >= NONE ? 0 : x >= BEST ? 1 - ((x - BEST) / (NONE - BEST)) ** 2 : Math.exp(-(((x - BEST) / 0.6) ** 2) / 2));
/** Blackness from 0 to 1 after some minutes: quick at first, then no further. */
export const black = (x, minutes, grain = 1) => 1 - Math.exp(-SPEED * grain * speed(x) * minutes);
export const slices = () => Array.from({ length: Math.round((TO - FROM) / STEP) }, (_, i) => FROM + (i + 0.5) * STEP);
/** A new paper: uneven coating slice by slice, and an error in marking the end of the violet, which the eye finds only roughly. */
export function paper(r) { return { off: 0.06 * r.normal(), grain: slices().map(() => Math.max(0.5, 1 + 0.05 * r.normal())) }; }
export const shade = (p, minutes) => slices().map((x, i) => black(x + p.off, minutes, p.grain[i]));
/** Mean place and its error; one mark is trusted to 0.15 inch. */
export function mean(v) { const n = v.length, m = v.reduce((a, b) => a + b, 0) / n, s = n > 1 ? Math.sqrt(v.reduce((q, x) => q + (x - m) ** 2, 0) / (n - 1)) : 0; return { m, err: Math.max(s, 0.15) / Math.sqrt(n) }; }
