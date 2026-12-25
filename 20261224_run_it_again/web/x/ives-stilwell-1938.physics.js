// Fast hydrogen atoms seen from in front and, in a mirror, from behind. Wavelengths in angstrom.
export const LAMBDA = 4861, THETA = 7 * Math.PI / 180, ATOM = 938.8e6; // hydrogen blue-green line; line of sight to beam; rest energy of a hydrogen atom, eV
// Speed over c of an atom from an ion of 2 or 3 hydrogen atoms accelerated through a voltage
export const beta = (volts, atoms) => Math.sqrt(2 * volts / (atoms * ATOM));
export const gamma = (b) => 1 / Math.sqrt(1 - b * b);
// The two shifted lines. slow = 0 leaves out the slowing of the moving clock.
export function lines(b, slow = 1, d = 0) { const k = LAMBDA * (slow ? gamma(b) : 1); return { front: k * (1 - b * Math.cos(THETA)), back: k * (1 + b * Math.cos(THETA + d)) }; }
export const half = (front, back) => (back - front) / 2;
export const drift = (front, rest, back) => (back + front) / 2 - rest;
// What relativity expects for the drift from the measured half distance (seen at 7 degrees)
export const expected = (h, cos = Math.cos(THETA)) => (h / cos) ** 2 / (2 * LAMBDA);
// Share of the expected slowing found in a set of [half distance, drift]: line through zero
export function share(points, cos = Math.cos(THETA)) {
  const p = points.map(([h, d]) => [expected(h, cos), d]), xx = p.reduce((s, q) => s + q[0] ** 2, 0), k = p.reduce((s, q) => s + q[0] * q[1], 0) / xx;
  return { k, err: p.length > 1 ? Math.sqrt(p.reduce((s, q) => s + (q[1] - k * q[0]) ** 2, 0) / (p.length - 1) / xx) : NaN };
}
// Published plates of 1938: volts, atoms in the ion, half distance along the beam, drift
export const PLATES = [[6788, 3, 10.35, 0.011], [7780, 2, 14.02, 0.0185], [9187, 2, 15.40, 0.0225], [10574, 2, 16.49, 0.027], [11566, 3, 14.07, 0.0205], [13560, 2, 18.67, 0.0345], [13560, 3, 15.14, 0.0215], [18350, 2, 21.37, 0.047]];
