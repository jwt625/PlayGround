import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/young-1804.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const range = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1)), I = P.INCH;
const card = P.CARD;
const wire = { width: P.WIRE.width, from: P.WIRE.from, on: P.WIRE.wall };
test('Fresnel integrals at 1 and at large argument', () => { const [c, s] = P.fresnel(1); near(c, 0.779893, 1e-5); near(s, 0.438259, 1e-5); near(P.fresnel(11.999)[0], P.fresnel(12.001)[0], 3e-3); });
test('no object leaves the light as it was; the geometric edge gets a quarter', () => { near(P.intensity(0.3, 550, { width: 0, from: 2000, on: 1000 }), 1, 1e-9); near(P.intensity(50, 550, { width: 100, from: 2000, on: 1000 }), 0.25, 0.005); });
test('spacing inside the shadow of the card, by hand', () => near((550e-6 * 2000) / P.CARD.width, 1.299, 0.001));
test('dark lines of an edge', () => { const w = 4000, g = { width: w, from: 1000, on: 1000 }, k = Math.sqrt(2 * 2000 / (550e-6 * 1e6)), v = range(1, 3.7, 2701), d = P.darkLines(v, v.map((q) => P.intensity(w / 2 + q / k, 550, g))); P.EDGE.forEach((e) => near(Math.min(...d.map((q) => Math.abs(q - e))), 0, 0.01)); });
test('Young\'s rule on his Experiment 4 gives his intervals', () => { [[1.165, 1.958e-5], [1.399, 4.135e-5], [1.586, 6.451e-5]].forEach(([X, r]) => near(P.pathGap(X * I, wire) / I, r, 0.02e-5)); });
test('the wave theory brings his three pairs of lines together', () => { [[1.165, 567], [1.399, 560], [1.586, 570]].forEach(([X, r], i) => near(P.fromOutside(X * I, i + 1, wire), r, 2)); });
test('middle of the shadow is bright, and one side closed removes the inner lines', () => {
  const g = { width: P.CARD.width, from: P.CARD.from, on: 700 }, xs = range(-0.45, 0.45, 181), inner = (q) => P.darkLines(xs, P.profile(xs, q)).length;
  const p = P.profile(xs, g); assert.ok(p[90] > p[80] && p[90] > p[100]); assert.ok(inner(g) >= 2); assert.equal(inner({ ...g, cut: -g.width / 2 }), 0);
});
test('one wavelength in, the same wavelength out', () => { for (const on of [200, 500, 1000]) near(P.fromInside(2 * P.insideLine(589, 1, { ...card, on }), 1, { ...card, on }), 589, 0.5); });
test('simple rule is right for a wide object close to the wall, and reads low for the card', () => {
  const wide = { width: 4, from: 2000, on: 500 }; near(P.simpleInside(2 * P.insideLine(550, 1, wide), 1, wide), 550, 6);
  const g = { ...card, on: 700 }; assert.ok(P.simpleInside(2 * P.insideLine(550, 1, g), 1, g) < 520);
});
test('a careful visitor finds the middle of the spectrum from the inner lines', () => {
  const got = [[200, 2], [300, 2], [400, 1], [700, 1], [1200, 1]].map(([on, n]) => { const xs = range(0, 1.2, 1201), g = { ...card, on }, d = P.darkLines(xs, P.profile(xs, g)); return P.fromInside(2 * d[n - 1], n, g); });
  for (const v of got) near(v, 560, 25);
});
test('and from the outer lines of the wire', () => {
  const xs = range(9, 24, 1201), d = P.darkLines(xs, P.profile(xs, wire)); const got = [1, 2].map((n) => { const s = P.EDGE[n - 1] / Math.sqrt(2 * (wire.from + wire.on) / (565e-6 * wire.from * wire.on)) * (wire.from + wire.on) / wire.from + 0.5 * wire.width * (wire.from + wire.on) / wire.from; const x = d.reduce((a, b) => (Math.abs(b - s) < Math.abs(a - s) ? b : a)); return P.fromOutside(2 * x, n, wire); });
  for (const v of got) near(v, 565, 20);
});
