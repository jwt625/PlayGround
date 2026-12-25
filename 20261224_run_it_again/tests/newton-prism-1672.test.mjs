import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/newton-prism-1672.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`), d = P.DEG;
test('index from his angles, and his angle of incidence', () => { near(P.indexFromLeast((44 + 56 / 60) * d), 1.5453, 1e-4); near(P.evenIncidence(1.5453) / d, 54 + 4 / 60, 0.01); });
test('the glass meets his extremes and his middle', () => { near(P.index(680), 1.54, 1e-9); near(P.index(410), 1.56, 1e-9); near(P.index(555), 1.5453, 0.001); });
test('bending is least at equal angles', () => { const n = 1.55, i = P.evenIncidence(n); near(P.bend(i, n), P.leastBend(n), 1e-12); assert.ok(P.bend(i + 0.05, n) > P.leastBend(n) && P.bend(i - 0.05, n) > P.leastBend(n)); });
test('at equal angles the Sun keeps its size', () => { const i = P.evenIncidence(1.55), f = (s) => P.bend(i + s, 1.55) + s; near((f(P.SUN / 2) - f(-P.SUN / 2)) / P.ARCMIN, 31, 0.05); });
test('off equal angles the image of the Sun narrows as the refraction at both faces demands', () => {
  for (const turn of [4 * d, 10 * d]) { const n = P.index(550), i = P.REST + turn, r = Math.asin(Math.sin(i) / n), q = P.APEX - r, o = Math.asin(n * Math.sin(q)); near(P.squeeze(550, turn), (Math.cos(i) * Math.cos(q)) / (Math.cos(r) * Math.cos(o)), 1e-4); }
});
test('spread for an index step of 0.0225 is 138 minutes', () => near((P.leastBend(1.55655) - P.leastBend(1.53405)) / P.ARCMIN, 138, 1.5));
test('index comes back from the bending', () => near(P.indexFrom(P.bend(P.REST, 1.5512), P.REST), 1.5512, 1e-9));
test('one colour alone lands in one place, whichever turn sent it', () => { near(P.landing(600, 0), P.TO_WALL * Math.tan(P.bend(P.REST, P.index(600)) - P.FIXED), 1e-9); });
const turns = Array.from({ length: 141 }, (_, i) => (i / 10) * d), seen = turns.map((t) => ({ t, ...P.patch(P.selected(t)) })).filter((q) => q.light > 0.002);
test('turning the first prism takes the patch from the most bent to the least bent colour', () => { for (let i = 25; i < seen.length; i++) assert.ok(seen[i].middle <= seen[i - 1].middle + 1e-6); });
test('a selected colour stays short, sunlight is drawn out again', () => { const all = P.patch(P.selected(null)).length, mid = P.patch(P.selected(8 * d)).length; assert.ok(mid < 0.6 * all, `${mid} ${all}`); });
test('a careful visitor who marks the first and last patch finds most of the step in index (the Sun\'s width keeps the ends out of reach)', () => {
  const y = seen.map((q) => q.middle), n = (v) => P.indexFrom(P.bendAt(v), P.REST), got = n(Math.max(...y) + 1) - n(Math.min(...y) + 1);
  near(got, 0.017, 0.003);
});
