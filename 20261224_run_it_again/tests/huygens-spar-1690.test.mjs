import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/huygens-spar-1690.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const { axis, edge } = P.rhomb();
test('indices at 589.3 nm', () => { near(P.nOrd(589.3), 1.6584, 3e-4); near(P.nExt(589.3), 1.4864, 3e-4); });
test('the face angle gives the two angles Huygens printed: axis 45 deg 20 min, edge 70 deg 57 min', () => { near(Math.acos(axis[0]) / P.DEG, 45 + 20 / 60, 0.03); near(Math.acos(-edge[0]) / P.DEG, 70 + 57 / 60, 0.03); });
test('ray direction agrees with the closed formula, and with the semi-axes of Huygens', () => {
  const th = Math.PI / 2 - Math.acos(axis[0]), f = (o, e) => (Math.atan((o / e) ** 2 * Math.tan(th)) - th) / P.DEG;
  near(P.bend(589.3), f(P.nOrd(589.3), P.nExt(589.3)), 1e-9); near(f(105032, 93410), 6 + 40 / 60, 0.03);
});
test('the ray leans away from the axis, so the second image lies further from the corner C (article 43)', () => { assert.ok(axis[0] > 0); assert.ok(P.slope() > 0); });
test('no double refraction when the indices are equal, or along the axis', () => { near(P.rayOf([0, 0, 1], axis, 1.6, 1.6)[0], 0, 1e-12); P.rayOf(axis, axis, 1.66, 1.49).forEach((v, i) => near(v, axis[i], 1e-12)); });
test('one image stays, the other circles', () => { for (const a of [0, 70, 200]) { const [o, e] = P.images(30, a); assert.deepEqual(o.slice(0, 2), [0, 0]); near(Math.hypot(e[0], e[1]), 30 * P.slope(), 1e-12); near(Math.atan2(e[1], e[0]), Math.atan2(Math.sin(a * P.DEG), Math.cos(a * P.DEG)), 1e-9); } });
test('two crystals: light is conserved; two images when parallel or crossed, four between', () => { for (const [a, n] of [[0, 2], [90, 2], [45, 4], [180, 2]]) { const im = P.images(20, 0, 20, a); near(im.reduce((s, i) => s + i[2], 0), 1, 1e-12); assert.equal(im.filter((i) => i[2] > 1e-9).length, n); } });
test('compass readings with their errors give the angle', () => { const e = [0.06, -0.08, 0.05, -0.04], r = P.PIECES.map((t, i) => [t + e[3 - i], t * P.slope() + e[i]]), f = P.fit(r); near(f.angle, P.bend(589.3), 0.25); assert.ok(f.err > 0.03 && f.err < 0.3); });
