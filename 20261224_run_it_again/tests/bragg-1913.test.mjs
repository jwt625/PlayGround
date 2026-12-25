import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/bragg-1913.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('5.9 degrees on rock salt: 0.5777 angstrom', () => near(P.wavelength(5.9, 1, 2.81), 0.5777, 1e-4));
test('orders of 0.576 at 5.88, 11.83 and 17.91 degrees', () => [5.88, 11.83, 17.91].forEach((a, i) => near(P.angle(i + 1, 0.576, 2.81), a, 0.01)));
test('spacing from density: 2.807 angstrom', () => near(P.spacing(2.17), 2.807, 1e-3));
test('modern palladium lines: strong pair near 0.587, weak one near 0.521', () => { near(P.MEAN, 0.5869, 1e-4); near(P.LINES[2].L, 0.5205, 1e-4); });
test('corner face: second order stronger than the first', () => { const top = (n) => P.rate(P.angle(n, P.MEAN, P.D_TRUE * P.FACES.corner), 'corner'); assert.ok(top(2) > 1.5 * top(1) && P.strength(2, 'corner') > 4 * P.strength(1, 'corner')); });
test('no order beyond the largest possible angle', () => assert.ok(Number.isNaN(P.angle(10, 0.6, 2.81))));
test('the leaf moves 10 to 20 divisions a second at the first order', () => { const r = P.rate(P.angle(1, P.MEAN, P.D_TRUE)); assert.ok(r > 10 && r < 20, r); });
test('peaks read to 0.04 degrees on both sides of a circle set 0.08 degrees wrong', () => {
  const e = [0.03, -0.04, 0.02, -0.02, 0.04, -0.01]; let k = 0; const r = [];
  for (const n of [1, 2, 3]) for (const [side, s] of [['left', 1], ['right', -1]]) r.push({ n, side, face: 'cube', deg: P.angle(n, P.MEAN, P.D_TRUE) + s * 0.08 + e[k++] });
  const m = P.mean(r); assert.equal(m.orders, 3); near(m.L, 0.576, 0.012); near(m.L, P.MEAN, 0.005);
});
