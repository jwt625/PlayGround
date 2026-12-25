import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/raman-1928.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('benzene lines beside 4358 and 4047', () => { near(P.moved(4358.33, 992), 4555.3, 0.1); near(P.moved(4358.33, -992), 4177.7, 0.1); near(P.moved(4046.56, 992), 4215.8, 0.1); near(P.moved(4358.33, 3062), 5029.7, 0.1); near(P.moved(4358.33, 606), 4476.6, 0.1); });
test('carbon tetrachloride beside 4358', () => { near(P.moved(4358.33, 217), 4400.0, 0.1); near(P.moved(4358.33, 313.5), 4418.7, 0.1); near(P.moved(4358.33, 458.7), 4447.3, 0.1); });
test('violet against red at 293 K', () => { near(P.violetRatio(4358.33, 217), 0.372, 0.002); near(P.violetRatio(4358.33, 313.5), 0.239, 0.002); near(P.violetRatio(4358.33, 458.7), 0.123, 0.001); near(P.violetRatio(4358.33, 992), 0.011, 0.0005); });
test('shift and move are inverse', () => near(P.shiftOf(4358.33, P.moved(4358.33, 777)), 777, 1e-6));
test('all new light together is a few hundredths of the ordinary', () => { for (const l of ['benzene', 'tetra']) { const s = P.lines(l), k = s.slice(3).reduce((a, q) => a + q[1], 0) / 2.15; assert.ok(k > 0.01 && k < 0.05, String(k)); } });
test('a setting on the darkest place beside each exciting line gives the same shift', () => {
  const set = P.lines('benzene'), peak = (a, b) => { let m = [0, 0]; for (let x = a; x < b; x += 0.5) { const v = P.light(x, set); if (v > m[0]) m = [v, x]; } return m[1]; };
  const rows = [{ from: 4358.33, shift: P.shiftOf(4358.33, peak(4500, 4580)) }, { from: 4046.56, shift: P.shiftOf(4046.56, peak(4160, 4235)) }], r = P.agreement(rows);
  near(r.value, 992, 3); assert.ok(Math.abs(r.value - 992) < 2 * r.err);
  assert.equal(P.agreement([rows[0], { from: 4358.33, shift: 992 }]), null);
});
