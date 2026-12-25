import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/sagnac-1913.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('two turns per second round 860 cm^2: offset 0.0661 fringes, delay 4.81e-17 s', () => { near(P.offset(2, 0.086), 0.0661, 1e-4); near(P.delay(2, 0.086), 4.81e-17, 1e-19); });
test('published run at 2.35 turns: 0.0783 against the printed 0.079', () => near(P.offset(2.35), 0.0783, 1e-4));
test('no turning, no shift; the other way round, the other sign', () => { near(P.offset(0), 0, 0); near(P.offset(-1), -P.offset(1), 0); });
test('slope gives back the speed of light', () => near(P.lightSpeed(P.slope([[1, P.offset(1)], [2, P.offset(2)]]).k), P.C / 1000, 1e-6));
test('readings with an error of 0.004 fringes give the slope within 5 percent', () => {
  const e = [0.004, -0.004, 0.003, -0.003, 0.004, -0.002], r = [1, 1.5, 2, 2.35, 2.35, 2].map((n, i) => [n, P.offset(n) + e[i]]); near(P.slope(r).k / P.offset(1), 1, 0.05);
});
