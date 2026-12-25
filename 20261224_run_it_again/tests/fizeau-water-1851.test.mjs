import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/fizeau-water-1851.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('shifts at 7.059 m/s: partly carried 0.2096, fully carried 0.476 fringes', () => { near(P.shift(7.059, P.share(false)), 0.2096, 1e-4); near(P.shift(7.059, 1), 0.476, 1e-3); });
test('transit times with relativistic addition agree with the first-order formula', () => near(P.exactShift(7.059), P.shift(7.059, P.share(false)), 1e-7));
test('water at rest gives c / n, and nothing exceeds c', () => { near(P.speedIn(0), P.C / P.N, 1e-6); near(P.speedIn(P.C), P.C, 1e-3); });
test('share without dispersion is 0.440', () => near(P.share(false), 0.4404, 1e-4));
test('mean of the published 19 readings', () => {
  const v = [0.200, 0.220, 0.240, 0.167, 0.171, 0.225, 0.247, 0.225, 0.214, 0.230, 0.224, 0.247, 0.224, 0.307, 0.307, 0.256, 0.240, 0.240, 0.189];
  near(v.reduce((a, b) => a + b) / 19, 0.23016, 1e-5);
});
test('a careful visitor recovers the share, once the speed on the axis is allowed for', () => {
  const axis = 1.15, r = [];
  [[7, 0.01], [-7, -0.012], [5.5, -0.008], [-5.5, 0.011], [3.7, 0.006], [-3.7, -0.009]].forEach(([u, e]) => r.push([u, 0.3 + P.shift(u * axis, P.share()) + e]));
  near(P.shareFrom(r, axis).share, P.share(), 0.02); assert.ok(P.shareFrom(r).share > 0.49);
});
