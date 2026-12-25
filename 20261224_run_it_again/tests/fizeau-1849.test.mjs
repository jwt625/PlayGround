import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/fizeau-1849.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('all light returns at rest, none half a period later', () => { near(P.returned(0), 1, 1e-12); near(P.returned(0.5), 0, 1e-12); near(P.returned(1), 1, 1e-12); });
test('first darkness by hand: c / (4 N d)', () => near(P.darkSpeed(1, P.C), 299792458 / (4 * 720 * 8633), 1e-9));
test('second brightness is at twice the first dark speed', () => near(P.returned(P.lag(2 * P.darkSpeed(1))), 1, 1e-9));
test('blurred edges never reach full darkness, and the minimum stays put', () => {
  assert.ok(P.returned(0.5, 0.05) > 0);
  for (const s of [0.45, 0.48, 0.52, 0.55]) assert.ok(P.returned(s, 0.05) > P.returned(0.5, 0.05));
});
test('a visitor who balances equal dimness on both sides gets c in air', () => {
  const same = 0.1; let lo = 0, hi = 0;
  for (let f = 5; f < 20; f += 0.001) { if (!lo && P.returned(P.lag(f), 0.05) < same) lo = f; if (lo && !hi && f > 12.1 && P.returned(P.lag(f), 0.05) > same) hi = f; }
  near(P.speedFrom((lo + hi) / 2, 1) / 1000, P.C / P.N_AIR / 1000, 100);
});
