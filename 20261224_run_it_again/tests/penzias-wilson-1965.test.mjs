import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/penzias-wilson-1965.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('0.1 dB of attenuator adds about 6.6 K, 0.04 dB gives about 7.5 K (Wilson)', () => { near(P.load(0.1) - P.load(0), 6.6, 0.15); near(P.load(0.04, 0.7), 7.5, 0.15); });
test('printed settings: 6.70 K at the zenith needs 2.10 K of added noise', () => near(P.load(P.balance(6.7)) - P.load(0), 2.1, 1e-9));
test('air grows as 1/sin within 3 percent down to 20 degrees, and rises towards the horizon', () => { near(P.air(90), 2.3, 1e-9); near(P.air(20) / (2.3 * P.path(20)), 1, 0.03); assert.ok(P.antenna(20) > P.antenna(45)); });
test('all elevations offered can be balanced within 0.11 dB', () => assert.ok(P.balance(P.antenna(20), 0) < 0.11));
test('careful balances with one-step slips give the printed remainder within the stated error', () => {
  const slip = [0.001, -0.001, 0.001, 0, -0.001];
  const f = P.line([90, 60, 40, 30, 20].map((e, i) => [P.path(e), P.load(Math.round(P.balance(P.antenna(e)) * 1000) / 1000 + slip[i])])), r = P.rest(f);
  near(f.b, 2.3, 0.12); near(f.at, 6.7, 0.12); near(r.value, 3.5, 0.2); assert.ok(r.err > 0.7 && r.err < 1.1);
});
test('no line from a single elevation', () => assert.equal(P.line([[1, 6.7], [1, 6.8]]), null));
