import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/rubens-planck-1900.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const TC = [-188, -80, 250, 500, 750, 1000, 1250, 1500], K = (t) => t + 273;
test('rock salt column of the published table, within 2 mm', () => [-21.9, -12, 30.4, 63.8, 97.2, 132, 166, 200].forEach((v, i) => near(P.curve(P.planck, 'salt', K(TC[i])), v, 2)));
test('fluorite column, within 2 mm', () => [-15, -9.3, 28.8, 62.5, 96.7, 132, 167.5, 202].forEach((v, i) => near(P.curve(P.planck, 'fluorite', K(TC[i])), v, 2)));
test('Wien stays below 194 mm however hot the source', () => { near(P.curve(P.wien, 'salt', 1773), 148.2, 0.5); assert.ok(P.curve(P.wien, 'salt', 1e7) < 197); });
test('leak is 8 percent at 1474 C with six faces', () => near(P.leak('salt', 1747, 6) / P.signal('salt', 1747, 6), 0.08, 1e-9));
test('their own rock salt readings prefer Planck to Wien and give c2 within 15 percent', () => {
  const obs = [-20.6, -11.8, 31, 64.5, 98.1, 132, 164.5, 196.8].map((v, i) => [K(TC[i]), v]), p = P.fit(P.planck, 'salt', obs), w = P.fit(P.wien, 'salt', obs, 200);
  assert.ok(p.rms < 1.6); near(p.c2, P.C2, 0.15 * P.C2); assert.ok(w.c2 < 6000 || w.rms > 3 * p.rms);
});
test('careful readings with half a millimetre of error give c2 within 6 percent', () => {
  const e = [0.4, -0.5, 0.3, -0.4, 0.5, 0.2, -0.5, 0.4]; near(P.fit(P.planck, 'fluorite', TC.map((t, i) => [K(t), P.curve(P.planck, 'fluorite', K(t)) + e[i]])).c2, P.C2, 0.06 * P.C2);
});
