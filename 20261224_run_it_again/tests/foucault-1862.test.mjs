import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/foucault-1862.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('shift with the modern speed: 0.696 mm', () => near(P.shift(400, 1.0254, P.PATH, P.C) * 1e3, 0.696, 5e-4));
test('formula with seven lines gives 298 061 km/s', () => near(P.speed(400, 1.0254, 7e-4) / 1e3, 298061, 30));
test('the trip takes 135 ns and the mirror turns 70 arcsec', () => { near(2 * P.PATH / P.C * 1e9, 135, 0.1); near(P.turned(400) * 180 / Math.PI * 3600, 70, 0.1); });
test('shift and speed are inverse', () => near(P.speed(400, 1.1, P.shift(400, 1.1)), P.AIR, 1e-3));
test('no turning, no shift', () => assert.equal(P.shift(0, 1), 0));
test('teeth stand still at 400 turns/s, and also at 200', () => { near(P.drift(400), 0, 1e-9); near(P.drift(200), 0, 1e-9); near(P.drift(401), -1, 1e-9); near(P.drift(399.5), 0.5, 1e-9); });
test('parallax of the Sun: 8.86 arcsec from 298 000 km/s, 8.57 from 308 000', () => { near(P.parallax(2.98e8), 8.865, 2e-3); near(P.parallax(3.08e8), 8.578, 2e-3); });
test('end to end: wire and line each set to 1.5 micrometres, six rounds', () => {
  let s = 3; const u = () => (s = (s * 16807) % 2147483647) / 2147483647, n = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
  let hit = 0; const N = 300;
  for (let k = 0; k < N; k++) {
    const v = Array.from({ length: 6 }, () => { const turns = 400 + 0.04 * n(), e = 2.1e-6 * n(), r = (7e-4 + e) / P.shift(turns, 1); return P.speed(400, r, 7e-4); });
    const m = v.reduce((a, b) => a + b) / 6, sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / 5 / 6); if (Math.abs(m - P.AIR) < 2.6 * sd) hit++; near(m, P.AIR, 1.7e6);
  }
  assert.ok(hit / N > 0.9, String(hit / N));
});
