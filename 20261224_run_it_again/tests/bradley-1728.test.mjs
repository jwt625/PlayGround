import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/bradley-1728.physics.js';
import { readFileSync } from 'node:fs';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('20.2 arcsec: light 10 211 times as fast as the Earth, 491.9 s from the Sun', () => { const r = P.result(20.2 * P.SIN_LAT); near(r.ratio, 10211.1, 0.2); near(r.time, 491.9, 0.1); near(P.result(20.25 * P.SIN_LAT).time, 493.1, 0.1); });
test('modern constant gives 499 s, circular orbit', () => near(P.result(P.KAPPA * P.SIN_LAT).time, 499.0, 0.2));
test('sine of the latitude: 39 / 40.4', () => near(P.SIN_LAT, 0.9656, 1e-4));
test('printed Wansted numbers agree within 1.7 arcsec with a half range of 19.5', () => {
  const day = (m, d, y) => (Date.UTC(y, m - 1, d) - Date.UTC(1727, 8, 7)) / 864e5;
  for (const [m, d, y, s] of [[10, 20, 1727, 4.5], [11, 17, 1727, 11.5], [12, 6, 1727, 17.5], [1, 24, 1728, 34], [2, 10, 1728, 38], [3, 7, 1728, 39], [3, 24, 1728, 37], [4, 6, 1728, 36], [5, 6, 1728, 28.5], [6, 5, 1728, 18.5], [7, 3, 1728, 11.5], [8, 2, 1728, 4], [9, 6, 1728, 0]]) near(19.5 * (1 - P.shape(day(m, d, y))), s, 1.7);
});
test('parallax would be a quarter of a year away', () => { near(P.shape(P.YEAR / 4, 'parallax'), -1, 1e-9); near(P.shape(P.YEAR / 4), 0, 1e-9); });
test('end to end: ten nights with 0.8 arcsec scatter, curve set for the least misfit', () => {
  let s = 5; const u = () => (s = (s * 16807) % 2147483647) / 2147483647, n = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
  let hit = 0, sum = 0; const N = 200;
  for (let k = 0; k < N; k++) {
    const r = Array.from({ length: 10 }, (_, i) => [i * 38, 5 + P.shift(i * 38) + 0.95 * n()]); let best = 9, h = 0;
    for (let q = 15; q < 25; q += 0.1) { const m = P.compare(r, q, 'motion').rms; if (m < best) { best = m; h = q; } }
    const e = P.halfError(r, best) / h * P.result(h).time, t = P.result(h).time; sum += t; if (Math.abs(t - 499) < 2 * e) hit++;
    assert.ok(P.compare(r, h, 'parallax').rms > 10);
  }
  near(sum / N, 499, 2); assert.ok(hit / N > 0.85, String(hit / N));
});
