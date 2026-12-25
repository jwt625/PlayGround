import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/hubble-1929.physics.js';
import { readFileSync } from 'node:fs';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const all = P.TABLE.map((t) => [t.r, t.v]);
test('24 nebulae, 14 with a star magnitude, sums as in the printed table', () => { assert.equal(P.TABLE.length, 24); assert.equal(P.TABLE.filter((t) => t.ms).length, 14); near(all.reduce((a, q) => a + q[1], 0), 8955, 0); near(all.reduce((a, q) => a + q[0], 0), 21.873, 1e-9); });
test('receding is to the red; 1000 km/s moves K by 13.12 angstrom', () => { near(P.shift(1000), 13.12, 0.01); near(P.velocity(P.shift(-220)), -220, 1e-9); assert.ok(P.shift(500, P.H) > P.shift(500)); });
test('the star rule gives back his distances to his rounding', () => { for (const t of P.TABLE) if (t.ms) near(P.distance(t.ms) / t.r, 1, 0.08); near(P.distance(3.7), 1e-3, 1e-9); });
test('fit: exact line, both kinds', () => { const p = [[1, 480], [2, 880], [3, 1280]]; near(P.fit(p, true).k, 400, 1e-9); near(P.fit(p, true).v0, 80, 1e-9); near(P.fit([[1, 70], [2, 140]]).k, 70, 1e-9); });
test('his 24 pairs without solar motion', () => { near(P.fit(all).k, 424, 1); near(P.fit(all, true).k, 454, 1); });
test('a visitor with 60 km/s and 0.15 magnitude of error stays near the slope of the same nebulae', () => {
  let n = 0; for (let s = 0; s < 200; s++) { const e = (i) => Math.sin(12.9898 * (i + 31 * s) + 1) * 1.41; const p = P.TABLE.filter((t) => t.ms).map((t, i) => [P.distance(t.ms + 0.15 * e(i)), t.v + 60 * e(i + 77)]), f = P.fit(p); if (Math.abs(f.k - 459) < f.err) n++; } assert.ok(n > 180, `${n}`);
});
test('the page does not print the outcome before the measurement', () => { const m = JSON.parse(readFileSync(new URL('../web/x/hubble-1929.json', import.meta.url))); assert.ok(!/\b(500|465|513|70)\b/.test([m.title, m.question, ...m.steps].join(' '))); });
