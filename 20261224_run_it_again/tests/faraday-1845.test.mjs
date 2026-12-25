import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/faraday-1845.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('ratios of his table come out of the turning', () => { const w = P.turn('water', 1, 1); near(P.turn('heavy', 1, 1) / w, 6, 1e-9); near(P.turn('flint', 1, 1) / w, 2.8, 1e-9); near(P.turn('salt', 1, 1) / w, 2.2, 1e-9); });
test('water, 0.3 T and 2 1/2 inches: 14.3 degrees', () => near(P.turn('water', 1.25, 3), 14.3, 0.05));
test('reversal changes the sign, two pieces turn twice as far, nothing in air or without current', () => { near(P.turn('heavy', 1, -1), -P.turn('heavy', 1, 1), 0); near(P.turn('flint', 2, 1), 2 * P.turn('flint', 1, 1), 1e-12); near(P.turn('air', 2, 1), 0, 0); near(P.turn('heavy', 2, 0), 0, 0); });
test('darkest setting is a true minimum of the light', () => { for (const k of ['heavy', 'water']) for (const p of [1, 2]) for (const w of [1, -1]) { const a = P.dark(k, p, w), b = P.bright(k, p, w, a); assert.ok(b < P.bright(k, p, w, a + 1) && b < P.bright(k, p, w, a - 1)); } });
test('white light: heavy glass leaves a trace of light at the darkest setting', () => assert.ok(P.bright('heavy', 1, 1, P.dark('heavy', 1, 1)) > 3 * P.FLOOR));
test('notes without a zero or water give no ratio', () => { assert.equal(P.solve([]), null); assert.equal(P.against(P.solve([{ kind: 'heavy', pieces: 1, way: 1, dial: 20 }])), null); });
test('whole run, settings off by up to a degree', () => {
  const e = [0.6, -0.8, 0.5, -0.4, 0.7, -0.6], z = 3.2, q = [['heavy', 1, 1], ['heavy', 1, -1], ['water', 2, 1], ['water', 2, -1], ['water', 2, 1], ['water', 2, -1]].map(([kind, pieces, way], i) => ({ kind, pieces, way, dial: Math.round(2 * (z + P.dark(kind, pieces, way) + e[i])) / 2 }));
  const r = P.against(P.solve(q)); near(r.v, 6, 0.9); near(r.v, 6, 3 * r.err); near(P.solve(q).zero, z, 0.6);
});
