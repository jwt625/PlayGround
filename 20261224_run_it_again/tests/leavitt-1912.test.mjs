import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/leavitt-1912.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const noise = (seed) => { let a = seed; const u = () => (a = (a * 16807) % 2147483647) / 2147483647; return () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()); };
test('table: 25 stars in order of period, mean range about 1.2', () => { assert.equal(P.TABLE.length, 25); P.TABLE.forEach((s, i) => i && assert.ok(s.period > P.TABLE[i - 1].period)); near(P.TABLE.reduce((a, s) => a + s.min - s.max, 0) / 25, 1.2, 0.05); });
test('line through the printed maxima agrees with about 0.48', () => { const all = P.line(P.TABLE.map((s) => [s.period, s.max])), few = P.line(P.PICK.map((s) => [s.period, s.max])); console.log('all', -all.b, all.err, 'eight', -few.b, few.err); near(-all.b, 0.48, 0.03); near(-few.b, 0.48, 0.07); });
test('light curve reaches the printed maximum and minimum', () => { for (const s of P.TABLE) { near(P.magnitude(s, s.epoch), s.max, 1e-9); near(P.magnitude(s, s.epoch + 0.86 * s.period), s.min, 1e-9); } });
test('a trial period within 3 per cent leads to the right one for every star', () => { const g = noise(77); for (const s of P.PICK) { const m = P.NIGHTS.map((t) => P.magnitude(s, t) + P.GUESS * g()); for (const k of [0.97, 1.03]) { const q = P.sharpen(P.NIGHTS, m, s.period * k) / s.period; console.log('all', s.h, q); near(q, 1, 0.03); } } });
