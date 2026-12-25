import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/hertz-1888.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const rng = (a) => { const r = () => { a = (a * 1664525 + 1013904223) >>> 0; return a / 2 ** 32; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307 * r()); return r; };
const L = P.WAVELENGTH;
test('period of the sender: 35.7 MHz, 8.39 m', () => { near(P.FREQUENCY / 1e6, 35.71, 0.01); near(L, 8.394, 0.001); });
test('9.6 m is 31.2 MHz, 0.66 m is 454 MHz', () => { near(P.C / 9.6 / 1e6, 31.2, 0.05); near(P.C / 0.66 / 1e6, 454, 0.5); });
test('both sides spark alike at every quarter wave and nowhere between', () => {
  for (let q = 1; q <= 4; q++) near(P.spark(q * L / 4, 1), P.spark(q * L / 4, -1), 1e-9);
  for (let q = 0; q < 4; q++) { const x = (q + 0.5) * L / 4, d = P.spark(x, 1) - P.spark(x, -1); assert.ok(q % 2 ? d < -3 : d > 3); }
});
test('the electric field vanishes at the wall at all times and nearly so half a wave out', () => { for (const p of [0, 1, 2]) near(P.field(0, p), 0, 1e-12); let m = 0; for (let p = 0; p < 6.3; p += 0.1) m = Math.max(m, Math.abs(P.field(L / 2, p))); near(m, 1 - Math.exp(-L / P.FADE), 0.01); });
test("Hertz's two equal places, 1.72 and 4.12 m, give 9.6 m", () => near(P.fromMarks([4.12, 1.72]).wavelength, 9.6, 1e-9));
test('a careful visitor gets the wavelength within the stated error', () => {
  const r = rng(4), out = [];
  for (let t = 0; t < 200; t++) {
    const xs = [], d = []; for (let x = 0.5; x <= 8.8; x += 0.5) { xs.push(x); d.push(P.setting(x, 1, r) - P.setting(x, -1, r)); }
    const marks = []; for (let i = 1; i < xs.length; i++) if (d[i] * d[i - 1] < 0) { const m = xs[i - 1] + 0.5 * d[i - 1] / (d[i - 1] - d[i]); if (!marks.length || m - marks.at(-1) > 0.8) marks.push(m); }
    out.push(P.fromMarks(marks));
  }
  near(out.reduce((a, q) => a + q.wavelength, 0) / 200, L, 0.1);
  assert.ok(out.filter((q) => Math.abs(q.wavelength - L) < 2 * q.err).length > 180);
});
