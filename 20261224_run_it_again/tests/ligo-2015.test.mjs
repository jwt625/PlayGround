import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as P from '../web/x/ligo-2015.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const read = (n) => { const b = readFileSync(new URL(`../web/x/ligo-2015-data/${n}.bin`, import.meta.url)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
test('transform and back returns the record', () => {
  const r = P.spectrum(Float32Array.from({ length: 4096 }, (_, i) => Math.sin(i * 0.3))), b = P.filter(r, 0, 1e9, false);
  near(b[2048], Math.sin(2048 * 0.3), 1e-6);
});
test('rate of change at 35 Hz for 30 solar masses is 77 Hz/s', () => {
  const m = 30 * P.GM_C3, tau = 5 / 256 * (Math.PI * 35) ** (-8 / 3) * m ** (-5 / 3);
  near(P.chirp(tau, 30), 35, 1e-6); near((P.chirp(tau - 1e-5, 30) - P.chirp(tau + 1e-5, 30)) / 2e-5, 77, 0.1); near(tau, 0.170, 0.001);
});
test('exact chirp gives back its mass', () => {
  const tf = [0.12, 0.1, 0.08, 0.05, 0.03].map((t) => [1 - t, P.chirp(t, 30)]), r = P.chirpMass(tf); near(r.mass, 30, 1e-6); near(r.merger, 1, 1e-6);
});
test('the recording: opposite sign, 6 to 8 ms delay, and a mass near the published hand estimate', () => {
  const h = P.filter(P.spectrum(read('H1')), 35, 250, true), l = P.filter(P.spectrum(read('L1')), 35, 250, true);
  let best = [0, 0]; for (let s = -0.012; s <= 0.012; s += 1e-4) { const m = P.match(h, l, s, 8.32, 8.45); if (Math.abs(m) > Math.abs(best[0])) best = [m, s]; }
  assert.ok(best[0] < -0.5); near(best[1], 0.007, 0.001);
  const p = best[1] * P.RATE, sum = h.map((v, i) => (i < 40 ? 0 : (v - l[Math.round(i - p)]) / 2));
  const r = P.chirpMass(P.frequencies(P.crossings(sum, 8.345, 8.42))); near(r.mass, 38, 7);
});
