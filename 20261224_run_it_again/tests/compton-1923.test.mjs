import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/compton-1923.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
function random(seed) {
  let a = seed >>> 0 || 1;
  const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.poisson = (m) => { if (m > 50) return Math.max(0, Math.round(m + Math.sqrt(m) * Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()))); const L = Math.exp(-m); let k = 0, p = r(); while (p > L) { k++; p *= r(); } return k; };
  return r;
}
test('h over mc', () => near(P.HMC, 0.0242631, 1e-7));
test('shifts at 45, 90, 135, 180 degrees', () => [[45, 0.007106], [90, 0.024263], [135, 0.04142], [180, 0.048526]].forEach(([a, s]) => near(P.shift(a), s, 1e-6)));
test('photon energies and recoil angle at 90 degrees', () => { near(P.keV(0.708), 17.512, 1e-3); near(P.keV(0.708 + P.shift(90)), 16.932, 1e-3); near(P.recoil(0.708, 90), 44.0, 0.05); });
test('glancing angles in calcite', () => { near(P.glancing(0.708), 6.712, 1e-3); near(P.glancing(0.73), 6.921, 1e-3); near(P.wavelength(P.glancing(0.7)), 0.7, 1e-12); });
test('energy and momentum are conserved', () => {
  const l = 0.708, a = 90, E = P.keV(l), F = P.keV(l + P.shift(a)), T = E - F, m = 510.999, p = Math.sqrt(T * (T + 2 * m)), q = (P.recoil(l, a) * Math.PI) / 180;
  near(p * Math.cos(q), E - F * Math.cos((a * Math.PI) / 180), 1e-3); near(p * Math.sin(q), F * Math.sin((a * Math.PI) / 180), 1e-3);
});
test('direct beam has one K-alpha peak, scattered at 90 degrees two', () => {
  const peaks = (a) => { let n = 0; for (let g = 6.55; g < 7.5; g += 0.01) { const v = P.intensity(g, a); if (v > 0.2 && v > P.intensity(g - 0.01, a) && v >= P.intensity(g + 0.01, a)) n++; } return n; };
  assert.equal(peaks(0), 1); assert.equal(peaks(90), 2); assert.equal(peaks(135), 2);
});
test('three sweeps at each angle and well placed lines give h/mc', () => {
  const rnd = random(4), got = []; let pull = 0; const N = 25;
  const place = (bins, l0, a, lo, hi) => { let best = [1e99, 0]; for (let l = lo; l < hi; l += 0.0005) { const f = P.fitLines(bins, l0, l, a); if (f && f.misfit < best[0]) best = [f.misfit, l]; } return best[1]; };
  for (let i = 0; i < N; i++) {
    const run = (a) => { const b = []; for (let g = P.RANGE[0]; g <= P.RANGE[1] + 1e-9; g += P.STEP) b.push([g, rnd.poisson(3 * 120 * P.intensity(g, a)), 3]); return b; };
    const l0 = place(run(0), 0, 0, 0.7, 0.72), f = P.slope([45, 90, 135].map((a) => [a, place(run(a), l0, a, l0 + 0.002, l0 + 0.06) - l0]));
    got.push(f.value); pull += ((f.value - P.HMC) / f.err) ** 2;
  }
  const m = got.reduce((a, b) => a + b, 0) / N; console.log('mean', m.toFixed(5), 'rms pull', Math.sqrt(pull / N).toFixed(2));
  near(m, P.HMC, 0.0003); assert.ok(Math.sqrt(pull / N) < 1.6);
});
