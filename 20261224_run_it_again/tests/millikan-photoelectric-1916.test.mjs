import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/millikan-photoelectric-1916.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
function random(seed) {
  let a = seed >>> 0 || 1;
  const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  return r;
}
test('frequencies of the six lines', () => [54.90, 69.09, 74.08, 82.13, 95.92, 118.28].forEach((f, i) => near(P.frequency(P.LINES[i]) / 1e13, f, 0.006)));
test('stopping voltages agree with the dossier', () => [-2.056, -1.470, -1.264, -0.932, -0.363, 0.560].forEach((v, i) => near(P.stopping(P.frequency(P.LINES[i])), v, 0.007)));
test('h over e', () => near(P.SLOPE, 4.135668e-15, 1e-20));
test('his slope with his e gives 6.57e-27 erg s', () => near((4.128e-15 * 4.774e-10) / 299.792458, 6.574e-27, 2e-30));
test('no electrons below the threshold, whatever the light', () => { near(P.energy(43e13), 0, 0); });
test('brightness changes the current, not the stop', () => {
  for (const l of P.LINES) { const v = P.stopping(P.frequency(l)); near(P.share(l, v + 1e-6), 0, 0); assert.ok(P.share(l, v - 0.01) > 0); near((P.deflection(l, v - 0.2, 0.5) - 0.5 * P.FOOT) * 2, P.deflection(l, v - 0.2, 1) - P.FOOT, 1e-9); }
});
test('the model follows the printed table', () => { for (const l of P.LINES) for (const [v, d] of P.PRINTED[l]) near(P.deflection(l, v), d, 3 + 0.3 * d); });
test('six lines read with care give h, and the stated error is honest', () => {
  const rnd = random(3), hs = []; let pull = 0; const N = 60;
  for (let i = 0; i < N; i++) {
    let age = 0; const pts = [];
    for (const l of P.LINES) {
      const vs = P.stopping(P.frequency(l)), step = l < 2600 ? 0.1 : 0.05, p = []; let v = Math.round((vs - 6.4 * step) / 0.05) * 0.05;
      for (let k = 0; k < 7; k++, v += step, age += 0.5) p.push([v, P.reading(rnd, l, v, 1, age)]);
      let best = [1e9, 0]; for (let z = vs - 0.3; z < vs + 0.3; z += 0.005) { const m = P.misfit(p, z); if (m < best[0]) best = [m, z]; }
      pts.push([P.frequency(l), best[1]]);
    }
    const f = P.line(pts); hs.push(f.slope * P.E * 1e34); pull += ((f.slope - P.SLOPE) / f.err) ** 2;
  }
  const m = hs.reduce((a, b) => a + b, 0) / N, sd = Math.sqrt(hs.reduce((a, b) => a + (b - m) ** 2, 0) / N);
  console.log('mean h', m.toFixed(3), 'scatter', sd.toFixed(3), 'rms pull', Math.sqrt(pull / N).toFixed(2));
  near(m, 6.626, 0.05); assert.ok(sd < 0.05); assert.ok(Math.sqrt(pull / N) < 1.5);
});
