import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/hanbury-brown-twiss-1956.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const rng = (a) => { const r = () => { a = (a * 1664525 + 1013904223) >>> 0; return a / 2 ** 32; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307 * r()); return r; };
const best = (pts) => { let m = [Infinity, 0]; for (let q = 1; q < 14; q += 0.02) { const f = P.misfit(pts, q); if (f < m[0]) m = [f, q]; } return m[1]; };

test('Bessel function', () => { near(P.j1(1), 0.4400505857, 1e-9); near(P.j1(3.8317059702), 0, 1e-9); });
test('a point source keeps full correlation, a disc loses it', () => { near(P.correlation(9, 1e-6), 1, 1e-9); near(P.correlation(0), 1, 1e-12); assert.ok(P.correlation(9.2) < P.correlation(5.54)); });
test('6.3 mas at 430 nm: first null near 17.2 m, 0.925 at 2.5 m', () => { near(P.nullBaseline(6.3), 17.2, 0.05); near(P.correlation(P.nullBaseline()), 0, 1e-9); near(P.correlation(2.5, 6.3), 0.925, 0.006); });
test('the printed 1956 points give about 7.1 mas, inside twice the published error of 6.8', () => near(best([[2.5, 0.84, 0.07], [5.54, 0.61, 0.12], [7.27, 0.52, 0.13], [9.2, 0.10, 0.15]]), 7.14, 0.1));
test('noise of the integrator has unit size and signal grows as the root of time', () => {
  const r = rng(5); let s2 = 0, m = 0; const n = 2000;
  for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < 10; k++) s = P.integrate(s, 10, 1, r); const c = P.inNoise(s, 100); m += c / n; s2 += c * c / n; }
  near(m, P.PER_ROOT_MINUTE * 10, 0.08); near(Math.sqrt(s2 - m * m), 1, 0.06);
});
test('four baselines of five hours each give the size within the stated error', () => {
  const r = rng(11), out = [];
  for (let k = 0; k < 80; k++) {
    const pts = [2.5, 5.5, 7.5, 9.5].map((d) => { let s = 0; for (let i = 0; i < 60; i++) s = P.integrate(s, 5, P.correlation(d), r); const q = P.normalised(s, 300); return [d, q.value, q.err]; });
    const m = best(pts); out.push([m, P.fitError(pts, m)]);
  }
  near(out.reduce((a, q) => a + q[0], 0) / out.length, P.SIRIUS, 0.2);
  assert.ok(out.filter(([m, e]) => Math.abs(m - P.SIRIUS) < 2 * e).length >= 70);
});
