import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/tyndall-1861.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('printed pairs of degrees and units, both ways, and the 81 per cent of the paper', () => {
  for (const [d, u] of [[1, 1], [36, 36], [42.5, 48], [56, 90], [66, 227], [70.3, 290], [71.5, 308], [75, 360]]) { near(P.units(d), u, 1e-9); near(P.degrees(-u), -d, 1e-9); }
  near(100 * P.units(70.3) / P.units(75), 81, 0.5); near(100 * P.units(1) / P.TOTAL, 0.33, 0.01);
  for (const d of [-88, 20, 50, 76, 85]) near(P.degrees(P.units(d)), d, 1e-6);
});
test('the calibration rises throughout', () => { for (let d = 0; d < 89; d += 0.5) assert.ok(P.units(d + 0.5) > P.units(d)); });
test('gases return the printed tables; none when empty; more gas never cuts off less', () => {
  near(P.absorbed('olefiant', 5), 168, 1e-9); near(P.absorbed('olefiant', 20), 227, 1e-9); near(P.absorbed('carbonic', 3), 21.8, 1e-9); near(P.absorbed('carbonic', 15), 48, 1e-9); near(P.absorbed('air', 30), 1, 1e-12);
  for (const g of ['air', 'olefiant', 'carbonic']) { assert.equal(P.absorbed(g, 0), 0); for (let p = 0.001; p < 30; p *= 1.1) { assert.ok(P.absorbed(g, p * 1.1) > P.absorbed(g, p)); assert.ok(P.absorbed(g, p * 1.1) < P.TOTAL); } }
});
test('Table II: ten measures of a fiftieth of a cubic inch in 220 cubic inches give 22 units', () => near(P.absorbed('olefiant', 10 * 30 / 11000), 22, 0.1));
test('signs: gas weakens the tube side, the metal plate removes the other side', () => {
  const open = P.TOTAL / P.SECOND; near(P.net({ gas: 'air', p: 0, open, plate: false }), 0, 1e-9);
  assert.ok(P.net({ gas: 'olefiant', p: 1, open, plate: false }) < 0); near(P.net({ gas: 'air', p: 0, open, plate: true }), P.TOTAL, 1e-9);
});
test('the needle overshoots, then settles', () => { const s = { a: 0, v: 0 }; let top = 0; for (let i = 0; i < 500; i++) { P.swing(s, 50, 0.016); top = Math.max(top, s.a); } assert.ok(top > 55); near(s.a, 50, 0.05); });
test('readings good to 0.2 degree with an unbalance of half a unit give the percentage within its error', () => {
  const open = (P.TOTAL + 0.5) / P.SECOND, read = (q, e) => Math.abs(P.units(Math.round((P.degrees(P.net(q)) + e) * 10) / 10));
  const a = P.percent([read({ gas: 'olefiant', p: 30, open }, 0.2)], [read({ gas: 'air', p: 0, open, plate: true }, -0.1)]), truth = 100 * P.absorbed('olefiant', 30) / P.TOTAL;
  near(a.value, truth, 2 * a.err); assert.ok(a.err < 2.5); near(truth, 80.3, 0.2);
});
