import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/frequency-comb-1999.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const read = (rate, off, e = 0) => { const c = P.beat(P.CAESIUM, rate, off), r = P.beat(P.REFERENCE, rate, off); return { rate, beatCs: c.at + e, beatRef: r.at, sideCs: c.side, sideRef: r.side }; };
test('reference and gap', () => { near(P.REFERENCE, 353504730.399904, 1e-6); near(P.GAP / 1e6, 18.38876, 1e-5); });
test('offset of the comb drops out', () => { for (const o of [0, 11, 40, 75]) { const q = read(76, o); near(P.caesium(q, P.lines(q)), P.CAESIUM, 1e-5); } });
test('a laser above its line: the beat falls when the comb moves up', () => { const a = P.beat(100.2 * 76, 76, 3), b = P.beat(100.2 * 76, 76, 4); assert.equal(a.side, 1); near(b.at - a.at, -1, 1e-9); });
test('three pulse rates agree for one whole number within 100 either way', () => { const q = [75.5, 76, 76.35].map((f, i) => read(f, 9 * i)), n0 = P.lines(q[0]); let hits = 0; for (let n = n0 - 100; n <= n0 + 100; n++) { const t = P.caesium(q[0], n), v = q.map((x) => P.nearest(x, t)); if (Math.max(...v) - Math.min(...v) < 0.6) hits++; } assert.equal(hits, 1); });
test('a wrong side gives no agreement near the true number', () => { const q = [75.5, 76, 76.35].map((f, i) => read(f, 9 * i)); q[1].sideCs *= -1; const n0 = P.lines(q[0]), t = P.caesium(q[0], n0), v = q.map((x) => P.nearest(x, t)); assert.ok(Math.max(...v) - Math.min(...v) > 0.6); });
test('beats good to 0.05 MHz give the line to 0.05 MHz', () => { const v = [75.5, 76, 76.35, 76.5].map((f, i) => { const q = read(f, 5 * i, [0.05, -0.05, 0.03, -0.02][i]); return P.nearest(q, P.CAESIUM); }); near(P.mean(v).m, P.CAESIUM, 0.05); });
test('no wrong whole number passes when the pulse rates span 0.6 MHz; closer rates are refused', () => {
  const run = (fs) => { const q = fs.map((f, i) => read(f, 9 * i, [0.05, -0.05, 0.03][i])), n0 = P.lines(q[0]), hits = []; for (let n = n0 - 150; n <= n0 + 150; n++) { const t = P.caesium(q[0], n), v = q.map((x) => P.nearest(x, t)); if (P.wide(q) && Math.max(...v) - Math.min(...v) < P.MEET) hits.push(n - n0); } return hits; };
  assert.deepEqual(run([76, 76.3, 76.6]), [0]); assert.deepEqual(run([75.6, 75.9, 76.2]), [0]); assert.deepEqual(run([76, 76.1, 76.2]), []);
});
