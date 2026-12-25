import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/michelson-morley-1887.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
// same generator as in ui.js, which needs a page
function random(seed) {
  let a = seed >>> 0 || 1;
  const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  return r;
}
test('orbital speed squared over c squared', () => near((29780 / P.C) ** 2, 9.868e-9, 1e-12));
test('expected displacement: 0.400 fringe at v/c = 1e-4, 0.040 for 1881', () => { near(P.expected(1e-4 * P.C), 0.4, 1e-4); near(P.expected(1e-4 * P.C, 1.1), 0.04, 1e-5); });
test('0.368 fringe with sodium light and the orbital speed', () => near(P.expected(29780, 11, 589.3e-9), 0.368, 5e-4));
test('exact light times agree with the second-order formula', () => { for (const a of [0, 0.3, 1, 2]) near(P.pathDifference(a, 29780), (P.PATH * (29780 / P.C) ** 2 * Math.cos(2 * a)) / P.LAMBDA, 1e-6); });
test('no wind, no difference at any angle', () => { for (let a = 0; a < 7; a += 0.1) near(P.pathDifference(a, 0), 0, 0); });
test('wind and displacement are inverse', () => near(P.windFor(P.expected(29780)), 29780, 1));
test('fit returns what was put in', () => {
  const f = P.fitTurn(Array.from({ length: 17 }, (_, m) => 90 - 0.7 * m + 5 * Math.cos(2 * P.angle(m))));
  near(f.shift, 0.2, 1e-9); near(f.drift, -11.2, 1e-9); near(f.start, 90, 1e-9); near(f.err, 0, 1e-9);
});
test('the printed means stay far below the expected displacement', () => {
  for (const r of Object.values(P.PRINTED)) assert.ok(Math.abs(P.fitTurn(r.map((x) => x * P.FRINGE)).shift) < 0.03);
  assert.ok(P.SCATTER > 0.5 && P.SCATTER < 4, String(P.SCATTER)); console.log('scatter of one reading, divisions', P.SCATTER.toFixed(2));
});
test('six careful turns: nothing in our world, 0.4 fringe with a wind, errors honest', () => {
  let pull = 0; const N = 200, rnd = random(5);
  for (let i = 0; i < N; i++) {
    const read = (v) => P.combine(Array.from({ length: 6 }, () => P.fitTurn(P.turnOfFringe(rnd, v).map((x) => x + rnd.normal()))));
    const a = read(0), b = read(P.ORBIT);
    assert.ok(Math.abs(a.shift) < 0.05); near(b.shift, 0.3948, 0.05); pull += (a.shift / a.err) ** 2;
  }
  near(Math.sqrt(pull / N), 1, 0.25);
});
