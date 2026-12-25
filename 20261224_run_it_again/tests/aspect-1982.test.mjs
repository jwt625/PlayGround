import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/aspect-1982.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
// same generator as ui.random, which cannot be imported without a page
function random(a) { const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); r.poisson = (m) => { if (m > 50) return Math.round(m + Math.sqrt(m) * r.normal()); const L = Math.exp(-m); let k = 0, p = r(); while (p > L) { k++; p *= r(); } return k; }; return r; }
const S = (f, a, a2, b, b2) => f(P.between(a, b)) - f(P.between(a, b2)) + f(P.between(a2, b)) + f(P.between(a2, b2));

test('contrast and S expected for this apparatus', () => { near(P.CONTRAST, 0.9551, 2e-4); near(S(P.quantum, 0, 45, 22.5, 67.5), 2.7015, 1e-3); near(S((t) => P.quantum(t, 1), 0, 45, 22.5, 67.5), 2 * Math.SQRT2, 1e-12); });
test('angle between two axes', () => { near(P.between(170, 10), 20, 1e-9); near(P.between(0, 90), 90, 1e-9); });
test('chances add up and give back the correlation', () => { const p = P.chances(0.4); near(p.reduce((a, b) => a + b), 1, 1e-12); near(p[0] + p[3] - p[1] - p[2], 0.4, 1e-12); });
test('accidentals are about 10 per second', () => near(P.ACCIDENTAL, 10, 0.01));
test('pairs with instructions follow the straight line and never pass 2, at any angles', () => {
  for (const t of [0, 22.5, 60, 90]) { let s = 0; for (let k = 0; k < 18000; k++) s += P.obey(0, k / 100 + 0.003) * P.obey(t, k / 100 + 0.003); near(s / 18000, P.carried(t), 2e-3); }
  for (let a2 = 0; a2 < 180; a2 += 7.5) for (let b = 0; b < 180; b += 7.5) for (let b2 = 0; b2 < 180; b2 += 7.5) assert.ok(Math.abs(S(P.carried, 0, a2, b, b2)) <= 2 + 1e-9);
});
test('without subtraction the accidentals dilute the correlation', () => { const n = P.chances(0.7).map((p) => (P.RATE * p + P.ACCIDENTAL) * 100); near(P.correlation(n, 100).E, 0.7, 1e-9); near(P.correlation(n, 100, false).E, 0.7 * 80 / 120, 1e-3); });
test('a visitor with five runs per setting', () => {
  const rnd = random(5), run = (f) => P.combine([[0, 22.5], [0, 67.5], [45, 22.5], [45, 67.5]].map(([a, b]) => { const n = [0, 0, 0, 0]; for (let k = 0; k < 5; k++) P.count(rnd, f(P.between(a, b)), 100).forEach((v, i) => { n[i] += v; }); return P.correlation(n, 500); }));
  const q = run(P.quantum), l = run(P.carried);
  near(q.S, 2.7015, 4 * q.err); assert.ok(q.err < 0.015); assert.ok((q.S - 2) / q.err > 30); near(l.S, 2, 4 * l.err);
});
