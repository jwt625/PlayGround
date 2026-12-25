import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/lunar-ranging-1969.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
// small seeded generator with a Poisson count, so that the test needs no page
const rng = (a) => { const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); r.poisson = (m) => { let k = 0, p = r(); const L = Math.exp(-m); while (p > L) { k++; p *= r(); } return k; }; return r; };
const run = (r, n, o) => { const c = new Array(12).fill(0); for (let i = 0; i < n; i++) P.shot(r, o).forEach((v, k) => { c[k] += v; }); return c; };
test('printed log: about 100 counts above background in the shots aimed at the reflector', () => { const { n, s } = P.printedSignal(); near(n, 100, 12); near(s, 145, 25); });
test('model signal: 80 percent of the shots give a count, as the report says', () => near(1 - Math.exp(-P.signal(0)), 0.8, 0.005));
test('Moon in the west and telescope further east: echo late, and later as the Moon sinks', () => { assert.ok(P.eastError(210, 45) > 0); assert.ok(P.eastError(150, 45) < 0); near(P.eastError(270, 0), 2 * 524 / 299.792458, 1e-9); assert.ok(P.eastAt(165) > P.eastAt(105)); });
test('one curve passes through the expected channels of runs 16, 17, 18, 20 and 21', () => { for (const r of P.LOG.filter((q) => q.run >= 16 && q.hit.length)) { const t = P.DELAY - P.eastAt(123) + P.eastAt(r.min), [a, b] = P.span(r.hit[0], r.start, r.width, r.hit.length > 1); assert.ok(t > a - 0.1 && t < b + 0.1, `run ${r.run}: ${t} not in ${a} to ${b}`); } });
test('time and distance', () => { near(P.distance(P.DELAY), P.RANGE, 1e-6); near((P.distance(1) - P.distance(0)) * 1000, 149.9, 0.01); near(P.PREDICTED / 1e6, 2.4395, 1e-4); });
test('counts agree with the expected means, spill included', () => {
  const n = 40000, c = run(rng(3), n, { ...P.SITE, start: -1, width: 0.5 }), bg = P.BACKGROUND * 0.6;
  c.forEach((v, k) => near(v / n, bg + (k === 5 ? 1 - Math.exp(-1.6) : 0), k === 5 ? 0.02 : 0.01));
});
test('16 km beside the site there is no echo', () => assert.ok(P.signal(16) < 1e-9));
test('a visitor who notes the fullest channel in three runs gets the delay within the error', () => {
  let good = 0; for (let s = 1; s <= 100; s++) { const r = rng(s * 77), spans = []; for (const [start, width, n] of [[-20, 2, 40], [-5, 1, 40], [-1, 0.5, 40]]) { const c = run(r, n, { ...P.SITE, start, width }); spans.push(P.span(c.indexOf(Math.max(...c)) + 1, start, width, false)); } const q = P.combine(spans); if (q.t && Math.abs(q.t - P.DELAY) <= q.err) good++; }
  assert.ok(good >= 95, `${good} of 100`);
});
