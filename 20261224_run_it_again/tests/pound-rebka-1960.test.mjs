import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/pound-rebka-1960.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const rng = (a) => { const r = () => { a = (a * 1664525 + 1013904223) >>> 0; return a / 2 ** 32; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307 * r()); r.poisson = (m) => Math.round(m + Math.sqrt(m) * r.normal()); return r; };
const visit = (r, hours, use = (w) => P.warmSpeed(w)) => {
  const pts = [], offset = P.OFFSET + 2 * (r() - 0.5);
  for (const up of [true, false]) for (const v of [-6, 0, 6, 12]) { const warm = 0.5 * (2 * r() - 1); pts.push({ v: v + use(warm), up, ...P.reading(P.count(hours, v, { up, warm, offset }, r)) }); }
  return P.fit(pts);
};

test('gravity: 2.461 one way, 4.922 two way, undone at 0.738 um/s', () => { near(P.GRAVITY, 2.461, 0.001); near(2 * P.GRAVITY, 4.922, 0.001); near(P.GRAVITY * P.PER_SHIFT, 0.738, 0.001); });
test('gravity is 0.38 percent of the line width', () => near(P.GRAVITY * P.PER_SHIFT / (2 * P.HALF), 0.0038, 0.0001));
test('up minus down is minus the two way shift, whatever the offset', () => { near(P.shift({ up: true }) - P.shift({ up: false }), -2 * P.GRAVITY, 1e-9); near(P.shift({ up: true }), -19.7, 0.5); });
test('balance without displacement, slope nearly straight over the speeds used', () => { near(P.imbalance(0), 0, 1e-12); near(P.imbalance(7) / 7, P.SLOPE, 0.02 * P.SLOPE); near(P.imbalance(-3), -P.imbalance(3), 1e-12); });
test('two days of counting give 0.8 parts in 10^15', () => near(1 / Math.sqrt(P.RATE * 172800) / P.SLOPE / P.PER_SHIFT, 0.8, 1e-6));
test('a visitor who swaps the ends and corrects for temperature gets the shift within the stated error', () => {
  const r = rng(3), out = Array.from({ length: 200 }, () => visit(r, 40));
  near(out.reduce((a, f) => a + f.value, 0) / out.length, 2 * P.GRAVITY, 0.2);
  const pull = Math.sqrt(out.reduce((a, f) => a + ((f.value - 2 * P.GRAVITY) / f.err) ** 2, 0) / out.length); near(pull, 1, 0.15);
});
test('without the temperature correction the scatter grows', () => {
  const sd = (use) => { const r = rng(9), o = Array.from({ length: 200 }, () => visit(r, 80, use).value); return Math.sqrt(o.reduce((a, v) => a + (v - 2 * P.GRAVITY) ** 2, 0) / o.length); };
  assert.ok(sd(() => 0) > 1.15 * sd(P.warmSpeed));
});
