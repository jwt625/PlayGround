import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/brewster-1815.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('indices recovered from the printed table', () => { near(P.TABLE[0].n, 1.336, 5e-4); near(P.TABLE[2].n, 1.5379, 5e-4); near(P.TABLE[5].n, 2.477, 1e-3); });
test('light straight down: both kinds alike, ((n-1)/(n+1))^2', () => { const r = P.reflect(0, 1.5); near(r.s, 0.04, 1e-12); near(r.p, 0.04, 1e-12); });
test('grazing light is all reflected', () => { const r = P.reflect(89.9999, 1.5); near(r.s, 1, 1e-4); near(r.p, 1, 1e-4); });
test('agrees with the sine and tangent form of the same laws', () => { for (const i of [30, 50, 62]) { const n = 1.5, t = P.refracted(i, n), r = P.reflect(i, n), R = P.RAD; near(r.s, (Math.sin((i - t) * R) / Math.sin((i + t) * R)) ** 2, 1e-12); near(r.p, (Math.tan((i - t) * R) / Math.tan((i + t) * R)) ** 2, 1e-12); } });
const darkest = (n) => { let b = 0, m = 1; for (let i = 40; i < 75; i += 0.005) { const p = P.reflect(i, n).p; if (p < m) { m = p; b = i; } } return b; };
test('darkest setting, found by search, puts the rays 90 degrees apart for every body', () => { for (const { n } of P.TABLE) near(P.between(darkest(n), n), 90, 0.02); });
test('one degree beyond is brighter than one degree before, as he says', () => { for (const { n } of P.TABLE) { const b = darkest(n); assert.ok(P.reflect(b + 1, n).p > P.reflect(b - 1, n).p); } });
test('his own readings give 90 degrees within half a degree', () => near(P.mean(P.TABLE.map((t) => P.between(t.seen, t.n))).m, 90, 0.5));
test('a visitor who halves the dark range, with 0.25 degree of setting error, gets 90 within 0.7', () => {
  const e = [0.25, -0.3, 0.1, -0.2, 0.3, -0.05]; const v = P.TABLE.map(({ n }, k) => { const d = []; for (let i = 40; i < 75; i += 0.1) if (P.seen(P.reflect(i, n).p) < 0.02) d.push(i); assert.ok(d.length > 2); return P.between((d[0] + d.at(-1)) / 2 + e[k], n); });
  near(P.mean(v).m, 90, 0.7);
});
