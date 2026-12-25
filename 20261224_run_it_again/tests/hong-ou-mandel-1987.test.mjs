import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/hong-ou-mandel-1987.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const rng = (a) => { const r = () => { a = (a * 1664525 + 1013904223) >>> 0; return a / 2 ** 32; }; const n = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307 * r()); r.poisson = (m) => Math.max(0, Math.round(m + Math.sqrt(m) * n())); return r; };

test('width at half depth is 16.64 um, 111 fs after doubling', () => { near(P.width(), 16.64, 0.01); near(P.packetTime(P.width()), 111, 0.1); });
test('splitter balance 0.99869', () => near(P.BALANCE, 0.99869, 1e-5));
test('minimum over wings: 0.0013 for a perfect match, 0.101 as in 1987', () => { near(P.dip(0, { overlap: 1 }), 0.00131, 1e-5); near(P.dip(0), 0.1012, 1e-4); });
test('415 counts at 7.5 um from the centre', () => near(850 * P.dip(7.5), 415, 1.5));
test('far away half the pairs split, crossed polarisations show no dip', () => { near(P.splitShare(500), 0.5, 0.001); near(P.dip(0, { deg: 90 }), 1, 1e-9); });
test('half the bandwidth doubles the width', () => near(P.width(P.BAND / 2) / P.width(), 2, 1e-12));
test('a careful visitor gets about 111 fs within the stated error', () => {
  const res = [];
  for (let s = 1; s <= 60; s++) {
    const r = rng(s * 7919), c = 300 + 10 * r(), pts = [];
    for (let x = 270; x <= 340; x += 10) pts.push([x, P.run(x - c, {}, r).net]);
    for (let x = Math.round(c) - 14; x <= c + 14; x += 2) pts.push([x, P.run(x - c, {}, r).net]);
    const { half } = P.levels(pts), near2 = (side) => { // straight line through the readings on one flank
      const q = pts.filter(([x]) => side * (x - c) > 4 && side * (x - c) < 13), n = q.length, mx = q.reduce((a, p) => a + p[0], 0) / n, my = q.reduce((a, p) => a + p[1], 0) / n;
      const k = q.reduce((a, p) => a + (p[0] - mx) * (p[1] - my), 0) / q.reduce((a, p) => a + (p[0] - mx) ** 2, 0); return mx + (half - my) / k; };
    const a = near2(-1), b = near2(1); res.push({ t: P.packetTime(b - a), e: P.packetTime(P.widthError(pts, a, b)) });
  }
  near(res.reduce((a, q) => a + q.t, 0) / res.length, 111, 3);
  assert.ok(res.filter((q) => Math.abs(q.t - 111) < 2 * q.e).length >= 54);
});
