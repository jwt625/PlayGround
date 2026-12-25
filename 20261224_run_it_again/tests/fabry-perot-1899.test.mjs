import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/fabry-perot-1899.physics.js';

const near = (a, b, e, m = '') => assert.ok(Math.abs(a - b) <= e, `${m} ${a} is not within ${e} of ${b}`), DEG = Math.PI / 180;
test('sharpness and finesse', () => { near(P.sharpness(0.8), 80, 1e-9); near(P.sharpness(0.9), 360, 1e-9); near(P.sharpness(0.04), 0.174, 1e-3); near(P.finesse(0.8), 14.05, 0.01); near(P.finesse(0.9), 29.80, 0.01); });
test('sodium: coincidences every 0.2908 mm, 987 fringes', () => { const d = P.between(P.SODIUM[0].wave, P.SODIUM[1].wave); near(d, 0.2908, 2e-4); near(P.fringes(d), 987, 1); near(P.splitting(d) * 1e6, 0.597, 1e-3); });
test('rings of the green mercury line at 5 mm', () => { const w = 546.1e-6, p = 18312, e = p * w / 2; [0.599, 0.847, 1.037].forEach((a, i) => near(Math.acos((p - i - 1) * w / 2 / e) / DEG, a, 2e-3)); });
test('order at 5 cm', () => near(P.order(50, 500e-6), 200000, 1e-6));
test('at a coincidence one sharp set of rings, half way two', () => {
  const d = P.between(P.SODIUM[0].wave, P.SODIUM[1].wave), A = Array.from({ length: 4000 }, (_, i) => i / 4000 * 3.2 * DEG), count = (e) => { const y = P.rings(P.SODIUM, e, 0.9, 0, A); let n = 0; for (let i = 1; i < y.length - 1; i++) if (y[i] > y[i - 1] && y[i] >= y[i + 1] && y[i] > 0.15 * P.peak(0.9)) n++; return n; };
  assert.ok(count(4.5 * d) >= 1.7 * count(4 * d), `${count(4.5 * d)} ${count(4 * d)}`);
});
test('plates out of parallel wash the rings out', () => { const A = Array.from({ length: 2000 }, (_, i) => i / 2000 * 0.055), r = (s) => { const y = P.rings(P.MERCURY, 1, 0.9, s, A); return Math.max(...y) / Math.min(...y); }; assert.ok(r(0) > 200 && r(0.00014) < 5); });
test('a visitor who notes the gap to 0.01 mm, and skips one', () => { const d = 0.2908, e = [0.004, -0.008, 0.006, -0.003, 0.009], f = P.fit([1, 2, 3, 5, 6].map((k, i) => 7.3 + k * d + e[i])); assert.deepEqual(f.k, [0, 1, 2, 4, 5]); near(P.fringes(f.slope), 987, 3 * P.fringes(f.err)); assert.ok(P.fringes(f.err) < 15); });
