import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/descartes-rainbow-1637.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const n = P.N_PAPER, dm = (d, m) => d + m / 60;
test('turning points for 250/187: 41.515 at 0.8588 and 51.907 at 0.9495', () => { near(P.edge(n, 1), 41.515, 0.001); near(P.edgeOffset(n, 1), 0.8588, 1e-4); near(P.edge(n, 2), 51.907, 0.001); near(P.edgeOffset(n, 2), 0.9495, 1e-4); });
test('rows of his table (8500 is known to disagree for two reflections)', () => {
  for (const [b, a, c] of [[0.1, dm(5, 40), dm(165, 45)], [0.5, dm(27, 52), dm(108, 12)], [0.8, dm(40, 44), dm(65, 46)], [0.86, 41.5, dm(58, 26)], [0.9, dm(40, 57), dm(54, 25)], [0.95, dm(37, 32), dm(51, 54)], [0.98, dm(31, 31), dm(54, 12)]]) { near(P.bow(b, n, 1), a, 0.15); near(P.bow(b, n, 2), c, 0.15); }
});
test('real water: red 42.3, second bow red 50.4; violet inside the first and outside the second', () => { near(P.edge(P.nWater(700), 1), 42.35, 0.1); near(P.edge(P.nWater(700), 2), 50.4, 0.1); assert.ok(P.edge(P.nWater(400), 1) < 41.3 && P.edge(P.nWater(400), 2) > 52); });
test('drawn path obeys the same angle and refracts by the sine law', () => {
  for (const k of [1, 2]) for (const s of [1, -1]) { const { pts, dir } = P.path(s * 0.86, n, k), a = pts[0], c = pts[1], d = [c[0] - a[0], c[1] - a[1]], l = Math.hypot(...d);
    assert.equal(pts.length, k + 2); near(a[1], s * 0.86, 1e-9); near(Math.abs(d[0] * a[1] - d[1] * a[0]) / l, 0.86 / n, 1e-9);
    const e = pts.at(-1); near(Math.abs(dir[0] * e[1] - dir[1] * e[0]), 0.86, 1e-9); near(Math.acos(-dir[0]) / P.DEG, P.bow(0.86, n, k), 1e-6); }
});
test('second bow is fainter', () => assert.ok(P.share(P.edgeOffset(n, 2), n, 2) < 0.6 * P.share(P.edgeOffset(n, 1), n, 1)));
test('eye on the flask: the red spot is brightest near 42 degrees, gone a little higher; the second appears past 50', () => {
  const N = P.nWater(700), D = 100, R = 12, G = P.DEG;
  const look = (H, k) => { // light gathered over the flask and where it comes from
    const c0 = Math.atan2(H, D) / G; let sum = 0, at = 0;
    for (let a = c0 - 7; a < c0 + 7; a += 0.05) for (let z = 0; z < 4; z += 0.2) { const v = P.seen([Math.cos(a * G) * Math.cos(z * G), Math.sin(a * G) * Math.cos(z * G), Math.sin(z * G)], [D, H, 0], R, N, k, 0.0045); sum += v; at += v * a; }
    return { sum, at: at / sum };
  };
  let top = { sum: 0 }; for (let H = 80; H < 112; H += 1) { const q = look(H, 1); if (q.sum > top.sum) top = q; }
  near(top.at, 42, 0.7); assert.ok(look(112, 1).sum < top.sum * 1e-2);
  assert.ok(look(98, 2).sum < top.sum * 1e-2);
  let two = { sum: 0 }; for (let H = 100; H < 140; H += 1) { const q = look(H, 2); if (q.sum > two.sum) two = q; }
  near(two.at, 51, 1);
});
test('five settings with 0.3 degree error give the answer within its own error', () => { const e = [0.3, -0.2, 0.1, -0.3, 0.2], r = e.map((x) => 42.3 + x); near(P.mean(r), 42.3, 3 * P.spread(r)); });
