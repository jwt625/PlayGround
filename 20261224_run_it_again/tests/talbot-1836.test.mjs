import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/talbot-1836.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const PAR = { far: 1e12 };
test('repeat distances of the dossier', () => { near(P.repeat(550, 0.1), 36.36, 0.01); near(P.repeat(450, 0.1), 44.44, 0.01); near(P.repeat(650, 0.1), 30.77, 0.01); near(P.repeat(532, 0.25), 234.96, 0.01); });
test('the pattern returns, and halfway it is shifted by half a period', () => {
  const z = P.repeat(546, 0.1), o = { ...PAR, orders: 5 }, a = P.near(0, 546, 0.1, o), b = P.near(z, 546, 0.1, o), c = P.near(z / 2, 546, 0.1, o);
  a.forEach((v, j) => { near(b[j], v, 0.02); near(c[P.HALF - j], v, 0.02); });
});
test('light is conserved at every distance, also after smearing', () => {
  const sum = (I) => I.reduce((s, v, j) => s + v * (j % P.HALF ? 1 : 0.5), 0) / P.HALF, a = sum(P.near(0, 546, 0.1));
  for (const z of [7, 31, 88]) { near(sum(P.near(z, 546, 0.1)), a, 1e-9); near(sum(P.smear(P.near(z, 546, 0.1), z, 2, 0.1)), a, 1e-9); }
});
test('agrees with adding the waves from every point of 161 open lines, lit from twenty feet', () => {
  const l = 546e-6, p = 0.1, k = 2 * Math.PI / l, Q = 90;
  for (const z of [9, 18.4, 27, 36.6]) {
    const I = P.near(z, 546, p, { orders: 60 }), mag = (P.FAR + z) / P.FAR; let worst = 0, sum = 0;
    for (let j = 0; j <= P.HALF; j += 3) {
      const x = j / P.HALF * p / 2 * mag; let re = 0, im = 0;
      for (let s = -80; s <= 80; s++) for (let q = 0; q < Q; q++) {
        const u = p * (s + P.OPEN * ((q + 0.5) / Q - 0.5)), d = x - u, r = Math.hypot(z, d), t = k * (u * u / (2 * P.FAR) + d * d / (r + z)), a = z / r / Math.sqrt(r);
        re += a * Math.cos(t); im += a * Math.sin(t);
      }
      const J = (re * re + im * im) * (p * P.OPEN / Q) ** 2 / l * mag; worst = Math.max(worst, Math.abs(J - I[j])); sum += Math.abs(J - I[j]);
    }
    assert.ok(sum / 9 < 0.06 && worst < 0.2, `z ${z}: mean ${sum / 9}, worst ${worst}`);
  }
});
test('a wide point of light washes the lines out far away, not close by', () => {
  const c = (z, s) => { const I = P.smear(P.near(z, 546, 0.1), z, s, 0.1), a = Math.max(...I), b = Math.min(...I); return (a - b) / (a + b); }, z = 111;
  assert.ok(c(z, 0.3) > 0.9); assert.ok(c(z, 5.5) < 0.25); assert.ok(c(2, 5.5) > 0.8);
});
test('white light: complementary colours, neutral at the grating', () => {
  const a = P.colours(0, 0.1, 0.3); near(a[0][0], a[1][0], 1e-9); near(a[2][0], a[1][0], 1e-9);
  const b = P.colours(72, 0.1, 0.3); assert.ok(b[1][0] > b[0][0] && b[0][P.HALF] > b[1][P.HALF]);
});
test('a careful visitor who matches the view by eye to one part in fifty of its contrast', () => {
  // the visitor does not know the formula: the place is where the view differs least from that at the grating
  const r = [];
  for (const [nm, p, from, to] of [[546, 0.1, 25, 50], [620, 0.1, 25, 50], [450, 0.1, 30, 60], [546, 0.13, 45, 90]]) {
    const a = P.near(0, nm, p); const d = (z) => P.near(z, nm, p).reduce((s, v, j) => s + (v - a[j]) ** 2, 0); let best = from;
    for (let z = from; z <= to; z += 0.1) if (d(z) < d(best)) best = z;
    r.push(P.ratio(best, 1, nm, p));
  }
  const m = P.mean(r); near(m.m, 2, 2 * m.err); near(m.m, 2, 0.02);
});
