import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/sted-2000.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
let s = 7; const rnd = () => { s = (s * 48271) % 2147483647; return s / 2147483647; };
const poisson = (m) => { let k = 0, t = -Math.log(1 - rnd()); while (t < m) { k++; t -= Math.log(1 - rnd()); } return k; };

test('first beam: near the 220 nm by 560 nm measured with a gold bead', () => { near(P.width((r) => P.green(r, 0)), 220, 30); near(P.width((z) => P.green(0, z)), 560, 30); });
test('axial width agrees with the textbook 0.886 wavelength / (n - sqrt(n2 - NA2))', () => near(P.width((z) => P.green(0, z)), 0.886 * 560 / (P.INDEX - Math.sqrt(P.INDEX ** 2 - P.NA ** 2)), 15));
test('second beam: dark centre with the plate, two equal maxima in depth, a weaker ring sideways', () => { assert.ok(P.red(0, 0) < 1e-6); near(P.red(0, 400), P.red(0, -400), 1e-9); let ring = 0, lobe = 0; for (let x = 0; x < 900; x += 10) { ring = Math.max(ring, P.red(x, 0)); lobe = Math.max(lobe, P.red(0, x)); } near(lobe, 1, 0.01); assert.ok(ring < 0.6 && ring > 0.01, `ring ${ring}`); });
test('10 percent of the glow is left at 0.75 GW/cm2 without the plate', () => { near(P.left(0.75), 0.1, 1e-12); near(P.spot(0, 0, 0.75, false), 0.1, 1e-3); });
test('more power, narrower in depth; no power, no change', () => { const w = [0, 0.4, 0.75, 1.5, 2.8].map((g) => P.width((z) => P.bead(z, g))); for (let i = 1; i < w.length; i++) assert.ok(w[i] < w[i - 1]); assert.equal(P.spot(0, 200, 0, true), P.spot(0, 200, 0, false)); });
test('widths read from counted photons agree with the calculated ones', () => {
  const read = (g) => { const c = []; for (let z = -700; z <= 700; z += 20) c.push([z, poisson(4 + 400 * P.bead(z + 13, g))]); const top = c.map((p) => p[1]).sort((x, y) => y - x).slice(0, 3).reduce((x, y) => x + y) / 3, i = c.findIndex((p) => p[1] > top / 2), j = c.findLastIndex((p) => p[1] > top / 2), cross = (p, q) => p[0] + (top / 2 - p[1]) / (q[1] - p[1]) * (q[0] - p[0]); return cross(c[j], c[j + 1]) - cross(c[i - 1], c[i]); };
  for (const g of [0, 2.8]) { const m = P.mean([1, 2, 3, 4].map(() => read(g))); near(m.m, P.width((z) => P.bead(z, g)), 15); }
});
