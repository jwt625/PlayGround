import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/fraunhofer-grating-1821.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const inch = (nm) => nm / P.INCH * 1e-6 * 1e5; // 1e-5 Paris inch
test('his printed angles give his printed products', () => {
  near(inch(P.length(44 + 45 / 60, 1, 'fine')), 2.541, 0.001);
  near(inch(P.length(38 + 19.3 / 60, 1, 'fine')), 2.176, 0.001);
  near(inch(P.length(34 + 14 / 60, 1, 'fine')), 1.944, 0.001);
  near(2.175e-5 * P.INCH * 1e6, 588.8, 0.05);
});
test('second spectrum of D near his 1 degree 16 minutes 38 seconds', () => near(P.angle(588.8, 2, 'fine'), 76 + 38 / 60, 0.1));
test('periods and slit width', () => { near(P.period('fine'), 0.05284, 1e-5); near(P.period('coarse'), 0.1593, 1e-4); near(P.SLIT * 60, 4.45, 0.05); });
test('red lies outside violet; a wider spacing gives a smaller angle', () => { assert.ok(P.angle(656, 1, 'fine') > P.angle(397, 1, 'fine')); near(P.angle(589, 1, 'fine') / P.angle(589, 1, 'coarse'), P.period('coarse') / P.period('fine'), 0.001); });
test('brightness of one opening equals a direct sum over the opening', () => {
  for (const k of ['fine', 'coarse']) for (const m of [1, 2, 3]) { let c = 0, n = 4000; const f = P.GRATINGS[k].gap / (P.GRATINGS[k].gap + P.GRATINGS[k].wire); for (let i = 0; i < n; i++) c += Math.cos(2 * Math.PI * m * f * ((i + 0.5) / n - 0.5)) / n; near(P.envelope(m, k), c * c, 1e-6); }
});
test('dark line D is darkest at the middle of the pair', () => { let best = [9]; for (let l = 585; l < 594; l += 0.05) { const s = P.sun(l, 1, 'fine'); if (s < best[0]) best = [s, l]; } near(best[1], 589.3, 0.1); assert.ok(best[0] < 0.5); });
test('left and right readings with 2 seconds scatter give D within the stated error, whatever the zero of the circle', () => {
  let bad = 0; const g = (i) => { const u = (n) => { const x = Math.sin(i * 12.9898 + n * 78.233) * 43758.5453; return x - Math.floor(x); }; return Math.sqrt(-2 * Math.log(1 - u(1))) * Math.cos(2 * Math.PI * u(2)); };
  for (let t = 0; t < 200; t++) {
    const v = [[1, 'fine'], [2, 'fine'], [1, 'coarse']].map(([m, k], j) => { const a = P.angle(589.3, m, k), z = 7000 + t; return [P.length((z + a + P.READ * g(t * 6 + j * 2) - (z - a + P.READ * g(t * 6 + j * 2 + 1))) / 2, m, k), P.error(m, k)]; });
    const f = P.mean(v); if (Math.abs(f.m - 589.3) > 2 * f.err) bad++;
  }
  assert.ok(bad < 10, `${bad} of 200 outside twice the error`);
});
