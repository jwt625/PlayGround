import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/fresnel-arago-spot-1819.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const at = (R, b, r, o = {}) => P.brightness(r, 0, P.outline(R), P.K(o.nm ?? 638, o.a ?? 4, b), o.a ?? 4, b, o.opening);
// independent check: the surface integral of the wave over the disc, taken directly
function direct(R, nm, a, b, x) {
  const k = P.K(nm, a, b), px = x * a / (a + b); let re = 0, im = 0; const n = 500, m = 400;
  for (let i = 0; i < n; i++) { const s = (i + 0.5) * R / n; for (let j = 0; j < m; j++) { const t = 2 * Math.PI * (j + 0.5) / m, q = k * ((s * Math.cos(t) - px) ** 2 + (s * Math.sin(t)) ** 2); re += Math.cos(q) * s; im += Math.sin(q) * s; } }
  const f = (k / Math.PI) * (R / n) * (2 * Math.PI / m); re *= f; im *= f; // field over the disc is (re + i im) / i
  return { disc: (1 - im) ** 2 + re ** 2, opening: re * re + im * im };
}
test('centre of the shadow is as bright as open light, for every size, distance and colour', () => { for (const R of [0.5, 1, 2]) for (const b of [0.5, 1, 4]) for (const nm of [450, 638]) near(at(R, b, 0, { nm }), 1, 0.01); });
test('edge sum agrees with the surface integral, inside and outside the shadow', () => { for (const x of [0, 0.2, 0.7, 1.1, 1.6, 2.5]) { const d = direct(1, 638, 4, 1, x); near(at(1, 1, x), d.disc, 0.006); near(at(1, 1, x, { opening: true }), d.opening, 0.006); } });
test('far outside the shadow the light is open light', () => near(at(1, 1, 14), 1, 0.12));
test('opening of 2.01 mm at 4000 mm: black at 987 mm for 638 nm', () => { near(P.lambdaFromBlack(1.005, 4, 0.987), 637.9, 0.1); assert.ok(at(1.005, 0.987, 0, { opening: true }) < 1e-4); near(at(1.005, 1.7, 0, { opening: true }), P.onAxisOpening(1.005, 638, 4, 1.7), 1e-3); });
test('first dark ring: 0.244 mm at 1 m, 0.488 mm at 2 m', () => { near(P.ringRadius(1, 638, 1), 0.244, 5e-4); near(P.ringRadius(1, 638, 2), 0.488, 5e-4); });
const darkest = (R, b) => { let m = 9, r0 = 0; for (let r = 0.01; r < 1.6 * P.ringRadius(R, 638, b); r += 0.001) { const v = at(R, b, r); if (v < m) { m = v; r0 = r; } } return r0; };
test('the real first minimum gives the wavelength within 2 percent', () => { for (const b of [0.5, 1, 2]) { const nm = P.lambdaFromRing(1, darkest(1, b), b); console.log(b, nm.toFixed(1)); near(nm, 638, b > 1 ? 32 : 13); } });
test('a wide source or a rough edge spoils the spot', () => {
  near(P.profile({ R: 1, nm: 638, a: 4, b: 1, source: 0.1, rmax: 3 }).p[0], 1, 0.02);
  assert.ok(P.profile({ R: 1, nm: 638, a: 4, b: 1, source: 1.96, rmax: 3 }).p[0] < 0.4);
  let s = 1; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647, e = P.outline(1, 0.15, 720, rnd);
  assert.ok(P.brightness(0, 0, e, P.K(638, 4, 1), 4, 1) < 0.4);
});
test('end to end: ring settings to 5 micrometres on both sides, five times', () => {
  let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647, r0 = darkest(1, 1), v = [];
  for (let i = 0; i < 5; i++) v.push(P.lambdaFromRing(1, (r0 + (rnd() - 0.5) * 0.02 + r0 + (rnd() - 0.5) * 0.02) / 2, 1));
  near(v.reduce((a, b) => a + b) / 5, 638, 20);
});
