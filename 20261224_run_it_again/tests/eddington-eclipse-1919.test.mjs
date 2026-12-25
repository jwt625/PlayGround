import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/eddington-eclipse-1919.physics.js';

const near = (a, b, e, m = '') => assert.ok(Math.abs(a - b) <= e, `${m} ${a} is not within ${e} of ${b}`);
function random(a) { const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; }
const average = (list) => P.STARS.map((_, i) => [0, 1].map((c) => list.reduce((q, m) => q + m[i][c], 0) / list.length));

test('deflection at the limb', () => { near(P.EINSTEIN, 1.7512, 2e-4); near(P.NEWTON, 0.8756, 2e-4); });
test('size on the plate at 19 feet and at 3.43 m, in micrometres', () => { near(1.75 * P.ARCSEC * P.FOCUS.small * 1e6, 49.1, 0.1); near(1.75 * P.ARCSEC * P.FOCUS.astro * 1e6, 29.1, 0.1); });
test('the seven printed displacements come out of 1.75 at the limb', () => { for (const s of P.STARS) { const d = P.displace(s, { limb: 1.75 }); for (const c of [0, 1]) near(d[c], s.printed[c], 0.015, `star ${s.n}`); } });
test('radial displacements printed for each star', () => { for (const [n, d] of [[11, 0.32], [10, 0.33], [6, 0.40], [5, 0.53], [4, 0.75], [2, 0.85], [3, 0.88]]) near(1.75 * P.closeness(P.STARS.find((s) => s.n === n)), d, 0.015); });
test('the fit gives back exact input', () => { const t = { sx: 0.4, sy: -0.7, turn: 0.2, scale: -0.3, limb: 1.2 }, f = P.fit(P.STARS, P.STARS.map((s) => P.displace(s, t))); for (const k in t) near(f[k], t[k], 1e-9, k); near(f.rms, 0, 1e-9); });
test('leaving out the scale spoils the answer', () => { const f = P.fit(P.STARS, P.STARS.map((s) => P.displace(s, { scale: 1, limb: 1.75 })), { scale: 0 }); assert.ok(Math.abs(f.limb - 1.75) > 0.3, String(f.limb)); });
test('careful visitors with seven plates: unbiased, and the stated error is right', () => {
  const rnd = random(7), z = [], e = [], v = [];
  for (let k = 0; k < 400; k++) { const s = P.setup(rnd, 'small'), f = P.fit(P.STARS, average(Array.from({ length: 7 }, () => P.plate(rnd, s).map((m) => m.map((q) => q + 0.05 * rnd.normal()))))); z.push(((f.limb - P.EINSTEIN) / f.err) ** 2); e.push(f.err); v.push(f.limb); }
  const mean = (a) => a.reduce((p, q) => p + q, 0) / a.length; console.log('seven plates: mean', mean(v).toFixed(3), 'error', mean(e).toFixed(3));
  near(mean(v), P.EINSTEIN, 0.05); assert.ok(mean(e) < 0.25); assert.ok(z.filter((q) => q < 4).length > 0.88 * 400);
});
test('the astrographic lens is worse, even with 19 plates', () => { const rnd = random(3); let e = 0; for (let k = 0; k < 100; k++) { const s = P.setup(rnd, 'astro'); e += P.fit(P.STARS, average(Array.from({ length: 19 }, () => P.plate(rnd, s)))).err / 100; } console.log('astrographic error', e.toFixed(2)); assert.ok(e > 0.35); });
