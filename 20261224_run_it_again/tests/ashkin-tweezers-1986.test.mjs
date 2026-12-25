import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/ashkin-tweezers-1986.physics.js';

const near = (a, b, e, m = '') => assert.ok(Math.abs(a - b) <= e, `${m} ${a} is not within ${e} of ${b}`);
function random(a) { const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; }
const hold = (rnd, d, W, most) => { const t = P.trap(d * 1e-9, W), p = [0, 0, 0]; let s = 0; while (s < most && P.inside(t, p)) s += P.move(rnd, t, p, 0.016); return s; };

test('power for a well of 10 kT', () => { near(P.powerFor(25e-9, 10), 1.15, 0.01); near(P.powerFor(110e-9, 10, 1.59) * 1e3, 6.9, 0.1); });
test('Stokes drag of a 1 um bead', () => { near(P.trap(1e-6, 1).drag * 1e9, 9.42, 0.01); near(P.trap(1e-6, 1).drag * 10e-6 * 1e12, 0.094, 0.001); });
test('power climbs as 1 / size cubed', () => near(P.powerFor(25e-9, 10) / P.powerFor(50e-9, 10), 8, 1e-9));
test('force is the slope of the energy', () => { const t = P.trap(60e-9, 0.5), x = 0.1e-6, z = 0.2e-6, h = 1e-11, U = (a, b) => -t.depth * P.intensity(t, a * a, b), f = P.force(t, x, 0, z, []); near(f[0] / (-(U(x + h, z) - U(x - h, z)) / 2 / h), 1, 1e-5); near((f[2] - t.push * P.intensity(t, x * x, z)) / (-(U(x, z + h) - U(x, z - h)) / 2 / h), 1, 1e-5); });
test('the bead rests a little beyond the focus; with a small aperture it is pushed away', () => { const r = P.restBeyond(P.trap(90e-9, 0.3)); assert.ok(r > 0 && r < 0.4 * P.trap(90e-9, 0.3).zR, String(r)); assert.equal(P.restBeyond(P.trap(90e-9, 0.3, 0.5)), null); });
test('jitter of a held bead gives back the stiffness', () => { const rnd = random(2), t = P.trap(60e-9, 0.2); let s = 0, n = 0; const p = [0, 0, 0]; for (let i = 0; i < 4000; i++) { P.move(rnd, t, p, 0.002); s += p[0] ** 2; n++; } console.log('depth', (t.depth / P.KT).toFixed(1)); near(P.KT / (s / n) / t.stiff, 1, 0.3); });
test('small steps and the spring law agree on the jitter', () => { const rnd = random(4), t = P.trap(60e-9, 0.25), q = { ...t, depth: t.depth }; assert.ok(t.depth / P.KT > 25); let a = 0, b = 0; const p = [0, 0, 0], F = []; const h = t.tau / 12, m = h / t.drag, s = Math.sqrt(2 * t.D * h); for (let i = 0; i < 400000; i++) { P.force(q, p[0], p[1], p[2], F); for (let c = 0; c < 3; c++) p[c] += F[c] * m + s * rnd.normal(); a += p[0] ** 2 / 400000; } const o = [0, 0, 0]; for (let i = 0; i < 20000; i++) { P.move(rnd, t, o, 0.01); b += o[0] ** 2 / 20000; } near(a / b, 1, 0.2); });
test('at full power a visitor loses 20 nm beads at once and holds 32 nm beads', () => {
  const rnd = random(9), T = {}; for (const d of [20, 23, 25, 27, 30, 32]) { const a = [1, 2, 3].map(() => hold(rnd, d, 1.5, 10)); T[d] = a; } console.log('held for, s:', Object.entries(T).map(([d, a]) => `${d} nm ${a.map((v) => v.toFixed(2)).join('/')}`).join('; '));
  assert.ok(Math.max(...T[20]) < 2); assert.ok(Math.min(...T[32]) >= 10);
});
