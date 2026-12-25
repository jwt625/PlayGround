import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/gabor-hologram-1948.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const n = 256, field = 0.8, d = field / n, at = [0, 0], one = new Float64Array(n * n).fill(1), dust = P.speck(n, field, at), wave = P.atPlate(one, dust, n, field), I = P.expose(wave, { source: 0, coherence: 1e9, n, field });
const mid = (n / 2) * n + n / 2;
test('transform there and back', () => { const a = Float64Array.from({ length: 64 }, (_, i) => Math.sin(i * i)), b = new Float64Array(64), c = a.slice(); P.fft2(a, b, 8); P.fft2(a, b, 8, true); a.forEach((v, i) => near(v, c[i], 1e-12)); });
test('ring formula by hand: 546.1 nm, 50 mm', () => { near(Math.sqrt(2 * P.LAMBDA * 50), 0.2337, 1e-4); near(P.fromRings([[1, 0.2337], [4, 0.4674]]).z, 50, 0.02); });
test('coherence: about 200 fringes', () => near(P.COHERENCE / P.LAMBDA, 183, 0.5));
test('light is kept on the way', () => { const s = wave[0].reduce((q, v, i) => q + v * v + wave[1][i] ** 2, 0), t = dust.reduce((q, v) => q + v * v, 0); near(s / t, 1, 1e-9); });
const radial = (I, r) => { let s = 0; for (let k = 0; k < 64; k++) { const a = k / 64 * 2 * Math.PI, x = n / 2 + r / d * Math.cos(a), y = n / 2 + r / d * Math.sin(a), i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, f = (p, q) => I[q * n + p]; s += (1 - v) * ((1 - u) * f(i, j) + u * f(i + 1, j)) + v * ((1 - u) * f(i, j + 1) + u * f(i + 1, j + 1)); } return s / 64; };
const rings = (I, want = 5) => { const r = [], h = 0.001; for (let q = 0.03; r.length < want && q < 0.3; q += h) if (radial(I, q) < radial(I, q - h) && radial(I, q) <= radial(I, q + h)) r.push([r.length + 1, q]); return r; };
test('dark rings of a speck give its distance', () => { const f = P.fromRings(rings(I)); near(f.z, P.SPECK, 0.15); });
test('and still do with the lamp and pinhole as they were', () => { const f = P.fromRings(rings(P.expose(wave, { n, field }))); near(f.z, P.SPECK, 0.2); });
test('relit, the speck is darkest at its own distance, with a twin at the mirror place', () => {
  const plate = P.print(I, n), c = (z) => P.look(plate, z, n, field)[mid], zs = [5.8, 6.3, 6.8, 7.3, 7.8], v = zs.map(c); assert.equal(v.indexOf(Math.min(...v)), 2, String(v)); near(c(-P.SPECK), c(P.SPECK), 1e-6); assert.ok(c(P.SPECK) < 0.6 && c(0) > 0.7);
});
test('a source too large washes the rings out', () => { const depth = (s) => { const q = P.expose(wave, { source: s, n, field }); return radial(q, 0.21) - radial(q, 0.193); }; assert.ok(Math.abs(depth(0.03)) < 0.5 * Math.abs(depth(0.0027))); });
