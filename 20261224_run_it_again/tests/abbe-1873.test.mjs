import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/abbe-1873.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const M = 2 * P.K + 1, step = (a, na) => P.WAVE / a / na; // distance between orders in the focal plane
// strength of a wave of the given period along direction (cx, cy), relative to the mean
const wave = (im, na, period, cx = 1, cy = 0) => { const n = P.SHOWN, px = P.pixel(na); let a = 0, b = 0, s = 0, w = 0; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const h = (0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / n)) * (0.5 - 0.5 * Math.cos(2 * Math.PI * (j + 0.5) / n)), p = 2 * Math.PI * ((i - n / 2) * cx + (j - n / 2) * cy) * px / period, v = im[j * n + i] * h; a += v * Math.cos(p); b += v * Math.sin(p); s += v; w += h; } return 2 * Math.hypot(a, b) / s; };

test('transform forth and back returns the input', () => { const r = Float64Array.from({ length: P.N }, (_, i) => Math.sin(i * i)), q = r.slice(), im = new Float64Array(P.N); P.fft(r, im, -1); P.fft(r, im, 1); for (let i = 0; i < P.N; i++) near(r[i] / P.N, q[i], 1e-12); });
test('orders of the ruled lines have the calculated positions and strengths', () => {
  const a = 24 / 0.2 / 16, sp = P.spectrum(P.object('lines', a, 0.2)); // 16 lines in the field: orders on whole samples
  for (const m of [0, 1, 2]) near(sp.re[P.K * M + P.K + 16 * m], m ? Math.sin(Math.PI * m * P.OPEN) / (Math.PI * m) : P.OPEN, 0.005);
  near(P.place(P.K + 16), step(a, 0.2), 1e-9);
});
test('550 nm and 8 um: first order at 3.94 degrees', () => near(Math.asin(P.WAVE / 8) * 180 / Math.PI, 3.94, 0.005));
const sp8 = P.spectrum(P.object('lines', 8, 0.2)), s8 = step(8, 0.2);
test('centre alone gives an even surface', () => { const n = P.SHOWN, im = P.image(sp8, { iris: s8 / 2 }).filter((_, i) => Math.hypot(i % n - n / 2, Math.floor(i / n) - n / 2) < n / 2); assert.ok((Math.max(...im) - Math.min(...im)) / Math.max(...im) < 0.05); });
test('without the first orders the lines are twice as fine', () => { const im = P.image(sp8, { covers: [-1, 1].map((m) => ({ x: m * s8, y: 0, r: s8 * 0.4 })) }); assert.ok(wave(im, 0.2, 4) > 0.8); assert.ok(wave(im, 0.2, 8) < 0.02); assert.ok(wave(P.image(sp8), 0.2, 8) > 0.8); });
test('a slit at 45 degrees turns a cross grating into diagonal lines, spacing 1 : root 2', () => { const im = P.image(P.spectrum(P.object('cross', 8, 0.2)), { slit: { x: 0, angle: Math.PI / 4, half: s8 * 0.4 } }), q = Math.SQRT1_2; assert.ok(wave(im, 0.2, 8 * q, q, q) > 0.5); assert.ok(wave(im, 0.2, 8) < 0.03); });
test('limits: 2.75 um with central light, 1.375 um with the most oblique', () => { near(P.finest(0.2), 2.75, 1e-9); near(P.finest(0.2, 1), 1.375, 1e-9); });
test('a visitor who makes the lines finer until they vanish finds half a wavelength', () => {
  const last = (na, tilt) => { let a = 4 * P.finest(na, tilt); while (wave(P.image(P.spectrum(P.object('lines', a, na), tilt)), na, a) > 0.2) a /= 1.03; return P.reduced(a * 1.03, na); };
  near(last(0.2, 0), 1, 0.05); near(last(0.2, 0.95), 0.51, 0.03); near(last(0.4, 0.95), 0.51, 0.03);
});
