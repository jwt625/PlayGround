import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/zernike-phase-contrast-1934.physics.js';

const near = (a, b, e, m = '') => assert.ok(Math.abs(a - b) <= e, `${m} ${a} is not within ${e} of ${b}`), Q = Math.PI / 2;
function random(a) { return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const cell = P.cell(random(1934)), F = P.spectrum(cell), spread = (I) => { let a = 0, b = 0; for (const v of I) { a += v; b += v * v; } a /= I.length; return Math.sqrt(b / I.length - a * a) / a; };

test('exact brightness of a small detail', () => { near(P.relative(0.1), 1.21, 1e-3); near(P.relative(0.1, 1, -1), 0.81, 1e-3); near(P.relative(0.3), 1.68, 2e-3); near(P.relative(0.3, 1, -1), 0.498, 1e-3); near(P.relative(0.1, 0.5), 1.439, 1e-3); near(P.relative(0.3, 0.5), 2.539, 2e-3); });
test('the transform there and back changes nothing, and keeps the energy', () => { const re = Float64Array.from(cell), im = new Float64Array(re.length); P.transform(re, im, -1); let e = 0, s = 0; re.forEach((v, i) => { e += v * v + im[i] * im[i]; s += cell[i] ** 2; }); near(e / re.length / s, 1, 1e-9); P.transform(re, im, 1); for (let i = 0; i < re.length; i += 977) near(re[i], cell[i], 1e-12); });
test('an isolated detail in the computed image follows the exact rule', () => {
  const m = new Float64Array(P.N ** 2); for (let j = 118; j < 138; j++) for (let i = 126; i < 130; i++) m[j * P.N + i] = 0.1;
  for (const [pass, turn, s] of [[1, Q, 1], [1, -Q, -1], [0.25, Q, 1]]) { const v = P.probe(P.image(P.spectrum(m), { strip: { at: 0, pass, turn } }).I, 50, 50, 0.3) / pass; near(v - 1, P.relative(0.1, Math.sqrt(pass), s) - 1, 0.25 * Math.abs(P.relative(0.1, Math.sqrt(pass), s) - 1)); }
});
test('in focus without the strip the cell is all but invisible; with it, or out of focus, it shows', () => { const a = spread(P.image(F).I), b = spread(P.image(F, { strip: { at: 0, pass: 1, turn: Q } }).I), c = spread(P.image(F, { focus: 30 }).I), d = spread(P.image(F, { strip: { at: 14, pass: 1, turn: Q } }).I); console.log('spread of brightness', [a, b, c, d].map((v) => v.toFixed(4)).join(' ')); assert.ok(a < 0.012 && b > 8 * a && c > 3 * a); });
test('polish of one thousandth of a wave: hidden with a clear strip, plain at amplitude 1/30', () => { const G = P.spectrum(P.polished(random(3))), s = (pass) => spread(P.image(G, { strip: { at: 0, pass, turn: Q } }).I); assert.ok(s(1) < 0.012, String(s(1))); assert.ok(s(1 / 900) > 0.12, String(s(1 / 900))); });
test('a visitor who reads several clear details with both strips finds about twice the contrast', () => {
  const A = P.image(F, { strip: { at: 0, pass: 1, turn: Q } }).I, B = P.image(F, { strip: { at: 0, pass: 0.25, turn: Q } }).I, r = [[49, 43], [47, 47], [82, 80], [33, 57]].map(([x, y]) => (P.probe(B, x, y) / 0.25 - 1) / (P.probe(A, x, y) - 1)); console.log('gain', r.map((v) => v.toFixed(2)).join(' '), 'contrast', [[49, 43], [47, 47], [82, 80], [33, 57]].map(([x, y]) => (P.probe(A, x, y) - 1).toFixed(3)).join(' '));
  near(r.reduce((a, b) => a + b) / r.length, 2, 0.25);
});
