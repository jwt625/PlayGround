import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/fraunhofer-1814.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`), S = P.SEC;
const D = 589.29, i = P.evenIncidence(P.index(D)), at = (nm, q = i) => P.bend(q, P.index(nm));
const look = (nm, o = {}) => { const step = 0.5 * S, count = 401, from = at(nm, o.i ?? i) - 200 * step, v = P.view({ i, slit: 15 * S, from, step, count, ...o }); return Array.from({ length: count }, (_, k) => v.rgb[3 * k] + v.rgb[3 * k + 1] + v.rgb[3 * k + 2]); };
const dips = (v, sign = 1) => { const r = []; for (let k = 3; k < v.length - 3; k++) if (sign * v[k] < sign * v[k - 1] && sign * v[k] <= sign * v[k + 1]) r.push(k); return r; };
const contrast = (v) => 1 - Math.min(...v) / Math.max(...v);
test('glass F2 at the d line: catalogue 1.62004', () => near(P.index(587.5618), 1.62004, 1e-4));
test('telescope blur at 589 nm: 5.06 seconds', () => near(P.lensBlur(589) / S, 5.06, 0.01));
test('least bending gives the index', () => near(P.indexFrom(at(D), i), P.index(D), 1e-9));
test('at equal angles the slit stays in focus, one degree off it does not', () => { near(P.focusBlur(i, P.index(D)) / S, 0, 1e-6); assert.ok(P.focusBlur(i + P.DEG, P.index(D)) / S > 30); });
test('a slit of 15 seconds shows D as two lines with a bright gap, 60 seconds does not', () => { const v = look(D), k = dips(v); assert.equal(k.length, 2, String(k)); near((k[1] - k[0]) * 0.5, (at(588.995) - at(589.592)) / S, 4); assert.equal(dips(look(D, { slit: 60 * S })).filter((q) => q > 150 && q < 250).length < 2, true); });
test('a wide slit all but hides the line F', () => { const q = P.evenIncidence(P.index(486.134)), a = contrast(look(486.134, { i: q })), b = contrast(look(486.134, { i: q, slit: 60 * S })); assert.ok(b < 0.5 * a, `${b} ${a}`); });
test('the lamp shines where D is dark: middle of the pair in both', () => {
  const a = dips(look(D)), b = look(D, { lamp: true }), t = b.reduce((q, v) => q + v, 0), m = b.reduce((q, v, k) => q + v * k, 0) / t; assert.ok(b[Math.round(m)] < 0.9 * Math.max(...b)); near((a[0] + a[1]) / 2, m, 2);
});
test('lines lie from red to violet in order of bending', () => { for (let k = 1; k < P.LINES.length; k++) assert.ok(at(P.LINES[k][1]) > at(P.LINES[k - 1][1])); });
