import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/ritter-1801.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
function random(a) { const r = () => { a = (a * 16807) % 2147483647; return a / 2147483647; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; }
test('fastest at half an inch, nothing from one and a half inches, next to nothing in the red', () => { let b = 0, at = 0; for (let x = -4; x < 3; x += 0.01) if (P.speed(x) > b) { b = P.speed(x); at = x; } near(at, 0.5, 0.011); assert.equal(P.speed(1.5), 0); assert.ok(P.speed(-2) < 1e-3); });
test('blackness only grows and stays below one; a long exposure spreads the black', () => { for (const x of [-1, 0, 0.5, 1]) { assert.ok(P.black(x, 5) < P.black(x, 20)); assert.ok(P.black(x, 60) <= 1); } assert.ok(P.black(0, 30) / P.black(0.5, 30) > P.black(0, 2) / P.black(0.5, 2)); });
test('four papers, middle of the darkest part: half an inch within the error', () => {
  const r = random(11), xs = P.slices(), v = []; for (let k = 0; k < 4; k++) { const s = P.shade(P.paper(r), 5), top = Math.max(...s), d = xs.filter((_, i) => s[i] > 0.85 * top); v.push(d.reduce((a, b) => a + b, 0) / d.length); }
  const q = P.mean(v); near(q.m, 0.5, 2.5 * q.err); assert.ok(q.err < 0.1);
});
