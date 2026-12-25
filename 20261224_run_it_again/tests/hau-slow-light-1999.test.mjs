import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/hau-slow-light-1999.physics.js';
import { readFileSync } from 'node:fs';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const random = (seed) => { let a = seed; const r = () => { a = (a * 1103515245 + 12345) % 2147483648; return a / 2147483648; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; };
test('229 um in 7.05 us is 32.5 m/s, error 0.48', () => { near(229 / 7.05, 32.48, 0.01); near(32.48 * Math.hypot(3 / 229, 0.05 / 7.05), 0.48, 0.01); });
test('the model passes through the shown pulse and the slowest one', () => { near(P.speed(12, P.density(450)), 32.48, 0.01); near(P.speed(12, P.density(50)), 17, 0.01); near(P.density(435), 5, 1e-9); });
test('speed grows with the coupling beam and falls with density', () => { near(P.speed(52, 5) / P.speed(12, 5), 52 / 12, 1e-9); near(P.speed(12, 5) / P.speed(12, 10), 2, 1e-9); });
test('17 m/s is 1.76e7 times slower; the pulse shrinks from 749 m to 42.5 um', () => { near(P.C / 17 / 1e7, 1.76, 0.01); near(P.C * 2.5e-6, 749, 1); near(17 * 2.5, 42.5, 1e-9); });
test('no coupling, no light; with it a weaker, longer pulse', () => { assert.ok(P.through(0, 0).height < 1e-27); const o = P.through(7.05, 12); assert.ok(o.height > 0.05 && o.height < 0.5 && o.s > P.S0); near(P.through(0, 12).height, 1, 1e-12); });
test('the delay gathers from 0 to 1 across the cloud', () => { near(P.gathered(-400, 200), 0, 1e-4); near(P.gathered(0, 200), 0.5, 1e-6); near(P.gathered(400, 200), 1, 1e-4); });
test('five clouds at 50 nK, read from noisy traces, give 17 m/s within 1.5', () => {
  const r = random(77), v = []; for (let k = 0; k < 5; k++) { const c = P.cloud(50, 12, r), t = P.trace(c, r); let a = 0, b = 0; for (const [x, y] of t) if (Math.abs(x - c.delay) < 3.5) { a += x * y; b += y; } v.push((c.L + 3 * r.normal()) / (a / b)); }
  near(v.reduce((a, b) => a + b) / 5, 17, 1.5);
});
test('the facts file is complete', () => { const m = JSON.parse(readFileSync(new URL('../web/x/hau-slow-light-1999.json', import.meta.url))); for (const k of ['title', 'question', 'steps', 'published', 'sources']) assert.ok(m[k]); });
