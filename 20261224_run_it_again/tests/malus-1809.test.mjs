import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/malus-1809.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
// repeatable normal deviates without the page
let a = 7; const u = () => (a = (a * 16807) % 2147483647) / 2147483647, normal = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
test('his printed angle between the plates in the dark: 70 deg 22.6 min', () => near(P.between(54 + 35 / 60, 90), 70.376, 2e-3));
test('at the special angle: a quarter at 60 degrees, half at 45, nothing at 90', () => {
  const b = P.brewster(), I = (f) => P.twice(b, f) / P.twice(b, 0); near(b, 56.31, 0.01); near(I(60), 0.25, 1e-9); near(I(45), 0.5, 1e-9); near(I(90), 0, 1e-12);
});
test('straight on, both directions reflect alike: 4 percent at index 1.5', () => { near(P.fresnel(0).s, 0.04, 1e-9); near(P.fresnel(0.01).p, 0.04, 1e-6); });
test('away from the special angle the dark is not dark', () => { assert.ok(P.seen(45, 90) / P.seen(45, 0) > 0.15); assert.ok(P.seen(56.3, 90) < 0.004); assert.ok(P.seen(52, 90) > 3 * P.seen(56.3, 90)); });
test('light turned right round comes back the same twice per turn', () => near(P.seen(50, 30), P.seen(50, 210), 1e-12));
test('readings matched to 5 percent, plates two degrees off, give the power within its error', () => {
  const f = P.power([0, 15, 30, 40, 50, 60, 70, 75].map((q) => [q, P.seen(54.5, q) * (1 + 0.05 * normal())])); near(f.k, 2, 0.12); assert.ok(f.err < 0.1);
});
test('taken at 45 degrees incidence the power comes out far too small', () => assert.ok(P.power([0, 15, 30, 45, 60, 75].map((q) => [q, P.seen(45, q)])).k < 1.5));
