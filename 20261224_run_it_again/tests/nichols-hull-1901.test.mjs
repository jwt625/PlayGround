import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/nichols-hull-1901.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('their energy of 1901 gives 1.33e-4 dyne', () => near(P.push(0.208) * 1e4, 1.33, 0.005));
test('sunlight on a perfect mirror: 9.08e-5 dyne per square centimetre', () => near(P.push(0.1361, 1) * 1e5, 9.08, 0.01));
test('the beam holds the balance at 22.5 mm', () => near(P.steady(P.push(P.POWER)), 22.5, 0.2));
test('6 seconds of light: first throw near their factor 1.357, below the undamped 1.414', () => near(P.throwFactor(6), 1.357, 0.03));
test('light left on: 1 + root of 0.783', () => near(P.throwFactor(20), 1.885, 0.005));
test('swings shrink to 0.783 of the one before', () => { const s = [1, 0], e = []; let v = 0; for (let t = 0; t < 70; t += 0.01) { P.swing(s, 0, 0.01); if (v * s[1] < 0) e.push(Math.abs(s[0])); v = s[1]; } near(e[2] / e[0], 0.783, 0.004); });
test('gas: from a small part of the push to about six times it, with a change of sign', () => { assert.ok(P.gasShare(0.03) > 5 && P.gasShare(1.5) < -0.5 && Math.abs(P.gasShare(16)) < 0.1); });
const shoot = (mmHg, face, vane, on, watt = P.POWER) => { const s = [0, 0]; let g = 0, best = 0; for (let t = 0; t < 16; t += 0.02) { const lit = t < on; g = P.warm(g, lit, 0.02); P.swing(s, vane * P.steady(P.push(watt)) * ((lit ? 1 : 0) + face * P.gasShare(mmHg) * g), 0.02); if (Math.abs(s[0]) > Math.abs(best)) best = s[0]; else if (t > 4) break; } return Math.abs(best); };
test('low gas pressure spoils a long exposure', () => assert.ok(shoot(0.05, 1, 1, 60) > 1.3 * P.steady(P.push(P.POWER)) * P.throwFactor(20)));
test('careful visitor: both vanes, both faces, short light, then the silver disc', () => {
  const th = [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([f, v], i) => shoot(16, f, v, 6) + [0.4, -0.3, 0.2, -0.5][i]), F = th.reduce((s, v) => s + P.forceFrom(v), 0) / 4;
  const slope = (P.warming(P.POWER, 5) - P.warming(P.POWER, 0)) / 5; near(F / P.push(P.powerFrom(slope)), 1, 0.05);
});
