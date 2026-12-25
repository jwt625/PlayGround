import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/newton-rings-1704.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('his fifth dark ring gives 1/88739 inch', () => near(1 / (P.thickness((8 / 79) * P.INCH) / P.INCH / 5), 88739.2, 0.5));
test('and from 1/5 inch on the glass, corrected to upright light, about 1/88952 inch', () => { const d = P.INCH / 5; near(P.INCH * 1e6 / P.step([[5, d], [0, 0]]).air, 88952, 10); });
test('fifth dark ring for 570.8 nm', () => near(P.darkRing(5, 570.8), 5.137, 0.002));
test('squares go as 2, 4, 6 and 1, 3, 5: dark and bright', () => { for (let m = 1; m < 7; m++) { near(P.reflected(P.thickness(P.darkRing(m, 550) / 2), 550), 0, 1e-9); near(P.reflected(P.thickness(P.darkRing(m - 0.5, 550) / 2), 550), 1, 1e-9); } });
test('looking at 60 degrees widens the rings by 14 to 10', () => near(P.darkRing(1, 550, 60) / P.darkRing(1, 550), 1.414, 0.001));
test('pressing: flat contact, no jump at its edge, the free shape far away', () => { const g = { spot: 0.5 }; assert.equal(P.thickness(0.4, g), 0); near(P.thickness(0.5001, g), 0, 1e-9); near(P.thickness(20, g) + 0.25 / P.RADIUS - 20 ** 2 / P.SPHERE, 0, 3e-6); });
test('daylight: black at contact, white average in thick air', () => { near(P.colour(0)[3], 0, 1e-12); near(P.colour(0.02)[3], 0.5, 0.06); });
const rings = (g, n) => { const r = []; let a = 1, b = 1; for (let i = 1; i < 6000 && r.length < n; i++) { const c = P.colour(P.thickness(i / 1000, g), P.TILT)[3]; if (i > 400 && b < a && b <= c) r.push(2 * (i - 1) / 1000); a = b; b = c; } return r; };
test('a careful visitor measures the step of air, touching or with dust between', () => {
  const err = [0.03, -0.02, 0.02, -0.03, 0.01], T = (d) => d.map((v, i) => [i + 1, v * P.SHRINK + err[i]]);
  const a = P.step(T(rings({}, 5))); near(a.air, 281, 9); assert.ok(a.err < 8);
  near(P.step(T(rings({ gap: 0.00006 }, 5))).air, 281, 12);
});
