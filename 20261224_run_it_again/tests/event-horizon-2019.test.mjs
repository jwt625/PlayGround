import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/event-horizon-2019.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
function random(seed) { let a = seed; const r = () => { a = (a * 1103515245 + 12345) % 2147483648; return a / 2147483648; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; }
const SIX = Object.keys(P.SITES);
test('1.3 mm over 10,700 km is 25.06 uas and 8.23 Gl', () => { near(P.LAMBDA / 1.07e7 / P.UAS, 25.06, 0.01); near(1.07e7 / P.LAMBDA / 1e9, 8.23, 0.01); });
test('the longest pair on M87 spans about 10,700 km', () => { let m = 0; for (let h = 0; h <= P.HOURS; h += 0.05) for (const a of SIX) for (const b of SIX) if (P.canSee(a, h) && P.canSee(b, h)) m = Math.max(m, Math.hypot(...P.baseline(a, b, h))); near(m * P.LAMBDA * 1e6, 10700, 250); });
test('the South Pole never sees M87', () => { for (let h = 0; h < 24; h += 0.5) assert.ok(P.height('pole', h) < 0); });
test('first zero of a thin ring: 46 uas at 3.43 Gl, 42 uas at 3.76 Gl', () => { near(P.thinRing(3.43), 46, 0.1); near(P.thinRing(3.76), 42, 0.1); });
test('Bessel functions', () => { near(P.bessel(0, 2.404826), 0, 1e-6); near(P.bessel(1, 1), 0.440051, 1e-5); near(P.bessel(0, 0), 1, 1e-12); });
test('a thick ring of 42 uas has its minimum near 3.4 Gl', () => { let z = 2; while (P.ring(z, 42, 20) > 0) z += 0.005; near(z, 3.43, 0.05); });
test('mass and shadow: 42 uas gives 6.5; 6.5 gives a shadow of 39.7 uas; 6.2 and 3.5 give 37.6 and 21.3', () => { near(P.mass(42), 6.5, 0.02); near(P.shadow(6.5), 39.7, 0.1); near(P.shadow(6.2), 37.6, 0.4); near(P.shadow(3.5), 21.3, 0.2); });
test('two nights with all sites give the ring within 3 uas', () => { const d = [1, 2].map((s) => { const r = random(s * 7919); return P.fit(P.scans(SIX, 0, P.HOURS, P.night(r), r)).d; }); near(d.reduce((a, b) => a + b) / 2, 42, 3); });
test('the image shows a ring, dark in the middle and brightest in the south', () => {
  const r = random(5), im = P.imager(P.scans(SIX, 0, P.HOURS, P.night(r), r)); for (let k = 0; k < 150; k++) im.step();
  const at = (x, y) => im.I[Math.round(y / 3 + 19.5) * 40 + Math.round(x / 3 + 19.5)], mean = [0, 1, 2, 3].map((k) => at(21 * Math.cos(k * Math.PI / 2), 21 * Math.sin(k * Math.PI / 2)));
  assert.ok(at(0, 0) < 0.5 * Math.min(...mean)); assert.ok(mean[1] > 1.5 * mean[3]); assert.ok(at(0, 48) < 0.3 * mean[1]);
});
