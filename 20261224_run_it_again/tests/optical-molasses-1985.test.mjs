import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/optical-molasses-1985.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('Doppler limit 240 microkelvin at half a line width', () => { near(P.doppler(-0.5), 240, 0.5); assert.ok(P.doppler(-0.3) > P.doppler(-0.5) && P.doppler(-1) > P.doppler(-0.5)); assert.equal(P.doppler(0.1), Infinity); });
test('one photon: 2.95 cm/s and 2.40 microkelvin', () => { near(P.recoil().speed, 2.95, 0.01); near(P.recoil().T, 2.4, 0.01); });
test('speeds: 29.5 cm/s at 240, 12.5 at 43 microkelvin; rise 4.4 mm', () => { near(P.spread(240), 29.5, 0.1); near(P.spread(43), 12.5, 0.1); near(P.spread(240) ** 2 / (2 * P.G) * 10, 4.4, 0.05); });
test('the beams push against the motion only below the line', () => { assert.ok(P.drag(20, -0.5) < 0 && P.drag(-20, -0.5) > 0 && P.drag(20, 0.5) > 0); near(P.drag(0, -0.5), 0, 1e-12); });
test('share kept: all at first, falling, less when hotter', () => { assert.equal(P.kept(0, 240), 1); for (let t = 2; t < 40; t += 2) assert.ok(P.kept(t, 240) < P.kept(t - 2, 240)); assert.ok(P.kept(12, 500) < P.kept(12, 240)); });
test('long flights: volume over spread cubed, less the fall', () => { const t = 40, T = 240, s = P.spread(T) * t / 1000, d = P.G * (t / 1000) ** 2 / 2; near(P.kept(t, T) / (P.VOLUME / ((2 * Math.PI) ** 1.5 * s ** 3) * Math.exp(-d * d / (2 * s * s))), 1, 0.35); });
test('careful visitor: eight shots of 3000 atoms give 240 microkelvin within the stated error', () => {
  const wob = [0.9, -1.1, 0.4, 1.2, -0.7, -0.3, 0.8, -1], p = [4, 7, 10, 13, 16, 20, 25, 30].map((t, i) => { const f = P.kept(t, 240), e = Math.sqrt(f * (1 - f) / 3000 + 0.015 ** 2); return [t, f + wob[i] * e, e]; });
  let best = 0, m = 1e9; for (let T = 60; T < 800; T += 5) { const q = P.misfit(p, T); if (q < m) { m = q; best = T; } } const e = P.margin(p, best); assert.ok(e > 2 && e < 40, String(e)); near(best, 240, 3 * e);
});
