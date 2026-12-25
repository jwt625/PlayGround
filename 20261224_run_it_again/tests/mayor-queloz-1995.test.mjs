import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/mayor-queloz-1995.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
function random(a) { const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; }
test('the Sun pulled by Jupiter moves at 12.5 m/s, the paper says 13', () => near(P.leastMass(4332.6, 12.46), 1, 0.005));
test('published period and swing give the published mass, distance and orbit of the star', () => { near(P.leastMass(4.2293, 59), 0.47, 0.005); near(P.distance(4.2293), 0.05, 0.002); near(59 * 4.2293 * 86400 / (2 * Math.PI) / 1e5, 34, 0.5); });
test('the printed mass function implies a star of one solar mass', () => { const f = 4.2293 * 86400 * 59 ** 3 / (2 * Math.PI * P.G) / P.SUN; near(f / 1e-10, 0.91, 0.02); near(Math.sqrt((0.47 * P.JUPITER / P.SUN) ** 3 / 0.91e-10), 1, 0.02); });
test('greatest velocity at the printed time; an approaching star shifts lines to the blue', () => { near(P.velocity(P.ORBIT.top), -33196, 1e-6); near(P.velocity(P.ORBIT.top + P.ORBIT.period / 2), -33314, 1e-6); assert.ok(P.shifted(520, -33) < 520); });
test('the calendar starts on 1995-07-01', () => near(Date.UTC(1995, 6, 1) / 864e5 + 2440587.5, P.START, 0));
test('light noise alone gives about 2.4 m/s, without bias', () => { const r = random(7), e = Array.from({ length: 30 }, () => 1000 * (P.dip(P.correlate(-33.2, r)).middle + 33.2)), m = e.reduce((a, b) => a + b) / 30, s = Math.sqrt(e.reduce((a, b) => a + (b - m) ** 2, 0) / 29); near(m, 0, 1.8); near(s, 2.4, 0.9); });
test('two runs of eight nights and a search for the smallest scatter give the mass', () => {
  const r = random(3), obs = []; for (const a of [0, 40]) for (let n = a; n < a + 8; n++) obs.push(P.observe(P.START + n + r() / 8, r));
  const ref = P.START + 24; let best = { scatter: 1e9 };
  for (let p = 2; p <= 10; p += 0.01) for (let f = 0; f < 1; f += 0.04) for (const k of [40, 50, 60, 70]) { const j = P.judge(obs, p, k, ref + f * p); if (j.scatter < best.scatter) best = { ...j, p, f, k }; }
  const { p: p0, f: f0, k: k0 } = best; for (let p = p0 - 0.02; p < p0 + 0.02; p += 0.0025) for (let f = f0 - 0.04; f < f0 + 0.04; f += 0.005) for (let k = k0 - 10; k < k0 + 10; k++) { const j = P.judge(obs, p, k, ref + f * p); if (j.scatter < best.scatter) best = { ...j, p, f, k }; }
  near(best.p, 4.2293, 0.04); near(best.scatter, 13, 6); near(P.leastMass(best.p, best.k), 0.47, 3 * best.dm); assert.ok(best.dm > 0.015 && best.dm < 0.07);
});
