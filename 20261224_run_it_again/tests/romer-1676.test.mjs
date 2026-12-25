import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/romer-1676.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('light time for one and two astronomical units', () => { near(P.lightTime(1), 499.005, 0.001); near(P.lightTime(2) / 60, 16.633, 0.001); });
test('calendar and Julian date agree', () => { near(P.julian(2000, 1, 1, 12), 2451545, 1e-9); const c = P.calendar(P.julian(1676, 11, 9, 17.5)); assert.deepEqual([c.y, c.m, c.d], [1676, 11, 9]); near(c.h, 17.5, 1e-4); });
test('distances to Jupiter in 1676', () => { for (const [m, d, r] of [[7, 8, 4.138], [8, 7, 4.255], [8, 14, 4.316], [8, 23, 4.411], [11, 9, 5.531], [11, 16, 5.621]]) near(P.geometry(P.julian(1676, m, d, 12)).dist, r, 0.012); });
test('sundial minus mean time', () => { near(P.sundial(P.julian(1676, 8, 7, 12)) / 60, -5.0, 0.3); near(P.sundial(P.julian(1676, 11, 9, 12)) / 60, 15.7, 0.3); });
test('eclipses return every 42.48 h on average', () => { const a = P.anchor1676(), e = P.eclipses(a, a - 2000, a + 2332.6); near((e.at(-1) - e[0]) / (e.length - 1) * 24, 42.4767, 0.002); });
test('the emersion of 7 August 1676 at 9 h 44 min 50 s by the Sun is met within 3 min', () => {
  const q = P.season().find((s) => { const c = P.calendar(P.toParis(s.seen)); return c.m === 8 && c.d === 7; });
  const h = P.calendar(P.toParis(q.seen)).h * 60 + P.sundial(q.seen) / 60; near(h, 21 * 60 + 44.83, 3);
});
test('Io brightens from nothing to full in a few minutes, half way at the edge', () => { near(P.brightness(0), 0.5, 1e-9); assert.equal(P.brightness(-200), 0); near(P.brightness(200), 1, 1e-9); });
test('Io comes out clear of the disc after opposition, hidden behind it at opposition or before', () => { near(P.ioPlace(0, 0), 1, 1e-9); assert.ok(P.ioPlace(0, 9) > 1.8); assert.ok(P.ioPlace(0, -3) < 1); });
test('careful readings on five nights give the crossing time within the stated error', () => {
  const s = P.season(), pick = [0, 3, 6, 9, s.length - 1].map((i) => s[i]), err = [15, -20, 10, -12, 18];
  const obs = pick.map((q, i) => q.seen * 86400 - 40 + err[i]), shift = obs[0] - pick[0].at * 86400;
  const f = P.line(pick.map((q, i) => [q.dist, (obs[i] - q.at * 86400 - shift) / 60]));
  near(2 * f.slope, 16.63, 3 * 2 * f.err); assert.ok(2 * f.err < 1);
});
