import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/kerr-1875.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('nitrobenzene, 10 cm, 1e6 V/m: 2.765 rad and 0.965 of the light; none at 0 and 90 degrees', () => { const d = P.phaseOf(4.4e-12, 0.1, 1e6); near(d, 2.765, 1e-3); near(P.passed(45, d / P.DEG), 0.965, 1e-3); near(P.passed(0, 158), 0, 1e-12); near(P.passed(90, 158), 0, 1e-12); near(P.phaseOf(4.4e-12, 0.1, 1.066e6), Math.PI, 2e-3); });
test('double voltage, four times the phase; reversed, the same', () => { near(P.settled('cs2', 100) / P.settled('cs2', 50), 4, 1e-12); assert.equal(P.settled('glass', -60), P.settled('glass', 60)); });
test('signs as Kerr gave them: stretch the strip for glass, squeeze it for carbon disulphide', () => { const at = (k) => -P.settled(k, 100) / P.PER_UNIT; assert.ok(at('glass') > 0 && at('oil') > 0 && at('cs2') < 0); near(P.passed(45, P.settled('glass', 100) + at('glass') * P.PER_UNIT), 0, 1e-20); });
test('drawn swings averaged over a wave give the same light as the formula', () => { for (const phi of [0, 45, 90, 20]) for (const d of [0, 70, 160, -110]) { let s = 0; for (let i = 0; i < 360; i++) s += P.through2(phi, P.swing(phi, d, i * P.DEG)) ** 2 / 180; near(s, P.passed(phi, d), 1e-9); } });
test('glass: little after 1 s, nearly all after 30 s, any step size', () => { const g = P.settled('glass', 100); near(P.follow(0, g, 30, 10) / g, 0.95, 0.001); near(P.follow(P.follow(0, g, 1, 10), g, 1, 10), P.follow(0, g, 2, 10), 1e-9); assert.ok(P.passed(45, P.follow(0, g, 1, 10)) < 0.01); assert.equal(P.follow(0, 5, 0.01, 0), 5); });
test('no result without a zero or with too few voltages', () => { assert.equal(P.power(P.shifts([100, 70, 50].map((volts) => ({ kind: 'cs2', volts, strip: -volts })))), null); assert.equal(P.power(P.shifts([0, 100, 100, 50].map((volts) => ({ kind: 'cs2', volts, strip: -volts })))), null); });
test('settings read to one step give the power within its error, most of the time', () => {
  let s = 7, ok = 0; const r = () => (s = (s * 16807) % 2147483647) / 2147483647, N = 400;
  for (let i = 0; i < N; i++) { const own = 20 * r() - 10, notes = [0, 100, 70, 50].map((volts) => ({ kind: 'cs2', volts, strip: Math.round(-(P.settled('cs2', volts) + own) / P.PER_UNIT + 2 * r() - 1) })), f = P.power(P.shifts(notes)); near(f.v, 2, 0.35); if (Math.abs(f.v - 2) <= 2 * f.err) ok++; }
  assert.ok(ok > 0.93 * N, `${ok}`);
});
