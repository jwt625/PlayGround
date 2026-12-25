import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/zeeman-1896.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('shift at 1 tesla: 0.1621 angstrom; grating: 0.173 mm per angstrom', () => { near(P.shift(1), 0.1621, 1e-4); near(P.DISPERSION, 0.173, 5e-4); });
test('a period changed by 1 in 40 000 at 10 000 gauss gives 1.60', () => near(P.chargeToMass(5893 / 40000, 1), 1.6, 0.01));
test('the simple shift gives back the modern ratio 1.7588', () => near(P.chargeToMass(P.shift(0.7), 0.7), 1.7588, 1e-3));
test('field: 1 tesla at 27 A, none without current', () => { near(P.field(27), 1, 1e-12); near(P.field(0), 0, 0); });
test('the line keeps its light and its middle', () => { for (const l of ['D1', 'D2']) { let a = 0, m = 0, b = 0; for (let x = -2; x <= 2; x += 0.01) { a += P.profile(l, x, 1); m += x * P.profile(l, x, 1); b += P.profile(l, x, 0); } near(a / b, 1, 1e-6); near(m / a, 0, 1e-9); } });
test('field towards the observer moves the anticlockwise light to shorter waves; reversed, to longer', () => { assert.ok(P.profile('D1', -0.2, 1, 1) > 0.9 * P.profile('D1', 0, 0) && P.profile('D1', 0.2, 1, 1) < 0.01); assert.ok(P.profile('D1', 0.2, 1, -1) > 0.9); });
test('no dark gap opens at 27 A: the lines only widen', () => { for (const l of ['D1', 'D2']) { let max = 0; for (let x = 0; x < 1; x += 0.01) max = Math.max(max, P.profile(l, x, 1)); assert.ok(P.profile(l, 0, 1) > 0.75 * max, `${l} ${P.profile(l, 0, 1) / max}`); } });
// edges taken where the light has sunk to a fixed faint level, set to 0.002 mm
for (const level of [0.02, 0.04, 0.1]) test(`edges read at ${level} of the full light give the right size`, () => {
  let k = 0; const e = [2, -1, 1, -2, 1, 2, -2, 0], r = [], full = { D2: 1, D1: 0.6 };
  for (const amp of [0, 27]) for (const line of ['D2', 'D1']) { let x = 1.5; while (full[line] * P.profile(line, x, P.field(amp)) < level) x -= 0.0005; for (const side of ['left', 'right']) r.push({ line, side, amp, mm: ((line === 'D1' ? P.GAP : 0) + (side === 'left' ? -x : x)) * P.DISPERSION + 0.001 * e[k++] }); }
  const q = P.result(r); near(q.gap, 5.97 * P.DISPERSION, 0.003); console.log(level, q.value.toFixed(2), 'one part in', (q.gap / q.shift).toFixed(1)); assert.ok(q.value > 1.1 && q.value < 2.1);
});
