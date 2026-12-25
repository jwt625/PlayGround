import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/strickland-mourou-1985.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('grating pair: 64.2 and 3.2 ps per nm at 1700 and 1200 lines', () => { near(P.delay(250, 1700), 64.2, 0.05); near(P.delay(250, 1200), 3.2, 0.02); });
test('at 25 cm the stretch is undone', () => { near(P.squeezed(250), 1.5, 0.2); assert.ok(P.squeezed(245) > 5 && P.squeezed(255) > 5); });
test('2 mJ: 6.7 MW stretched, 1 GW in 2 ps', () => { near(P.peak(2, 300), 6.67, 0.01); near(P.peak(2, 2), 1000, 1e-9); });
test('shortest pulse for 4 nm is 0.42 ps', () => near(P.limit(), 0.42, 0.005));
test('squeezed first the glass breaks at a fraction of 2 mJ; stretched it holds at 5 mJ', () => { assert.ok(P.peak(0.1, P.inside('compress', 250)) > P.BREAK); assert.ok(P.peak(5, P.inside('amplify', 250)) < P.BREAK); });
test('camera adds its own 2 ps', () => near(P.seen(1.5), 2.5, 1e-9));
test('2 mJ shots over the grating distance, widths read to 5 percent: shortest near 25 cm, 0.7 to 0.9 GW', () => {
  const e = [0.05, -0.05, 0.03, -0.03, 0.04, -0.04], shots = [240, 245, 249, 250, 252, 258].map((d, i) => [d, P.seen(P.squeezed(d)) * (1 + e[i])]).sort((a, b) => a[1] - b[1]);
  near(shots[0][0], 250, 1); near(P.peak(2, shots[0][1]) / 1000, 0.8, 0.1);
});
test('red comes later through the gratings, and later still further apart', () => assert.ok(P.delay(300) > P.delay(200) && P.delay(200) > 0));
