import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/kao-hockham-1966.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('0.05 percent a centimetre is 217 dB/km', () => near(P.GLASS.glass.loss, 217.2, 0.1));
test('20 dB/km leaves 1 percent after 1 km; 200 dB/km after 100 m', () => { near(P.left(20, 1), 0.01, 1e-12); near(P.reach(200), 0.1, 1e-12); });
test('20 dB/km over 20 cm passes 0.99908', () => near(P.left(20, 0.0002), 0.99908, 1e-5));
test('faces drop out of the slope', () => near(P.slope([5, 20, 40].map((L) => [L, P.rod('glass', L)])).loss, P.GLASS.glass.loss, 1e-6));
test('eight readings with alternating errors give the loss within the stated error', () => {
  const e = [1, -1, -1, 1, 1, -1, 1, -1].map((s) => s * P.FACE), p = [5, 5, 5, 5, 40, 40, 40, 40].map((L, i) => [L, P.rod('glass', L) + e[i]]), f = P.slope(p); near(f.loss, 217, 2 * f.err); assert.ok(f.err < 20);
});
test('no slope from one length', () => assert.equal(P.slope([[5, 1], [5, 1], [5, 1]]), null));
