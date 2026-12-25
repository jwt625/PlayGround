import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/kirchhoff-bunsen-1860.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('prism bends the sodium line by 49 degrees', () => { near(P.index(589.3), 1.628, 0.001); near(P.deviation(589.3), 48.95, 0.1); });
test('scale and wavelength are inverse, violet at high numbers', () => { near(P.wavelength(P.division(455.5)), 455.5, 1e-6); assert.ok(P.division(404) > P.division(670)); });
test('a lamp brighter than the flame turns the sodium line dark, no lamp leaves it bright', () => { const d = P.division(589), s = [['sodium', 1]]; assert.ok(P.light(d, s, 0.3, 1) < 0.3); assert.ok(P.light(d, s, 0.3, 0) > 0.9); near(P.light(d + 20, s, 0.3, 1), 1, 1e-6); });
test('known lines read to 0.05 divisions place the new blue line within 0.6 nm', () => { const e = [0.05, -0.05, 0.04, -0.03, 0.05], p = [589.3, 670.8, 404.5, 460.7, 422.7].map((l, i) => [P.division(l) + e[i], l]), f = P.rule(p); near(f.at(P.division(455.528)), 455.53, 0.6); });
test('two known lines are not enough', () => assert.equal(P.rule([[50, 589.3], [28, 670.8]]), null));
