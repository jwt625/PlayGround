import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/michelson-betelgeuse-1920.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('Bessel function at known points', () => { near(P.J1(1), 0.4400506, 1e-6); near(P.J1(3.831706), 0, 1e-6); near(P.J1(5), -0.3275791, 1e-6); });
test('121 inches at 575 nm is 0.047 arcsec', () => near(P.diameter(121 * P.INCH), 0.04708, 2e-5));
test('contrast at the settings of 1920', () => { for (const [b, v] of [[81, 0.376], [100, 0.175], [121, 0.001], [156, 0.130]]) near(Math.abs(P.contrast(0.047, b * P.INCH)), v, 0.002); });
test('a point keeps full contrast', () => near(P.contrast(0, 5), 1, 1e-12));
test('fringe spacing 0.02 mm, about 18 of them across the star image', () => { near(P.FRINGE * 1e3, 0.02055, 2e-5); near(P.airy(1.21967 * P.WAVE * P.FOCAL / P.OPENING), 0, 1e-6); near(2 * 1.21967 * P.WAVE * P.FOCAL / P.OPENING / P.FRINGE, 18.3, 0.1); });
test('fringes last about a third of a turn of the wedge', () => { const half = P.PATH_PER_TURN / 6; assert.ok(P.envelope(half) < 0.2 && P.envelope(half / 2) > 0.6); });
test('an eye that loses fringes below 4 percent and notes both ends of the gap gets the diameter within the error', () => {
  const blind = []; for (let b = 60; b < 180; b++) if (Math.abs(P.contrast(P.DIAMETER, b * P.INCH)) < 0.04) blind.push(b);
  const lo = blind[0], hi = blind.at(-1), err = (hi - lo) / (hi + lo); console.log('no fringes from', lo, 'to', hi, 'inches');
  near(P.diameter((lo + hi) / 2 * P.INCH), 0.047, 0.047 * err); assert.ok(err < 0.1);
});
