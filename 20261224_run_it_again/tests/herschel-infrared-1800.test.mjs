import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/herschel-infrared-1800.physics.js';
import { readFileSync } from 'node:fs';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('places on the paper: 1000 nm at 0.44 inch, 400 nm at -1.43, and back again', () => { near(P.place(1000), 0.44, 0.01); near(P.place(400), -1.43, 0.01); near(P.place(P.RED), 0, 1e-12); for (const l of [420, 600, 900, 1800]) near(P.colourAt(P.place(l)), l, 0.01); });
test('heat per inch is greatest at 835 nm, 0.23 inch beyond the red', () => { let m = 0, at = 0; for (let l = 500; l < 2000; l++) if (P.heat(l) > m) { m = P.heat(l); at = l; } near(at, 835, 6); near(P.place(at), 0.23, 0.01); });
test('ball readings relative to the best place', () => [[-0.25, 0.76], [0, 0.93], [0.25, 1], [0.5, 0.85], [1, 0.33], [1.5, 0.12]].forEach(([x, v]) => near(P.rise(x, 1), v, 0.02)));
test('nothing an inch beyond the violet', () => near(P.rise(P.place(400) - 1), 0, 0.125));
test('glass turns light at both faces by the sine law, least at the chosen entry', () => { const q = P.prism(550), n = P.index(550); near(Math.sin(P.ENTRY * P.DEG), n * Math.sin(q.r1 * P.DEG), 1e-12); near(q.r1, 30, 1e-9); assert.ok(P.prism(550, P.ENTRY + 3).turn > q.turn && P.prism(550, P.ENTRY - 3).turn > q.turn); });
test('thermometer: two thirds after one time constant, all of it in the end', () => { near(P.settle(0, 1, 3.5, 3.5), 0.632, 0.001); near(P.settle(0, 1, 60, 3.5), 1, 1e-6); });
test('no peak from two places or when the highest is at the end', () => { assert.equal(P.peak([[0, 1], [1, 2]]), null); assert.equal(P.peak([[0, 1], [0.5, 2], [1, 3]]), null); });
test('a careful run, read to a quarter degree after 14 minutes, puts the peak in the dark', () => {
  const e = [0.2, -0.2, 0.15, -0.1, 0.2, -0.15, 0.1], X = [-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1], r = X.map((x, i) => [x, Math.round(4 * (P.settle(0, P.rise(x), 14, 3.5) + e[i])) / 4]); near(P.peak(r), 0.2, 0.12);
});
test('facts file is sound', () => { const j = JSON.parse(readFileSync(new URL('../web/x/herschel-infrared-1800.json', import.meta.url))); assert.equal(j.slug, 'herschel-infrared-1800'); assert.ok(!/0\.5|half an inch/.test(j.question + j.steps.join())); });
