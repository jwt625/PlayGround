import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as P from '../web/x/rayleigh-sky-1871.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const meta = JSON.parse(readFileSync(new URL('../web/x/rayleigh-sky-1871.json', import.meta.url)));
test('law scaled to 25 at C', () => { near(25 * P.scatter(P.LINES.D), 38.5, 0.1); near(25 * P.scatter(P.LINES.b), 64.8, 0.1); near(25 * P.scatter(P.LINES.F), 83, 0.1); });
test('700 against 400 nm: 9.38 times; forward twice sideways', () => { near(P.scatter(400) / P.scatter(700), 9.38, 0.01); near(P.scatter(500, 0) / P.scatter(500), 2, 1e-12); });
test('every match is within reach of the opening', () => { for (const l of Object.values(P.LINES)) for (const z of [false, true]) assert.ok(P.match(l, z) > 6 && P.match(l, z) < 97, `${P.match(l, z)}`); });
test('published power follows from the four printed values', () => near(P.power(Object.keys(P.LINES).map((k) => [P.LINES[k], P.PRINTED[k]])).n, meta.published.value, 0.005));
test('haze weakens the dependence', () => { const f = P.power(Object.values(P.LINES).map((l) => [l, P.match(l, true)])); assert.ok(f.n > -3.2 && f.n < -2, `${f.n}`); });
test('no power from one line alone', () => assert.ok(Number.isNaN(P.power([[500, 1], [500, 2]]).n)));
test('two rounds matched to 2.5 percent: right on average, stated error fair', () => {
  let a = 7; const r = () => (a = (a * 48271) % 2147483647) / 2147483647, N = () => Math.sqrt(-2 * Math.log(r())) * Math.cos(2 * Math.PI * r());
  const runs = Array.from({ length: 400 }, () => P.power([0, 1].flatMap(() => Object.values(P.LINES).map((l) => [l, P.match(l) * (1 + 0.025 * N())]))));
  const m = runs.reduce((s, f) => s + f.n, 0) / 400, sd = Math.sqrt(runs.reduce((s, f) => s + (f.n - m) ** 2, 0) / 400), e = runs.reduce((s, f) => s + f.err, 0) / 400;
  near(m, -4, 0.02); assert.ok(sd < 0.12 && e / sd > 0.8 && e / sd < 1.2, `${sd} ${e}`);
});
