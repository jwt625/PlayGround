import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/ptolemy-refraction.physics.js';
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
test('his columns follow the rule exactly', () => P.SET.forEach((i, k) => { near(P.rule(i, 0.825), P.TABLE.water[k], 1e-9); near(P.rule(i, 0.725), P.TABLE.glass[k], 1e-9); }));
test('his second differences are all minus one half', () => { for (const c of Object.values(P.TABLE)) for (const d of P.steps(P.steps(c))) near(d, -0.5, 1e-9); });
test('sine law: 7.5 to 47.6 in water, 41.0 at 80 in glass', () => { [7.5, 14.9, 22, 28.8, 35.1, 40.5, 44.8, 47.6].forEach((r, k) => near(P.bend(P.SET[k], 1.333), r, 0.06)); near(P.bend(80, 1.5), 41, 0.06); });
test('ratio of sines in his water column', () => [1.248, 1.28, 1.307, 1.326, 1.336, 1.333, 1.317, 1.286].forEach((v, k) => near(Math.sin(P.SET[k] * P.DEG) / Math.sin(P.TABLE.water[k] * P.DEG), v, 1e-3)));
test('traced line of sight through the centre lands at the sine law angle, water and glass', () => { for (const kind of ['water', 'glass']) for (const i of P.SET) { near(P.sight(i, 0, kind).arc, P.bend(i, P.N[kind]), 1e-6); near(P.seenAt(i, P.bend(i, P.N[kind]), kind), 0, 1e-6); } });
test('a rod too far out is seen to one side, too near to the other', () => { for (const i of P.SET) for (const kind of ['water', 'glass']) { const r = P.bend(i, P.N[kind]); assert.ok(P.seenAt(i, r + 1, kind) > 0 && P.seenAt(i, r - 1, kind) < 0, `${i} ${kind}`); } });
test('whole run: alignment to a twentieth of a degree of view, water level off by 0.4 percent, reading to half a degree', () => {
  const e = [1, -1, 0.5, -0.7, 0.8, -0.4, 0.6, -0.9], q = P.SET.map((i, k) => [i, Math.round(2 * P.sight(i, 0.0009 * e[(k + 3) % 8], 'water', 0.004 * e[k]).arc) / 2]);
  const f = P.ratio(q); near(f.k, 1.333, 0.03); assert.ok(P.steps(P.steps(q.map((v) => v[1]))).some((d) => Math.abs(d + 0.5) > 0.2));
});
