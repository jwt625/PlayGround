import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/grangier-1986.physics.js';
import { readFileSync } from 'node:fs';
const src = readFileSync(new URL('../web/js/ui.js', import.meta.url), 'utf8'), random = new Function(src.match(/export function random[\s\S]*?\n}\n/)[0].replace('export', 'return'))();
const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const many = (source, rate, w, T) => { const r = P.rates(source, rate, w); return Object.fromEntries(Object.entries(r).map(([k, v]) => [k, v * T])); };
test('printed run: 5 counts a second on each side, about 50 chance coincidences in 5 hours', () => { const n = many('atoms', 8800, 9, 18000); near(n.t / 18000, 5, 1e-9); near(P.chance(n), 51, 0.5); });
test('ratio agrees with equation 8 of the paper apart from dark counts', () => { near(P.formula(P.others(8800, 9)), 0.205, 0.001); near(P.ratio(many('atoms', 8800, 9, 1)).a, 0.205, 0.015); near(P.ratio(many('atoms', 70000, 9, 1)).a, 0.75, 0.01); });
test('the diode gives one at every rate and gate', () => { for (const r of [5000, 8800, 70000]) for (const w of [4, 9, 30]) near(P.ratio(many('diode', r, w, 1)).a, 1, 1e-9); });
test('ratio rises with rate and with gate, and stays below one', () => { let last = 0; for (const r of [5000, 8800, 20000, 40000, 70000]) { const a = P.ratio(many('atoms', r, 9, 1)).a; assert.ok(a > last && a < 1); last = a; } last = 0; for (const w of [4, 9, 20, 40]) { const a = P.ratio(many('atoms', 8800, w, 1)).a; assert.ok(a > last && a < 1); last = a; } });
test('delay counts add up to the counts in the gate', () => { let s = 0; for (let a = 0; a < 9; a++) s += P.delay('atoms', 20000, a, 1); near(s, 2 * P.rates('atoms', 20000, 9).t, 0.1); });
test('outputs are opposite and their sum constant', () => { for (const d of [0, 0.2, 0.5]) { const [a, b] = P.outputs(8800, 9, d); near(a + b, 17, 1e-9); } assert.ok(P.outputs(8800, 9, 0)[0] > 16.8); });
test('300 runs of 5 hours scatter by the stated error', () => {
  const rnd = random(5), v = []; for (let i = 0; i < 300; i++) v.push(P.ratio(P.count(P.empty(), 'atoms', 8800, 9, 18000, rnd)).a);
  const m = v.reduce((a, b) => a + b) / 300, sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / 299); near(m, 0.21, 0.015); near(sd, 0.064, 0.012);
});
test('fifteen sweeps give the contrast put in, with the stated error', () => {
  const rnd = random(9), x = Array.from({ length: P.STEPS }, (_, k) => P.path(k)), v = []; let e = 0;
  for (let i = 0; i < 60; i++) { const q = P.visibility(x, x.map((d) => rnd.poisson(15 * P.outputs(8800, 9, d)[0]))); v.push(q.v); e = q.err; }
  const m = v.reduce((a, b) => a + b) / 60, sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / 59); near(m, 0.987, 0.003); near(sd / e, 1, 0.35);
});
