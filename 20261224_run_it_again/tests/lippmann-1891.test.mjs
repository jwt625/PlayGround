import test from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../web/x/lippmann-1891.physics.js';

const near = (a, b, e) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`), fine = Array.from({ length: 1501 }, (_, i) => 450 + i * 0.2);
const width = (r) => { const m = Math.max(...r) / 2, i = r.findIndex((v) => v > m), j = r.length - 1 - r.slice().reverse().findIndex((v) => v > m); return fine[j] - fine[i]; };
test('spacing in the layer', () => { for (const [w, d] of [[450, 150], [550, 183.33], [620, 206.67]]) near(P.spacing(w), d, 0.01); near(P.spacing(500, 1), 250, 1e-9); });
test('dark at the mirror, planes one spacing apart', () => { near(P.planes(0, 550), 0, 1e-12); near(P.planes(P.spacing(550) / 2, 550), 1, 1e-12); near(P.planes(P.spacing(550), 550), 0, 1e-12); });
test('the layer gives back the wavelength it was made with', () => { for (const w of [460, 550, 640]) near(P.peak(P.reflected([[w, 1]], 1, fine), fine), w, 0.5); });
test('tilted by 30 degrees: 518.5 nm; swollen by 10 percent: 605 nm', () => { near(P.peak(P.reflected([[550, 1]], P.inside(30), fine), fine), 518.5, 0.6); near(P.peak(P.reflected([[550, 1]], 1.1, fine), fine), 605, 0.6); });
test('10 micron layer: width about wavelength / number of planes', () => { const r = fine.map((w) => { const e = P.echo(w, 550, 1, 10000, 1e-9); return e[0] ** 2 + e[1] ** 2; }); near(width(r), 10, 2); });
test('closed form agrees with the sum over depth', () => { let re = 0, im = 0; const h = 1; for (let z = 0.5; z < P.LAYER; z += h) { const c = Math.cos((4 * Math.PI * 1.5 * z) / 550) * Math.exp(-0.00012 * z) * 2, q = (4 * Math.PI * 1.5 * z) / 560; re += c * Math.cos(q); im += c * Math.sin(q); } const e = P.echo(560, 550); near(e[0], re / P.LAYER, 1e-3); near(e[1], im / P.LAYER, 1e-3); });
test('coarse grains wipe the planes out', () => { assert.ok(P.kept(550, 20) > 0.95 && P.kept(550, 1000) < 1e-6); });
test('red needs the longest exposure, and the right times serve all colours', () => { assert.ok(P.speed(450) > 20 * P.speed(550) && P.speed(550) > 8 * P.speed(650)); const t = { red: 45, green: 4, blue: 0.15 }; for (const w of [440, 540, 640]) assert.ok(P.silver(P.dose(w, t)) > 0.7, `${w} ${P.dose(w, t)}`); });
test('a visitor who counts planes over 2 microns gets the wavelength', () => { const d = P.spacing(610), n = 9, marks = n * d + 8; near(P.waveFrom(marks / n), 610, 4); });
