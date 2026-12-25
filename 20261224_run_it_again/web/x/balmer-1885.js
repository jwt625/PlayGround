import * as P from './balmer-1885.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const LO = 3700, HI = 6700, FIELD = 60; // whole scale, and width of the eyepiece field
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

export default function (ui) {
  let notes = [], found = [], n = 1, count = 0, by = 'eye'; const seed = Date.now() % 1e6;
  const at = () => clamp(coarse.value + fine.value, LO, HI), lines = () => (by === 'eye' ? P.VISIBLE : [...P.VISIBLE.slice(3), ...P.PLATE]);
  const seen = () => lines().some((l) => Math.abs(l - at()) < FIELD / 2);
  const colour = (l) => { const [r, g, b] = wavelengthRGB(l / 10); return `rgb(${r},${g},${b})`; };
  const sx = (l, w) => 16 + (l - LO) / (HI - LO) * (w - 32);
  let from = null;

  const view = ui.canvas({
    ratio: 1.6, minHeight: 370, label: 'Spectroscope: the whole spectrum with the place of the telescope, and the field of the eyepiece with a cross-wire',
    caption: 'Above, the whole spectrum. Below, the field of the eyepiece, much magnified. Drag either. For the photograph, the spectrum above shows only lines you have noted. The bench is not to scale.',
    draw(g, w, h) {
      const plate = by === 'plate', top = 24, sh = 44, pos = at();
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#0d0d0d'; g.fillRect(16, top, w - 32, sh);
      if (plate) { g.fillStyle = '#b9b3a4'; g.fillRect(sx(LO, w), top, sx(4200, w) - sx(LO, w), sh); }
      // on the photograph only lines already noted are marked here, so that the strip does not answer before the prediction
      for (const l of lines()) { if (plate && !found.some((x) => Math.abs(x - l) < 20)) continue; g.fillStyle = plate ? '#1b1815' : colour(l); g.fillRect(sx(l, w) - 1, top, 2, sh); }
      g.strokeStyle = '#6a6a6a'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; g.textAlign = 'center';
      for (let l = LO; l <= HI; l += 100) { const x = sx(l, w), big = l % 1000 === 0 || (w > 620 && l % 500 === 0); g.beginPath(); g.moveTo(x, top + sh); g.lineTo(x, top + sh + (big ? 9 : 5)); g.stroke(); if (big) g.fillText(l, x, top + sh + 23); }
      const px = sx(pos, w); g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.5; g.strokeRect(px - 4, top - 5, 8, sh + 10);

      const y0 = top + sh + 36, R = Math.min((h - y0 - 10) / 2, w / 2 - 14), wide = w > 640, cx = wide ? w - R - 24 : w / 2, cy = y0 + R, k = 2 * R / FIELD;
      g.save(); g.beginPath(); g.arc(cx, cy, R, 0, 7); g.clip();
      g.fillStyle = plate && pos < 4200 ? '#b9b3a4' : '#0b0b0c'; g.fillRect(cx - R, cy - R, 2 * R, 2 * R);
      if (plate && pos < 4200) { const r = ui.random(5 + Math.round(pos)); for (let i = 0; i < 900; i++) { g.fillStyle = r() < 0.5 ? 'rgba(50,42,34,.18)' : 'rgba(255,250,235,.16)'; g.fillRect(cx - R + r() * 2 * R, cy - R + r() * 2 * R, 1.6, 1.6); } }
      for (const l of lines()) {
        const x = cx + (l - pos) * k, s = 1.1 * k; if (Math.abs(x - cx) > R + 4 * s) continue;
        const q = g.createLinearGradient(x - 2.2 * s, 0, x + 2.2 * s, 0), c = plate ? '27,24,21' : colour(l).slice(4, -1);
        for (let i = 0; i <= 16; i++) { const u = (i / 8 - 1) * 2.2; q.addColorStop(i / 16, `rgba(${c},${(Math.exp(-u * u * 1.6) * 0.95).toFixed(3)})`); }
        g.fillStyle = q; g.fillRect(x - 2.2 * s, cy - R * 0.72, 4.4 * s, R * 1.44);
      }
      g.strokeStyle = plate && pos < 4200 ? '#111' : '#d8d8d8'; g.lineWidth = 1; const d = R * 0.98;
      g.beginPath(); g.moveTo(cx, cy - d); g.lineTo(cx, cy + d); g.moveTo(cx - d, cy); g.lineTo(cx + d, cy); g.stroke();
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.stroke();

      if (wide) { // bench from above: hydrogen tube, collimator, grating, telescope turned by the angle of diffraction
        const L = cx - R - 40, gx = 16 + L * 0.56, gy = cy + R * 0.35, a = Math.asin(pos / 12000), len = Math.min(L * 0.42, R * 1.15);
        const tube = (l0, l1, half) => { g.fillStyle = '#17181a'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.fillRect(l0, -half, l1 - l0, 2 * half); g.strokeRect(l0, -half, l1 - l0, 2 * half); };
        g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.arc(gx, gy, len * 0.62, -0.65, 0.35); g.stroke();
        g.strokeStyle = '#8f7f98'; g.beginPath(); g.moveTo(24, gy); g.lineTo(gx, gy); g.stroke();
        g.fillStyle = '#d7a3bd'; g.fillRect(24, gy - 26, 5, 52); g.strokeStyle = '#8a8a8a'; g.strokeRect(21, gy - 34, 11, 68);
        g.save(); g.translate(gx, gy); tube(-len * 0.95, -len * 0.3, 9);
        g.rotate(-a); g.strokeStyle = plate ? '#8f86b8' : colour(pos); g.beginPath(); g.moveTo(0, 0); g.lineTo(len * 0.3, 0); g.stroke();
        tube(len * 0.3, len * 0.9, 9); if (plate) tube(len * 0.9, len * 0.98, 16); else tube(len * 0.9, len, 6); g.restore();
        g.fillStyle = '#cfcfcf'; g.fillRect(gx - 2, gy - 17, 4, 34);
        g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Hydrogen tube', 16, gy + 54); g.textAlign = 'center'; g.fillText('Slit', gx - len * 0.9, gy - 18); g.fillText('Grating', gx, gy + 36);
        g.fillText(plate ? 'Camera' : 'Telescope', gx + len * 0.62 * Math.cos(a), gy - len * 0.62 * Math.sin(a) - 32);
      }
    },
    drag(p) {
      if (p.type === 'down') from = { strip: p.y < 104, x: p.x, at: at() };
      if (!from) return;
      if (from.strip) go(LO + (p.x - 16) / (p.w - 32) * (HI - LO)); else { const R = Math.min((p.h - 114) / 2, p.w / 2 - 14); go(from.at - (p.x - from.x) * FIELD / (2 * R)); }
      if (p.type === 'up') from = null;
    },
  });
  const graph = ui.plot({ x: 'Wavelength of the line, 10\u207b\u2077 mm', y: 'Off the mean, %', xlim: [3900, 6800], ratio: 3, minHeight: 200, label: 'How far the length from each line is off the mean',
    ylim: () => { const v = off().map((p) => Math.abs(p[1])), top = 1.05 * Math.max(0, ...v), a = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50].find((x) => x >= top) ?? 100; return [-a, a]; },
    series: () => { const g = P.group(notes); if (!g.length) return []; return [{ name: 'Length from each line', points: off(), dots: true, line: false }, { name: 'Mean', points: [[3900, 0], [6800, 0]], color: '#8a8a8a', dash: true }]; } });

  ui.heading('Telescope', 'The scale is marked directly in wavelength, in units of 10\u207b\u2077 mm. The real instrument gives an angle, from which the wavelength is worked out.');
  const how = ui.choice({ options: { eye: 'By eye', plate: 'Photograph' }, value: 'eye', onChange: (v) => { by = v; turn(); } });
  const f1 = (v) => v.toFixed(1);
  const coarse = ui.slider({ label: 'Turn', min: LO, max: HI, step: 1, value: 5300, format: (v) => v.toFixed(0), onInput: () => { fine.set(0, true); turn(); } });
  const fine = ui.slider({ label: 'Fine screw', min: -30, max: 30, step: 0.1, value: 0, format: f1, onInput: () => turn() });
  const wire = ui.readout('Cross-wire at');
  const act = ui.buttons({ 'Note this line': () => {
    const r = ui.random(seed + 101 * ++count), x = at() + P.SETTING * r.normal(), c = common();
    if (by === 'eye') notes.push(x); else found.push(x);
    book.add([f1(x), by, by === 'plate' && c && next.value > n ? `${f1(c.m * P.factor(next.value, n))} (m = ${next.value})` : '-']);
    work(); view.redraw();
  }, Clear: () => { notes = []; found = []; book.clear(); work(); view.redraw(); } }, { main: 'Note this line' });
  const book = ui.table(['Read, 10\u207b\u2077 mm', 'By', 'Expected']);

  ui.heading('Whole numbers', 'Each wavelength is divided by m\u00b2 / (m\u00b2 - n\u00b2). The reddest line gets the first m, and each next line the next whole number. That form is taken from the paper.');
  ui.choice({ options: [[1, 'n = 1'], [2, 'n = 2'], [3, 'n = 3'], [4, 'n = 4']], value: 1, onChange: (v) => { n = +v; if (first.value <= n) first.set(n + 1, true); work(); } });
  const first = ui.slider({ label: 'First m', min: 2, max: 12, step: 1, value: 6, format: (v) => v.toFixed(0), onInput: (v) => { if (v <= n) first.set(n + 1, true); work(); } });
  const res = ui.readout('Mean length'), far = ui.readout('Largest difference', 'Between the lengths from the lines. Below 0.1 % they count as one common length here. All four visible lines are needed.');
  ui.heading('Another line');
  const next = ui.slider({ label: 'Its m', min: 3, max: 16, step: 1, value: 3, format: (v) => v.toFixed(0), onInput: () => work() });
  const pred = ui.readout('It should lie at');
  const point = ui.buttons({ 'Turn there': () => { const c = common(); if (c) go(c.m * P.factor(next.value, n)); } });

  function off() { const g = P.group(notes); if (!g.length) return []; const v = P.lengths(g, first.value, n), m = P.mean(v).m; return g.map((l, i) => [l, 100 * (v[i] / m - 1)]); }
  function go(x) { x = clamp(x, LO, HI); const c = Math.round(x); coarse.set(c, true); fine.set(x - c, true); turn(); }
  function common() { const g = P.group(notes); if (g.length !== 4 || first.value <= n) return null; const v = P.lengths(g, first.value, n); return P.spread(v) < P.COMMON ? P.mean(v) : null; }
  function turn() { wire(at().toFixed(1)); act['Note this line'].disabled = !seen(); view.redraw(); }
  function work() {
    const g = P.group(notes), v = P.lengths(g, first.value, n), c = common();
    res(g.length ? f1(P.mean(v).m) + (c ? ` \u00b1 ${Math.max(0.1, c.err).toFixed(1)}` : '') : '-'); far(g.length > 1 ? `${(100 * P.spread(v)).toPrecision(2)} %` : '-');
    const ok = c && next.value > n, x = ok ? c.m * P.factor(next.value, n) : 0;
    pred(ok ? f1(x) : '-'); point['Turn there'].disabled = !ok || x > HI; act.Clear.disabled = !notes.length && !found.length;
    if (c) ui.answer(c.m, Math.max(0.1, c.err)); graph.redraw();
  }
  turn(); work();
}
