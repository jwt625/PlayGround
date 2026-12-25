import * as P from './talbot-1836.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const END = 120, STEP = 0.1, N = Math.round(END / STEP), H = P.HALF, TAU = 2 * Math.PI;
const LIGHT = { white: ['White', 0], red: ['Red', 650], green: ['Green', 532], blue: ['Blue', 450] };
const byte = (v) => 255 * Math.min(1, Math.max(0, v * 0.85)) ** (1 / 2.2);

export default function (ui) {
  let light = 'white', period = 0.1, n = 1, seen = 0, notes = [], last = '';
  const nm = () => LIGHT[light][1];
  // colours of half a period, middle of a slit to middle of a bar, at distance z
  function strip(z) {
    if (light === 'white') { const c = P.colours(z, period, point.value); return Array.from(c[0], (_, j) => [byte(c[0][j]), byte(c[1][j]), byte(c[2][j])]); }
    const I = P.smear(P.near(z, nm(), period), z, point.value, period), rgb = wavelengthRGB(nm());
    return Array.from(I, (v) => rgb.map((q) => q * byte(v) / 255));
  }
  // record of everything looked at since the last change of light, grating or point: one column per 0.1 mm
  const rec = ui.el('canvas', { width: N + 1, height: H + 1 }), rg = rec.getContext('2d'), had = new Uint8Array(N + 1);
  function look(a, b) {
    for (let i = Math.min(a, b); i <= Math.max(a, b); i++) {
      if (had[i]) continue; had[i] = 1;
      const d = rg.createImageData(1, H + 1); strip(i * STEP).forEach((c, j) => d.data.set([...c, 255], 4 * j)); rg.putImageData(d, i, 0);
    }
  }

  const bench = ui.canvas({
    ratio: 2.5, minHeight: 250, label: 'Point of sunlight, grating, the light behind it and the lens, seen from above',
    caption: 'From above. The light you have looked at is kept as a record. Across, the record shows 6 lines of the grating, enlarged far more than along.',
    draw(g, w, h) {
      const gx = Math.max(62, w * 0.14), ex = w - 22, top = 34, bot = h - 48, mid = (top + bot) / 2, X = (z) => gx + z / END * (ex - gx), lines = 6, ph = (bot - top) / lines;
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      // light from the far point; the gap in the axis stands for twenty feet
      g.fillStyle = 'rgba(255,248,225,.10)'; g.beginPath(); g.moveTo(14, mid); g.lineTo(gx, top); g.lineTo(gx, bot); g.fill();
      g.fillStyle = '#fff8e1'; g.beginPath(); g.arc(14, mid, 2 + point.value * 0.6, 0, TAU); g.fill();
      const bx = 14 + (gx - 14) * 0.5; g.fillStyle = '#050505'; g.beginPath(); g.moveTo(bx - 2, top); g.lineTo(bx + 6, top); g.lineTo(bx + 2, bot); g.lineTo(bx - 6, bot); g.fill();
      g.fillStyle = '#101010'; g.fillRect(gx, top, ex - gx, bot - top);
      // each line of the grating: half a period and its mirror image
      g.save(); g.beginPath(); g.rect(gx, top, ex - gx, bot - top); g.clip(); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
      for (let k = 0; k < lines; k++) for (const s of [1, -1]) { g.save(); g.translate(0, top + (k + 0.5) * ph); g.scale(1, s); g.drawImage(rec, 0, 0.5, N + 1, H, gx, 0, ex - gx, ph / 2 + 0.4); g.restore(); }
      g.restore();
      // gold leaf with open lines
      g.fillStyle = '#b79a55'; for (let k = 0; k <= lines; k++) { const c = top + k * ph, a = Math.max(top, c - ph * (1 - P.OPEN) / 2), b = Math.min(bot, c + ph * (1 - P.OPEN) / 2); g.fillRect(gx - 5, a, 5, b - a); }
      const x = X(lens.value);
      g.fillStyle = 'rgba(190,215,230,.35)'; g.strokeStyle = '#dfe8ee'; g.lineWidth = 1.2; g.beginPath(); g.ellipse(x + 5, mid, 5, (bot - top) / 2 + 8, 0, 0, TAU); g.fill(); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Point', 5, mid + 26); g.textAlign = 'center'; g.fillText('Grating', gx, 20);
      const half = g.measureText('Lens').width / 2; if (x + 5 - half > gx + 34) g.fillText('Lens', Math.min(w - half - 4, x + 5), 20);
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; for (let z = 0; z <= END; z += 10) { g.beginPath(); g.moveTo(X(z), bot + 4); g.lineTo(X(z), bot + (z % 20 ? 8 : 12)); g.stroke(); if (z % 20 === 0) g.fillText(z, X(z), bot + 26); }
      g.fillText('Behind the grating, mm', (gx + ex) / 2, h - 6);
      if (w > 600) g.fillText('20 feet', bx, h - 6);
    },
    drag(p) { const gx = Math.max(62, p.w * 0.14); lens.set(Math.max(0, Math.min(END, (p.x - gx - 5) / (p.w - 22 - gx) * END))); },
  });

  const view = ui.canvas({
    ratio: 2.5, minHeight: 215, label: 'The field of the lens, at the grating and at its present place',
    caption: 'Through the lens. The short white marks show where the open lines of the grating stand.',
    draw(g, w, h) {
      const R = Math.min(h / 2 - 20, w / 4 - 8), cy = R + 6, gap = Math.min(w / 4, R + 40);
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      for (const [cx, z, name] of [[w / 2 - gap, 0, 'At the grating'], [w / 2 + gap, lens.value, `${lens.value.toFixed(1)} mm behind it`]]) {
        const c = strip(z), pp = 2 * R / 4.4 * (1 + z / P.FAR);
        g.save(); g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.clip();
        for (let q = -Math.ceil(R); q <= R; q++) { const f = Math.abs(((q / pp) % 1 + 1.5) % 1 - 0.5) * 2 * H, j = Math.min(H - 1, Math.floor(f)), t = f - j; g.fillStyle = `rgb(${c[j].map((v, i) => Math.round(v + t * (c[j + 1][i] - v)))})`; g.fillRect(cx + q, cy - R, 1.5, 2 * R); }
        g.restore();
        g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke();
        for (let k = -1; k <= 1; k++) { const x = cx + k * 2 * R / 4.4, y = Math.sqrt(R * R - (x - cx) ** 2); for (const s of [-1, 1]) { g.fillStyle = '#000'; g.fillRect(x - 2.5, cy + s * y - (s > 0 ? 15 : 0), 5, 15); g.fillStyle = '#fff'; g.fillRect(x - 1, cy + s * y - (s > 0 ? 14 : 0), 2, 14); } }
        g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText(name, cx, h - 8);
      }
    },
  });

  const graph = ui.plot({ x: 'Line spacing squared / wavelength, mm', y: 'Distance / count, mm', ratio: 2.6, minHeight: 220, xlim: [0, 40], ylim: [0, 100],
    series: () => { const s = notes.map((r) => [r.x, r.y]), o = [{ name: 'Your readings', points: s, dots: true, line: false }]; if (s.length > 2) { const m = P.mean(notes.map((r) => r.r)).m; o.push({ name: 'Mean ratio', points: [[0, 0], [40, 40 * m]], color: '#8a8a8a' }); } return o; } });

  function moved() { const i = Math.round(lens.value / STEP); look(seen, i); seen = i; bench.redraw(); view.redraw(); state(); }
  function changed() { had.fill(0); rg.clearRect(0, 0, N + 1, H + 1); seen = Math.round(lens.value / STEP); look(0, 0); moved(); }

  ui.heading('Light and grating');
  ui.choice({ options: Object.fromEntries(Object.entries(LIGHT).map(([k, v]) => [k, v[0]])), value: light, onChange: (v) => { light = v; changed(); } });
  const colour = ui.readout('Wavelength', 'White is the full light of the sun. The single colours are an addition: they were not used in 1836.');
  ui.choice({ options: [['0.1', 'Lines 0.10 mm apart'], ['0.13', '0.13 mm']], value: '0.1', onChange: (v) => { period = +v; changed(); } });
  const point = ui.slider({ label: 'Width of the point of light', min: 0.1, max: 6, step: 0.1, value: 0.3, format: (v) => `${v.toFixed(1)} mm`, tip: 'The patch of sunlight that lights the grating from twenty feet away.', onInput: () => changed() });
  ui.heading('Lens');
  const lens = ui.slider({ label: 'Distance from the grating', min: 0, max: END, step: STEP, value: 0, format: (v) => `${v.toFixed(1)} mm`, tip: 'The arrow keys move the lens by 0.1 mm. You can also drag it in the drawing.', onInput: () => moved() });
  ui.heading('In white light', 'Note the pair of colours when you see it clearly. This gives no number.');
  const pair = ui.buttons({ 'Red and green': () => colourNote('red, green'), 'Blue and yellow': () => colourNote('blue, yellow'), 'Other': () => colourNote('other colours') });
  ui.heading('In one colour', 'Count from the grating: the first place behind it where the lines look as they do at the grating is 1, the next is 2. Places where the bright lines stand between the marks do not count.');
  ui.choice({ options: [['1', 'Count 1'], ['2', 'Count 2'], ['3', 'Count 3']], value: '1', onChange: (v) => { n = +v; state(); } });
  const act = ui.buttons({ 'Note this distance': () => {
    const z = lens.value, r = P.ratio(z, n, nm(), period), x = period ** 2 / (nm() * 1e-6);
    notes.push({ r, x, y: r * x }); last = key(); book.add([LIGHT[light][0], period.toFixed(2), z.toFixed(1), `count ${n}`, r.toFixed(3)]); done();
  }, Clear: () => { notes = []; last = ''; book.clear(); done(); } }, { main: 'Note this distance' });
  const book = ui.table(['Light', 'Lines, mm', 'At, mm', 'Seen', 'Ratio']);
  const res = ui.readout('Mean ratio', 'Distance divided by the count, then by line spacing squared over wavelength. Each distance is first corrected for the point of light being only twenty feet away, at most 2 percent. The error is the scatter, or 1 percent for each reading if that is larger. Needs three readings in at least two colours.');

  const key = () => [light, period, lens.value.toFixed(1), n].join();
  function colourNote(t) { last = key(); book.add(['White', period.toFixed(2), lens.value.toFixed(1), t, '-']); state(); }
  function state() {
    const w = light === 'white', off = lens.value < 1 || key() === last; colour(w ? 'all, 400 to 700 nm' : `${nm()} nm`);
    for (const b of Object.values(pair)) b.disabled = !w || off;
    act['Note this distance'].disabled = w || off; act.Clear.disabled = !book.rows.length;
  }
  function done() {
    const enough = notes.length > 2 && new Set(notes.map((r) => r.x)).size > 1, m = enough ? P.mean(notes.map((r) => r.r)) : null;
    res(m ? `${m.m.toFixed(3)} \u00b1 ${m.err.toFixed(3)}` : `${notes.length} of 3 readings`); if (m) ui.answer(m.m, m.err); graph.redraw(); state();
  }
  changed(); done();
}
