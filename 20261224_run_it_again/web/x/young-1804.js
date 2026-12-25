import * as P from './young-1804.physics.js';

const SPEC = P.spectrum(10), FEW = P.spectrum(25), GAMMA = new Uint8ClampedArray(4097);
for (let i = 0; i <= 4096; i++) { const v = i / 4096; GAMMA[i] = 255 * (v < 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055); }
const TINT = [0.78, 0.745, 0.67], tone = (v, c) => GAMMA[Math.max(0, Math.min(4096, v * TINT[c] * 4096)) | 0];
const KINDS = {
  card: { ...P.CARD, name: 'Card', field: 4, tick: 0.1, min: 200, max: 1500, on: 400, card: true, marks: [-0.55, 0.55] },
  end: { ...P.CARD, name: 'Card', field: 4, tick: 0.1, min: 200, max: 1500, on: 700, card: true, end: true, marks: [-0.55, 0.55] },
  wire: { ...P.WIRE, name: 'Wire', field: 56, tick: 1, min: 1500, max: 6000, on: P.WIRE.wall, marks: [-24, 24] },
};

// running mean over a width that need not be a whole number of pixels
function blur(src, n, m, step, stride, width) {
  if (width <= 1) return; const h = (width - 1) / 2, i0 = Math.floor(h), f = h - i0, t = new Float32Array(n);
  for (let j = 0; j < m; j++) { const o = j * stride, at = (i) => src[o + 3 * step * Math.max(0, Math.min(n - 1, i))];
    let s = 0; for (let i = -i0; i <= i0; i++) s += at(i);
    for (let i = 0; i < n; i++) { t[i] = (s + f * (at(i - i0 - 1) + at(i + i0 + 1))) / width; s += at(i + i0 + 1) - at(i - i0); }
    for (let i = 0; i < n; i++) src[o + 3 * step * i] = t[i]; }
}

export default function (ui) {
  const rnd = ui.random(7), wall = document.createElement('canvas'), map = document.createElement('canvas');
  wall.width = 480; wall.height = 200; map.width = 420; map.height = 110;
  const grain = Float32Array.from({ length: wall.width * wall.height }, () => 1 - 0.05 * rnd());
  let kind = KINDS.card, on = kind.on, cut = -Infinity, marks = [...kind.marks], held = 0, pair = 1;
  const g0 = () => ({ width: kind.width, from: kind.from, on, cut }), D = () => kind.from + on;

  // the shadow on the wall, in colour
  function paintWall() {
    const n = wall.width, m = wall.height, px = kind.field / n, G = g0(), top = kind.end ? 0.8 : 9, buf = new Float32Array(n * m * 3), out = [0, 0];
    const re = new Float64Array(n), im = new Float64Array(n), sr = new Float64Array(n), si = new Float64Array(n);
    for (const [nm, r, gr, b] of SPEC) {
      let k = 0; for (let i = 0; i < n; i++) { const w = P.wave(((i + 0.5 - n / 2) * px * kind.from) / D(), nm, G); re[i] = w.open[0]; im[i] = w.open[1]; sr[i] = w.strip[0]; si[i] = w.strip[1]; k = w.k; }
      for (let j = 0; j < m; j++) {
        const y = (m / 2 - j - 0.5) * px, c = kind.end ? P.below(k * ((y - top) * kind.from) / D(), out) : [0, 0], p = c[0], q = c[1]; let o = 3 * j * n;
        for (let i = 0; i < n; i++, o += 3) { const a = re[i] + sr[i] * p - si[i] * q, e = im[i] + sr[i] * q + si[i] * p, I = a * a + e * e; buf[o] += r * I; buf[o + 1] += gr * I; buf[o + 2] += b * I; }
      }
    }
    const wide = (P.HOLE * on) / kind.from / px * 0.886;
    for (let c = 0; c < 3; c++) { const v = buf.subarray(c); blur(v, n, m, 1, 3 * n, wide); blur(v, m, n, n, 3, wide); }
    const x = wall.getContext('2d'), d = x.createImageData(n, m);
    for (let i = 0, o = 0, q = 0; i < n * m; i++, o += 3, q += 4) { for (let c = 0; c < 3; c++) d.data[q + c] = tone(buf[o + c] * grain[i], c); d.data[q + 3] = 255; }
    x.putImageData(d, 0, 0);
  }
  // the light behind the object, seen from above: distance to the right, across enlarged
  const reach = () => kind.from + kind.max, half = () => (kind.card ? 2.2 : 32);
  function paintMap() {
    const n = map.width, m = map.height, x = map.getContext('2d'), d = x.createImageData(n, m), R = reach(), H = half();
    for (let i = 0; i < n; i++) {
      const z = ((i + 0.5) / n) * R, past = z > D();
      for (let j = 0; j < m; j++) {
        const y = ((j + 0.5) / m * 2 - 1) * H, q = 4 * (j * n + i); d.data[q + 3] = 255; if (past || Math.abs(y) > (H * z) / R) continue;
        let r = 0, g = 0, b = 0;
        if (z <= kind.from + 5) r = g = b = 1; else { const G = { width: kind.width, from: kind.from, on: z - kind.from, cut }, x0 = (y * kind.from) / z; for (const [nm, a, c, e] of FEW) { const I = P.intensity(x0, nm, G); r += a * I; g += c * I; b += e * I; } }
        d.data[q] = tone(0.5 * r, 0); d.data[q + 1] = tone(0.5 * g, 1); d.data[q + 2] = tone(0.5 * b, 2);
      }
    }
    x.putImageData(d, 0, 0);
  }

  const split = (h) => Math.round(h * 0.64);
  const view = ui.canvas({
    ratio: 1.6, minHeight: 400, label: 'The shadow on the wall, enlarged, with a rule, and the beam from above',
    caption: 'Top: the shadow on the wall, enlarged, with a rule in mm. Bottom: the beam from above, its width greatly enlarged.',
    draw(g, w, h) {
      const H = split(h), rule = 34, s = w / kind.field, X = (mm) => w / 2 + mm * s;
      g.imageSmoothingEnabled = true; const ih = w * wall.height / wall.width; g.save(); g.beginPath(); g.rect(0, 0, w, H - rule); g.clip();
      if (ih >= H - rule) g.drawImage(wall, 0, 0, w, ih); else g.drawImage(wall, 0, 0, wall.width, wall.height, 0, 0, w, H - rule);
      g.restore();
      // rule
      g.fillStyle = '#c9b98f'; g.fillRect(0, H - rule, w, rule); g.strokeStyle = '#2a2417'; g.fillStyle = '#2a2417'; g.lineWidth = 1; g.textAlign = 'center'; g.beginPath();
      const count = Math.floor(kind.field / 2 / kind.tick);
      for (let i = -count; i <= count; i++) { const x = Math.round(X(i * kind.tick)) + 0.5, big = i % 10 === 0; g.moveTo(x, H - rule); g.lineTo(x, H - rule + (big ? 15 : i % 5 ? 7 : 11)); if (big && Math.abs(x - w / 2) < w / 2 - 12) g.fillText(String(Math.abs(Math.round(i * kind.tick))), x, H - 6); }
      g.stroke();
      // marks
      marks.forEach((mm, i) => { const x = X(mm); g.strokeStyle = '#000'; g.lineWidth = 3; g.beginPath(); g.moveTo(x, (H - rule) * 0.42); g.lineTo(x, H - rule + 8); g.stroke(); g.strokeStyle = '#ffffff'; g.lineWidth = 1; g.stroke(); g.fillStyle = i === held ? '#fff' : '#cfcfcf'; g.fillRect(x - 5, H - rule - 4, 10, 14); g.strokeStyle = '#000'; g.strokeRect(x - 5, H - rule - 4, 10, 14); });
      // beam from above
      const top = H + 26, mh = h - top - 26, L = 16, W = w - 32, Z = (z) => L + (z / reach()) * W, my = top + mh / 2, Y = (mm) => my + (mm / half()) * (mh / 2), zc = Z(kind.from), zw = Z(D());
      g.fillStyle = '#050505'; g.fillRect(0, H, w, h - H); g.drawImage(map, L, top, W, mh);
      g.fillStyle = '#6b5a3c'; g.fillRect(L - 6, top, 6, mh / 2 - 2); g.fillRect(L - 6, my + 2, 6, mh / 2 - 2);
      g.fillStyle = '#efe6cf'; const cw = Math.max(3, Y(kind.width / 2) - Y(-kind.width / 2)); g.fillRect(zc - 3, my - cw / 2, 6, cw);
      if (cut > -Infinity) { g.fillStyle = '#8a8a8a'; g.fillRect(zc + 5, top, 4, Math.max(0, Y(cut) - top)); }
      g.fillStyle = '#cfcfcf'; g.fillRect(zw, top - 4, 4, mh + 8);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(w < 560 ? 'Hole' : 'Needle hole', 8, H + 18); g.textAlign = 'center'; g.fillText(kind.name, zc, H + 18); g.textAlign = zw > w - 40 ? 'right' : 'center'; g.fillText('Wall', zw > w - 40 ? w - 8 : zw + 2, H + 18);
      g.textAlign = 'center'; g.fillText(`${(kind.from / 1000).toFixed(2)} m`, (L + zc) / 2, h - 8); if (zw - zc > 30) g.fillText(`${(on / 1000).toFixed(2)} m`, (zc + zw) / 2, h - 8);
    },
    drag(p) {
      if (p.y > split(p.h) && p.type === 'down') { held = -1; return; }
      const mm = (p.x / p.w - 0.5) * kind.field; if (p.type === 'down') held = Math.abs(mm - marks[0]) < Math.abs(mm - marks[1]) ? 0 : 1;
      if (held >= 0 && p.type !== 'up') { sliders[held].set(mm); }
      if (p.type === 'up' && held < 0) held = 0;
    },
  });

  ui.heading('Object in the beam', 'Card: 1/30 inch wide, 2 m from the hole (this distance is assumed). Wire: 0.083 inch wide, 32 inches from the hole, wall at 250 inches, as in his Experiment 4. The end of the card is for looking only: the lines bend round its corners.');
  ui.choice({ options: { card: 'Slip of card', end: 'Its end', wire: 'Wire' }, value: 'card', onChange: (v) => { kind = KINDS[v]; cut = -Infinity; marks = [...kind.marks]; range(); optics(); moved(); } });
  const far = ui.slider({ label: 'To the wall', min: 0, max: 1, step: 0.005, value: 0, format: () => `${(on / 1000).toFixed(2)} m`, onInput: (v) => { on = kind.min + v * (kind.max - kind.min); far.set(v, true); optics(); moved(); } });
  const screen = ui.slider({ label: 'Little screen', min: 0, max: 1, step: 0.01, value: 0, tip: 'Comes in from the left, close behind the object, and stops the light that passes the left edge.', format: (v) => (v < 0.01 ? 'away' : v < 0.8 ? 'coming in' : 'left side shut'), onInput: (v) => { cut = v < 0.01 ? -Infinity : kind.width * (-3 + 3.125 * v); optics(); } });
  ui.heading('Marks on the rule', 'Drag the two marks in the picture, or use the sliders and arrow keys.');
  const sliders = [0, 1].map((i) => ui.slider({ label: i ? 'Right mark' : 'Left mark', min: -28, max: 28, step: 0.005, value: marks[i], format: (v) => `${v.toFixed(kind.card ? 2 : 1)} mm`, onInput: (v) => { marks[i] = v; held = i; moved(); } }));
  const which = ui.heading('Dark lines under the marks', 'Card: count from the middle of the shadow outwards; the first pair is one on each side of the bright middle. Wire: count the lines outside the shadow, outwards from its edge.');
  ui.choice({ options: { 1: 'First pair', 2: 'Second', 3: 'Third' }, value: 1, onChange: (v) => { pair = +v; moved(); } });
  const apart = ui.readout('Apart');
  const simple = ui.readout('Simple rule', 'Card: the two edges act as two sources, spacing x width / distance. Wire: his rule, one, three and five half waves for the three pairs. Both take the light at an edge to start in step with the rest, which is only roughly true.');
  const full = ui.readout('Wave theory', 'The wavelength for which the full theory of diffraction puts these two lines where you marked them. This is the value used.');
  const book = ui.table(['Object', 'Wall, m', 'Pair', 'Apart, mm', 'Simple, nm', 'Full, nm']), notes = [];
  const b = ui.buttons({ 'Note this pair': () => { const [X, a, c] = now(); notes.push(c); book.add([kind.name, (on / 1000).toFixed(2), String(pair), X.toFixed(kind.card ? 2 : 1), a.toFixed(0), c.toFixed(0)]); result(); }, Clear: () => { notes.length = 0; book.clear(); b.Clear.disabled = true; } }, { main: 'Note this pair' });
  b.Clear.disabled = true;

  function now() {
    const X = Math.abs(marks[1] - marks[0]), G = { ...g0(), cut: -Infinity };
    return kind.end ? [X, NaN, NaN] : kind.card ? [X, P.simpleInside(X, pair, G), P.fromInside(X, pair, G)] : [X, P.byYoung(X, pair, G), X > (kind.width * D()) / kind.from ? P.fromOutside(X, pair, G) : NaN];
  }
  function moved() {
    const [X, a, c] = now(), ok = c > 300 && c < 1000; apart(`${X.toFixed(kind.card ? 2 : 1)} mm`); simple(ok ? `${a.toFixed(0)} nm` : '-'); full(ok ? `${c.toFixed(0)} nm` : kind.end ? 'use the long card' : 'marks are not on it');
    b['Note this pair'].disabled = !ok; view.redraw();
  }
  function result() { const n = notes.length, m = notes.reduce((p, q) => p + q, 0) / n, sd = Math.sqrt(notes.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, n - 1)); b.Clear.disabled = false; ui.answer(m, n > 1 ? sd / Math.sqrt(n) : null); }
  function range() {
    on = kind.on; far.set((on - kind.min) / (kind.max - kind.min), true); screen.set(0, true);
    sliders.forEach((s, i) => { s.input.min = -kind.field / 2; s.input.max = kind.field / 2; s.input.step = kind.card ? 0.005 : 0.05; s.set(marks[i], true); });
  }
  function optics() { paintWall(); paintMap(); view.redraw(); }
  range(); optics(); moved();
}
