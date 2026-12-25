import * as P from './lippmann-1891.physics.js';

const srgb = (v) => 255 * (v < 0.0031308 ? 12.92 * Math.max(0, v) : 1.055 * Math.min(1, v) ** (1 / 2.4) - 0.055), SHOW = 2400, RED = 'rgb(214,86,60)';

export default function (ui) {
  const rnd = ui.random(3), pic = document.createElement('canvas'), cut = document.createElement('canvas'); Object.assign(pic, { width: 300, height: 1 }); Object.assign(cut, { width: 1000, height: 260 });
  const dots = Float32Array.from({ length: 3 * 60000 }, () => rnd()), panes = {};
  const time = { red: 3, green: 3, blue: 3 / 60 }; let grain = 15, mercury = true, subject = 'spectrum', place = 0.55, tilt = 0, swell = 0, marks = [300, 1500], held = 1, many = 6; const notes = [];
  const stretch = () => (1 + swell) * P.inside(tilt), nmAt = (x) => 400 + 300 * x, spot = () => (subject === 'spectrum' ? null : place < 0.5 ? 'blue' : 'green');
  const written = (x) => (!mercury ? [[550, 0]] : subject === 'spectrum' ? [[nmAt(x), P.silver(P.dose(nmAt(x), time)) * P.kept(nmAt(x), grain)]] : P.mixed(P.GLASS[x < 0.5 ? 'blue' : 'green'], time, grain));
  // light thrown back, made visible: the surface always adds a little white
  const paintOf = (made, gain) => { const c = P.colour(P.reflected(made, stretch())); return c.map((v, k) => srgb(gain * Math.max(0, v) + [0.022, 0.021, 0.019][k])); };
  function plate() {
    if (subject === 'spectrum') { const x = pic.getContext('2d'), d = x.createImageData(300, 1); for (let i = 0; i < 300; i += 2) { const c = paintOf(written((i + 1) / 300), 6.5); for (const j of [i, i + 1]) { d.data.set(c, 4 * j); d.data[4 * j + 3] = 255; } } x.putImageData(d, 0, 0); } else for (const k of ['blue', 'green']) panes[k] = paintOf(written(k === 'blue' ? 0 : 1), 20);
  }
  // section through the layer: silver grains where the light was strong
  function section() {
    const x = cut.getContext('2d'), w = cut.width, h = cut.height, made = written(place), all = mercury ? null : 0.5; x.fillStyle = '#d9cfb4'; x.fillRect(0, 0, w, h); x.fillStyle = 'rgba(24,20,16,.8)';
    const strength = subject === 'spectrum' ? P.silver(P.dose(nmAt(place), time)) : P.mixed(P.GLASS[spot()], time, 0).reduce((s, q) => s + q[1], 0), sum = made.reduce((s, q) => s + q[1], 0) || 1, big = grain > 100, s = big ? 34 : 3, n = big ? 900 : 60000;
    const dens = new Float32Array(w); for (let i = 0; i < w; i++) { const z = ((i + 0.5) / w) * SHOW; let m = 0; for (const [nm, a] of made) m += a * (P.planes(z, nm) - 0.5); dens[i] = all ?? 0.5 + 0.5 * (m / (strength || 1)) * 2 * Math.min(1, sum / (sum || 1)); }
    const cover = Math.min(1, strength) * (big ? 0.5 : 0.75); for (let i = 0; i < n; i++) { const a = dots[3 * i], b = dots[3 * i + 1], c = dots[3 * i + 2], p = big ? 0.5 : dens[(a * w) | 0]; if (c < p * p * cover) { if (big) { x.beginPath(); x.arc(a * w, b * h, s * (0.4 + 0.6 * dots[3 * i + 3]), 0, 7); x.fill(); } else x.fillRect(a * w - s / 2, b * h - s / 2, s, s); } }
  }

  const lay = (w, h) => { const small = w < 560, top = Math.round(h * 0.53); return { small, top, cut: [small ? 34 : 64, top + 34, w - (small ? 44 : 78), h - top - 34 - 46] }; };
  const view = ui.canvas({
    ratio: 1.5, minHeight: 500, label: 'The finished plate in reflected daylight, and a section through its layer',
    caption: 'Top: the dry plate, seen by reflected daylight. Bottom: section through the layer at the arrow, next to the mirror, with a rule in thousandths of a millimetre.',
    draw(g, w, h) {
      const L = lay(w, h), T = L.top; g.fillStyle = '#0a0a0a'; g.fillRect(0, 0, w, h);
      const lean = Math.min(1, tilt / 60) * 0.12, x0 = 16, x1 = w - 16, y0 = 14, y1 = T - 26, H = y1 - y0;
      // the plate, tilted away at the top
      const rows = 60; for (let r = 0; r < rows; r++) { const f = r / rows, inset = lean * w * (1 - f), Y0 = y0 + lean * H * 1.6, y = Math.round(Y0 + f * (y1 - Y0)), a = x0 + inset, b = x1 - inset, dy = Math.round(Y0 + ((r + 1) / rows) * (y1 - Y0)) - y; const edge = r < 3 || r > rows - 4;
        g.fillStyle = '#16181a'; g.fillRect(a, y, b - a, dy); if (edge) continue;
        if (subject === 'spectrum') { if (f > 0.16 && f < 0.84) { g.imageSmoothingEnabled = true; g.drawImage(pic, 0, 0, 300, 1, a + 0.03 * w, y, b - a - 0.06 * w, dy); } } else for (const [k, u] of [['blue', 0.04], ['green', 0.52]]) { const c = panes[k]; g.fillStyle = `rgb(${c.map(Math.round)})`; g.fillRect(a + u * (b - a), y, 0.44 * (b - a), dy); } }
      if (subject !== 'spectrum') { g.save(); g.beginPath(); g.moveTo(x0 + lean * w, y0 + lean * H * 1.6); g.lineTo(x1 - lean * w, y0 + lean * H * 1.6); g.lineTo(x1, y1); g.lineTo(x0, y1); g.clip(); g.strokeStyle = '#0b0b0b'; g.lineWidth = 5; const W = x1 - x0, D = Math.min(70, W / 9); for (const u of [0.04, 0.52]) { g.save(); g.beginPath(); g.rect(x0 + u * W, y0, 0.44 * W, H); g.clip(); g.beginPath(); for (let q = -H; q < W; q += D) { g.moveTo(x0 + u * W + q, y0); g.lineTo(x0 + u * W + q + H * 0.62, y1); g.moveTo(x0 + u * W + q + H * 0.62, y0); g.lineTo(x0 + u * W + q, y1); } g.stroke(); g.restore(); } g.restore(); }
      const ax = x0 + 0.03 * w + place * (x1 - x0 - 0.06 * w); g.fillStyle = '#fff'; g.beginPath(); g.moveTo(ax, y1 + 3); g.lineTo(ax - 7, y1 + 16); g.lineTo(ax + 7, y1 + 16); g.fill();
      // section
      const [x, y, a, b] = L.cut, X = (z) => x + (z / SHOW) * a; g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(cut, x, y, a, b);
      const m = g.createLinearGradient(0, y, 0, y + b); m.addColorStop(0, '#f2f4f5'); m.addColorStop(0.5, '#8f989c'); m.addColorStop(1, '#c9ced0'); g.fillStyle = mercury ? m : '#0a0a0a'; g.fillRect(0, y, x, b); if (!mercury) { g.strokeStyle = '#4a4a4a'; g.strokeRect(0.5, y + 0.5, x - 1, b - 1); }
      g.fillStyle = '#c9b98f'; g.fillRect(x, y + b, a, 24); g.strokeStyle = g.fillStyle = '#2a2417'; g.lineWidth = 1; g.textAlign = 'center'; g.beginPath(); for (let z = 0; z < SHOW; z += 100) { const q = Math.round(X(z)) + 0.5; g.moveTo(q, y + b); g.lineTo(q, y + b + (z % 500 ? 6 : 10)); if (z % 500 === 0 && z) g.fillText((z / 1000).toFixed(1), q, y + b + 22); } g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(mercury ? 'Mercury' : 'No mercury', 2, y - 9); g.textAlign = 'right'; g.fillText('Layer, silver grains', x + a, y - 9);
      marks.forEach((z, i) => { const q = X(z); g.strokeStyle = '#fff'; g.lineWidth = 3.5; g.beginPath(); g.moveTo(q, y); g.lineTo(q, y + b + 5); g.stroke(); g.strokeStyle = RED; g.lineWidth = 1.5; g.stroke(); g.fillStyle = i === held ? '#fff' : '#cfcfcf'; g.strokeStyle = '#000'; g.lineWidth = 1; g.fillRect(q - 5, y + b - 3, 10, 13); g.strokeRect(q - 5, y + b - 3, 10, 13); });
    },
    drag(p) { const L = lay(p.w, p.h); if (p.type === 'down') zone = p.y < L.top ? 'plate' : 'cut'; if (p.type === 'up') return; if (zone === 'plate') where.set(Math.max(0, Math.min(1, (p.x - 16 - 0.03 * p.w) / (p.w - 32 - 0.06 * p.w)))); else { const z = ((p.x - L.cut[0]) / L.cut[2]) * SHOW; if (p.type === 'down') held = Math.abs(z - marks[0]) < Math.abs(z - marks[1]) ? 0 : 1; rules[held].set(z); } },
  });
  let zone = '';
  const graph = ui.plot({ x: 'Wavelength, nm', y: 'Reflected at the arrow', ratio: 3.6, minHeight: 180, xlim: [380, 740], ylim: () => [0, 1.1 * Math.max(0.05, ...now)], series: () => { const r = [{ points: P.WAVES.map((w, i) => [w, now[i]]), line: true, color: '#cfcfcf' }], v = guess(); if (v > 380 && v < 740) r.push({ points: [[v, 0], [v, 2]], line: true, dash: true, color: ui.COLORS[1], name: 'from your spacing' }); return r; } });
  let now = P.WAVES.map(() => 0);
  const gap = () => Math.abs(marks[1] - marks[0]) / many, guess = () => P.waveFrom(gap()) * stretch();

  ui.heading('Plate');
  ui.choice({ options: { spectrum: 'Spectrum', glass: 'Two stained glasses' }, value: 'spectrum', onChange: (v) => { subject = v; expose(); } });
  ui.choice({ options: { fine: 'No visible grain', coarse: 'Ordinary plate' }, value: 'fine', onChange: (v) => { grain = v === 'fine' ? 15 : 1000; expose(); } });
  ui.toggle({ label: 'Mercury behind the layer', value: true, tip: 'It touches the layer and throws the light back. Light going in and light coming back make waves that stand still.', onChange: (v) => { mercury = v; expose(); } });
  ui.heading('Exposure', 'The plate answers to blue in seconds, to green in minutes, and to red only after a long time. So red comes first, through a red liquid that holds back the rest, then green through bichromate, then blue with no filter. Too much is as bad as too little.');
  const mins = (v) => (v < 1 ? `${Math.round(v * 60)} s` : `${v < 10 ? v.toFixed(1) : v.toFixed(0)} min`);
  ui.slider({ label: 'Red', min: 1, max: 180, log: true, value: 3, format: mins, tip: 'Through helianthine, which holds back green and blue.', onInput: (v) => { time.red = v; expose(); } });
  ui.slider({ label: 'Green', min: 0.2, max: 40, log: true, value: 3, format: mins, tip: 'Through potassium bichromate, which stops blue.', onInput: (v) => { time.green = v; expose(); } });
  ui.slider({ label: 'Blue', min: 1 / 60, max: 2, log: true, value: 3 / 60, format: mins, tip: 'No filter.', onInput: (v) => { time.blue = v; expose(); } });
  ui.heading('Silver planes', 'Set the marks on two dark planes far apart and count the steps between them.');
  const where = ui.slider({ label: 'Arrow', min: 0, max: 1, step: 0.005, value: place, format: (v) => `${(v * 100).toFixed(0)} %`, tip: 'Place on the plate where the layer is cut.', onInput: (v) => { place = v; section(); refresh(); } });
  const rules = [0, 1].map((i) => ui.slider({ label: i ? 'Right mark' : 'Left mark', min: 0, max: SHOW, step: 2, value: marks[i], format: (v) => `${(v / 1000).toFixed(3)} \u00b5m`, onInput: (v) => { marks[i] = v; held = i; refresh(); } }));
  const steps = ui.slider({ label: 'Steps between', min: 1, max: 15, step: 1, value: many, format: (v) => v.toFixed(0), onInput: (v) => { many = Math.round(v); refresh(); } });
  const dist = ui.readout('Plane to plane'), half = ui.readout('Times index 1.5', 'Light is slower in the layer, so its waves are shorter there by the refractive index, taken as 1.5. The product is half the wavelength in air.');
  const b = ui.buttons({ 'Note it': () => { const d = gap(); notes.push(d * P.N_LAYER); book.add([`${(place * 100).toFixed(0)} %`, d.toFixed(0), (d * P.N_LAYER).toFixed(0), P.waveFrom(d).toFixed(0)]); done(); }, Clear: () => { notes.length = 0; book.clear(); done(); } }, { main: 'Note it' });
  const book = ui.table(['Arrow', 'Planes, nm', 'x 1.5', 'Colour, nm']);
  ui.heading('Look at it', 'The colour is in the spacing alone. Change the spacing, or the way light crosses it, and the colour moves.');
  ui.slider({ label: 'Tilt', min: 0, max: 60, step: 1, value: 0, format: (v) => `${v.toFixed(0)}\u00b0`, onInput: (v) => { tilt = v; plate(); refresh(); } });
  ui.slider({ label: 'Damp', min: 0, max: 0.2, step: 0.005, value: 0, tip: 'Breath on the plate swells the layer and spreads the planes. The section above shows it dry.', format: (v) => `${(v * 100).toFixed(1)} % thicker`, onInput: (v) => { swell = v; plate(); refresh(); } });

  function refresh() { now = P.reflected(written(place), stretch()); dist(`${gap().toFixed(0)} nm`); half(`${(gap() * P.N_LAYER).toFixed(0)} nm`); view.redraw(); graph.redraw(); }
  function expose() { plate(); section(); refresh(); }
  function done() { b.Clear.disabled = !notes.length; const n = notes.length; if (!n) return; const m = notes.reduce((p, q) => p + q, 0) / n; ui.answer(m); }
  expose(); done();
}
