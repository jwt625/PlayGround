import * as P from './taylor-feeble-light-1909.physics.js';

const HALF = 3.4, COLS = 680, ROWS = 440, AREA = 2 * HALF * 2.2 / 100; // half width shown, mm; grains across and down; shown area, cm2
const PATTERN = Float64Array.from({ length: COLS }, (_, i) => P.pattern(((i + 0.5) / COLS * 2 - 1) * HALF));

export function span(s) { return s < 100 ? `${s.toFixed(0)} s` : s < 5400 ? `${(s / 60).toFixed(0)} min` : s < 172800 ? `${(s / 3600).toFixed(1)} h` : `${(s / 86400).toFixed(0)} days`; }

export default function (ui) {
  const seed = Date.now() % 1e6, store = document.createElement('canvas'), notes = { bright: [], weak: [] }; store.width = COLS; store.height = ROWS;
  let count = 0, plate = null, run = null, phase = 0, columns = new Float64Array(COLS), all = [];

  const bench = ui.canvas({
    ratio: 3.4, minHeight: 190, label: 'Gas flame, smoked glasses, slit, needle and photographic plate in a dark box', caption: 'The arrangement from the side, not to scale. The needle is seen end on.',
    draw(g, w, h) {
      const u = w / 100, y = h * 0.52, k = +glasses.value, a = P.strength(k) ** 0.12, on = !!run;
      g.fillStyle = '#0f0f10'; g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.fillRect(34 * u, h * 0.17, 63 * u, h * 0.66); g.strokeRect(34 * u, h * 0.17, 63 * u, h * 0.66);
      const f = g.createRadialGradient(7 * u, y + 6, 1, 7 * u, y, h * 0.2); f.addColorStop(0, '#fff3c4'); f.addColorStop(0.35, '#f2b84a'); f.addColorStop(1, 'rgba(220,110,20,0)'); g.fillStyle = f; g.beginPath(); g.ellipse(7 * u, y - h * 0.03, Math.min(12, 2 * u), h * 0.19, 0, 0, 7); g.fill(); g.fillStyle = '#7b7f83'; g.fillRect(7 * u - 4, y + h * 0.15, 8, h * 0.17);
      if (on) { // cone from the slit; the needle leaves a shadow
        const px = 94 * u, H = h * 0.27, n = h * 0.05, nx = 64 * u; g.fillStyle = `rgba(250,205,120,${0.42 * a})`; g.fillRect(9 * u, y - 4, 25 * u, 8);
        for (const s of [-1, 1]) { g.beginPath(); g.moveTo(34 * u, y); g.lineTo(px, y + s * H); g.lineTo(px, y + s * n * 2); g.lineTo(nx, y + s * n); g.closePath(); g.fillStyle = `rgba(250,205,120,${0.36 * a})`; g.fill(); }
        if (k > 1 && !ui.calm) { const r = ui.random(Math.floor(phase * 3) + 5); g.fillStyle = '#fff0cc'; for (let i = 0; i < 6 - k; i++) { const q = r(), t = (phase * 3) % 1, s = (q - 0.5) * 2; const x = 34 * u + (px - 34 * u) * t; if (Math.abs(s) > 0.32) g.fillRect(x - 1.5, y + s * H * t - 1.5, 3, 3); } }
      }
      for (let i = 0; i < k; i++) { g.fillStyle = 'rgba(70,62,54,.85)'; g.fillRect((14 + 4 * i) * u, y - h * 0.18, Math.max(3, 1.1 * u), h * 0.36); g.strokeStyle = '#8b8074'; g.strokeRect((14 + 4 * i) * u, y - h * 0.18, Math.max(3, 1.1 * u), h * 0.36); }
      g.fillStyle = '#8f979c'; g.fillRect(34 * u - 2, h * 0.17, 4, y - h * 0.17 - 2); g.fillRect(34 * u - 2, y + 2, 4, h * 0.83 - y - 2);
      g.fillStyle = '#d5dade'; g.beginPath(); g.arc(64 * u, y, h * 0.05, 0, 7); g.fill(); g.fillStyle = '#d9d3c0'; g.fillRect(94 * u, h * 0.22, 4, h * 0.6);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const T = (t, x, yy) => g.fillText(t, x, yy); T('Flame', Math.max(20, 7 * u), h * 0.95); if (k) T('Smoked glass', 21 * u, h * 0.12); T('Slit', 36 * u, h * 0.95); T('Needle', 64 * u, h * 0.95); g.textAlign = 'right'; T('Plate', w - 6, h * 0.95);
    },
  });

  const X = (mm, w) => (mm / HALF + 1) / 2 * w;
  const film = ui.canvas({
    ratio: 3.1, minHeight: 200, label: 'Photographic plate with the shadow of the needle', caption: 'The plate, dark where light fell, 7 mm wide. It is shown while it fills up, which nobody could see. Drag either mark.',
    draw(g, w, h) { g.imageSmoothingEnabled = false; if (all.length || run) g.drawImage(store, 0, 0, w, h); else { g.fillStyle = '#1a1a1a'; g.fillRect(0, 0, w, h); g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText('Not exposed yet', w / 2, h / 2); } marks(g, w, h, 0); },
    drag(p) { move(p); },
  });
  const trace = ui.canvas({
    ratio: 4.6, minHeight: 150, label: 'Amount of light across the plate', caption: 'Light across the plate, from its darkness. Dashed: with no needle in the way.',
    draw(g, w, h) {
      const Y = (v) => h - 12 - v / 1.75 * (h - 24); g.strokeStyle = '#6a6a6a'; g.setLineDash([5, 5]); g.beginPath(); const f = plate ? P.light(P.black(plate.done)) : 1; g.moveTo(0, Y(1)); g.lineTo(w, Y(1)); g.stroke(); g.setLineDash([]);
      if (plate && f > 0.001) { g.strokeStyle = ui.COLORS[0]; g.lineWidth = 1.5; g.beginPath(); for (let i = 4; i < COLS - 4; i++) { let s = 0; for (let k = -4; k <= 4; k++) s += columns[i + k]; const x = (i + 0.5) / COLS * w, y = Y(Math.min(1.74, P.light(s / 9) / f)); i > 4 ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); }
      marks(g, w, h, 1);
    },
    drag(p) { move(p); },
  });
  function marks(g, w, h, names) { g.lineWidth = 1.2; [[hi, '#e76624', 'bright'], [lo, '#d8d8d8', 'dark']].forEach(([s, c, n]) => { const x = X(s.value, w); g.strokeStyle = c; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); if (names) { g.fillStyle = c; const left = s.value < (s === hi ? lo : hi).value; g.textAlign = left ? 'right' : 'left'; g.fillText(n, x + (left ? -5 : 5), h - 6); } }); }
  let held = null; // the mark in hand
  function move(p) { const v = Math.max(-HALF, Math.min(HALF, (p.x / p.w * 2 - 1) * HALF)); if (p.type === 'down') held = Math.abs(v - hi.value) < Math.abs(v - lo.value) ? hi : lo; if (p.type !== 'up') held.set(v); }

  ui.heading('Exposure');
  const glasses = { value: 0 };
  ui.choice({ options: [['0', 'None'], ['1', '1'], ['2', '2'], ['3', '3'], ['4', '4']], value: '0', onChange: (v) => { glasses.value = +v; info(); bench.redraw(); } });
  ui.text('Smoked glasses. Each lets one part in 29 through.');
  const time = ui.slider({ label: 'Time', min: 1, max: P.LONGEST, value: 10, log: true, format: span, onInput: () => info() });
  const go = ui.buttons({ 'Equal light': () => { time.set(P.needed(glasses.value)); info(); }, 'Expose a plate': () => { count++; plate = { glasses: glasses.value, time: time.value, seed: seed + count * 131, done: 0, noted: false }; run = { t: 0, all: ui.calm ? 0.4 : 3.5 }; all = []; lock(); } }, { main: 'Expose a plate' });
  const box = ui.readout('In the box at one time', 'Light quanta on their way from the needle to the piece of plate shown, one metre, counted as blue light of 450 nm. From the energy Taylor gave for his weakest light.');
  const clock = ui.readout('Clock');
  ui.heading('Plate', 'Compare the same pair of bright and dark lines on every plate, for example the first bright line outside the shadow and the dark one next to it.');
  const hi = ui.slider({ label: 'Bright line', min: -HALF, max: HALF, step: 0.01, value: -0.6, format: (v) => `${v.toFixed(2)} mm`, onInput: () => read() });
  const lo = ui.slider({ label: 'Dark line', min: -HALF, max: HALF, step: 0.01, value: 0.6, format: (v) => `${v.toFixed(2)} mm`, onInput: () => read() });
  const now = ui.readout('Contrast', 'Difference of the light at the two marks over their sum: 1 for perfect darkness between bright lines, 0 for no lines at all.');
  const book = ui.table(['Glasses', 'Time', 'Contrast']);
  const act = ui.buttons({ 'Note the contrast': () => { const v = here(); (plate.glasses === 0 ? notes.bright : plate.glasses > 2 ? notes.weak : []).push(v); book.add([plate.glasses, span(plate.time), v.toFixed(3)]); plate.noted = true; lock(); done(); }, Clear: () => { notes.bright = []; notes.weak = []; book.clear(); done(); } }, { main: 'Note the contrast' });
  const res = ui.readout('Weak light over direct light', 'Mean contrast with three or four glasses, divided by the mean contrast without any.');

  function info() { const n = P.between(glasses.value, AREA); box(n >= 10 ? `${Number(n.toPrecision(2)).toLocaleString('en-GB')} quanta` : `${n.toPrecision(2)} quanta`); }
  function at(mm) { const i = (mm / HALF + 1) / 2 * COLS; let s = 0, n = 0; for (let k = Math.floor(i - 7); k <= i + 7; k++) if (k >= 0 && k < COLS) { s += columns[k]; n++; } return P.light(s / n); }
  const here = () => P.contrast(at(hi.value), at(lo.value));
  function read() { const v = plate && !run && plate.done > 0.05 ? here() : NaN; now(Number.isFinite(v) ? v.toFixed(3) : '-'); film.redraw(); trace.redraw(); }
  function lock() { go['Expose a plate'].disabled = go['Equal light'].disabled = !!run; act['Note the contrast'].disabled = !!run || !plate || plate.noted || plate.done < 0.05 || plate.done > 3; }
  function done() { act.Clear.disabled = !book || !(notes.bright.length + notes.weak.length); if (!notes.bright.length || !notes.weak.length) { res('-'); return; } const a = P.mean(notes.weak), b = P.mean(notes.bright), v = a.m / b.m, e = v * Math.hypot(Math.max(a.err, 0.012 / Math.sqrt(notes.weak.length)) / a.m, Math.max(b.err, 0.012 / Math.sqrt(notes.bright.length)) / b.m); res(`${v.toFixed(2)} \u00b1 ${e.toFixed(2)}`); ui.answer(v, e); }
  function develop(part) { // grains: each has its own fixed threshold, so they come up one after another
    plate.done = P.effect(plate.glasses, plate.time * part); const g = store.getContext('2d'), im = g.createImageData(COLS, ROWS), d = im.data, r = ui.random(plate.seed), p = PATTERN.map((v) => P.black(plate.done * v)); columns.fill(0);
    for (let y = 0, q = 0; y < ROWS; y++) for (let x = 0; x < COLS; x++, q += 4) { const t = r(), on = t < p[x]; if (on) columns[x]++; const v = on ? 30 + 40 * (t / p[x]) : 214 - 14 * ((t * 7) % 1); d[q] = v; d[q + 1] = v * 0.97; d[q + 2] = v * 0.9; d[q + 3] = 255; }
    for (let x = 0; x < COLS; x++) columns[x] /= ROWS; g.putImageData(im, 0, 0);
  }
  ui.loop((dt) => { if (!run) return; run.t += dt; phase += dt; const f = Math.min(1, run.t / run.all); develop(f ** 2); clock(span(plate.time * f ** 2)); if (f >= 1) { run = null; all = [1]; lock(); read(); } film.redraw(); trace.redraw(); bench.redraw(); });
  info(); clock('-'); lock(); read(); done(); bench.redraw();
}
