import * as P from './ives-stilwell-1938.physics.js';

const SPAN = 0.6, WIDTH = 0.13, NAMES = ['From the front', 'At rest', 'In the mirror'];

export default function (ui) {
  let held = null; // the mark in hand
  const seed = Date.now() % 1e6; let count = 0, plate = null, notes = [], phase = 0, busy = 0;

  const tube = ui.canvas({
    ratio: 2.7, minHeight: 230, label: 'Discharge tube with accelerating plates, beam of atoms, mirror and window', caption: 'The tube from the side, not to scale. The angle between beam and line of sight is drawn larger than its 7 degrees.',
    draw(g, w, h) {
      const u = w / 100, y = h * 0.52, on = true, dim = busy > 0 ? 1 : 0.4, tilt = 0.22, X0 = 30 * u, X1 = 78 * u, ox = 55 * u, at = (x) => y - (x - ox) * tilt;
      g.fillStyle = '#101214'; g.strokeStyle = '#6a6a6a'; g.lineWidth = 1.2; g.beginPath(); g.rect(5 * u, h * 0.2, 80 * u, h * 0.64); g.fill(); g.stroke();
      g.globalAlpha = dim; if (on) { const q = g.createLinearGradient(6 * u, 0, X0, 0); q.addColorStop(0, 'rgba(235,150,190,.10)'); q.addColorStop(1, 'rgba(235,150,190,.42)'); g.fillStyle = q; g.fillRect(6 * u, h * 0.24, 17 * u, h * 0.56); }
      // line of sight: from the mirror through the beam and out of the window
      const mx = 36 * u, wx = 85 * u; if (on) for (const [d, c] of [[-3, 'rgba(90,190,255,.9)'], [3, 'rgba(120,225,150,.9)']]) { g.strokeStyle = c; g.lineWidth = 2; g.beginPath(); g.moveTo(d < 0 ? ox : mx, at(d < 0 ? ox : mx) + d); g.lineTo(94 * u, at(94 * u) + d); g.stroke(); if (d > 0) { g.strokeStyle = 'rgba(120,225,150,.45)'; g.beginPath(); g.moveTo(ox, y + 9); g.lineTo(mx, at(mx) + 6); g.stroke(); } }
      if (on) { g.fillStyle = 'rgba(120,190,255,.16)'; g.fillRect(27 * u, y - h * 0.05, X1 - 27 * u, h * 0.1); g.fillStyle = '#cfe6ff'; const r = ui.random(4); for (let k = 0; k < 46; k++) { const s = (r() + phase * (0.8 + 0.1 * r())) % 1; g.fillRect(27 * u + s * (X1 - 27 * u), y + (r() - 0.5) * h * 0.09, 2.4, 2.4); } }
      g.globalAlpha = 1; g.fillStyle = '#b9bec2'; for (const x of [23, 27]) for (const s of [-1, 1]) g.fillRect(x * u, s < 0 ? h * 0.24 : y + h * 0.055, 3, s < 0 ? y - h * 0.055 - h * 0.24 : h * 0.8 - y - h * 0.055);
      g.save(); g.translate(mx, at(mx)); g.rotate(-Math.atan(tilt)); g.strokeStyle = '#f0f0f0'; g.lineWidth = 4; g.beginPath(); g.arc(h * 0.62, 0, h * 0.62 + 2, Math.PI - 0.16, Math.PI + 0.16); g.stroke(); g.restore();
      g.fillStyle = 'rgba(180,215,235,.8)'; g.fillRect(wx - 2, at(wx) - h * 0.09, 4, h * 0.18);
      g.fillStyle = '#17181a'; g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.fillRect(94 * u, at(94 * u) - h * 0.1, 6 * u, h * 0.2); g.strokeRect(94 * u, at(94 * u) - h * 0.1, 6 * u, h * 0.2);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Discharge', 14 * u, h * 0.2 - 8); g.fillText(`${volts.value.toFixed(1)} kV`, 22 * u, h * 0.84 + 18); g.fillText('Mirror', Math.max(mx, 22 * u + 58), h * 0.84 + 18); g.fillText('Atoms', 64 * u, y + h * 0.15); g.textAlign = 'right'; g.fillText('Spectrograph', w - 4, h * 0.13);
    },
  });

  const strip = ui.canvas({
    ratio: 6, minHeight: 104, label: 'Whole photographic plate with all lines', caption: 'The whole plate. A pair for each kind of ion lies around the line of atoms at rest. The three boxes are enlarged below.',
    draw(g, w, h) {
      const X = (l) => w / 2 + (l - P.LAMBDA) / 28 * (w / 2 - 10), H = h - 30; g.fillStyle = plate ? '#cbc5b6' : '#1a1a1a'; g.fillRect(10, 4, w - 20, H);
      if (!plate) { g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText('No exposure yet', w / 2, 4 + H / 2 + 4); }
      if (plate) { g.fillStyle = 'rgba(28,24,20,.9)'; g.fillRect(X(P.LAMBDA) - 1.5, 4, 3, H); for (const n of [2, 3]) { const l = P.lines(P.beta(plate.volts, n)); g.fillStyle = `rgba(28,24,20,${n === 2 ? 0.62 : 0.48})`; g.fillRect(X(l.front) - 1, 4, 2, H); g.fillRect(X(l.back) - 1, 4, 2, H); } g.strokeStyle = '#e76624'; g.lineWidth = 1.4; plate.near.forEach((l) => g.strokeRect(X(l) - 5, 7, 10, H - 6)); }
      g.fillStyle = '#a3a3a3'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.textAlign = 'center'; for (let l = 4835; l <= 4885; l += 5) { g.beginPath(); g.moveTo(X(l), H + 7); g.lineTo(X(l), H + 12); g.stroke(); if (l % 10 === 0) g.fillText(l, X(l), h - 5); }
    },
  });

  const boxes = (w) => { const gap = 8, b = (w - 2 * gap) / 3; return [0, 1, 2].map((i) => [i * (b + gap), b]); };
  const zoom = ui.canvas({
    ratio: 3.4, minHeight: 210, label: 'The three lines through the microscope', caption: 'Through the measuring microscope, wavelengths in angstrom (tenths of a nanometre). Drag each line onto the middle of the dark band.',
    draw(g, w, h) {
      const H = h - 54; boxes(w).forEach(([x0, b], i) => {
        g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText(NAMES[i], x0 + b / 2, 13);
        if (!plate) { g.fillStyle = '#1a1a1a'; g.fillRect(x0, 20, b, H); return; }
        const r = ui.random(plate.seed + i), px = 2, at = plate.at[i] - plate.near[i], s = i === 1 ? WIDTH * 0.8 : WIDTH, depth = i === 1 ? 0.85 : 0.66;
        for (let x = 0; x < b; x += px) { const d = ((x + 1) / b * 2 - 1) * SPAN - at, v = depth * Math.exp(-d * d / (2 * s * s)); for (let y = 0; y < H; y += 3) { const k = Math.max(0, Math.min(1, 1 - v + 0.34 * (r() - 0.5))); g.fillStyle = `rgb(${28 + 176 * k | 0},${24 + 173 * k | 0},${20 + 162 * k | 0})`; g.fillRect(x0 + x, 20 + y, Math.min(px, b - x), Math.min(3, H - y)); } }
        const c = x0 + (sl[i].value / SPAN + 1) / 2 * b; g.strokeStyle = '#e76624'; g.lineWidth = 1.4; g.beginPath(); g.moveTo(c, 20); g.lineTo(c, 20 + H); g.stroke();
        g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.fillStyle = '#a3a3a3'; for (let k = -5; k <= 5; k++) { const x = x0 + (k / 10 / SPAN + 1) / 2 * b; g.beginPath(); g.moveTo(x, H + 24); g.lineTo(x, H + (k ? 29 : 34)); g.stroke(); } g.fillText(plate.near[i].toFixed(1), x0 + b / 2, h - 5);
      });
    },
    drag(p) { if (p.type === 'up') return; if (p.type === 'down') held = Math.max(0, Math.min(2, Math.floor(p.x / p.w * 3))); const i = held, [x0, b] = boxes(p.w)[i]; sl[i].set(Math.max(-SPAN, Math.min(SPAN, ((p.x - x0) / b * 2 - 1) * SPAN))); },
  });

  const graph = ui.plot({ x: 'Half the distance between the shifted lines, \u00c5', y: 'Middle minus rest, \u00c5', ratio: 2.8, minHeight: 210, xlim: [0, 24], ylim: () => [-0.02, Math.max(0.065, ...notes.map((n) => n[1] + 0.005))],
    series: () => { const c = Array.from({ length: 49 }, (_, i) => [i / 2, P.expected(i / 2)]); return [{ name: 'Your plates', points: notes, dots: true, line: false }, ...(notes.length ? [{ name: 'Moving clocks run slow', points: c, color: ui.COLORS[1] }, { name: 'They do not', points: [[0, 0], [24, 0]], color: '#8a8a8a' }] : [])]; } });

  ui.heading('Tube');
  const volts = ui.slider({ label: 'Voltage', min: 7, max: 20, step: 0.1, value: 13.6, format: (v) => `${v.toFixed(1)} kV`, onInput: () => tube.redraw() });
  const ion = { value: '2' };
  ui.choice({ options: [['2', 'Pair from H\u2082'], ['3', 'Pair from H\u2083']], value: '2', onChange: (v) => { ion.value = v; if (plate) develop(false); } });
  ui.text('Ions of two or three atoms are sped up, then break apart.');
  const fire = ui.buttons({ 'Expose a plate': () => { busy = 1.4; fire['Expose a plate'].disabled = true; tube.redraw(); } }, { main: 'Expose a plate' });
  function develop(fresh) {
    if (fresh) plate = { volts: volts.value * 1000 * (1 + 0.004 * ui.random(seed + 3 * ++count).normal()) };
    const r = ui.random(seed + 31 * count + +ion.value), l = P.lines(P.beta(plate.volts, +ion.value)), shift = 0.12 * (r() - 0.5);
    plate.seed = seed + 77 * count + +ion.value; plate.ion = +ion.value; plate.noted = false;
    plate.near = [l.front, P.LAMBDA, l.back].map((v) => Math.round(v * 5) / 5); plate.at = [l.front, P.LAMBDA, l.back].map((v) => v + shift + 0.0015 * r.normal());
    sl.forEach((s, i) => s.set([-0.45, 0.45, -0.45][i])); read(); strip.redraw();
  }
  ui.heading('Microscope', 'A thousandth of an angstrom matters here. Use the arrow keys for the last steps.');
  const sl = NAMES.map((n, i) => ui.slider({ label: n, min: -SPAN, max: SPAN, step: 0.001, value: 0, format: (v) => (plate ? (plate.near[i] + v).toFixed(3) : '-'), onInput: () => read() }));
  const hOut = ui.readout('Half the distance', 'Grows with speed: the ordinary Doppler shift.'), dOut = ui.readout('Middle minus rest', 'The middle of the two shifted lines, minus the line of atoms at rest. Zero if a moving atom keeps the same time as one at rest.');
  const book = ui.table(['kV', 'Ion', 'Half, \u00c5', 'Middle, \u00c5']);
  const act = ui.buttons({ 'Note this plate': () => { const [h, d] = value(); notes.push([h, d]); book.add([(plate.volts / 1000).toFixed(1), plate.ion === 2 ? 'H\u2082' : 'H\u2083', h.toFixed(2), d.toFixed(4)]); plate.noted = true; read(); done(); }, Clear: () => { notes = []; book.clear(); done(); } }, { main: 'Note this plate' });
  const res = ui.readout('Share of the slowing');
  function value() { const v = sl.map((s, i) => plate.near[i] + s.value); return [P.half(v[0], v[2]), P.drift(...v)]; }
  function read() { const v = plate && value(); hOut(v ? `${v[0].toFixed(3)} \u00c5` : '-'); dOut(v ? `${v[1].toFixed(4)} \u00c5` : '-'); act['Note this plate'].disabled = !plate || plate.noted; zoom.redraw(); }
  function done() { const f = notes.length ? P.share(notes) : null, err = f && (Number.isFinite(f.err) ? f.err : 0.15); act.Clear.disabled = !notes.length; res(f ? `${f.k.toFixed(2)} \u00b1 ${err.toFixed(2)}` : '-'); if (notes.length > 1) ui.answer(f.k, err); graph.redraw(); }
  ui.loop((dt) => { if (busy <= 0) return; busy -= dt; if (!ui.calm) phase = (phase + dt * 0.7) % 1; if (busy <= 0) { fire['Expose a plate'].disabled = false; develop(true); } tube.redraw(); });
  read(); done(); tube.redraw();
}
