import * as P from './hanbury-brown-twiss-1956.physics.js';

const MAX = 14, TAU = 2 * Math.PI, HOURS = 60; // minutes of observing per second

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), sky = ui.random(1956), pts = [];
  let running = false, sum = 0, time = 0, total = 0, twinkle = 1, shown = 0;
  const stars = Array.from({ length: 170 }, () => [sky(), sky() ** 1.1, 0.12 + 0.55 * sky() ** 4, sky() < 0.1 ? 2 : 1]);
  const hills = Array.from({ length: 90 }, (_, i) => 5 + 3 * Math.sin(i * 0.21) + 2 * Math.sin(i * 0.53 + 1) + (sky() < 0.35 ? 6 * sky() : 0));
  // flicker of the light at the two mirrors, and the far larger noise of the tubes
  const N = 220, field = Array.from({ length: 6 }, () => [0, 0]), trace = [[], []];
  function advance() {
    for (const q of field) { q[0] += 0.45 * (rnd.normal() - q[0]); q[1] += 0.6 * (q[0] - q[1]); }
    const c = lamp.value === 'star' ? P.coherence(base.value) : 0, s = Math.sqrt(1 - c * c), v = field.map((q) => q[1] * 1.9), I = (a, b) => a * a + b * b;
    const own = [I(v[0], v[1]), I(c * v[0] + s * v[2], c * v[1] + s * v[3])];
    for (const k of [0, 1]) { trace[k].push(flicker.value ? own[k] * 0.42 - 0.6 : v[4 + k] * 0.62); if (trace[k].length > N) trace[k].shift(); }
  }

  const view = ui.canvas({
    ratio: 1.9, minHeight: 380, label: 'Two searchlight mirrors under the night sky, pointed at Sirius, with cables to a correlator',
    caption: 'Mirrors and spacing are to scale with each other. The view is from behind the mirrors.',
    draw(g, w, h) {
      const s = w < 560, gy = h * 0.62, hz = h * 0.5, scale = (w - 24) / (MAX + P.MIRROR + 0.3), R = P.MIRROR * scale / 2, cx = w / 2, my = gy - R * 1.25 - 4;
      const text = (t, x, y, al = 'center', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(t, x, y); };
      const grd = g.createLinearGradient(0, 0, 0, hz); grd.addColorStop(0, '#04060c'); grd.addColorStop(1, '#141a27'); g.fillStyle = grd; g.fillRect(0, 0, w, hz);
      for (const [x, y, b, z] of stars) { g.fillStyle = `rgba(225,232,255,${b})`; g.fillRect(x * w, y * hz * 0.94, z, z); }
      const sx = cx, sy = h * 0.13, star = lamp.value === 'star';
      g.fillStyle = '#080a0d'; g.beginPath(); g.moveTo(0, hz + 6); hills.forEach((v, i) => g.lineTo(i / 89 * w, hz + 4 - v)); g.lineTo(w, hz + 6); g.closePath(); g.fill();
      const gr = g.createLinearGradient(0, hz, 0, h * 0.75); gr.addColorStop(0, '#0a0d0c'); gr.addColorStop(1, '#141715'); g.fillStyle = gr; g.fillRect(0, hz + 4, w, h * 0.77 - hz);
      // Sirius
      const b = twinkle, r = (s ? 32 : 54) * (0.85 + 0.15 * b), q = g.createRadialGradient(sx, sy, 0, sx, sy, r);
      q.addColorStop(0, `rgba(255,255,255,${b})`); q.addColorStop(0.07, `rgba(222,234,255,${0.95 * b})`); q.addColorStop(0.18, `rgba(150,185,255,${0.22 * b})`); q.addColorStop(1, 'rgba(120,160,255,0)');
      g.fillStyle = q; g.fillRect(sx - r, sy - r, 2 * r, 2 * r); text('Sirius', sx + 16, sy - 8, 'left', '#cfcfcf');

      const d = base.value * scale / 2;
      for (const k of [-1, 1]) {
        const x = cx + k * d;
        // starlight falling on the mirror
        if (star) { const l = g.createLinearGradient(sx, sy, x, my); l.addColorStop(0, 'rgba(170,200,255,.02)'); l.addColorStop(1, `rgba(170,200,255,${0.2 * b})`); g.fillStyle = l; g.beginPath(); g.moveTo(sx, sy); g.lineTo(x - R * 0.96, my); g.lineTo(x + R * 0.96, my); g.fill(); }
        // stand, fork and drum
        g.fillStyle = '#000'; g.globalAlpha = 0.5; g.beginPath(); g.ellipse(x, gy + 3, R * 1.1, R * 0.17, 0, 0, TAU); g.fill(); g.globalAlpha = 1;
        g.fillStyle = '#34383a'; g.fillRect(x - R * 0.75, gy - R * 0.2, R * 1.5, R * 0.2); g.fillRect(x - R * 0.14, gy - R * 0.45, R * 0.28, R * 0.3);
        g.strokeStyle = '#4b5154'; g.lineWidth = Math.max(2.5, R * 0.1); g.beginPath(); g.moveTo(x - R * 1.07, my); g.lineTo(x - R * 1.07, my + R * 0.45); g.arc(x, my + R * 0.05, R * 1.13, Math.PI * 0.87, Math.PI * 0.13, true); g.lineTo(x + R * 1.07, my); g.stroke();
        const m = g.createLinearGradient(x - R, my - R, x + R, my + R); m.addColorStop(0, '#7d8488'); m.addColorStop(0.45, '#4a5053'); m.addColorStop(1, '#25292b');
        g.fillStyle = m; g.beginPath(); g.ellipse(x, my, R, R * 0.96, 0, 0, TAU); g.fill();
        g.strokeStyle = star ? `rgba(200,220,255,${0.5 + 0.4 * b})` : '#8b9194'; g.lineWidth = 1.5; g.beginPath(); g.ellipse(x, my, R, R * 0.96, 0, 0, TAU); g.stroke();
        g.strokeStyle = 'rgba(0,0,0,.35)'; g.lineWidth = 1; for (const f of [0.72, 0.4]) { g.beginPath(); g.ellipse(x, my + R * 0.04, R * f, R * f * 0.96, 0, 0, TAU); g.stroke(); }
        g.fillStyle = '#1c2022'; g.beginPath(); g.arc(x, my + R * 0.04, R * 0.13, 0, TAU); g.fill();
        // cable to the correlator
        g.strokeStyle = ui.COLORS[k < 0 ? 0 : 1]; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, my + R * 0.08); g.bezierCurveTo(x, gy + h * 0.06, cx + k * 40, gy + h * 0.02, cx + k * 14, h * 0.755); g.stroke();
      }
      // spacing
      const yy = gy + h * 0.055; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.beginPath(); g.moveTo(cx - d, yy); g.lineTo(cx + d, yy); for (const k of [-1, 1]) { g.moveTo(cx + k * d, yy - 5); g.lineTo(cx + k * d, yy + 5); } g.stroke();
      const lab = base.value.toFixed(1) + ' m', lw = g.measureText(lab).width + 10; g.fillStyle = '#111412'; g.fillRect(cx - lw / 2, yy - 9, lw, 18); text(lab, cx, yy + 4, 'center', '#ededed');

      // correlator: two currents and the integrating motor
      const top = h * 0.755, bh = h - top; g.fillStyle = '#0b0c0c'; g.fillRect(0, top, w, bh); g.strokeStyle = '#3a3a3a'; g.beginPath(); g.moveTo(0, top + 0.5); g.lineTo(w, top + 0.5); g.stroke();
      const dr = Math.min(bh * 0.36, 40), dx = w - dr - 16, dy = top + bh / 2 + 7, x0 = 12, x1 = dx - dr - 16;
      for (const k of [0, 1]) { const y = top + bh * (k ? 0.76 : 0.42); g.strokeStyle = ui.COLORS[k]; g.lineWidth = 1.4; g.beginPath(); trace[k].forEach((v, i) => g.lineTo(x0 + i / (N - 1) * (x1 - x0), y - Math.max(-1.3, Math.min(1.5, v)) * bh * 0.13)); g.stroke(); }
      text(flicker.value ? 'Flicker of the light alone' : s ? 'Current of each tube' : 'Current of each photomultiplier', x0, top + 17, 'left'); text('Correlation', w - 12, top + 17, 'right');
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(dx, dy, dr, 0, TAU); g.stroke();
      for (let i = 0; i < 20; i++) { const a = i / 20 * TAU, l = i % 5 ? 0.9 : 0.8; g.beginPath(); g.moveTo(dx + Math.sin(a) * dr * l, dy - Math.cos(a) * dr * l); g.lineTo(dx + Math.sin(a) * dr, dy - Math.cos(a) * dr); g.stroke(); }
      const a = sum / 100 * TAU; g.strokeStyle = '#ededed'; g.lineWidth = 2; g.beginPath(); g.moveTo(dx, dy); g.lineTo(dx + Math.sin(a) * dr * 0.78, dy - Math.cos(a) * dr * 0.78); g.stroke();
    },
    drag(p) { if (!running) base.set(Math.max(2.5, Math.min(MAX, Math.round(2 * Math.abs(p.x - p.w / 2) / ((p.w - 24) / (MAX + P.MIRROR + 0.3)) * 10) / 10))); },
  });

  const plot = ui.plot({
    x: 'Spacing of the mirrors, m', y: 'Correlation', xlim: [0, MAX + 1], ylim: [-0.5, 1.5], ratio: 2.4, minHeight: 230,
    label: 'Correlation relative to a point source against spacing',
    series: () => {
      const r = [];
      if (pts.length) r.push({ points: Array.from({ length: 80 }, (_, i) => [i * (MAX + 1) / 79, P.correlation(i * (MAX + 1) / 79, size.value)]), color: '#9a9a9a' });
      if (running && time > 15) { const q = P.normalised(sum, time); r.push({ points: [[base.value, q.value, q.err]], dots: true, color: '#cfcfcf' }); }
      r.push({ points: pts, dots: true, color: ui.COLORS[2] }); return r;
    },
  });
  const paint = () => { view.redraw(); plot.redraw(); };

  ui.heading('Mirrors', 'Each mirror gathers starlight onto a photomultiplier. The mirrors need not be accurate, because only the flicker of the current is used.');
  const base = ui.slider({ label: 'Spacing', min: 2.5, max: MAX, step: 0.1, value: 2.5, format: (v) => v.toFixed(1) + ' m', onInput: () => { sum = time = 0; refill(); tell(); paint(); } });
  const b = ui.buttons({ Observe: () => {
    if (!running) { sum = time = 0; running = true; } else {
      running = false;
      if (time >= 30) {
        const q = P.normalised(sum, time);
        if (lamp.value === 'star') pts.push([base.value, q.value, q.err]);
        book.add([lamp.value === 'star' ? base.value.toFixed(1) : 'lamps', (time / 60).toFixed(1), P.inNoise(sum, time).toFixed(1), `${q.value.toFixed(2)} \u00b1 ${q.err.toFixed(2)}`]);
      }
    }
    able(); paint();
  } }, { main: 'Observe' });
  const rT = ui.readout('Observing time', 'One hour passes in a second. The noise falls with the square root of the time: four times as long for half the error.');
  const rC = ui.readout('Correlation / noise', 'How far the correlation counter stands from zero, in units of its own random wandering. Below about 3 it could be chance.');
  const rN = ui.readout('Relative to a point', 'The reading divided by what a star too small to measure would give in the same time.');
  const book = ui.table(['Spacing, m', 'Hours', '/ noise', 'Relative']);

  ui.heading('Size of the star', 'The curve is the correlation expected for a round, evenly bright disc. A wide star loses it at a short spacing.');
  const size = ui.slider({ label: 'Star diameter', min: 1, max: 15, step: 0.05, value: 12, format: (v) => v.toFixed(2) + ' mas', tip: 'In milliarcseconds, thousandths of a second of arc. One is about the height of a tall person standing on the Moon, seen from the Earth.', onInput: () => { fit(); plot.redraw(); } });
  const rM = ui.readout('Misfit', 'Sum of the squared distances of your readings from the curve, each in units of its error. The best diameter makes it smallest; about one per reading is normal.');
  const b2 = ui.buttons({ 'Use this diameter': () => { const e = P.fitError(pts, size.value); ui.answer(size.value, Number.isFinite(e) ? e : null); }, Clear: () => { pts.length = 0; total = 0; book.clear(); able(); paint(); } }, { main: 'Use this diameter' });

  ui.heading('Look closer');
  const lamp = ui.choice({ options: { star: 'Sirius', lamps: 'Two small lamps' }, value: 'star', onChange: () => { sum = time = 0; refill(); tell(); paint(); } });
  const flicker = ui.toggle({ label: 'Show the flicker without the tube noise', tip: 'The random arrival of electrons in the tubes is far larger than the flicker of the light, so this could not be seen. With the mirrors together the two traces are almost the same. Apart, they differ. A lamp in front of each mirror gives two unrelated traces: a test that the instrument does not invent a correlation.', onChange: () => { refill(); paint(); } });

  function refill() { for (let i = 0; i < N; i++) advance(); }
  function fit() { rM(pts.length ? P.misfit(pts, size.value).toFixed(1) : '-'); }
  function able() {
    b.Observe.textContent = running ? 'Stop and note' : 'Observe'; base.enable(!running); fit();
    const n = new Set(pts.map((p) => p[0])).size; b2['Use this diameter'].disabled = n < 3; b2['Use this diameter'].title = n < 3 ? 'Take readings at three spacings or more' : ''; b2.Clear.disabled = !pts.length;
    for (const x of lampBox) x.disabled = running;
  }
  function tell() {
    const q = P.normalised(sum, time); rT(`${(time / 60).toFixed(1)} h`); rC(time > 15 ? P.inNoise(sum, time).toFixed(1) : '-'); rN(time > 15 ? `${q.value.toFixed(2)} \u00b1 ${q.err.toFixed(2)}` : '-');
  }
  const lampBox = [...document.querySelectorAll('#panel .seg button')];
  refill(); able(); tell();

  ui.loop((dt, t) => {
    if (running) {
      const m = dt * HOURS; time += m; total += m; sum = P.integrate(sum, m, lamp.value === 'star' ? P.correlation(base.value) : 0, rnd);
      if (t - shown > 0.15) { shown = t; tell(); plot.redraw(); }
    }
    if (ui.calm && !running) return;
    twinkle += (0.8 + 0.28 * rnd.normal() - twinkle) * Math.min(1, dt * 9); twinkle = Math.max(0.45, Math.min(1, twinkle));
    if (!ui.calm) { advance(); if (running) advance(); }
    view.redraw();
  });
}
