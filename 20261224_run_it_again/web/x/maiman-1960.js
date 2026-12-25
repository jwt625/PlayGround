import * as P from './maiman-1960.physics.js';

const A = 691.6, B = 696, STRONG = 70, RED = '255,48,36';

export default function (ui) {
  const seed = Date.now() % 1e6; let count = 0, shot = null, before = null, glow = 0, marks = [], drawn = null;

  const bench = ui.canvas({
    ratio: 3.1, minHeight: 170, label: 'Ruby inside a coiled flash lamp, slit, grating and photographic plate',
    caption: 'Section from the side, not to scale. The housing is cut open.',
    draw(g, w, h) {
      const u = w / 100, y0 = h * 0.42, X = (x) => x * u, Y = (y) => y0 + y * u, on = glow > 0, lit = Math.min(1, glow * 1.6);
      const poly = (p, fill, a = 1) => { g.globalAlpha = a; g.fillStyle = fill; g.beginPath(); p.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.closePath(); g.fill(); g.globalAlpha = 1; };
      const rect = (x, y, dx, dy, fill, line) => { g.fillStyle = fill; g.fillRect(X(x), Y(y), dx * u, dy * u); if (line) { g.strokeStyle = line; g.lineWidth = 1; g.strokeRect(X(x), Y(y), dx * u, dy * u); } };
      const line = (x, y, x2, y2, c, t = 1.2) => { g.strokeStyle = c; g.lineWidth = t; g.beginPath(); g.moveTo(X(x), Y(y)); g.lineTo(X(x2), Y(y2)); g.stroke(); };
      // housing: tube wall cut open, end plates, opening on the right
      rect(3, -9, 22, 18, '#0c0c0d');
      if (on) rect(3, -9, 22, 18, `rgba(235,240,255,${0.16 * lit})`);
      for (const y of [-9, 8]) rect(3, y, 22, 1, '#8d9296');
      rect(3, -9, 1, 18, '#8d9296'); rect(24, -9, 1, 7.2, '#8d9296'); rect(24, 1.8, 1, 7.2, '#8d9296');
      // coil of the lamp: rear half, then ruby, then front half
      const turns = 6, coil = (front) => { g.strokeStyle = on ? `rgba(245,248,255,${front ? 0.95 : 0.6})` : front ? '#aeb6bc' : '#565c61'; g.lineWidth = Math.max(2, 0.8 * u); g.lineCap = 'round'; for (let k = 0; k < turns; k++) { g.beginPath(); for (let i = 0; i <= 14; i++) { const q = (i / 14) * Math.PI + (front ? 0 : Math.PI), x = 8 + (k + q / (2 * Math.PI)) * 2, y = 5.6 * Math.cos(q); i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); } g.stroke(); } g.lineCap = 'butt'; };
      coil(false);
      rect(4, -0.7, 5, 1.4, '#6e7276');
      rect(9, -2.4, 10, 4.8, on ? `rgb(${120 + 130 * lit},${30 + 20 * lit},40)` : '#7d2433', '#b0606c');
      rect(8.7, -2.4, 0.5, 4.8, '#e4e8ea'); rect(18.8, -2.4, 0.5, 2.05, '#e4e8ea'); rect(18.8, 0.35, 0.5, 2.05, '#e4e8ea');
      coil(true);
      for (const x of [8, 20]) rect(x - 0.8, 7.5, 1.6, 2, '#e9e4d6', '#7a766c'); // insulators in the wall
      g.strokeStyle = on ? '#8f979c' : '#5c6368'; g.lineWidth = 1.3; g.beginPath(); g.moveTo(X(8), Y(5.6)); g.lineTo(X(8), Y(12)); g.moveTo(X(20), Y(5.6)); g.lineTo(X(20), Y(12)); g.stroke();
      rect(6, 11.4, 16, 3.6, '#17181a', '#6a6a6a');
      // light from the hole: imaged on the slit, made parallel, turned by the grating, focused on the plate
      const th = 28 * Math.PI / 180, c = Math.cos(th), s = Math.sin(th), D = (d, v) => [66 + d * c - v * s, d * s + v * c], b = 3 * c, a = 0.2 + 0.5 * lit * (shot ? Math.max(0.35, shot.power) : 0), F = D(25, 0);
      if (on) {
        const red = `rgb(${RED})`;
        poly([[19.3, 0], [33, -3], [45, 0], [33, 3]], red, a); poly([[45, 0], [57, -3], [66, -3], [66, 3], [57, 3]], red, a);
        poly([[66, -3], D(12 , -b), F, D(12, b), [66, 3]], red, a);
      }
      const lens = (x, y, half, q) => { g.save(); g.translate(X(x), Y(y)); g.rotate(q); g.fillStyle = 'rgba(170,205,225,.3)'; g.strokeStyle = '#9fb4c0'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, -half * u); g.quadraticCurveTo(1.5 * u, 0, 0, half * u); g.quadraticCurveTo(-1.5 * u, 0, 0, -half * u); g.fill(); g.stroke(); g.restore(); };
      lens(33, 0, 4.2, 0); lens(57, 0, 4.2, 0); lens(...D(12, 0), 4.2, th);
      line(45, -5, 45, -0.3, '#cfcfcf', 2.5); line(45, 0.3, 45, 5, '#cfcfcf', 2.5);
      rect(65.7, -4.6, 0.6, 9.2, 'rgba(190,205,215,.55)', '#aab6bd'); g.strokeStyle = '#dfe6ea'; g.lineWidth = 1; for (let y = -4.2; y <= 4.2; y += 0.7) { g.beginPath(); g.moveTo(X(66.3), Y(y)); g.lineTo(X(66.8), Y(y)); g.stroke(); }
      line(...D(25.2, -5), ...D(25.2, 5), '#d9d3c0', 4);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const T = (t, x, y) => g.fillText(t, X(x), Y(y));
      const small = w < 560; T(small ? 'Lamp, ruby' : 'Coiled lamp around the ruby', small ? 16 : 14, -10.6); T('Slit', 45, -6.4); T('Grating', 66, -6.4); g.textAlign = 'left'; g.fillText('Supply', X(23.5), Y(13.2) + 5); g.textAlign = 'right'; g.fillText('Plate', X(...[D(25, 0)[0]]) - 3.8 * u, Y(D(25, 5)[1]) + 6);
    },
  });

  const sx = (nm, w) => 14 + (nm - A) / (B - A) * (w - 28);
  const film = ui.canvas({
    ratio: 2.3, minHeight: 320, label: 'Spectrum of the red light: the plate and the amount of light along it',
    caption: 'Top: the plate, shown as light. Below: the light along it. Each trace is scaled to its own highest point. Drag the white line.',
    draw(g, w, h) {
      const strip = Math.round(h * 0.2), base = h - 40, top = strip + 54, H = base - top; g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h); g.fillStyle = '#050505'; g.fillRect(14, 6, w - 28, strip);
      g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.lineWidth = 1;
      for (let k = Math.ceil(A * 10); k <= B * 10; k++) { const x = sx(k / 10, w), whole = k % 10 === 0; g.strokeStyle = whole ? '#2e2e2e' : '#4a4a4a'; g.beginPath(); g.moveTo(x, whole ? top : base); g.lineTo(x, base + (whole ? 6 : 3)); g.stroke(); if (whole) g.fillText(k / 10, Math.min(w - 26, x), base + 20); }
      g.strokeStyle = '#6a6a6a'; g.beginPath(); g.moveTo(14, base); g.lineTo(w - 14, base); g.stroke(); g.fillText('Wavelength, nm', w / 2, h - 5);
      if (!shot) { g.fillStyle = '#6f6f6f'; g.fillText('Fire the lamp to record a spectrum', w / 2, top + H / 2); } else {
        if (drawn?.shot !== shot || drawn.w !== w) { const cv = document.createElement('canvas'); cv.width = Math.round(w - 28); cv.height = 1; const q = cv.getContext('2d'); for (let i = 0; i < cv.width; i++) { const v = Math.max(0, value(shot, A + (i + 0.5) / cv.width * (B - A))); q.fillStyle = `rgba(${RED},${v ** 0.75})`; q.fillRect(i, 0, 1, 1); } drawn = { shot, w, cv }; }
        g.drawImage(drawn.cv, 14, 6, w - 28, strip);
        const trace = (s, col, dash) => { g.strokeStyle = col; g.lineWidth = dash ? 1.3 : 1.8; g.setLineDash(dash ? [5, 4] : []); g.beginPath(); for (let i = 0; i <= 440; i++) { const nm = A + i / 440 * (B - A), x = sx(nm, w), y = base - H * value(s, nm); i ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); g.setLineDash([]); };
        if (before) trace(before, '#8a8a8a', true); trace(shot, '#ff5a48');
        g.textAlign = 'right'; g.fillStyle = '#ff7a6a'; g.fillText(`This flash, ${shot.set} %`, w - 18, strip + 24); if (before) { g.fillStyle = '#a3a3a3'; g.fillText(`Dashed: flash before, ${before.set} %`, w - 18, strip + 42); }
      }
      const x = sx(cursor.value, w); g.strokeStyle = '#ffffff'; g.lineWidth = 1; g.beginPath(); g.moveTo(x, 6); g.lineTo(x, base + 6); g.stroke();
    },
    drag(p) { cursor.set(Math.max(A, Math.min(B, A + (p.x - 14) / (p.w - 28) * (B - A)))); },
  });
  const value = (s, nm) => P.at(s.trace, nm - s.slip);

  const clock = ui.plot({ x: 'Time since the lamp was fired, ms', y: 'Red light', xlim: [0, 8], ylim: [0, 1.05], ratio: 3.4, minHeight: 180, series: () => [...(shot ? [{ name: `This flash, ${shot.set} %`, points: shot.time, color: '#ff5a48' }] : []), ...(before ? [{ name: `Flash before, ${before.set} %`, points: before.time, color: '#8a8a8a', dash: true }] : [])] });

  ui.heading('Flash');
  const power = ui.slider({ label: 'Lamp energy', min: 5, max: 100, step: 5, value: 20, format: (v) => `${v.toFixed(0)} %`, tip: 'Per cent of the strongest flash. The energies used in 1960 are not given in the letter.' });
  const fire = ui.buttons({ 'Fire the lamp': () => {
    const r = ui.random(seed + 977 * ++count), real = power.value / 100 * (1 + 0.02 * r.normal()), f = P.flash(real), top = Math.max(...f.spectrum), high = Math.max(...f.time.map((p) => p[1]));
    before = shot; shot = { set: power.value.toFixed(0), power: real, slip: 0.05 * r.normal(), trace: f.spectrum.map((v) => v / top + 0.004 * r.normal()), time: f.time.map(([t, v]) => [t, v / high]), top: f.top, light: f.spectrum.reduce((a, b) => a + b, 0) };
    glow = 1; fire['Fire the lamp'].disabled = true; show();
  } }, { main: 'Fire the lamp' });
  const total = ui.readout('Light on the plate', 'All the red light of this flash, compared with the flash before.');
  const lifted = ui.readout('Ions excited, at most', 'Largest share of the chromium ions in the excited state during the flash. Worked out by the model from the lamp energy. It could not be seen directly.');
  ui.heading('Spectrum', 'The plate is never set in quite the same place, so the scale shifts by about 0.05 nm from flash to flash.');
  const cursor = ui.slider({ label: 'White line', min: A, max: B, step: 0.01, value: 695, format: (v) => `${v.toFixed(2)} nm`, onInput: () => show() });
  const height = ui.readout('Light at the white line', 'In per cent of the highest point of this trace.');
  const book = ui.table(['Flash', 'Lamp, %', 'Line at, nm', 'Light, %']);
  const act = ui.buttons({
    'Note this line': () => { book.add([count, shot.set, cursor.value.toFixed(2), (100 * value(shot, cursor.value)).toFixed(0)]); if (+shot.set >= STRONG && value(shot, cursor.value) >= 0.5) marks.push(cursor.value); done(); },
    Clear: () => { marks = []; book.clear(); done(); },
  }, { main: 'Note this line' });
  const res = ui.readout('Mean, 70 % and up', 'Only lines noted on the highest peak of a strong flash count here, where the light is at least 50 % of the highest point. Note one line on each.');

  function show() {
    act['Note this line'].disabled = !shot || glow > 0; height(shot ? `${(100 * Math.max(0, value(shot, cursor.value))).toFixed(0)} %` : '-');
    lifted(shot ? `${(100 * shot.top).toFixed(0)} %` : '-'); total(shot && before ? `${ui.num(shot.light / before.light, 2)} times` : '-'); film.redraw(); clock.redraw();
  }
  function done() { act.Clear.disabled = !book.rows.length; if (!marks.length) { res('-'); return; } const m = P.mean(marks), e = Math.max(Number.isFinite(m.err) ? m.err : 0, 0.05 / Math.sqrt(marks.length)); res(`${m.m.toFixed(2)} \u00b1 ${e.toFixed(2)} nm`); ui.answer(m.m, e); }
  ui.loop((dt) => { if (glow <= 0) return; glow -= dt * 1.2; bench.redraw(); if (glow <= 0) { fire['Fire the lamp'].disabled = false; show(); } });
  show(); done();
}
