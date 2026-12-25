import * as P from './leavitt-1912.physics.js';

const TAU = 2 * Math.PI, SEQ = [11, 12, 13, 14, 15, 16], size = (m) => 1.6 + (16.6 - m) * 1.45;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), [BLUE, ORANGE] = ui.COLORS, sky = ui.random(12);
  const field = Array.from({ length: 330 }, () => [sky(), sky(), 0.5 + 1.6 * sky() ** 4]);
  const est = P.PICK.map((s) => P.NIGHTS.map((t) => P.magnitude(s, t) + P.GUESS * rnd.normal())), done = new Map(); let k = 0, exact = null, coarse = null;
  const star = () => P.PICK[k];

  const plate = ui.canvas({
    ratio: 2.5, minHeight: 260, label: 'Photographic negative with the variable star in a ring, and a row of comparison stars with their magnitudes',
    caption: 'A negative: stars are black, and brighter stars make larger dots. Smaller magnitudes are brighter. Orange: a dot of the magnitude you set. The star field is invented.',
    draw(g, w, h) {
      const n = +night.value - 1, H = h - 74, vx = w * 0.5, vy = H * 0.5, m = P.magnitude(star(), P.NIGHTS[n]); g.fillStyle = '#c4beaf'; g.fillRect(0, 0, w, h);
      const dot = (x, y, r, c = '#1b1815') => { g.fillStyle = c; g.beginPath(); g.arc(x, y, r, 0, TAU); g.fill(); };
      for (const [x, y, r] of field) { const X = ((x + k * 0.137) % 1) * w, Y = y * H; if (Math.hypot(X - vx, Y - vy) > 40) dot(X, Y, r); }
      dot(vx, vy, size(m)); g.strokeStyle = '#5a5348'; g.lineWidth = 1; g.beginPath(); g.arc(vx, vy, 30, 0, TAU); g.stroke();
      g.fillStyle = '#d3cdbf'; g.fillRect(0, H, w, h - H); const X = (v) => w * 0.07 + (v - 11) / 5 * w * 0.86;
      g.textAlign = 'center'; for (const s of SEQ) { dot(X(s), H + 28, size(s)); g.fillStyle = '#1b1815'; g.fillText(s, X(s), H + 60); }
      const t = level.value; dot(X(t), H + 28, size(t), '#c2500f'); g.strokeStyle = '#c2500f'; g.beginPath(); g.moveTo(X(t), H + 2); g.lineTo(X(t), H + 12); g.stroke();
      g.fillStyle = '#1b1815'; g.textAlign = 'left'; const label = `Star ${star().h}, day ${P.NIGHTS[n].toFixed(1)}`; g.fillStyle = '#c4beaf'; g.fillRect(6, 6, g.measureText(label).width + 12, 22); g.fillStyle = '#1b1815'; g.fillText(label, 12, 22);
    },
  });
  const points = () => P.NIGHTS.map((t, i) => [axis.value !== 'fold' ? t : P.phase(t, period()) * period(), est[k][i]]);
  const curve = ui.canvas({
    ratio: 2.6, minHeight: 250, label: 'Estimated magnitude of the star on every plate, by date or folded over the trial period', caption: 'One point for each plate, brighter upwards. White: the plate shown above. Click a point to see its plate.',
    draw(g, w, h) {
      const p = points(), xm = { date: 45.5, all: 283, fold: period() }[axis.value], X = (x) => 44 + x / xm * (w - 58), Y = (m) => 12 + (m - 10.8) / 5.6 * (h - 56); g.lineWidth = 1; g.fillStyle = '#a3a3a3';
      g.textAlign = 'right'; for (const s of SEQ) { g.strokeStyle = '#2e2e2e'; g.beginPath(); g.moveTo(44, Y(s)); g.lineTo(w - 14, Y(s)); g.stroke(); g.fillText(s, 36, Y(s) + 4); }
      g.textAlign = 'center'; const q = xm / (w < 600 ? 4 : 8), b = 10 ** Math.floor(Math.log10(q)), step = [1, 2, 5, 10].find((v) => v * b >= q) * b; for (let x = 0; x <= xm + 1e-9; x += step) g.fillText(+x.toFixed(2), X(x), h - 26);
      g.fillText(axis.value === 'fold' ? 'Days within one period' : 'Day', w / 2, h - 7);
      g.strokeStyle = ORANGE; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(44, Y(level.value)); g.lineTo(w - 14, Y(level.value)); g.stroke(); g.setLineDash([]);
      p.forEach(([x, m], i) => { if (x > xm) return; g.fillStyle = BLUE; g.fillRect(X(x) - 2.5, Y(m) - 2.5, 5, 5); if (i === +night.value - 1) { g.fillStyle = '#ffffff'; g.fillRect(X(x) - 4.5, Y(m) - 4.5, 9, 9); } });
      curve.near = (px, py) => p.reduce((a, [x, m], i) => { if (x > xm) return a; const d = Math.hypot(X(x) - px, Y(m) - py); return d < a[0] ? [d, i] : a; }, [40, -1])[1];
    },
    drag(p) { if (p.type === 'down') { const i = curve.near(p.x, p.y); if (i >= 0) night.set(i + 1); } },
  });
  const mine = () => P.PICK.map((s) => done.get(s.h)).filter(Boolean);
  const plot = ui.plot({ x: 'Period, days', y: 'Magnitude at maximum', xlim: [1, 200], ylim: [16, 10.5], xlog: true, ratio: 2.6, minHeight: 230, series: () => {
    const d = mine(), out = []; if (rest.value) out.push({ points: P.TABLE.filter((s) => !done.has(s.h)).map((s) => [s.period, s.max]), dots: true, line: false, color: '#8a8a8a', name: 'Printed in 1912' });
    out.push({ points: d, dots: true, line: false, color: '#ffffff', name: 'Your stars' });
    if (d.length > 3) { const l = P.line(d); out.push({ points: [10.7, 15.8].map((m) => [10 ** (l.a + l.b * m), m]), color: ORANGE, name: 'Line through your stars' }); } return out;
  } });

  ui.heading('Star', 'Eight of the 25 stars, by their Harvard numbers.');
  const pick = ui.choice({ options: P.PICK.map((s, i) => [i, String(s.h)]), value: 0, onChange(v) { k = +v; axis.set('date', true); paint(); } });
  const night = ui.slider({ label: 'Plate', min: 1, max: P.NIGHTS.length, step: 1, value: 1, format: (v) => v.toFixed(0), onInput: () => paint() });
  ui.heading('Period', 'In the first two views, read the days from one maximum to the next. Folded, all plates are laid over one period: with the right one the points form a single curve.');
  const axis = ui.choice({ options: { date: '45 nights', all: 'All nights', fold: 'Folded' }, value: 'date', onChange: () => paint() });
  coarse = ui.slider({ label: 'Trial period', min: 2, max: 150, log: true, value: 20, format: () => `${period().toPrecision(4)} d`, onInput: () => { exact = null; axis.set('fold', true); paint(); } });
  function period() { return exact ?? coarse?.value ?? 20; }
  ui.buttons({ 'Smoothest within 5 %': () => { exact = P.sharpen(P.NIGHTS, est[k], period()); coarse.set(exact, true); axis.set('fold', true); paint(); } });
  ui.heading('Brightness');
  const level = ui.slider({ label: 'At maximum', min: 10.8, max: 16, step: 0.05, value: 15.5, format: (v) => v.toFixed(2), tip: 'Go to a plate near maximum and set the orange dot to the size of the star in the ring.', onInput: () => paint() });
  ui.buttons({ 'Note this star': () => { done.set(star().h, [period(), level.value]); book.clear(); for (const s of P.PICK) if (done.has(s.h)) { const [d, m] = done.get(s.h); book.add([String(s.h), d.toPrecision(4), m.toFixed(2)]); } result(); paint(); }, Clear: () => { done.clear(); book.clear(); result(); paint(); } }, { main: 'Note this star' });
  const book = ui.table(['Star', 'Period, days', 'At maximum']);
  const slope = ui.readout('Slope of the line', 'Change of the logarithm (base 10) of the period for one magnitude brighter. Needs four stars.');
  const rest = ui.toggle({ label: 'Add the other stars of the printed table', onChange: () => plot.redraw() });
  function result() { const d = mine(); if (d.length < 4) { slope('-'); return; } const l = P.line(d); slope(`${(-l.b).toFixed(2)} \u00b1 ${l.err.toFixed(2)}`); ui.answer(-l.b, l.err); }
  function paint() { plate.redraw(); curve.redraw(); plot.redraw(); }
  coarse.set(20, true);
}
