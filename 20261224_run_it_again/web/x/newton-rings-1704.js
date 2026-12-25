import * as P from './newton-rings-1704.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const srgb = (v) => 255 * (v < 0.0031308 ? 12.92 * Math.max(0, v) : 1.055 * Math.min(1, v) ** (1 / 2.4) - 0.055);
const FIELD = 11, DEEP = 0.0021; // mm across the view; mm of air drawn in the section
const name = (nm) => (nm < 450 ? 'violet' : nm < 490 ? 'blue' : nm < 560 ? 'green' : nm < 590 ? 'yellow' : nm < 625 ? 'orange' : 'red');

export default function (ui) {
  const N = 1400, rgb = new Float32Array(3 * N), pic = document.createElement('canvas'), px = pic.getContext('2d');
  let gap = 0.0011, spot = 0, tilt = P.TILT, one = null, marks = [-2.2, 2.2], held = 1;
  const notes = [], shape = () => ({ gap, spot }), key = () => `${one ? one.nm : 'day'} ${tilt}`, mine = () => notes.filter((q) => q.key === key());
  // colours against the square of the distance, so that every ring gets the same number of steps
  const R2 = (FIELD * 0.78 / P.SHRINK) ** 2, at = (i) => Math.sqrt(((i + 0.5) / N) * R2);
  function film() {
    for (let i = 0; i < N; i++) { const c = P.colour(P.thickness(at(i), shape()), tilt, one), low = Math.min(c[0], c[1], c[2]); if (low < 0) { const f = c[3] / (c[3] - low); for (let k = 0; k < 3; k++) c[k] = c[3] + f * (c[k] - c[3]); } rgb[3 * i] = srgb(0.86 * c[0]); rgb[3 * i + 1] = srgb(0.83 * c[1]); rgb[3 * i + 2] = srgb(0.77 * c[2]); }
  }
  function rings(w, h) {
    const W = pic.width = Math.min(900, Math.round(w)), H = pic.height = Math.round(h * W / w), d = px.createImageData(W, H), s = FIELD / W / P.SHRINK, sq = 1 / Math.cos(tilt * Math.PI / 180);
    for (let j = 0, q = 0; j < H; j++) { const y = (j + 0.5 - H / 2) * s * sq, y2 = y * y; for (let i = 0; i < W; i++, q += 4) {
      const x = (i + 0.5 - W / 2) * s, r2 = x * x + y2, u = Math.max(0, Math.min(N - 1.001, r2 / R2 * N - 0.5)), k = 3 * (u | 0), f = u - (u | 0), v = 1 - 0.0045 * r2;
      d.data[q] = (rgb[k] + f * (rgb[k + 3] - rgb[k])) * v; d.data[q + 1] = (rgb[k + 1] + f * (rgb[k + 1 + 3] - rgb[k + 1])) * v; d.data[q + 2] = (rgb[k + 2] + f * (rgb[k + 2 + 3] - rgb[k + 2])) * v; d.data[q + 3] = 255; } }
    px.putImageData(d, 0, 0);
  }

  let stale = true;
  const top = (h) => Math.round(h * 0.7), X = (mm, w) => w / 2 + (mm / FIELD) * w;
  const view = ui.canvas({
    ratio: 1.45, minHeight: 440, label: 'Coloured rings between two glasses, seen from above, with compasses; below, a section through the air between them',
    caption: 'Top: the rings from above, enlarged, with the points of the compasses. Bottom: the air between the glasses along the same line, its height enlarged far more.',
    draw(g, w, h) {
      const H = top(h), cy = H / 2;
      if (stale || pic.width !== Math.min(900, Math.round(w))) { rings(w, H); stale = false; }
      g.drawImage(pic, 0, 0, w, H);
      // compasses: hinge above the picture, points on the middle line
      const p = marks.map((m) => X(m, w)), mx = (p[0] + p[1]) / 2, hy = -H * 0.25;
      p.forEach((x, i) => {
        const dx = x - mx, l = Math.hypot(dx, cy - hy), nx = -(cy - hy) / l, ny = dx / l, J = 0.62, jx = mx + dx * J, jy = hy + (cy - hy) * J;
        const leg = (a, b, c, d, wa, wb, col) => { g.fillStyle = col; g.beginPath(); g.moveTo(a + nx * wa, b + ny * wa); g.lineTo(c + nx * wb, d + ny * wb); g.lineTo(c - nx * wb, d - ny * wb); g.lineTo(a - nx * wa, b - ny * wa); g.fill(); };
        leg(jx, jy, x, cy, 3.2, 0.7, '#0a0a0a'); leg(jx, jy, x, cy, 2.2, 0.3, '#d6dade'); leg(mx, hy, jx, jy, 8, 5, '#17130a'); leg(mx, hy, jx, jy, 7, 4, '#a98c4b'); leg(mx, hy, jx, jy, 2.4, 1.2, '#d3b877');
        g.strokeStyle = i === held ? '#fff' : '#d6dade'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, cy + 3); g.lineTo(x, cy + 11); g.stroke();
      });
      // section: flat glass, air in its colours, curved glass
      const B = h - 26, Y = (t) => B - (t / DEEP) * (B - H - 14), glass = '#2b3336';
      g.fillStyle = '#0b0b0b'; g.fillRect(0, H, w, h - H); g.save(); g.beginPath(); g.rect(0, H + 1, w, h - H); g.clip();
      for (let x = 0; x < w; x += 2) { const r = Math.abs((x + 1 - w / 2) / w * FIELD) / P.SHRINK, t = P.thickness(r, shape()), k = 3 * Math.min(N - 1, (r * r / R2 * N) | 0), y = Y(Math.min(t, DEEP * 1.2)); g.fillStyle = `rgb(${rgb[k]},${rgb[k + 1]},${rgb[k + 2]})`; g.fillRect(x, y, 2, B - y); g.fillStyle = glass; g.fillRect(x, H, 2, y - H); }
      g.fillStyle = glass; g.fillRect(0, B, w, h - B);
      g.strokeStyle = '#cfd8da'; g.lineWidth = 1.5; g.beginPath(); for (let x = 0; x <= w; x += 2) { const y = Y(P.thickness(Math.abs((x - w / 2) / w * FIELD) / P.SHRINK, shape())); x ? g.lineTo(x, y) : g.moveTo(x, y); } g.moveTo(0, B); g.lineTo(w, B); g.stroke();
      g.setLineDash([3, 4]); g.lineWidth = 1; g.strokeStyle = '#fff';
      for (const x of p) { g.beginPath(); g.moveTo(x, H); g.lineTo(x, B); g.stroke(); }
      g.setLineDash([]);
      // noted rings: their thickness as levels, evenly spaced if the rule holds
      g.strokeStyle = ui.COLORS[1]; for (const q of mine()) { const r = q.d / 2 / P.SHRINK, y = Y(r * r / P.SPHERE), a = X(-q.d / 2, w), b = X(q.d / 2, w); g.beginPath(); g.moveTo(a, y); g.lineTo(b, y); g.stroke(); }
      g.restore(); g.fillStyle = '#cfcfcf'; g.textAlign = 'left'; g.fillText('Flat glass', 8, h - 8); g.textAlign = 'center'; g.fillText('Telescope glass', w / 2, H + 18);
      g.strokeStyle = '#2e2e2e'; g.beginPath(); g.moveTo(0, H + 0.5); g.lineTo(w, H + 0.5); g.stroke();
    },
    drag(p) {
      const mm = (p.x / p.w - 0.5) * FIELD; if (p.type === 'down') held = Math.abs(mm - marks[0]) < Math.abs(mm - marks[1]) ? 0 : 1;
      if (p.type !== 'up') points[held].set(mm);
    },
  });
  const graph = ui.plot({ x: 'Dark ring', y: 'Diameter squared, mm\u00b2', ratio: 3, minHeight: 200, xlim: [0, 9], ylim: () => [0, Math.max(30, ...mine().map((q) => q.d ** 2 * 1.15))],
    series: () => { const m = mine(), r = [{ points: m.map((q) => [q.m, q.d ** 2]), dots: true }]; if (fit) r.push({ points: [0, 9].map((x) => [x, (fit.cut + fit.slope * x) * P.SHRINK ** 2]), line: true, dash: true, color: '#8a8a8a' }); return r; } });
  let fit = null;

  ui.heading('Glasses', 'A telescope glass whose surface belongs to a sphere 182 inches across, on a flat glass. At first dust keeps them a little apart.');
  const press = ui.slider({ label: 'Press together', min: 0, max: 1, step: 0.004, value: 0, tip: 'Press until the middle just turns black. More pressure flattens the glasses and widens every ring.', format: (v) => (v < 0.695 ? `${Math.round((1 - v / 0.7) * 1100)} nm apart` : v < 0.72 ? 'touching' : 'flattened'), onInput: (v) => { gap = 0.0011 * Math.max(0, 1 - v / 0.7); spot = v > 0.715 ? 1.4 * Math.sqrt((v - 0.715) / 0.285) : 0; all(); } });
  ui.slider({ label: 'Eye', min: P.TILT, max: 60, step: 1, value: P.TILT, tip: 'Angle between the line of sight and the upright. Newton looked almost straight down, about 4 degrees off. Readings are kept apart for each angle and colour.', format: (v) => `${v.toFixed(0)}\u00b0 off upright`, onInput: (v) => { tilt = v; all(); write(); } });
  const light = ui.choice({ options: { day: 'Daylight', one: 'One colour' }, value: 'day', onChange: () => tone() });
  const hue = ui.slider({ label: 'Colour', min: 420, max: 680, step: 1, value: 589, format: (v) => `${name(v)}, ${v.toFixed(0)} nm`, onInput: () => tone() });
  ui.heading('Compasses', 'Drag the points in the picture, or use the sliders and arrow keys. Measure across the middle.');
  const points = [0, 1].map((i) => ui.slider({ label: i ? 'Right point' : 'Left point', min: -5.4, max: 5.4, step: 0.01, value: marks[i], format: (v) => `${v.toFixed(2)} mm`, onInput: (v) => { marks[i] = v; held = i; moved(); } }));
  const ring = ui.slider({ label: 'Dark ring', min: 1, max: 8, step: 1, value: 1, tip: 'Count outwards. The black spot in the middle is not counted. In daylight the dark rings are violet at first, then purple and dull pink further out.', format: (v) => `number ${v.toFixed(0)}` });
  const across = ui.readout('Diameter', 'As measured on top of the glass. The ring between the glasses is larger by 80 to 79, which the result allows for.');
  const b = ui.buttons({
    'Note this ring': () => { const m = Math.round(ring.value), old = notes.findIndex((q) => q.m === m && q.key === key()); if (old >= 0) notes.splice(old, 1); notes.push({ m, d: Math.abs(marks[1] - marks[0]), key: key() }); if (m < 8) ring.set(m + 1); write(); },
    Clear: () => { notes.length = 0; write(); },
  }, { main: 'Note this ring' });
  const book = ui.table(['Dark ring', 'Diameter, mm', 'Squared, mm\u00b2']);
  const air = ui.readout('More air per ring', 'From the slope of the line: diameter squared / (4 x 182 inches), for light going straight down. The slope does not depend on a little dust in the middle.');
  const inch = ui.readout('In parts of an inch');

  function tone() { const on = light.value === 'one', nm = hue.value; hue.enable(on); one = on ? { nm, rgb: wavelengthRGB(nm).map((v) => (v / 255) ** 2.2) } : null; all(); write(); }
  function moved() { across(`${Math.abs(marks[1] - marks[0]).toFixed(2)} mm`); view.redraw(); }
  function all() { film(); stale = true; view.redraw(); }
  function write() {
    const m = mine().sort((p, q) => p.m - q.m); book.clear(); for (const q of m) book.add([String(q.m), q.d.toFixed(2), (q.d ** 2).toFixed(2)]);
    fit = m.length > 1 ? P.step(m.map((q) => [q.m, q.d]), tilt) : null; const ok = fit && fit.air > 0;
    air(ok ? `${fit.air.toFixed(0)} nm` : 'needs two rings'); inch(ok ? `1/${ui.num(P.INCH * 1e6 / fit.air, 3)}` : '-');
    b.Clear.disabled = !notes.length; if (ok && !one) ui.answer(fit.air, fit.err); view.redraw(); graph.redraw();
  }
  tone(); moved();
}
