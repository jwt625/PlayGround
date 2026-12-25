import * as P from './fizeau-water-1851.physics.js';
import { wavelengthRGB } from '../js/ui.js';

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), AXIS = 1.15, zero = 0.35 + 0.3 * rnd(), [r0, g0, b0] = wavelengthRGB(526);
  let dir = 0, clock = 0, u = 0, shake = 0, flow = 0, readings = [];
  const pos = () => zero + P.shift(u * AXIS, P.share()) + shake; // dark fringe, in fringes

  const view = ui.canvas({
    ratio: 1.75, minHeight: 330, label: 'Fringes in the eyepiece above the two water tubes',
    caption: 'Top: the eyepiece, five divisions to a fringe. Bottom: the tubes and the path of the light, not to scale.',
    draw(g, w, h) {
      // eyepiece: window of 3 fringes
      const x0 = 12, x1 = w - 12, y0 = 10, y1 = h * 0.42, X = (f) => x0 + (f + 1) / 3 * (x1 - x0), p = pos();
      for (let x = x0; x < x1; x += 2) { const f = (x - x0) / (x1 - x0) * 3 - 1, i = 0.5 - 0.5 * 0.92 * Math.cos(2 * Math.PI * (f - p)), k = i ** 0.6; g.fillStyle = `rgb(${r0 * k},${g0 * k},${b0 * k})`; g.fillRect(x, y0, 2, y1 - y0); }
      g.strokeStyle = '#0a0a0a'; g.lineWidth = 1; g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      g.fillStyle = '#0d0d0d'; g.fillRect(x0, y1, x1 - x0, 24); g.fillStyle = '#a3a3a3'; g.strokeStyle = '#8a8a8a';
      for (let d = -5; d <= 10; d++) { const x = X(d / P.DIVISIONS); g.beginPath(); g.moveTo(x, y1); g.lineTo(x, y1 + (d % 5 ? 5 : 9)); g.stroke(); if (d % 5 === 0) g.fillText(String(d), Math.min(x1 - 8, Math.max(x0 + 8, x)), y1 + 21); }
      const hx = X(hair.value / P.DIVISIONS); g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(hx, y0); g.lineTo(hx, y1 + 9); g.stroke();
      // tubes
      const a = w * 0.2, b = w * 0.8, t1 = h * 0.64, t2 = h * 0.83, th = Math.max(16, h * 0.055), mid = (t1 + t2) / 2;
      for (const [y, s] of [[t1, 1], [t2, -1]]) {
        g.fillStyle = '#12283a'; g.fillRect(a, y - th / 2, b - a, th); g.strokeStyle = '#7f97a8'; g.lineWidth = 1; g.strokeRect(a, y - th / 2, b - a, th);
        g.fillStyle = '#9fc3dc';
        for (let k = 0; k < 26; k++) { const q = (k * 0.618) % 1 - 0.5, sp = 1.2 * (1 - (2 * q) ** 2) + 0.15, c = (((k / 26 + s * flow * sp * 0.12) % 1) + 1) % 1; g.fillRect(a + 3 + c * (b - a - 8), y + q * th * 0.8 - 1, 4 + 1.2 * Math.abs(u) * sp, 1.5); }
        if (u) { const d = Math.sign(u) * s, cx = (a + b) / 2; g.strokeStyle = '#cfe4f2'; g.beginPath(); g.moveTo(cx - 16 * d, y - th); g.lineTo(cx + 16 * d, y - th); g.lineTo(cx + 9 * d, y - th - 4); g.moveTo(cx + 16 * d, y - th); g.lineTo(cx + 9 * d, y - th + 4); g.stroke(); }
      }
      // light: slits and a lens on the left, lens and mirror on the right; both senses drawn a little apart
      const sx = w * 0.05, mx = w * 0.95, lx = w * (w < 560 ? 0.83 : 0.88); g.lineWidth = 1.5;
      for (const [o, c] of [[-1.5, 'rgb(150,235,120)'], [1.5, 'rgb(90,175,80)']]) { g.strokeStyle = c; g.beginPath(); g.moveTo(sx, mid + o); g.lineTo(a - w * 0.05, t1 + o); g.lineTo(lx, t1 + o); g.lineTo(mx, mid + o); g.lineTo(lx, t2 + o); g.lineTo(a - w * 0.05, t2 + o); g.closePath(); g.stroke(); }
      g.fillStyle = '#cfcfcf'; g.fillRect(mx, mid - 14, 4, 28); g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.5; g.beginPath(); g.ellipse(lx, mid, 5, (t2 - t1) / 2 + th, 0, 0, 7); g.stroke(); g.beginPath(); g.ellipse(a - w * 0.05, mid, 5, (t2 - t1) / 2 + th, 0, 0, 7); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'right'; g.fillText('Mirror', w - 8, mid + 32); g.textAlign = 'center'; g.fillText('Lens', lx, t2 + th + 18); g.fillText('Lens', a - w * 0.05, t2 + th + 18); g.fillText('Water, 1.49 m', (a + b) / 2, mid + 5); g.textAlign = 'left'; g.fillText('Slits', 8, mid + 20);
    },
    drag(p) { if (p.y < p.h * 0.42 + 24) hair.set(Math.max(-5, Math.min(10, (((p.x - 12) / (p.w - 24)) * 3 - 1) * P.DIVISIONS))); },
  });
  const graph = ui.plot({ x: 'Water speed, m/s', y: 'Hairline, fringes', ratio: 3, minHeight: 190, xlim: [-8, 8], ylim: () => [zero - 0.65, zero + 0.65], series: () => {
    const f = fit(), l = (k) => [-7.5, 7.5].map((v) => [v, (f?.zero ?? zero) + k * v]), ax = axis.value;
    return [{ name: 'Your readings', points: readings, dots: true, line: false }, ...(f ? [{ name: 'Fully carried', points: l(P.shift(1, 1) * ax), dash: true, color: '#8a8a8a' }, { name: 'Not carried', points: l(0), dash: true, color: '#5c5c5c' }, { name: 'Fit', points: l(f.slope), color: ui.COLORS[1] }] : [])];
  } });
  const fit = () => (new Set(readings.map((r) => Math.round(r[0]))).size > 1 ? P.shareFrom(readings, axis.value) : null);

  ui.heading('Water', 'Compressed air drives the water from one pair of flasks to the other. The flow is steady for some seconds, then the flask runs empty.');
  const press = ui.choice({ options: { low: 'Low pressure', mid: 'Medium', high: 'High' }, value: 'high' }), top = { low: 3.7, mid: 5.5, high: 7.05 };
  ui.buttons({ 'Tap 1': () => { dir = 1; clock = 0; }, 'Tap 2': () => { dir = -1; clock = 0; }, Stop: () => { dir = 0; } });
  const speed = ui.readout('Mean speed', 'From the volume of water per second and the section of the tube.');
  ui.heading('Eyepiece', 'Drag in the eyepiece, or use the slider and the arrow keys.');
  const hair = ui.slider({ label: 'Hairline', min: -5, max: 10, step: 0.05, value: 0, format: (v) => `${v.toFixed(2)} div.` });
  const book = ui.table(['Speed, m/s', 'Hairline, div.', 'Fringes']);
  const b = ui.buttons({
    'On the dark fringe: note it': () => { const f = hair.value / P.DIVISIONS; readings.push([u, f]); book.add([u.toFixed(2), hair.value.toFixed(2), f.toFixed(3)]); b.Clear.disabled = false; tell(); },
    Clear: () => { readings = []; book.clear(); b.Clear.disabled = true; tell(); },
  }, { main: 'On the dark fringe: note it' }); b.Clear.disabled = true;
  ui.heading('Evaluation');
  const axis = ui.slider({ label: 'Middle / mean', min: 1, max: 1.25, step: 0.01, value: 1, format: (v) => v.toFixed(2), tip: 'The light runs along the middle of the tubes, where the water is faster than the average. Fizeau considered 1.1 to 1.2.', onInput: () => tell() });
  const got = ui.readout('Share of the water speed');
  function tell() { const f = fit(); got(f ? `${f.share.toFixed(2)}${f.err ? ` \u00b1 ${f.err.toFixed(2)}` : ''}` : '-'); if (f && readings.length > 2) ui.answer(f.share, f.err); graph.redraw(); }

  let shown = 0;
  ui.loop((dt, t) => {
    clock += dt; const hold = 9, want = dir * top[press.value] * (clock < hold ? 1 : Math.max(0, 1 - (clock - hold) / 3));
    if (dir && clock > hold + 3) dir = 0;
    u += (want - u) * Math.min(1, dt * 2.5); if (Math.abs(u) < 0.005 && !dir) u = 0;
    if (!ui.calm) flow += u * dt;
    shake += (0.02 * rnd.normal() * (0.3 + Math.abs(u) / 7) - shake) * Math.min(1, dt * 8);
    if (t - shown > 0.15) { shown = t; speed(`${Math.abs(u).toFixed(2)} m/s${u > 0.05 ? ', tap 1' : u < -0.05 ? ', tap 2' : ''}`); }
    view.redraw();
  });
}
