import * as P from './abbe-1873.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const M = 2 * P.K + 1, TAU = 2 * Math.PI, GREEN = wavelengthRGB(550);
const STOPS = { all: 'All open', centre: 'Centre only', even: 'Every other', dark: 'Centre covered', slit: 'Slit' };

export default function (ui) {
  let sp, t, im, covers = [], key = '', top = 1;
  const off = (n) => { const c = document.createElement('canvas'); c.width = c.height = n; return c; }, focal = off(M), pic = off(P.SHOWN);
  const spacing = () => P.WAVE / a.value / na(), na = () => +lens.value, tiltX = () => tilt.value / 100;

  const stop = () => {
    const d = spacing(), x = tiltX(), r = { iris: iris.value / 100, covers: [...covers] };
    if (mode.value === 'centre') r.iris = 1, r.only = { x, y: 0, r: Math.min(0.5, d * 0.45) };
    if (mode.value === 'slit') r.slit = { x, angle: angle.value * Math.PI / 180, half: Math.min(0.12, d * 0.35) };
    if (mode.value === 'dark') r.covers.push({ x, y: 0, r: Math.min(0.3, d * 0.4) });
    if (mode.value === 'even') for (let m = -31; m <= 31; m++) for (let n = -31; n <= 31; n++) if ((m & 1) || (n & 1)) { if (n && object.value === 'lines') continue; const q = { x: x + m * d, y: n * d, r: d * 0.4 }; if (Math.hypot(q.x, q.y) < 1 + q.r) r.covers.push(q); }
    return r;
  };
  const open = (x, y, s) => P.passes(x, y, s) && (!s.only || (x - s.only.x) ** 2 + (y - s.only.y) ** 2 < s.only.r ** 2);

  function compute() {
    const k = [object.value, a.value, na(), tilt.value].join();
    if (k !== key) { if (key) covers = []; key = k; t = P.object(object.value, a.value, na()); sp = P.spectrum(t, tiltX()); const c = P.image(sp); top = 0; for (const v of c) if (v > top) top = v; }
    const s = stop();
    if (s.only) { const m = { re: sp.re.slice(), im: sp.im.slice() }; for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) if (!open(P.place(i), P.place(j), s)) m.re[j * M + i] = m.im[j * M + i] = 0; im = P.image(m); } else im = P.image(sp, s);
    // focal plane as seen down the tube
    const f = focal.getContext('2d'), d = f.createImageData(M, M); let peak = 0;
    for (let i = 0; i < M * M; i++) peak = Math.max(peak, sp.re[i] ** 2 + sp.im[i] ** 2);
    for (let i = 0; i < M * M; i++) { const v = Math.min(1, 1.5 * ((sp.re[i] ** 2 + sp.im[i] ** 2) / Math.max(peak, 1e-3)) ** 0.33 - 0.06); for (let q = 0; q < 3; q++) d.data[4 * i + q] = Math.max(0, v) * GREEN[q] + 110 * Math.max(0, v - 0.75) * 4 * (q !== 1); d.data[4 * i + 3] = 255; }
    f.putImageData(d, 0, 0);
    // image in the eyepiece
    const g = pic.getContext('2d'), e = g.createImageData(P.SHOWN, P.SHOWN); let max = 0; for (const v of im) if (v > max) max = v;
    const scale = Math.max(max, top * 0.02);
    for (let i = 0; i < im.length; i++) { const v = (im[i] / scale) ** 0.6; for (let q = 0; q < 3; q++) e.data[4 * i + q] = v * GREEN[q] * 0.92 + 5; e.data[4 * i + 3] = 255; }
    g.putImageData(e, 0, 0);
  }

  let geo = null;
  const view = ui.canvas({
    ratio: 2.15, minHeight: 372, label: 'Light through the object and the lens, the spots behind the lens, and the image in the eyepiece',
    caption: 'Click a spot to cover it or uncover it. The angles in the drawing are true, the lengths are not.',
    draw(g, w, h) {
      if (!sp) return;
      const s = w < 620, text = (q, x, y, al = 'center', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(q, x, y); };
      const rw = s ? 0 : w * 0.25, R = s ? w * 0.232 : Math.min(h * 0.4, (w - rw) * 0.232), y = s ? R + 30 : h / 2 + 8, x1 = s ? w * 0.25 : rw + (w - rw) * 0.25, x2 = s ? w * 0.75 : rw + (w - rw) * 0.75;
      geo = { x: x1, y, R }; const st = stop();
      // spots behind the lens
      g.save(); g.beginPath(); g.arc(x1, y, R, 0, TAU); g.clip(); g.fillStyle = '#000'; g.fillRect(x1 - R, y - R, 2 * R, 2 * R); g.imageSmoothingQuality = 'high';
      const half = (P.K + 0.5) * P.WAVE / P.FIELD * R; g.drawImage(focal, x1 - half, y - half, 2 * half, 2 * half);
      g.fillStyle = 'rgba(74,70,64,.93)'; const rect = [x1 - R, y - R, 2 * R, 2 * R];
      if (st.iris < 1) { g.beginPath(); g.rect(...rect); g.arc(x1, y, R * st.iris, 0, TAU, true); g.fill(); }
      if (st.only) { g.beginPath(); g.rect(...rect); g.arc(x1 + st.only.x * R, y, R * st.only.r, 0, TAU, true); g.fill(); }
      if (st.slit) { g.save(); g.translate(x1 + st.slit.x * R, y); g.rotate(st.slit.angle); g.fillRect(-3 * R, st.slit.half * R, 6 * R, 3 * R); g.fillRect(-3 * R, -st.slit.half * R - 3 * R, 6 * R, 3 * R); g.restore(); }
      for (const c of st.covers) { g.beginPath(); g.arc(x1 + c.x * R, y + c.y * R, c.r * R, 0, TAU); g.fill(); }
      g.restore(); g.strokeStyle = '#8a8a8a'; g.lineWidth = 1.5; g.beginPath(); g.arc(x1, y, R, 0, TAU); g.stroke();
      // eyepiece
      g.save(); g.beginPath(); g.arc(x2, y, R, 0, TAU); g.clip(); g.drawImage(pic, x2 - R, y - R, 2 * R, 2 * R); g.restore();
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(x2, y, R, 0, TAU); g.stroke();
      text('Behind the lens', x1, y - R - 11, 'center', '#cfcfcf'); text('In the eyepiece', x2, y - R - 11, 'center', '#cfcfcf');
      const um = na() < 0.3 ? 10 : na() < 0.5 ? 5 : 2, len = um / (P.pixel(na()) * P.SHOWN) * 2 * R, by = y + R + 14; g.fillStyle = '#cfcfcf'; g.fillRect(x2 - len / 2, by, len, 2); text(um + ' \u00b5m', x2, by + 18);

      // drawing: light, object, diffracted beams, lens, spots
      const box = s ? { x: 0, y: y + R + 46, w, h: h - (y + R + 46) } : { x: 0, y: 0, w: rw, h };
      const cx = s ? w / 2 : box.w / 2 + 4, oy = box.y + box.h * (s ? 0.72 : 0.74), ly = oy - (s ? Math.min(box.h * 0.4, 52) : h * 0.2), tan = (v) => v / Math.sqrt(1 - v * v), maxR = s ? w * 0.3 : rw * 0.36, dist = Math.min(oy - ly, maxR / tan(na())), Ly = oy - dist, r = dist * tan(na()), fy = Ly - (s ? 26 : h * 0.15);
      const line = (x, y1, u, v, c, l = 1.5) => { g.strokeStyle = c; g.lineWidth = l; g.beginPath(); g.moveTo(x, y1); g.lineTo(u, v); g.stroke(); }, col = (o) => `rgba(${GREEN.join()},${o})`;
      const s0 = tiltX() * na(), below = box.y + box.h - oy - (s ? 4 : 30);
      g.save(); g.beginPath(); g.rect(box.x, box.y, box.w, box.h); g.clip();
      line(cx - below * tan(s0), oy + below, cx, oy, col(0.95), 3);
      const dm = P.WAVE / a.value, mm = object.value === 'powder' ? 0 : Math.min(30, Math.ceil(2 / dm));
      for (let m = -mm; m <= mm; m++) {
        const v = s0 + m * dm; if (Math.abs(v) > 0.97) continue; const c = Math.abs(P.OPEN * (m ? Math.sin(Math.PI * m * P.OPEN) / (Math.PI * m * P.OPEN) : 1)) / P.OPEN, o = 0.18 + 0.75 * c, inside = Math.abs(v) <= na() * 1.001;
        if (!inside) { const l = dist * 1.2; line(cx, oy, cx + l * tan(v), oy - l, col(o * 0.55)); continue; }
        const lx = cx + dist * tan(v), fx = cx + v / na() * r * 0.86, go = open(v / na(), 0, st); line(cx, oy, lx, Ly, col(o)); line(lx, Ly, fx, fy, col(o));
        if (go && !s) line(fx, fy, cx - (fx - cx) * 0.25, box.y + 34, col(o * 0.8));
        if (!go) { g.fillStyle = '#8b8478'; g.fillRect(fx - 4, fy - 3, 8, 4); }
      }
      g.restore();
      g.fillStyle = 'rgba(170,205,225,.3)'; g.strokeStyle = '#c4dbe6'; g.lineWidth = 1; g.beginPath(); g.ellipse(cx, Ly, r + 5, s ? 6 : 9, 0, 0, TAU); g.fill(); g.stroke();
      g.setLineDash([3, 4]); line(cx - r * 1.05, fy, cx + r * 1.05, fy, '#6a6a6a', 1); g.setLineDash([]);
      g.fillStyle = '#cfcfcf'; const ow = s ? 46 : 38; for (let i = -ow; i < ow; i += 6) g.fillRect(cx + i, oy - 1, 4, 3);
      if (s) { text('Lens', 12, Ly + 4, 'left'); text('Object', 12, oy + 4, 'left'); text('Light', 12, oy + below, 'left'); text('Spots', 12, fy + 4, 'left'); }
      else { text('Object', 10, oy + 20, 'left'); text('Light', 10, h - 14, 'left'); text('Lens', 10, Ly - 14, 'left'); text('Spots', 10, fy - 9, 'left'); text('To the eyepiece', 10, 22, 'left'); }
    },
    drag(p) {
      if (p.type !== 'down' || !geo) return; const x = (p.x - geo.x) / geo.R, y = (p.y - geo.y) / geo.R; if (Math.hypot(x, y) > 1) return;
      const d = spacing(), hex = object.value === 'dots', free = object.value === 'powder', q = free ? { x, y, r: 0.12 } : { r: Math.min(0.3, d * 0.4) };
      if (!free) { if (hex) { q.x = x; q.y = y; } else { q.x = tiltX() + Math.round((x - tiltX()) / d) * d; q.y = object.value === 'lines' ? 0 : Math.round(y / d) * d; } }
      const i = covers.findIndex((c) => Math.hypot(c.x - (hex || free ? x : q.x), c.y - (hex || free ? y : q.y)) < c.r * 0.9);
      if (i >= 0) covers.splice(i, 1); else covers.push(q);
      change();
    },
  });
  let due = 0; const change = () => { if (due) return; due = requestAnimationFrame(() => { due = 0; compute(); view.redraw(); angle.enable(mode.value === 'slit'); }); };

  ui.heading('Object', 'The spacing is that of neighbouring lines or rows. Powder has grains of about half that size.');
  const object = ui.choice({ options: { lines: 'Lines', cross: 'Crossed lines', dots: 'Dots', powder: 'Powder' }, value: 'lines', onChange: change });
  const a = ui.slider({ label: 'Spacing', min: 0.3, max: 12, value: 8, log: true, format: (v) => v.toFixed(2) + ' \u00b5m', onInput: change });
  ui.heading('Lens and light', 'The number is the sine of half the angle that the lens takes in, as seen from the object. A wider lens also magnifies more here.');
  const lens = ui.choice({ options: { '0.20': 'Narrow 0.20', '0.40': 'Medium 0.40', '0.65': 'Wide 0.65' }, value: '0.20', onChange: change });
  const tilt = ui.slider({ label: 'Tilt of the light', min: 0, max: 95, step: 1, value: 0, format: (v) => Math.round(v) + ' %', tip: 'At 100 percent the direct beam would just pass the edge of the lens. Tilted light lets the first beam on one side in, where before both missed.', onInput: change });
  ui.heading('Diaphragm behind the lens', 'It covers part of the light where the spots lie. Every other also leaves out the spots in between on a crossed grating.');
  const mode = ui.choice({ options: STOPS, value: 'all', onChange: () => { covers = []; change(); } });
  const iris = ui.slider({ label: 'Opening', min: 5, max: 100, step: 1, value: 100, format: (v) => Math.round(v) + ' %', onInput: change });
  const angle = ui.slider({ label: 'Slit angle', min: 0, max: 180, step: 1, value: 45, format: (v) => Math.round(v) + '\u00b0', tip: 'Try crossed lines with the slit at 45 and at 27 degrees.', onInput: change });

  ui.heading('Finest lines', 'Spacing times the sine of half the opening angle, divided by the wavelength of 0.55 \u00b5m. This is what would be left for a lens that took in everything, sine 1.');
  const rows = [], book = ui.table(['Lens', 'Tilt', 'Finest, \u00b5m', 'Widest lens, wavelengths']);
  const b = ui.buttons({ 'Lines just visible': () => {
    const v = P.reduced(a.value, na()); rows.push({ na: na(), tilt: tilt.value, v }); book.add([na().toFixed(2), Math.round(tilt.value) + '\u00a0%', a.value.toFixed(2), v.toFixed(2)]); b.Clear.disabled = false;
    const best = [...new Set(rows.filter((r) => r.tilt >= 80).map((r) => r.na))].map((n) => Math.min(...rows.filter((r) => r.na === n && r.tilt >= 80).map((r) => r.v)));
    if (best.length) ui.answer(best.reduce((x, y) => x + y, 0) / best.length);
  }, Clear: () => { rows.length = 0; book.clear(); b.Clear.disabled = true; } }, { main: 'Lines just visible' });
  b.Clear.disabled = true;
  change();
}
