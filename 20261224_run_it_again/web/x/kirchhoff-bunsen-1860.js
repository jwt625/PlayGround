import * as P from './kirchhoff-bunsen-1860.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const D0 = 5, D1 = 195, NEAR = 11; // scale shown; half width of the enlarged piece
const BEADS = { sodium: [['sodium', 1.3]], lithium: [['lithium', 1]], potassium: [['potassium', 1]], calcium: [['calcium', 1]], strontium: [['strontium', 1]], unknown: [['lithium', 0.5], ['potassium', 0.6], ['strontium', 0.75], ['caesium', 0.8], ['sodium', 0.6]] };
const css = (c, k) => `rgb(${c.map((v) => Math.round(Math.min(255, v * k)))})`;

export default function (ui) {
  const r = ui.random(Date.now() % 1e6); let bead = 'none', flick = 1, known = [], found = [], slack = 0, painted = 0;
  const colour = []; for (let i = 0; i <= 900; i++) colour.push(wavelengthRGB(Math.max(388, Math.min(748, P.wavelength(D0 + (D1 - D0) * i / 900))), 1.15));
  const burning = () => [...(BEADS[bead] ?? []), ['sodium', bead === 'sodium' ? 0 : dust]].filter((q) => q[1] > 0); let dust = 0.05;
  const width = () => 0.18 + slit.value * 0.4, light = (d) => P.light(d - slack, burning(), width(), behind.value / 100) * flick;
  const tint = () => { const c = [0, 0, 0]; let s = 0; for (const [salt, a] of burning()) { const q = P.SALTS[salt]; for (const [nm, k] of [...q.lines, ...(q.bands ?? []).map((b) => [b[0], b[2]])]) { const e = a * k * Math.exp(-(((nm - 565) / 75) ** 2)) + a * k * 0.12, w = wavelengthRGB(Math.min(700, nm)); w.forEach((v, i) => { c[i] += v * e; }); s += e; } } return { c: c.map((v) => v / Math.max(s, 1e-6)), k: Math.min(1, s * 1.1) }; };

  const bench = ui.canvas({
    ratio: 2.4, minHeight: 260, label: 'Flame, slit telescope, hollow prism and viewing telescope from above', caption: 'From above, only the flame from the side. The prism is a hollow glass wedge filled with carbon disulphide. Not to scale.',
    draw(g, w, h) {
      const u = Math.min(w / 100, h / 42), ox = w / 2 - 50 * u, T = (x) => ox + x * u, y = h * 0.36, px = T(58), t = tint(), dev = P.deviation(589.3) * Math.PI / 180, L = 34 * u;
      // telescopes
      const tube = (x, yy, a, l, d) => { g.save(); g.translate(x, yy); g.rotate(a); g.fillStyle = '#5d4a22'; g.strokeStyle = '#c0a35c'; g.lineWidth = 1; g.fillRect(0, -d, l, 2 * d); g.strokeRect(0, -d, l, 2 * d); g.fillStyle = '#c0a35c'; g.fillRect(l * 0.06, -d - 1.5, 3, 2 * d + 3); g.fillRect(l * 0.94, -d - 1.5, 3, 2 * d + 3); g.restore(); };
      g.fillStyle = '#121212'; g.strokeStyle = '#6a6a6a'; g.lineWidth = 1.2; const ex = px + Math.cos(dev) * 15 * u, ey = y + Math.sin(dev) * 15 * u, nx = -Math.sin(dev), ny = Math.cos(dev), b = 6 * u;
      g.beginPath(); g.moveTo(px - 13 * u, y - b); g.lineTo(px + 7 * u, y - 9 * u); g.lineTo(ex - nx * b, ey - ny * b); g.lineTo(ex + nx * b, ey + ny * b); g.lineTo(px - 3 * u, y + 11 * u); g.lineTo(px - 13 * u, y + b); g.closePath(); g.fill(); g.stroke();
      tube(T(22), y, 0, 23 * u, 2.6 * u); tube(ex, ey, dev, 17.5 * u, 2.6 * u);
      // prism: base towards the bending side
      const m = dev / 2, s = 5.4 * u; g.save(); g.translate(px, y); g.rotate(m); g.fillStyle = 'rgba(190,215,205,.22)'; g.strokeStyle = '#b9ccc4'; g.lineWidth = 2; g.beginPath(); g.moveTo(0, -s * 1.15); g.lineTo(s, s * 0.6); g.lineTo(-s, s * 0.6); g.closePath(); g.fill(); g.stroke(); g.restore();
      // light: in along the axis, sorted behind the prism
      const lamp = behind.value / 100; g.lineWidth = 2; g.strokeStyle = lamp > 0.05 ? `rgba(235,235,225,${0.25 + 0.5 * lamp})` : `rgba(${t.c.map(Math.round)},${0.2 + 0.7 * t.k})`; if (bead !== 'none' || lamp > 0) { g.beginPath(); g.moveTo(T(10), y); g.lineTo(px - 5.35 * u, y); g.lineTo(px + 3.35 * u, y + 2.94 * u); g.stroke();
        for (let i = 0; i <= 60; i++) { const d = D0 + (D1 - D0) * i / 60; let v = 0; for (let q = 0; q < 6; q++) v = Math.max(v, light(d + q * 0.5)); if (v < 0.03) continue; const a = dev + (P.deviation(P.wavelength(d)) - P.deviation(540)) * Math.PI / 180 * 1.6; g.strokeStyle = css(colour[Math.round((d - D0) / (D1 - D0) * 900)], Math.min(1, 0.3 + v)); g.lineWidth = 1.2; g.beginPath(); g.moveTo(px + 3.35 * u, y + 2.94 * u); g.lineTo(px + 3.35 * u + Math.cos(a) * 13 * u, y + 2.94 * u + Math.sin(a) * 13 * u); g.stroke(); } }
      // flame seen from the side for its colour, lamp behind it
      const fx = T(11), F = (rx, ry, c0, c1) => { const q = g.createRadialGradient(0, 0.25, 0.05, 0, 0, 1); q.addColorStop(0, c0); q.addColorStop(1, c1); g.save(); g.translate(fx, y - 1.4 * u); g.scale(rx, ry); g.fillStyle = q; g.beginPath(); g.arc(0, 0, 1, 0, 7); g.fill(); g.restore(); };
      if (lamp > 0) { const q = g.createRadialGradient(T(3), y, 1, T(3), y, 5 * u); q.addColorStop(0, `rgba(255,255,245,${lamp})`); q.addColorStop(0.3, `rgba(255,250,230,${0.6 * lamp})`); q.addColorStop(1, 'rgba(255,245,220,0)'); g.fillStyle = q; g.fillRect(T(3) - 5 * u, y - 5 * u, 10 * u, 10 * u); }
      F(2.3 * u, 8 * u, 'rgba(90,120,220,.5)', 'rgba(60,80,190,0)'); if (bead !== 'none') F(2.9 * u * (0.95 + 0.05 * flick), 9 * u * flick, `rgba(${t.c.map(Math.round)},${0.95 * t.k})`, `rgba(${t.c.map(Math.round)},0)`);
      g.fillStyle = '#7b7f83'; g.fillRect(fx - 1.1 * u, y + 5 * u, 2.2 * u, 6 * u); g.strokeStyle = '#d5dade'; g.lineWidth = 1; if (bead !== 'none') { g.beginPath(); g.moveTo(fx - 7 * u, y + 2.4 * u); g.lineTo(fx - 0.4 * u, y + 2.4 * u); g.stroke(); g.fillStyle = '#ffffff'; g.beginPath(); g.arc(fx, y + 2.4 * u, 2.4, 0, 7); g.fill(); }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Flame', fx, y + 14 * u); g.fillText('Slit and lens', T(33), y - 5 * u); g.fillText('Prism', px, y - 10.5 * u); g.textAlign = 'right'; g.fillText('To the eye', ex + 6 * u, Math.min(h - 8, ey + 14 * u));
    },
  });

  const paint = (g, x0, y0, wide, tall, a, b) => { for (let x = 0; x < wide; x++) { const d = a + (b - a) * (x + 0.5) / wide, step = (b - a) / wide; let v = 0; const n = Math.max(1, Math.min(8, Math.ceil(step / 0.15))); for (let q = 0; q < n; q++) { const l = light(d + ((q + 0.5) / n - 0.5) * step); v = behind.value > 0 ? v + l / n : Math.max(v, l); } g.fillStyle = css(colour[Math.max(0, Math.min(900, Math.round((d - D0) / (D1 - D0) * 900)))], Math.min(1.25, v) ** 0.6); g.fillRect(x0 + x, y0, 1, tall); } };
  const scale = (g, x0, y0, wide, a, b, small, big) => { g.strokeStyle = '#8a8a8a'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; g.textAlign = 'center'; for (let d = Math.ceil(a / small) * small; d <= b + 1e-6; d += small) { const x = x0 + (d - a) / (b - a) * wide, m = Math.abs(d / big - Math.round(d / big)) < 1e-6; g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y0 + (m ? 9 : 5)); g.stroke(); if (m && x > x0 + 8 && x < x0 + wide - 8) g.fillText(Math.round(d), x, y0 + 23); } };
  let pull = null;
  const eye = ui.canvas({
    ratio: 3.4, minHeight: 250, label: 'Spectrum in the telescope: all of it above, the piece round the thread enlarged below', caption: 'In the telescope: the whole spectrum, and enlarged the piece round the thread. Numbers are scale divisions. Drag to move.',
    draw(g, w, h) {
      const H1 = (h - 72) * 0.38, H2 = (h - 72) * 0.62, y2 = H1 + 38; g.fillStyle = '#050505'; g.fillRect(0, 0, w, h); paint(g, 0, 4, w, H1, D0, D1); scale(g, 0, H1 + 7, w, D0, D1, 5, 20);
      const c = thread.value, a = c - NEAR, b = c + NEAR; paint(g, 0, y2, w, H2, a, b); scale(g, 0, y2 + H2 + 3, w, a, b, 1, 5);
      const x = (c - D0) / (D1 - D0) * w; g.strokeStyle = '#d8d8d8'; g.lineWidth = 1; g.strokeRect(x - NEAR / (D1 - D0) * w, 3, 2 * NEAR / (D1 - D0) * w, H1 + 2); g.beginPath(); g.moveTo(w / 2 + 0.5, y2); g.lineTo(w / 2 + 0.5, y2 + H2 * 0.36); g.moveTo(w / 2 + 0.5, y2 + H2 * 0.64); g.lineTo(w / 2 + 0.5, y2 + H2); g.stroke();
      for (const [d, l] of known) { const q = (d - D0) / (D1 - D0) * w; g.fillStyle = '#e0e0e0'; g.fillRect(q - 1, H1 + 5, 2, 7); void l; }
    },
    // above: put the thread there; below: pull the enlarged spectrum along
    drag(p) { if (p.type === 'down') pull = p.y < (p.h - 72) * 0.38 + 34 ? null : [p.x, thread.value]; if (p.type !== 'up') thread.set(Math.max(D0 + 2, Math.min(D1 - 2, pull ? pull[1] - (p.x - pull[0]) / p.w * 2 * NEAR : D0 + p.x / p.w * (D1 - D0)))); },
  });

  ui.heading('Flame');
  ui.choice({ options: [['none', 'Empty'], ['sodium', 'Sodium'], ['lithium', 'Lithium'], ['potassium', 'Potassium'], ['calcium', 'Calcium'], ['strontium', 'Strontium'], ['unknown', 'Unknown bead']], value: 'none', onChange: (v) => { bead = v; slack = 0.04 * r.normal(); dust = 0.03 + 0.06 * r(); draw(); read(); } });
  const slit = ui.slider({ label: 'Slit', min: 0, max: 2, step: 0.05, value: 0.4, format: (v) => (v < 0.3 ? 'fine' : v < 1 ? 'medium' : 'wide'), onInput: () => eye.redraw() });
  const behind = ui.slider({ label: 'White lamp behind', min: 0, max: 100, step: 5, value: 0, format: (v) => (v ? `${v}%` : 'off'), tip: 'A limelight, shining through the flame. When it is brighter than the flame, the bright lines turn dark in the same places, as in sunlight.', onInput: () => draw() });
  ui.heading('Scale', 'The numbers on the scale mean nothing by themselves. Lines of known metals turn them into wavelengths.');
  const thread = ui.slider({ label: 'Thread', min: D0 + 2, max: D1 - 2, step: 0.05, value: 60, format: (v) => v.toFixed(2), onInput: () => { eye.redraw(); read(); } });
  const wave = ui.readout('Wavelength here', 'By a smooth curve through your noted lines. It needs three different ones.');
  const act = ui.buttons({
    'Note known line': () => { const t = target(); known.push([thread.value, t]); book.add([P.SALTS[bead].name, thread.value.toFixed(2), t.toFixed(1)]); done(); },
    'Note new line': () => { const f = P.rule(known); found.push(f ? [f.at(thread.value), f] : null); book.add(['New?', thread.value.toFixed(2), f.at(thread.value).toFixed(1)]); done(); },
    Clear: () => { known = []; found = []; book.clear(); done(); },
  }, { main: 'Note new line' });
  const say = ui.readout('Thread is on');
  const book = ui.table(['Metal', 'Division', 'Wavelength, nm']);
  function target() { const q = P.REFERENCE[bead]; if (!q) return null; const c = q.map((nm) => [Math.abs(P.division(nm) - thread.value), nm]).sort((a, b) => a[0] - b[0])[0]; return c[0] < 1.5 ? c[1] : null; }
  function lit() { let v = 0; for (let d = -0.5; d <= 0.5; d += 0.1) v = Math.max(v, P.light(thread.value + d - slack, burning(), 0.3)); return v; }
  function read() { const t = target(), f = P.rule(known), on = lit() > 0.12; act['Note known line'].disabled = !t; act['Note new line'].disabled = !(bead === 'unknown' && f && on); wave(f ? `${f.at(thread.value).toFixed(1)} nm` : '-'); say(t ? `${P.SALTS[bead].name}, ${t.toFixed(1)} nm` : bead === 'none' ? 'an empty flame' : on ? 'light' : 'darkness'); }
  function done() { const f = found.at(-1); if (f) ui.answer(f[0], Math.max(0.4, f[1].rms)); act.Clear.disabled = !known.length && !found.length; eye.redraw(); read(); }
  function draw() { bench.redraw(); eye.redraw(); }
  ui.loop((dt, t) => { if (bead === 'none' || ui.calm || t - painted < 0.09) return; painted = t; flick = 0.96 + 0.04 * Math.sin(t * 9) * Math.sin(t * 5.3); draw(); });
  read(); done();
}
