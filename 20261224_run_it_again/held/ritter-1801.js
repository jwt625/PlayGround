import * as P from './ritter-1801.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const END = 60, XS = P.slices();
const ink = (b) => `rgb(${Math.round(232 - 196 * b)},${Math.round(228 - 200 * b)},${Math.round(222 - 186 * b)})`;
const inches = (v) => `${Math.abs(v).toFixed(2)} in. ${v < -0.004 ? 'inside' : v > 0.004 ? 'outside' : ''}`.trim();

export default function (ui) {
  const r = ui.random(Date.now() % 1e9); let sheet = P.paper(r), t = 0, open = false, noted = false, rows = [], marks = [], n = 1;
  const X = (x, w) => 14 + (x - P.FROM) / (P.TO - P.FROM) * (w - 28);
  const strip = (g, w, y, h, minutes) => { const b = P.shade(sheet, minutes), d = (w - 28) / XS.length; const y0 = Math.round(y), y1 = Math.round(y + h); b.forEach((q, i) => { const x0 = Math.round(14 + i * d); g.fillStyle = ink(q); g.fillRect(x0, y0, Math.round(14 + (i + 1) * d) - x0, y1 - y0); }); };
  const cursor = (g, w, a, b) => { const x = X(line.value, w); g.strokeStyle = '#e76624'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, a); g.lineTo(x, b); g.stroke(); };
  const drag = (p) => line.set(Math.max(P.FROM, Math.min(P.TO, P.FROM + (p.x - 14) / (p.w - 28) * (P.TO - P.FROM))));

  const top = ui.canvas({
    ratio: 2.7, minHeight: 250, label: 'Prism, spectrum and the coated paper with a scale in inches', caption: 'The prism is drawn small and out of scale. The scale is in inches from the end of the visible violet. Drag the orange line.', drag,
    draw(g, w, h) {
      const y = h * 0.6, H = h * 0.2, px = X(2.1, w), py = h * 0.17, s = h * 0.1;
      if (open) { // white beam from the right, turned down towards the base of the prism, violet the most
        g.strokeStyle = '#e8e8e8'; g.lineWidth = 3; g.beginPath(); g.moveTo(w, py + h * 0.05); g.lineTo(px, py); g.stroke();
        for (let i = 0; i < 60; i++) { const f = i / 59, nm = 690 - 285 * f, [a, b, c] = wavelengthRGB(nm); g.strokeStyle = `rgba(${a},${b},${c},.4)`; g.lineWidth = Math.max(1, w / 130); g.beginPath(); g.moveTo(px, py); g.lineTo(X(P.RED * (1 - f), w), y - 14); g.stroke(); g.fillStyle = `rgb(${a},${b},${c})`; g.fillRect(X(P.RED * (1 - f), w) - w / 260, y - 14, w / 120, 11); }
      }
      g.fillStyle = 'rgba(170,205,225,.35)'; g.strokeStyle = '#9fb4c0'; g.lineWidth = 1; g.beginPath(); g.moveTo(px, py - s); g.lineTo(px + s * 1.15, py + s); g.lineTo(px - s * 1.15, py + s); g.closePath(); g.fill(); g.stroke();
      strip(g, w, y, H, t);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; for (let q = P.FROM; q <= P.TO; q += 0.25) { const x = X(q, w), big = q % 1 === 0; g.fillRect(x, y + H + 3, 1, big ? 9 : 5); if (big) g.fillText(Math.abs(q), Math.max(18, Math.min(w - 18, x)), y + H + 26); }
      g.textAlign = 'right'; g.fillText('towards the red', X(-0.35, w), y + H + 43); g.textAlign = 'left'; g.fillText(w < 500 ? 'outside' : 'outside the colours', X(0.35, w), y + H + 43);
      g.textAlign = 'center'; g.fillText('Prism', px, py + s + 17); g.textAlign = 'left'; g.fillText(`${Math.floor(t)} minutes of sun`, 10, 18);
      cursor(g, w, y - 14, y + H + 3);
    },
  });
  const film = ui.canvas({
    ratio: 2.7, minHeight: 250, label: 'The same paper after each minute, one row below the other', caption: 'The same paper minute by minute, first minute at the top.', drag,
    draw(g, w, h) {
      const y = 8, H = h - 16; g.fillStyle = '#141414'; g.fillRect(14, y, w - 28, H); const count = 30, d = H / count;
      rows.forEach((m, i) => strip(g, w, y + i * d, d, m));
      if (!rows.length) { g.fillStyle = '#8a8a8a'; g.textAlign = 'center'; g.fillText('Open the shutter', w / 2, h / 2); }
      cursor(g, w, y, h - 8);
    },
  });

  ui.heading('Paper', 'Horn silver is silver chloride. It is white when fresh and is kept in the dark until the shutter opens.');
  const act = ui.buttons({ 'Open shutter': () => { open = !open; state(); }, 'New paper': () => { sheet = P.paper(r); t = 0; rows = []; open = false; noted = false; n++; state(); } }, { main: 'Open shutter' });
  const clock = ui.readout('Time in the sun', 'One minute passes in about half a second. The true times are not known from the source used here.');
  ui.heading('Mark');
  const line = ui.slider({ label: 'Orange line', min: P.FROM, max: P.TO, step: 0.01, value: -1.5, format: inches, tip: 'Counted from the end of the visible violet. Inside means among the colours, outside means in the dark beyond them.', onInput: () => { top.redraw(); film.redraw(); } });
  const book = ui.table(['Paper', 'Minutes', 'Blackest at']);
  const pen = ui.buttons({ 'Note the blackest place': () => { marks.push(line.value); noted = true; book.add([n, Math.floor(t), inches(line.value)]); state(); done(); }, Clear: () => { marks = []; book.clear(); done(); } }, { main: 'Note the blackest place' });
  const res = ui.readout('Mean of your marks');
  function done() { pen.Clear.disabled = !marks.length; if (!marks.length) { res('-'); return; } const q = P.mean(marks); res(`${inches(q.m)} \u00b1 ${q.err.toFixed(2)}`); ui.answer(q.m, q.err); }
  function state() { act['Open shutter'].textContent = open ? 'Close shutter' : 'Open shutter'; act['Open shutter'].disabled = t >= END; act['New paper'].disabled = t === 0; pen['Note the blackest place'].disabled = noted || open || t < 1; clock(`${Math.floor(t)} min`); top.redraw(); film.redraw(); }
  ui.loop((dt) => { if (!open) return; const a = Math.floor(t); t = Math.min(END, t + dt * 2); if (Math.floor(t) > a) { if (rows.length < 30) rows.push(Math.floor(t)); if (t >= END) open = false; state(); } });
  state(); done();
}
