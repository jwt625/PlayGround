import * as P from './frequency-comb-1999.physics.js';

const JITTER = 0.05, LOW = 75.4, HIGH = 76.6; // MHz
export default function (ui) {
  const r = ui.random(Date.now() % 1e6), drift = 76 * r(), guess = P.GAP + 9000 * (r() - 0.5); let notes = [], phase = 0, painted = 0, now = null;
  const offset = () => (drift + shift.value) % rate.value;

  const bench = ui.canvas({
    ratio: 3, minHeight: 250, label: 'Pulses in time above, and the comb of colours they contain below', caption: 'Above: the pulses in time. Below: the colours in them, an even comb of lines, far too fine to draw. The two steady lasers stand 18 million MHz apart.',
    draw(g, w, h) {
      const top = h * 0.36, gap = 90 * (76 / rate.value) ** 12; // spacing exaggerated so that a change shows
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.moveTo(10, top); g.lineTo(w - 10, top); g.stroke(); g.strokeStyle = '#f0c8c0'; g.lineWidth = 1.4;
      for (let x = 20 + (phase * gap) % gap; x < w - 14; x += gap) { g.beginPath(); for (let k = -14; k <= 14; k += 0.5) { const y = top - 0.5 * (top - 26) * Math.exp(-k * k / 26) * (1 + Math.cos(k * 1.7)) ; k > -14 ? g.lineTo(x + k, y) : g.moveTo(x + k, y); } g.stroke(); }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(`One pulse every ${(1000 / rate.value).toFixed(3)} billionths of a second`, 10, 16);
      const y0 = h - 30, X = (t) => 14 + (t - 326) / (362 - 326) * (w - 28), S = 5.2; // THz
      for (let x = 14; x < w - 14; x += S) { const t = 326 + (x - 14) / (w - 28) * 36, a = 0.3 + 0.7 * Math.exp(-(((t - 344) / 11) ** 2)), k = (t - 326) / 36; g.strokeStyle = `rgba(${200 + 40 * k},${40 + 40 * k},${40},${0.75})`; g.lineWidth = 1.4; g.beginPath(); g.moveTo(x + ((phase * 0) % S), y0); g.lineTo(x, y0 - a * (h * 0.36)); g.stroke(); }
      g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.beginPath(); g.moveTo(14, y0); g.lineTo(w - 14, y0); g.stroke();
      for (const [f, c, t] of [[335.116, '#e76624', 'Caesium'], [353.505, '#338ced', 'Reference']]) { const x = X(f); g.strokeStyle = c; g.lineWidth = 3; g.beginPath(); g.moveTo(x, y0 + 4); g.lineTo(x, y0 - h * 0.43); g.stroke(); g.fillStyle = c; g.textAlign = 'center'; g.fillText(t, x, y0 - h * 0.43 - 6); }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; for (let t = 330; t <= 350; t += 10) g.fillText(`${t}`, X(t), h - 10); g.textAlign = 'right'; g.fillText('million MHz', w - 8, h - 10);
    },
  });

  const radio = ui.canvas({
    ratio: 4.2, minHeight: 190, label: 'Radio spectra of the two beats', caption: 'Each laser beats with its nearest comb line. The peak shows how far away that line is, in MHz, but not on which side.',
    draw(g, w, h) {
      const gap = 14, b = (w - gap) / 2, H = h - 34; if (!now) return; [['Caesium', now.cs.at, '#e76624'], ['Reference', now.ref.at, '#338ced']].forEach(([t, at, c], i) => {
        const x0 = i * (b + gap), X = (f) => x0 + f / 39 * b; g.fillStyle = '#0a0a0a'; g.fillRect(x0, 0, b, H); g.strokeStyle = '#1f1f1f'; for (let f = 10; f < 39; f += 10) { g.beginPath(); g.moveTo(X(f), 0); g.lineTo(X(f), H); g.stroke(); }
        g.strokeStyle = c; g.lineWidth = 1.2; g.beginPath(); for (let x = 0; x <= b; x += 1) { const f = x / b * 39, y = 0.1 + 0.05 * r() + 0.78 / (1 + ((f - at) / 0.28) ** 2) + 0.5 / (1 + (f / 0.15) ** 2); g[x ? 'lineTo' : 'moveTo'](x0 + x, H - Math.min(0.97, y) * H * 0.86); } g.stroke();
        g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(t, x0 + b * 0.05 + 8, 16); g.textAlign = 'center'; for (let f = 0; f <= 30; f += 10) g.fillText(f, Math.max(x0 + 5, X(f)), h - 16); g.textAlign = 'right'; g.fillText('MHz', x0 + b - 6, h - 16);
      });
    },
  });

  const rungs = ui.canvas({
    ratio: 4, minHeight: 190, label: 'Possible caesium frequencies from each reading', caption: 'Each noted reading allows a ladder of values, one for each possible number of lines. Change the number until all rows meet at the thread.',
    draw(g, w, h) {
      const H = h - 36, X = (d) => w / 2 + d / 45 * (w / 2); g.strokeStyle = '#d8d8d8'; g.lineWidth = 1; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(w / 2, 0); g.lineTo(w / 2, H); g.stroke(); g.setLineDash([]); g.fillStyle = '#a3a3a3';
      if (!notes.length) { g.textAlign = 'center'; g.fillStyle = '#050505'; g.fillRect(w / 2 - 56, H / 2 - 24, 112, 24); g.fillStyle = '#a3a3a3'; g.fillText('No readings yet', w / 2 , H / 2 - 8); }
      const trial = notes.length && P.caesium(notes[0], first() + count.value), row = Math.min(30, H / Math.max(3, notes.length));
      notes.forEach((q, i) => { const y = 4 + i * row, v = P.nearest(q, trial); g.fillStyle = '#141414'; g.fillRect(0, y, w, row - 4); for (let k = -1; k <= 1; k++) { const d = v - trial + k * q.rate; if (Math.abs(d) < 45) { g.fillStyle = Math.abs(d) < P.MEET ? '#00a888' : ui.COLORS[0]; g.fillRect(X(d) - 2, y, 4, row - 4); } } g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(q.rate.toFixed(3), 6, y + row / 2 + 2); });
      g.fillStyle = '#a3a3a3'; g.strokeStyle = '#8a8a8a'; g.textAlign = 'center'; for (let d = -40; d <= 40; d += 20) { g.beginPath(); g.moveTo(X(d), H); g.lineTo(X(d), H + 5); g.stroke(); g.fillText(`${d > 0 ? '+' : ''}${d}${d ? '' : ' MHz'}`, X(d), h - 14); }
    },
  });

  ui.heading('Comb');
  const rate = ui.slider({ label: 'Pulse rate', min: LOW, max: HIGH, step: 0.001, value: 76, format: (v) => `${v.toFixed(3)} MHz`, tip: 'Counted against a caesium clock. It is also the distance between neighbouring lines of the comb.', onInput: () => tune() });
  const shift = ui.slider({ label: 'Slide the comb up', min: 0, max: 20, step: 0.1, value: 0, format: (v) => `${v.toFixed(1)} MHz`, tip: 'Moves all lines to higher frequency together. If a laser stands above its line, the line comes closer and the beat falls. If it stands below, the beat rises.', onInput: () => tune() });
  ui.heading('Which side', 'Slide the comb up a little and watch each peak. A sliding comb passes the laser at zero, and the side changes.');
  let sideCs = 1, sideRef = 1; const above = [['1', 'Above its line'], ['-1', 'Below']];
  ui.text('Caesium laser'); ui.choice({ options: above, value: '1', onChange: (v) => { sideCs = +v; } });
  ui.text('Reference laser'); ui.choice({ options: above, value: '1', onChange: (v) => { sideRef = +v; } });
  const c1 = ui.readout('Caesium beat'), c2 = ui.readout('Reference beat');
  const book = ui.table(['Rate, MHz', 'Caesium', 'Reference']);
  const act = ui.buttons({
    'Note both beats': () => { const q = { rate: rate.value, beatCs: Math.abs(now.cs.at + JITTER * r.normal()), beatRef: Math.abs(now.ref.at + 0.3 * JITTER * r.normal()), sideCs, sideRef }; notes.push(q); if (notes.length === 1) count.set(0); book.add([q.rate.toFixed(3), `${sideCs > 0 ? '+' : '\u2212'}${q.beatCs.toFixed(3)}`, `${sideRef > 0 ? '+' : '\u2212'}${q.beatRef.toFixed(3)}`]); act['Note both beats'].disabled = true; done(); },
    Clear: () => { notes = []; book.clear(); done(); },
  }, { main: 'Note both beats' });
  ui.heading('Counting', 'The first reading alone allows any whole number. Readings at quite different pulse rates agree for one number only. A wrong side spoils the agreement.');
  const count = ui.slider({ label: 'Lines between', min: -90, max: 90, step: 1, value: 0, format: (v) => (first() + v).toLocaleString('en-GB'), tip: 'For the pulse rate of your first reading. It starts from a rough earlier value of the caesium line.', onInput: () => done() });
  function first() { return Math.round(guess / (notes[0]?.rate ?? 76)); }
  const spread = ui.readout('Rows differ by'), res = ui.readout('Caesium', 'In MHz above 335 115 000 MHz.');

  function tune() { now = { cs: P.beat(P.CAESIUM, rate.value, offset()), ref: P.beat(P.REFERENCE, rate.value, offset()) }; c1(`${now.cs.at.toFixed(1)} MHz`); c2(`${now.ref.at.toFixed(1)} MHz`); act['Note both beats'].disabled = notes.some((q) => Math.abs(q.rate - rate.value) < 0.05); bench.redraw(); radio.redraw(); }
  function done() {
    act.Clear.disabled = !notes.length; rungs.redraw(); if (!notes.length) { spread('-'); res('-'); return; }
    const trial = P.caesium(notes[0], first() + count.value), v = notes.map((q) => P.nearest(q, trial)), s = Math.max(...v) - Math.min(...v), f = P.mean(v), far = P.wide(notes), ok = notes.length > 2 && far && s < P.MEET;
    spread(notes.length > 1 ? `${s.toFixed(2)} MHz` : '-'); res(ok ? `${(f.m - P.BASE).toFixed(3)} \u00b1 ${Math.max(f.err, 0.052 / Math.sqrt(notes.length)).toFixed(3)}` : notes.length < 3 ? 'three readings needed' : far ? 'rows do not meet' : 'pulse rates too close');
    if (ok) ui.answer(f.m - P.BASE, Math.max(f.err, 0.052 / Math.sqrt(notes.length)));
  }
  ui.loop((dt, t) => { if (t - painted < 0.08) return; painted = t; if (!ui.calm) { phase = (phase + 0.02) % 1; bench.redraw(); } radio.redraw(); });
  tune(); done();
}
