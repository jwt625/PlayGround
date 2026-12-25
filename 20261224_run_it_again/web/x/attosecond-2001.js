import * as P from './attosecond-2001.physics.js';

const TAU = 2 * Math.PI, EMAX = 15.5, BIN = 0.1, NB = EMAX / BIN, SPAN = 5.3, N = 41, SIG = 0.17; // eV, eV, bins, fs, delays, eV
const VIO = ['#8f7bff', '#7d8cff', '#6aa2ff', '#5fbcf5', '#66d6dd'], IR = 'rgba(214,52,38,';
const signed = (v) => `${v < 0 ? '\u2212' : ''}${Math.abs(v).toFixed(0)}`;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), OFF = 0.4 * (rnd() - 0.5); // the zero of the delay is not known
  let open = false, dressed = false, rows = null, scan = -1, wait = 0, phase = 0, mix = [], widths = [], hold = null; const set4 = [null, null, null, null];
  const tiltNow = () => (scan >= 0 ? (scan / (N - 1)) * SPAN : tilt.value);
  const line = (e0, e) => Math.exp(-(((e - e0) / SIG) ** 2) / 2);
  function count(delay) { // one exposure: electrons in each bin
    const jit = 1 + 0.05 * rnd.normal(), d = delay + OFF + 0.03 * rnd.normal(), r = new Float32Array(NB);
    for (let i = 0; i < NB; i++) { const e = (i + 0.5) * BIN; let m = 0.15; P.ODD.forEach((q, k) => { m += 60 * P.POWER[k] * (open ? 0.75 : 1) * line(P.electron(q), e); }); if (open) P.SIDE.forEach((q, k) => { m += 22 * Math.sqrt(P.POWER[k] * P.POWER[k + 1]) * P.side(k, d) * line(P.electron(q), e); }); r[i] = rnd.poisson(m * jit); }
    return r;
  }
  let now = count(0);
  const map = document.createElement('canvas'); map.width = N; map.height = NB; const mg = map.getContext('2d'), im = mg.createImageData(N, NB);
  function paint() { for (let j = 0; j < N; j++) for (let i = 0; i < NB; i++) { const o = 4 * ((NB - 1 - i) * N + j), r = rows?.[j]; im.data[o + 3] = r ? 255 : 0; if (r) { const v = Math.min(1, r[i] / 48) ** 0.7; im.data[o] = 255 * Math.min(1, v * 1.5) * (0.25 + 0.75 * v); im.data[o + 1] = 235 * v ** 1.6; im.data[o + 2] = 90 + 150 * Math.sin(Math.min(1, v * 1.2) * 2.4) * v - 80 * (1 - v); } } mg.putImageData(im, 0, 0); }

  const view = ui.canvas({
    ratio: 1.75, minHeight: 500, label: 'Laser, two gas jets and electron spectrometer; electron energies against delay',
    caption: 'Above: the path of the light, not to scale. Below: electrons counted at each energy, now (left) and through the scan (right).',
    draw(g, w, h) {
      const H = h * 0.4, small = w < 560, y = H * 0.5, X = (f) => w * f, R = H * 0.27, r0 = H * 0.05, ti = tiltNow();
      const xm = X(0.1), xg = X(0.2), xl = X(0.32), xj = X(0.5), xp = X(0.61), xs = X(0.94), xt = X(0.76), yt = y + H * 0.2;
      // ring beam: laser, focused into the first jet and stopped after it
      const beam = (p, c) => { g.fillStyle = c; g.beginPath(); p.forEach(([a, b], i) => g[i ? 'lineTo' : 'moveTo'](a, b)); g.closePath(); g.fill(); };
      beam([[0, y - R], [xm, y - R], [xm, y + R], [0, y + R]], IR + '.38)');
      const ry = R * (xp - xj) / (xj - xl); for (const s of [-1, 1]) { beam([[xm, y + s * R], [xl, y + s * R], [xj, y], [xl, y + s * R * 0.45], [xm, y + s * R * 0.45]], IR + '.5)'); beam([[xj, y], [xp, y + s * ry], [xp, y + s * ry * 0.45]], IR + '.5)'); }
      if (open) { beam([[xm, y - r0], [xl, y - r0], [xj, y - 1.5], [xj, y + 1.5], [xl, y + r0], [xm, y + r0]], IR + '.75)'); const rs = r0 * (xs - xj) / (xj - xl); beam([[xj, y - 1], [xs, y - rs], [xs, y + rs], [xj, y + 1]], IR + '.45)'); beam([[xs, y - rs], [xs, y + rs], [xt, yt + 1.5], [xt, yt - 1.5]], IR + '.45)'); }
      // harmonics, from the jet to the mirror and back to the second jet
      g.globalCompositeOperation = 'lighter'; const rv = H * 0.028; beam([[xj, y - 1], [xs, y - rv], [xs, y + rv], [xj, y + 1]], 'rgba(120,120,255,.85)'); beam([[xs, y - rv], [xs, y + rv], [xt, yt + 1], [xt, yt - 1]], 'rgba(120,120,255,.85)'); g.globalCompositeOperation = 'source-over';
      const box = (x, y0, bw, bh, c) => { g.fillStyle = c; g.fillRect(x - bw / 2, y0, bw, bh); };
      box(xm, y - R * 1.35, 5, R * 0.35, '#8a8a8a'); box(xm, y + R, 5, R * 0.35, '#8a8a8a'); box(xm, y - R * 0.45, 5, R * 0.45 - r0, '#8a8a8a'); box(xm, y + r0, 5, R * 0.45 - r0, '#8a8a8a'); if (!open) box(xm, y - r0 - 1, 5, 2 * r0 + 2, '#8a8a8a');
      g.fillStyle = 'rgba(170,215,230,.5)'; for (const s of [-1, 1]) g.fillRect(xg - 4, s < 0 ? y - R * 1.15 : y + R * 0.4, 8, R * 0.75); g.save(); g.translate(xg, y); g.rotate(ti * 5 * Math.PI / 180); g.fillStyle = 'rgba(190,230,245,.9)'; g.fillRect(-4, -R * 0.33, 8, R * 0.66); g.restore();
      g.fillStyle = 'rgba(170,215,230,.35)'; g.strokeStyle = '#b9cdd6'; g.lineWidth = 1; g.beginPath(); g.moveTo(xl, y - R * 1.25); g.quadraticCurveTo(xl + 13, y, xl, y + R * 1.25); g.quadraticCurveTo(xl - 13, y, xl, y - R * 1.25); g.fill(); g.stroke();
      g.fillStyle = '#6a6a6a'; g.fillRect(xj - 4, y - H * 0.27, 8, H * 0.14); const q0 = g.createLinearGradient(0, y - H * 0.13, 0, y + H * 0.1); q0.addColorStop(0, 'rgba(210,190,255,.6)'); q0.addColorStop(1, 'rgba(210,190,255,0)'); g.fillStyle = q0; g.beginPath(); g.moveTo(xj - 3, y - H * 0.13); g.lineTo(xj + 3, y - H * 0.13); g.lineTo(xj + 11, y + H * 0.1); g.lineTo(xj - 11, y + H * 0.1); g.fill();
      box(xp, y - H * 0.4, 5, H * 0.34, '#8a8a8a'); box(xp, y + H * 0.06, 5, H * 0.34, '#8a8a8a');
      g.fillStyle = '#d8d8d8'; g.beginPath(); g.moveTo(xs, y - H * 0.2); g.quadraticCurveTo(xs + 9, y, xs, y + H * 0.2); g.lineTo(xs + 9, y + H * 0.2); g.quadraticCurveTo(xs + 17, y, xs + 9, y - H * 0.2); g.fill();
      g.strokeStyle = '#b08a4a'; g.lineWidth = 2; g.beginPath(); g.moveTo(xt - 5, yt + 5); g.quadraticCurveTo(xt - 26, yt + H * 0.12, xt - 26, H + 2); g.moveTo(xt + 5, yt + 5); g.quadraticCurveTo(xt + 26, yt + H * 0.12, xt + 26, H + 2); g.stroke(); g.fillStyle = 'rgba(210,190,255,.7)'; g.beginPath(); g.arc(xt, yt, 5, 0, TAU); g.fill();
      if (!ui.calm) { g.fillStyle = '#ffd98a'; for (let k = 0; k < 5; k++) { const f = (phase * (0.6 + 0.12 * k) + k / 5) % 1; g.fillRect(xt - 1.5 + 9 * Math.sin(k * 2 + f * 9) * f, yt + 6 + f * (H - yt - 8), 3, 3); } }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const L = (t, x, yy) => { const m = g.measureText(t).width / 2 + 4; g.fillText(t, Math.max(m, Math.min(w - m, x)), yy); }; L(small ? 'Mask' : 'Laser, mask', xm, 15); L('Glass', xg, H - 6); if (!small) L('Lens', xl, 15); L(small ? 'Argon' : 'Argon jet', xj, 15); L(small ? 'Stop' : 'Pinhole', xp, H - 6); L('Mirror', xs, 15); if (!small) { g.textAlign = 'left'; g.fillText('Second jet, electron counter', xt + 34, H - 6); }
      // spectrum now, and the scan
      const T = H + 16, B = h - 36, l0 = 40, l1 = w * (small ? 0.34 : 0.3), m0 = l1 + 14, m1 = w - 12, Y = (e) => B - e / EMAX * (B - T);
      g.fillStyle = '#0b0b0f'; g.fillRect(l0, T, l1 - l0, B - T); g.fillRect(m0, T, m1 - m0, B - T);
      g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.textAlign = 'right'; g.lineWidth = 1; for (let e = 0; e <= 15; e += 5) { g.fillText(e, l0 - 6, Y(e) + 4); g.beginPath(); g.moveTo(l0, Y(e)); g.lineTo(l1, Y(e)); g.stroke(); } g.save(); g.translate(12, (T + B) / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText('Electron energy, eV', 0, 0); g.restore();
      g.fillStyle = '#9aa0ff'; for (let i = 0; i < NB; i++) { const bw = Math.min(1, now[i] / 85) * (l1 - l0); g.fillRect(l0, Y((i + 1) * BIN), bw, Math.max(1, (B - T) / NB - 0.3)); }
      g.imageSmoothingEnabled = false; if (rows) g.drawImage(map, m0, T, m1 - m0, B - T);
      const dw = (m1 - m0) / N, xd = (d) => m0 + dw / 2 + d / SPAN * (m1 - m0 - dw); g.strokeStyle = 'rgba(237,237,237,.8)'; g.beginPath(); g.moveTo(xd(ti), T); g.lineTo(xd(ti), B); g.stroke();
      g.textAlign = 'center'; g.fillStyle = '#a3a3a3'; for (let d = 0; d <= 5; d++) g.fillText(d, xd(d), B + 15); g.fillText('Delay, fs', (m0 + m1) / 2, h - 5); g.fillText('Counts', (l0 + l1) / 2, B + 15);
      if (dressed && rows) { const yq = Y(P.electron(P.SIDE[+sel.value])), e = (B - T) * 0.035; g.strokeStyle = 'rgba(237,237,237,.6)'; g.setLineDash([3, 4]); g.beginPath(); for (const s of [-e, e]) { g.moveTo(m0, yq + s); g.lineTo(m1, yq + s); } g.stroke(); g.setLineDash([]); }
      if (!small) { g.textAlign = 'right'; g.fillStyle = '#cfcfcf'; [...P.ODD, ...(open ? P.SIDE : [])].forEach((q) => g.fillText(q, l1 - 4, Y(P.electron(q)) + 4)); }
    },
  });

  // counts of one new line against delay, over all counts
  const beat = (k) => { if (!rows || !dressed) return []; const c = P.electron(P.SIDE[k]), a = Math.floor((c - 0.45) / BIN), b = Math.ceil((c + 0.45) / BIN), v = rows.map((r, j) => (r ? [j / (N - 1) * SPAN, r.slice(a, b).reduce((p, q) => p + q, 0) / r.reduce((p, q) => p + q, 0)] : null)).filter(Boolean), m = v.reduce((p, q) => p + q[1], 0) / Math.max(1, v.length); return v.map(([d, y]) => [d, y / m]); };
  const fit = ui.plot({ x: 'Delay, fs', y: 'Line, over its mean', ratio: 3, minHeight: 200, xlim: [0, SPAN], ylim: [0, 2.1], series: () => { const k = +sel.value, d = beat(k), a = d.length > 12 ? P.cosine(d).size : P.CONTRAST; return [{ name: `Counts at line ${P.SIDE[k]}`, points: d, dots: true, line: false, color: ui.COLORS[0] }, { name: 'Your cosine', color: ui.COLORS[1], points: d.length ? Array.from({ length: 160 }, (_, i) => [i / 159 * SPAN, 1 + a * Math.cos(2 * P.W * (i / 159 * SPAN) - shift.value)]) : [] }]; } });

  const HALF = 1.7, ready = () => dressed && set4.every((v) => v !== null), phases = () => P.chain(set4).map((v, i) => v + (how.value === 'mixed' ? mix[i] : 0));
  const wave = ui.canvas({
    ratio: 2.1, minHeight: 330, label: 'The five waves and the bursts they add up to', caption: 'The five waves, and below them the light of their sum over 3.4 femtoseconds. Drag the two edges.',
    draw(g, w, h) {
      const T = h * 0.42, B = h - 34, X = (t) => (t / HALF + 1) / 2 * w; g.textAlign = 'center'; if (!ready()) { g.fillStyle = '#8a8a8a'; g.fillText('The waves appear when all four lines are set', w / 2, h / 2); return; }
      const p = phases(), top = P.pulse(p), at = (x) => top.at + (x / w * 2 - 1) * HALF, row = T / 5; P.ODD.forEach((q, k) => { g.strokeStyle = VIO[k]; g.lineWidth = 1.4; g.beginPath(); for (let x = 0; x <= w; x += 1) { const y = row * (4 - k + 0.5) + 4 - Math.sqrt(P.POWER[k]) * row * 0.44 * Math.cos(-q * P.W * at(x) + p[k]); x ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); });
      const Y = (v) => B - v * (B - T - 14), gr = g.createLinearGradient(0, T, 0, B); gr.addColorStop(0, '#ffffff'); gr.addColorStop(0.5, '#a9b4ff'); gr.addColorStop(1, '#3a37a8'); g.fillStyle = gr; g.beginPath(); g.moveTo(0, B); for (let x = 0; x <= w; x += 0.5) g.lineTo(x, Y(P.burst(at(x), p))); g.lineTo(w, B); g.fill();
      g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(0, Y(top.top / 2)); g.lineTo(w, Y(top.top / 2)); g.stroke(); g.setLineDash([]); g.strokeStyle = '#e76624'; g.lineWidth = 1.5; for (const e of [e1.value, e2.value]) { g.beginPath(); g.moveTo(X(e / 1000), T); g.lineTo(X(e / 1000), B + 5); g.stroke(); }
      g.fillStyle = '#a3a3a3'; for (let q = -1500; q <= 1500; q += 500) g.fillText(signed(q), X(q / 1000), h - 17); g.fillText('Attoseconds', w * 0.5, h - 3); g.fillText('Half height', w * 0.31, Y(top.top / 2) - 6);
    },
    drag(p) { const v = (p.x / p.w * 2 - 1) * HALF * 1000; if (p.type === 'down') hold = Math.abs(v - e1.value) < Math.abs(v - e2.value) ? e1 : e2; if (hold) hold.set(Math.max(-600, Math.min(600, v))); if (p.type === 'up') hold = null; },
  });

  ui.heading('Weak laser beam', 'The central spot of the laser, let through the pinhole after the harmonics.');
  ui.choice({ options: { shut: 'Blocked', open: 'Open' }, value: 'shut', onChange: (v) => { open = v === 'open'; now = count(tiltNow()); view.redraw(); } });
  const tilt = ui.slider({ label: 'Glass tilt', min: 0, max: SPAN, step: 0.02, value: 0, format: (v) => `${v.toFixed(2)}\u00b0`, tip: 'The window in the central beam. One degree delays it by one femtosecond.', onInput: () => { now = count(tilt.value); view.redraw(); } });
  const go = ui.buttons({ 'Scan the glass': () => { rows = Array(N).fill(null); dressed = open; set4.fill(null); shift.set(0, true); scan = 0; wait = 0; go['Scan the glass'].disabled = true; paint(); tell(); wave.redraw(); } }, { main: 'Scan the glass' });
  ui.heading('Beat of the new lines', 'Numbers count photons of the laser. Line 12 lies between harmonics 11 and 13, and so on.');
  const sel = ui.choice({ options: [[0, '12'], [1, '14'], [2, '16'], [3, '18']], value: '0', onChange: (k) => { shift.set(set4[k] ?? 0, true); fit.redraw(); view.redraw(); } });
  const shift = ui.slider({ label: 'Slide cosine', min: 0, max: 6.28, step: 0.02, value: 0, format: (v) => `${v.toFixed(2)} rad`, tip: 'Set it for each of the four lines.', onInput: (v) => { if (dressed && rows && scan < 0) { set4[+sel.value] = v; tell(); wave.redraw(); } fit.redraw(); } });
  const state = ui.readout('Lines set'), tell = () => { state(set4.map((v, k) => (v === null ? null : P.SIDE[k])).filter(Boolean).join(', ') || 'none yet'); b['Note the width'].disabled = !ready() || how.value === 'mixed'; };
  ui.heading('Sum of the waves');
  const how = ui.choice({ options: { own: 'As measured', mixed: 'Scrambled' }, value: 'own', onChange: () => { mix = P.ODD.map(() => TAU * rnd()); tell(); wave.redraw(); } });
  const edge = (label, value) => ui.slider({ label, min: -600, max: 600, step: 2, value, format: (v) => `${signed(v)} as`, onInput: () => width() }), e1 = edge('Left edge', -400), e2 = edge('Right edge', 400);
  const wd = ui.readout('Between the edges'), width = () => { wd(`${Math.abs(e2.value - e1.value).toFixed(0)} as`); wave.redraw(); };
  const book = ui.table(['Reading', 'Width, as']);
  const b = ui.buttons({ 'Note the width': () => { widths.push(Math.abs(e2.value - e1.value)); book.add([widths.length, widths.at(-1).toFixed(0)]); const m = widths.reduce((p, q) => p + q, 0) / widths.length, sd = Math.sqrt(widths.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, widths.length - 1)); ui.answer(m, sd ? sd / Math.sqrt(widths.length) : null); b.Clear.disabled = false; }, Clear: () => { widths = []; book.clear(); b.Clear.disabled = true; } }, { main: 'Note the width' }); b.Clear.disabled = true;
  width(); tell();

  let shown = 0;
  ui.loop((dt, t) => {
    phase = (phase + dt * 0.5) % 1000;
    if (scan >= 0) { wait += dt; if (wait > 0.1) { wait = 0; now = count(scan / (N - 1) * SPAN); rows[scan] = now; paint(); scan++; if (scan >= N) { scan = -1; go['Scan the glass'].disabled = false; } fit.redraw(); view.redraw(); } } else if (!ui.calm && t - shown > 0.05) { shown = t; view.redraw(); }
  });
}
