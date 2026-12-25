import * as P from './sagnac-1913.physics.js';

const TAU = 2 * Math.PI;

export default function (ui) {
  let held = null; // the mark in hand
  const seedBase = Date.now() % 1e6; let angle = 0, turns = 0, zero = 0, shots = [null, null], readings = [], grain = 1;
  const pitch = () => 0.5 + 0.5 * (1 - (tilt.value - 1) / 3); // mm between fringes on the plate

  const table = ui.canvas({
    ratio: 1.9, minHeight: 300, label: 'Turning table with lamp, beam splitter, mirrors and camera, seen from above',
    caption: 'The table from above. Both beams go round the same square, one each way. Faint while the table rests.',
    draw(g, w, h) {
      const R = Math.min(h * 0.46, w * 0.42), cx = w / 2, cy = h / 2; g.save(); g.translate(cx, cy); g.rotate(angle * TAU);
      g.fillStyle = '#1c1a18'; g.strokeStyle = '#6a6a6a'; g.beginPath(); g.arc(0, 0, R, 0, TAU); g.fill(); g.stroke();
      g.strokeStyle = '#2b2825'; for (let k = 0; k < 12; k++) { g.beginPath(); g.moveTo(0, 0); g.lineTo(R * Math.cos(k * TAU / 12), R * Math.sin(k * TAU / 12)); g.stroke(); }
      const a = R * 0.56, c = [[-a, a], [-a, -a], [a, -a], [a, a]], lit = lamp.on, q = 3; // beam splitter at c[0]
      const line = (p, col, s) => { g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); p.forEach(([x, y], i) => (i ? g.lineTo(x * s, y * s) : g.moveTo(x * s, y * s))); g.closePath(); g.stroke(); };
      g.globalAlpha = lit ? 1 : 0.45;
      { line(c, 'rgba(120,120,255,.95)', 1 + q / a / 2); line(c, 'rgba(170,140,255,.75)', 1 - q / a / 2); g.beginPath(); g.moveTo(-a, a); g.lineTo(-a, R * 0.86); g.moveTo(-a, a); g.lineTo(-R * 0.86, a); g.strokeStyle = 'rgba(150,140,255,.9)'; }
      { g.beginPath(); g.moveTo(-a, a); g.lineTo(-a, a + R * 0.2); g.moveTo(-a, a); g.lineTo(-a - R * 0.2, a); g.stroke(); } g.globalAlpha = 1;
      if (lit && !ui.calm) for (const [d, col] of [[1, '#b9b9ff'], [-1, '#e0ccff']]) for (let k = 0; k < 3; k++) { const s = (((phase * d + k / 3) % 1) + 1) % 1 * 4, i = Math.floor(s), f = s - i, p1 = c[i], p2 = c[(i + 1) % 4]; g.fillStyle = col; g.fillRect(p1[0] + (p2[0] - p1[0]) * f - 3, p1[1] + (p2[1] - p1[1]) * f - 3, 6, 6); }
      // the splitter lies along the diagonal through the centre, the three mirrors across it
      c.forEach(([x, y], i) => { g.save(); g.translate(x, y); g.rotate(i === 2 ? Math.PI / 4 : -Math.PI / 4); if (i) { const out = i === 3 ? 2 : -6; g.fillStyle = '#cfcfcf'; g.fillRect(-R * 0.1, out, R * 0.2, 4); } else { g.fillStyle = 'rgba(190,220,240,.6)'; g.fillRect(-R * 0.13, -2, R * 0.26, 4); } g.restore(); });
      g.fillStyle = lit ? '#ffe9b0' : '#b39a62'; g.fillRect(-a - 8, a + R * 0.2, 16, 12); g.fillStyle = '#3f4a52'; g.fillRect(-a - R * 0.2 - 14, a - 12, 14, 24); g.fillStyle = '#d9d3c0'; g.fillRect(-a - R * 0.2 - 18, a - 12, 4, 24);
      g.fillStyle = '#8a8a8a'; g.beginPath(); g.arc(0, 0, 4, 0, TAU); g.fill(); g.restore();
      g.fillStyle = '#a3a3a3'; if (!turns) for (const [t, px, py] of [['Lamp', -a, a + R * 0.2 + 6], ['Camera', -a - R * 0.2 - 9, a]]) { const co = Math.cos(angle * TAU), si = Math.sin(angle * TAU), x = px * co - py * si, y = px * si + py * co; g.textAlign = x < 0 ? 'right' : 'left'; g.fillText(t, cx + x + (x < 0 ? -18 : 18), Math.min(h - 6, Math.max(14, cy + y + 4))); }
      g.textAlign = 'right'; g.fillText('50 cm across', w - 10, h - 10);
    },
  });

  // plate: two exposures, one above the other; 4 mm wide
  const W = 4, X = (mm, w) => 14 + (mm / W + 0.5) * (w - 28), plate = ui.canvas({
    ratio: 3, minHeight: 200, label: 'Photographic plate with two exposures', caption: 'The plate under the microscope, 4 mm wide. Drag the line in either half.',
    draw(g, w, h) {
      const H = (h - 34) / 2; g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h);
      shots.forEach((s, i) => {
        const y = 4 + i * (H + 2);
        if (!s) { g.fillStyle = '#1a1a1a'; g.fillRect(14, y, w - 28, H); g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText(i ? 'Not exposed: spin the other way' : 'Not exposed: spin one way', w / 2, y + H / 2 + 4); return; }
        const r = ui.random(s.seed);
        for (let x = 14; x < w - 14; x += 2) { const mm = ((x - 14) / (w - 28) - 0.5) * W, d = mm - s.at, v = 0.5 - 0.5 * Math.exp(-((d / (2.2 * s.pitch)) ** 2)) * Math.cos(TAU * d / s.pitch); for (let q = 0; q < H; q += 4) { const k = Math.max(0, Math.min(1, v + 0.13 * (r() - 0.5))) * 225 + 12; g.fillStyle = `rgb(${k},${k * 0.97},${k * 0.9})`; g.fillRect(x, y + q, 2, Math.min(4, H - q)); } }
      });
      g.strokeStyle = '#e76624'; g.lineWidth = 1.5; [l1.value, l2.value].forEach((v, i) => { const y = 4 + i * (H + 2); g.beginPath(); g.moveTo(X(v, w), y); g.lineTo(X(v, w), y + H); g.stroke(); });
      g.fillStyle = '#a3a3a3'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.textAlign = 'center'; for (let k = -20; k <= 20; k++) { const x = X(k / 10, w); g.beginPath(); g.moveTo(x, h - 27); g.lineTo(x, h - (k % 10 ? 22 : 18)); g.stroke(); if (k % 10 === 0) g.fillText(`${k / 10} mm`, Math.min(w - 24, Math.max(24, x)), h - 5); }
    },
    drag(p) { const v = Math.max(-W / 2, Math.min(W / 2, ((p.x - 14) / (p.w - 28) - 0.5) * W)); if (p.type === 'down') held = p.y < (p.h - 34) / 2 + 5 ? l1 : l2; if (p.type !== 'up') held.set(v); },
  });
  const graph = ui.plot({ x: 'Turns per second', y: 'Offset, fringes', ratio: 3, minHeight: 190, xlim: [0, 2.6], ylim: () => [0, Math.max(0.1, ...readings.map((r) => r[1] * 1.1))], series: () => { const f = readings.length ? P.slope(readings) : null; return [{ name: 'Your readings', points: readings, dots: true, line: false }, ...(f ? [{ name: 'Line through zero', points: [[0, 0], [2.6, 2.6 * f.k]], color: ui.COLORS[1] }] : [])]; } });

  const lamp = { on: false }; let phase = 0, flash = false;
  ui.heading('Table');
  const speed = ui.slider({ label: 'Speed', min: 0, max: 2.4, step: 0.05, value: 2, format: (v) => `${v.toFixed(2)} turns/s` });
  const tilt = ui.slider({ label: 'Splitter tilt', min: 1, max: 4, step: 0.1, value: 2, format: (v) => ['', 'small', 'medium', 'large', 'large'][Math.floor(v)], tip: 'More tilt gives narrower fringes. A shift is a fixed share of the spacing, so wide fringes are easier to measure.', onInput: () => { if (shots.some(Boolean)) { shots = [null, null]; plate.redraw(); } } });
  const b = ui.buttons({ 'Spin clockwise, expose': () => expose(0), 'Spin the other way, expose': () => expose(1) });
  let want = 0, job = null;
  function expose(i) { if (job) return; zero = shots[1 - i] ? zero : 0.25 * (ui.random(seedBase + grain)() - 0.5); job = { i, wait: 1.8 }; want = (i ? -1 : 1) * speed.value; for (const k in b) b[k].disabled = true; }
  const now = ui.readout('Turning');
  ui.heading('Plate', 'The central fringe is the darkest one with the clearest neighbours on both sides.');
  const l1 = ui.slider({ label: 'Upper line', min: -2, max: 2, step: 0.002, value: -1, format: (v) => `${v.toFixed(3)} mm`, onInput: () => read() });
  const l2 = ui.slider({ label: 'Lower line', min: -2, max: 2, step: 0.002, value: 1, format: (v) => `${v.toFixed(3)} mm`, onInput: () => read() });
  const off = ui.readout('Offset'), book = ui.table(['Turns/s', 'Spacing, mm', 'Offset, fringes']);
  const c = ui.buttons({
    'Note the offset': () => { const n = Math.abs(shots[0].turns - shots[1].turns) / 2, v = Math.abs(l1.value - l2.value) / shots[0].pitch; readings.push([n, v]); book.add([n.toFixed(2), shots[0].pitch.toFixed(2), v.toFixed(3)]); shots = [null, null]; c.Clear.disabled = false; read(); done(); },
    Clear: () => { readings = []; book.clear(); c.Clear.disabled = true; done(); },
  }, { main: 'Note the offset' }); c.Clear.disabled = true;
  const res = ui.readout('Slope', 'Fringes per turn per second, by a straight line through zero.');
  function read() { const ok = shots[0] && shots[1]; off(ok ? `${(Math.abs(l1.value - l2.value) / shots[0].pitch).toFixed(3)} fringes` : '-'); c['Note the offset'].disabled = !ok; plate.redraw(); }
  function done() { const f = readings.length ? P.slope(readings) : null; res(f ? `${f.k.toFixed(4)}${f.err ? ` \u00b1 ${f.err.toFixed(4)}` : ''}` : '-'); if (f && readings.length > 1) ui.answer(f.k, f.err); graph.redraw(); }

  let shown = 0;
  ui.loop((dt, t) => {
    turns += (want - turns) * Math.min(1, dt * 4); if (Math.abs(turns) < 0.004 && !want) turns = 0;
    angle = (angle + (ui.calm ? 0 : turns * dt)) % 1; phase = (phase + dt * 0.35) % 1;
    if (job) { job.wait -= dt; lamp.on = job.wait < 0.6; if (job.wait <= 0) { const r = ui.random(seedBase + 7 * ++grain), n = turns * (1 + 0.01 * r.normal()), p = pitch(); shots[job.i] = { turns: n, pitch: p, seed: grain * 31, at: zero + P.shift(n) * p + 0.0015 * r.normal() }; job = null; want = 0; lamp.on = false; for (const k in b) b[k].disabled = false; read(); } }
    if (t - shown > 0.15) { shown = t; now(turns ? `${Math.abs(turns).toFixed(2)} turns/s` : 'at rest'); }
    const live = turns !== 0 || lamp.on; if (live || flash !== live) { flash = live; table.redraw(); }
  });
  read();
}
