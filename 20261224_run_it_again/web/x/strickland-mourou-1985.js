import * as P from './strickland-mourou-1985.physics.js';

const span = (ps) => (ps >= 100 ? `${ps.toFixed(0)} ps` : `${ps.toFixed(1)} ps`), power = (mw) => (mw >= 1000 ? `${(mw / 1000).toFixed(1)} GW` : mw >= 1 ? `${mw.toFixed(mw < 10 ? 1 : 0)} MW` : mw >= 1e-3 ? `${+(mw * 1000).toPrecision(2)} kW` : `${(mw * 1e6).toPrecision(2)} W`);
const RED = [255, 80, 60], BLUE = [90, 130, 255], mix = (t) => `rgb(${RED.map((v, i) => Math.round(v + (BLUE[i] - v) * t))})`;

export default function (ui) {
  let held = null; // the mark in hand
  const r = ui.random(Date.now() % 1e6), off = 6 * (r() - 0.5); let first = 'amplify', broken = false, run = null, trace = null, runs = [], shown = false, felt = null; // shown: a shot has been taken at this setting
  const gap = () => dist.value + off, SEED = 1e-6; // mJ before amplification
  // width and energy after each stage
  function stages() {
    const s = [{ n: 'Laser', w: 150, e: SEED, chirp: 0 }, { n: 'Fibre', w: P.STRETCHED, e: SEED, chirp: 1 }], q = P.squeezed(gap()), c = Math.min(1, q / 40) * Math.sign(P.CHIRP - P.delay(gap())); // red in front, or behind when squeezed too far
   
    if (first === 'amplify') s.push({ n: 'Amplifier', w: P.STRETCHED, e: energy.value, chirp: 1 }, { n: 'Gratings', w: q, e: energy.value, chirp: c }); else s.push({ n: 'Gratings', w: q, e: SEED, chirp: c }, { n: 'Amplifier', w: q, e: energy.value, chirp: c });
    return s;
  }

  // The bench is drawn once into a store and copied while the pulse runs.
  const store = document.createElement('canvas'), shares = { Laser: 1, Fibre: 1, Amplifier: 1, Gratings: 1.75, Camera: 0.85 };
  let drawn = '', path = [], ends = [], lamps = [];
  const bench = ui.canvas({
    ratio: 2.75, minHeight: 390, label: 'Laser, fibre, amplifier, grating pair and streak camera, with the pulse after each',
    caption: 'Below each part: the pulse behind it, its front on the right. Width and height follow the logarithm of duration and power. False colours: red for the longer waves. The angles at the gratings are opened up for clarity. The prism sends the light back a little lower, onto the small mirror.',
    draw(g, w, h) {
      const k = g.getTransform().a, key = [w, h, k, first, broken, shown, dist.value, energy.value].join();
      if (key !== drawn) { drawn = key; store.width = Math.round(w * k); store.height = Math.round(h * k); const q = store.getContext('2d'); q.scale(k, k); q.font = g.font; still(q, w, h); }
      g.drawImage(store, 0, 0, w, h);
      if (!run) return;
      const all = ends[ends.length - 1], at = run.t * all; let i = 1; while (i < ends.length - 1 && ends[i] < at) i++;
      const f = Math.min(1, (at - ends[i - 1]) / (ends[i] - ends[i - 1] || 1)), [x1, y1] = path[i - 1], [x2, y2] = path[i];
      g.fillStyle = 'rgba(5,5,5,.72)'; for (const l of lamps) if (at < l.at) g.fillRect(l.x, l.y, l.w, l.h);
      g.fillStyle = '#ffffff'; g.fillRect(x1 + (x2 - x1) * f - 4, y1 + (y2 - y1) * f - 4, 8, 8);
    },
  });
  function still(g, w, h) {
    const s = stages(), small = w < 560, rows = small ? [s.slice(0, 2), s.slice(2)] : [[...s, { n: 'Camera' }]], R = small ? h / 2 : h;
    path = [[0, 0]]; lamps = []; g.textAlign = 'center';
    const beam = 'rgba(255,110,80,.8)', line = (pts, c = beam, wd = 1.8) => { g.strokeStyle = c; g.lineWidth = wd; g.beginPath(); pts.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...p)); g.stroke(); };
    const go = (...pts) => { line([path[path.length - 1], ...pts]); path.push(...pts); }, mirror = (x, y, up) => line([[x - 7, y - 7 * up], [x + 7, y + 7 * up]], '#d8d8d8', 3); // up 1: from top left to bottom right
    const box = (x, y, a, b) => { g.fillStyle = '#26282b'; g.strokeStyle = '#8f979c'; g.lineWidth = 1; g.fillRect(x - a, y - b, 2 * a, 2 * b); g.strokeRect(x - a, y - b, 2 * a, 2 * b); };
    rows.forEach((row, j) => {
      const top = j * R, base = top + R - 42, total = row.reduce((a, q) => a + shares[q.n], 0), pad = small ? 16 : 0, unit = (w - 2 * pad) / total, S = Math.min(unit * 0.32, 46); let X = pad, y = top + (small ? 70 : R * 0.33);
      if (j) { const p = path[path.length - 1], m = top - 1; go([w - 9, p[1]], [w - 9, m], [9, m], [9, y]); mirror(w - 9, p[1], 1); mirror(w - 9, m, -1); mirror(9, m, -1); mirror(9, y, 1); }
      for (const q of row) {
        const U = unit * shares[q.n], x = X + U / 2, name = q.n; let label = x;
        if (name === 'Laser') { path = [[x + S, y]]; box(x, y, S, S * 0.42); }
        if (name === 'Fibre') { go([x - S, y]); path.push([x + S, y]); g.lineWidth = 1.1; for (let k = 0; k < 7; k++) { g.strokeStyle = `rgba(255,150,110,${0.9 - k * 0.1})`; g.beginPath(); g.arc(x, y, S * (1 - k * 0.07), 0, 7); g.stroke(); } g.fillStyle = '#a3a3a3'; g.fillText('1.4 km', x, y + 4); }
        if (name === 'Amplifier') {
          box(x, y, S * 1.1, S * 0.65); go([x + S * 1.1, y]); g.fillStyle = broken ? '#4a4450' : 'rgba(150,95,200,.85)'; g.fillRect(x - S * 0.72, y - S * 0.17, S * 1.44, S * 0.34); for (const k of [-1, 1]) line([[x + k * S * 0.93, y - S * 0.34], [x + k * S * 0.93, y + S * 0.34]], '#d8d8d8', 2);
          if (broken) { g.strokeStyle = '#ffffff'; g.lineWidth = 1.2; g.beginPath(); for (let k = 0; k < 7; k++) { const a = k * 0.9 + 0.3; g.moveTo(x, y); g.lineTo(x + Math.cos(a) * S * 0.34, y + Math.sin(a) * S * 0.17); g.lineTo(x + Math.cos(a + 0.3) * S * 0.62, y + Math.sin(a + 0.3) * S * 0.17); } g.stroke(); }
        }
        if (name === 'Gratings') {
          // Each grating sends light back to the side it came from, red further round: incidence 30, leaving 47 (blue) to 53 (red) degrees from the upright on the grating.
          const rad = Math.PI / 180, L = U * 0.342 * dist.value / 300, G1 = [X + U * 0.72, y], end = X + U * 0.93, low = y + U * 0.17, xm = X + U * 0.1;
          const hit = (deg) => { const r = L / Math.cos(deg * rad), a = (210 - deg) * rad; return [G1[0] + r * Math.cos(a), G1[1] - r * Math.sin(a)]; }, mid = hit(50);
          go([xm, y], G1); for (let k = 0; k <= 6; k++) { const c = hit(53 - k); line([G1, c, [end, c[1]]], mix(k / 6), 1.2); }
          path.push(mid, [end, mid[1]], mid, G1, [xm, y]); go([xm, low], [X + U, low]); mirror(xm, y, -1); mirror(xm, low, 1);
          for (const [c, side] of [[G1, -1], [mid, 1]]) { const t = [Math.cos(120 * rad), -Math.sin(120 * rad)], n = [-Math.cos(210 * rad) * -side, Math.sin(210 * rad) * -side], z = U * 0.085; line([[c[0] - t[0] * z, c[1] - t[1] * z], [c[0] + t[0] * z, c[1] + t[1] * z]], '#e0e0e0', 2.5); for (let k = -5; k <= 5; k++) { const a = [c[0] + t[0] * z * k / 5, c[1] + t[1] * z * k / 5]; line([a, [a[0] + n[0] * 5, a[1] + n[1] * 5]], '#8f979c', 1); } }
          g.fillStyle = 'rgba(150,190,215,.4)'; g.strokeStyle = '#a9c4d4'; g.lineWidth = 1; g.fillRect(end, y - U * 0.25, U * 0.045, U * 0.18); g.strokeRect(end, y - U * 0.25, U * 0.045, U * 0.18); g.fillStyle = '#8a8a8a'; if (!small) { g.textAlign = 'right'; g.fillText('Prism', X + U * 0.995, y - U * 0.25 - 6); g.textAlign = 'center'; }
          y = low; label = X + U * 0.42;
        }
        if (name === 'Camera') { go([x - S * 0.9, y]); box(x, y, S * 0.9, S * 0.5); g.fillStyle = '#3a5a3e'; g.fillRect(x + S * 0.3, y - S * 0.35, S * 0.45, S * 0.7); }
        g.fillStyle = '#a3a3a3'; g.fillText(name, label, top + 20);
        if (name !== 'Camera') { pulse(g, q, X + U / 2, base, Math.min(U, 190), R * (small ? 0.22 : 0.29), broken && (name === 'Amplifier' || (name === 'Gratings' && first === 'amplify')), name === 'Gratings' || (name === 'Amplifier' && first === 'compress')); lamps.push({ x: X + 1, y: base - R * (small ? 0.24 : 0.31), w: U - 2, h: R * (small ? 0.24 : 0.31) + 38, n: path.length - 1 }); }
        X += U;
      }
      if (small && j) { go([w, y]); g.fillStyle = '#a3a3a3'; g.textAlign = 'right'; g.fillText('to the camera', w - 5, y + 17); g.textAlign = 'center'; }
    });
    ends = [0]; for (let i = 1; i < path.length; i++) ends.push(ends[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
    for (const l of lamps) l.at = ends[l.n];
  }
  function pulse(g, q, x, base, u, top, dead, late) { // late: behind the gratings, where only the camera tells the width
    g.strokeStyle = '#3a3a3a'; g.lineWidth = 1; g.beginPath(); g.moveTo(x - u * 0.44, base); g.lineTo(x + u * 0.44, base); g.stroke(); g.textAlign = 'center'; if (dead) { g.fillStyle = '#7a7a7a'; g.fillText('no pulse', x, base - 8); return; }
    if (late && !shown) { g.fillStyle = '#7a7a7a'; g.fillText('no shot yet', x, base - 8); return; }
    const mw = P.peak(q.e, q.w), half = u * (0.05 + 0.27 * Math.max(0, Math.log10(q.w)) / 2.6), H = top * Math.max(0.05, Math.min(1, (Math.log10(mw) + 5.4) / 8.8)), W = half * 1.6;
    const fill = g.createLinearGradient(x - half, 0, x + half, 0), c = Math.abs(q.chirp) < 0.05 ? 0 : q.chirp; for (let k = 0; k <= 4; k++) fill.addColorStop(k / 4, c ? mix(0.5 - 0.5 * c * (k / 2 - 1)) : '#e6dcee');
    g.fillStyle = fill; g.beginPath(); g.moveTo(x - W, base); for (let k = -20; k <= 20; k++) g.lineTo(x + W * k / 20, base - H * Math.exp(-2.7726 * (W * k / 20 / half) ** 2 / 1.6)); g.lineTo(x + W, base); g.fill();
    if (late) { g.fillStyle = '#a3a3a3'; g.fillText(broken ? '' : 'width: see camera', x, base + 16); return; }
    g.fillStyle = '#d0d0d0'; g.fillText(span(q.w), x, base + 16); g.fillStyle = '#a3a3a3'; g.fillText(power(mw), x, base + 32);
  }

  const cam = ui.canvas({
    ratio: 3.4, minHeight: 210, label: 'Streak camera trace', caption: 'The streak camera. Set the marks where the trace is half as high as its top. Nothing can look shorter than 2 ps here.',
    draw(g, w, h) {
      const H = h - 28; if (!trace) { g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText(broken ? 'The amplifier glass is broken' : 'No shot yet', w / 2, H / 2); return; }
      const X = (t) => (t / trace.span + 0.5) * w; g.strokeStyle = '#262626'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, H * 0.54); g.lineTo(w, H * 0.54); g.stroke();
      g.strokeStyle = '#9fe0a8'; g.lineWidth = 1.5; g.beginPath(); trace.y.forEach((v, i) => { const x = i / (trace.y.length - 1) * w, y = H * 0.97 - v * H * 0.86; i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke();
      g.strokeStyle = '#e76624'; g.lineWidth = 1.3; for (const s of [m1, m2]) { const x = (s.value + 0.5) * w; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
      g.fillStyle = '#a3a3a3'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; const st = trace.span / 5; for (let k = -2; k <= 2; k++) { g.beginPath(); g.moveTo(X(k * st), H); g.lineTo(X(k * st), H + 5); g.stroke(); g.textAlign = 'center'; g.fillText(k ? `${+(k * st).toFixed(1)}` : '0 ps', X(k * st), h - 6); }
    },
    drag(p) { const v = Math.max(-0.5, Math.min(0.5, p.x / p.w - 0.5)); if (p.type === 'down') held = Math.abs(v - m1.value) < Math.abs(v - m2.value) ? m1 : m2; if (p.type !== 'up') held.set(v); },
  });

  ui.heading('Order');
  ui.choice({ options: [['compress', 'Squeeze, then amplify'], ['amplify', 'Amplify, then squeeze']], value: 'amplify', onChange: (v) => { first = v; clear(); } });
  const energy = ui.slider({ label: 'Energy', min: 0.001, max: 2.5, value: 0.01, log: true, format: (v) => (v < 0.1 ? `${(v * 1000).toPrecision(2)} \u00b5J` : `${v.toPrecision(2)} mJ`), tip: 'Energy of one pulse behind the amplifier.', onInput: () => clear() });
  const dist = ui.slider({ label: 'Grating distance', min: 200, max: 300, step: 0.2, value: 238, format: (v) => `${(v / 10).toFixed(2)} cm`, tip: 'Red light, ahead after the fibre, is bent more and takes a longer way between the gratings. At the right distance blue has just caught up.', onInput: () => clear() });
  const b = ui.buttons({ 'Fire': () => { run = { t: 0, from: null }; trace = null; b.Fire.disabled = true; b['New glass'].disabled = true; read(); }, 'New glass': () => { broken = false; clear(); } }, { main: 'Fire' });
  const glass = ui.readout('Peak power in the glass', 'The glass breaks above 50 MW in this model.');
  ui.heading('Camera');
  const m1 = ui.slider({ label: 'Left mark', min: -0.5, max: 0.5, step: 0.001, value: -0.4, format: (v) => (trace ? `${(v * trace.span).toFixed(1)} ps` : '-'), onInput: () => read() });
  const m2 = ui.slider({ label: 'Right mark', min: -0.5, max: 0.5, step: 0.001, value: 0.4, format: (v) => (trace ? `${(v * trace.span).toFixed(1)} ps` : '-'), onInput: () => read() });
  const wOut = ui.readout('Width'), pOut = ui.readout('Peak power', 'Energy divided by width.');
  const book = ui.table(['Energy, mJ', 'Gratings, cm', 'Width, ps', 'Power, GW']);
  const act = ui.buttons({ 'Note this shot': () => { const v = value(); runs.push(v.gw); book.add([trace.mj.toPrecision(2), (dist.value / 10).toFixed(2), v.ps.toFixed(1), v.gw.toPrecision(2)]); trace.noted = true; read(); done(); }, Clear: () => { runs = []; book.clear(); done(); } }, { main: 'Note this shot' });
  const best = ui.readout('Highest power');
  function value() { const ps = Math.abs(m2.value - m1.value) * trace.span; return { ps, gw: ps > 0 ? P.peak(trace.mj, ps) / 1000 : NaN }; }
  function read() { m1.set(m1.value, true); m2.set(m2.value, true); const v = trace && value(), ok = v && Number.isFinite(v.gw); wOut(ok ? `${v.ps.toFixed(1)} ps` : '-'); pOut(ok ? power(v.gw * 1000) : '-'); act['Note this shot'].disabled = !ok || trace.noted; cam.redraw(); }
  function done() { act.Clear.disabled = !runs.length; const v = Math.max(...runs); best(runs.length ? power(v * 1000) : '-'); if (runs.length && v > 0.1) ui.answer(v); }
  function clear() { if (run) return; trace = null; if (!broken) { shown = false; felt = null; } b.Fire.disabled = broken; b['New glass'].disabled = !broken; glass(broken ? `${power(felt)}, broken` : first === 'amplify' ? power(P.peak(energy.value, P.STRETCHED)) : 'unknown before the shot'); read(); bench.redraw(); }
  function land() {
    felt = P.peak(energy.value, P.inside(first, gap())); shown = true; if (felt > P.BREAK) { broken = true; return; }
    const w = P.squeezed(gap()), s = P.seen(w), span2 = [10, 20, 50, 100, 200, 500, 1000].find((v) => v > 2.6 * s) ?? 1000, at = 0.12 * span2 * (r() - 0.5);
    trace = { span: span2, mj: energy.value * (1 + 0.03 * r.normal()), y: Array.from({ length: 260 }, (_, i) => { const t = (i / 259 - 0.5) * span2 - at; return 0.96 * Math.exp(-2.7726 * (t / s) ** 2) + 0.04 * Math.exp(-2.7726 * (t / s / 2.6) ** 2) + 0.012 * r.normal(); }) };
  }
  // timed by the clock, so that a slow computer shows fewer frames and not a longer shot
  ui.loop((dt, t) => {
    if (!run) return; run.from ??= t; run.t = Math.min(1, (t - run.from) / 2);
    const stop = P.peak(energy.value, P.inside(first, gap())) > P.BREAK, glassAt = lamps[first === 'amplify' ? 2 : 3].at / ends[ends.length - 1];
    if (stop && run.t >= glassAt) { land(); run = null; clear(); return; }
    if (run.t >= 1) { land(); run = null; b.Fire.disabled = false; glass(power(felt)); read(); }
    bench.redraw();
  });
  clear(); done();
}
