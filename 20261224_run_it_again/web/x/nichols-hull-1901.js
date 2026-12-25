import * as P from './nichols-hull-1901.physics.js';

const TAU = 2 * Math.PI, FAST = 3, LONG = 66, HEAT = 40, RANGE = 75; // clock rate; seconds drawn for balance and disc; mm of scale each side

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  let vane = 1, face = 1, gas = 0.05, open = 40, s = [0, 0], g = 0, clock = null, trace = [], used = { open: 6 }, flick = 0, mode = 'balance', temp = [], heat = null, rest = 0, turn = 20, slope = 0.06, watt = null, held = 1, lit = false;
  const notes = [];

  // scene in cm: x along the arm, y up, z towards the lamp; seen from the side and a little from above
  const YAW = 0.62, TIP = 0.2, cy = Math.cos(YAW), sy = Math.sin(YAW), ct = Math.cos(TIP), st = Math.sin(TIP);
  function scene(c, w, h) {
    const k = Math.min(w / 14.5, h / 8.8), ox = w * 0.57, oy = h * 0.5;
    const V = (x, y, z) => { const a = x * cy - z * sy, b = x * sy + z * cy; return [ox + a * k, oy - (y * ct - b * st) * k, b]; };
    const path = (p, fill, line, lw = 1) => { c.beginPath(); p.forEach((q, i) => (i ? c.lineTo(q[0], q[1]) : c.moveTo(q[0], q[1]))); c.closePath(); if (fill) { c.fillStyle = fill; c.fill(); } if (line) { c.strokeStyle = line; c.lineWidth = lw; c.stroke(); } };
    const ring = (x, y, z, r, a0 = 0, flat = false) => Array.from({ length: 40 }, (_, i) => { const a = (i / 40) * TAU, u = r * Math.cos(a), v = r * Math.sin(a); return flat ? V(x + u, y, z + v) : V(x + u * Math.cos(a0), y + v, z - u * Math.sin(a0)); });
    const hull = (a, b) => { const p = [...a, ...b].map((q) => [q[0], q[1]]).sort((m, n) => m[0] - n[0] || m[1] - n[1]), half = (v) => { const o = []; for (const q of v) { while (o.length > 1 && (o.at(-1)[0] - o.at(-2)[0]) * (q[1] - o.at(-2)[1]) - (o.at(-1)[1] - o.at(-2)[1]) * (q[0] - o.at(-2)[0]) <= 0) o.pop(); o.push(q); } o.pop(); return o; }; return [...half(p), ...half(p.slice().reverse())]; };
    const seg = (a, b, col, lw) => { c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); };
    const phi = (s[0] / 2100) * 13, disc = mode === 'disc', on = lit && !disc, lx = vane * 0.95, L = 6; // turn drawn 13 times too large
    path(ring(0, -3.1, 0, 3.5, 0, true), '#17130d', '#5a4a30'); path(ring(0, -3.1, 0, 3.05, 0, true), '#0c0b09', '#6a6a6a');
    c.globalAlpha = disc ? 0.35 : 1;
    const top = V(0, 3.3, 0), hub = V(0, 0.95, 0), low = V(0, -1.6, 0); seg(top, hub, '#cfd8da', 0.9); seg(hub, low, '#a9b0b3', 2);
    path(hull(ring(0, -1.6, 0, 0.3, 0, true), ring(0, -2.1, 0, 0.3, 0, true)), '#8f743a', '#b08d4a'); path(ring(0, -1.6, 0, 0.3, 0, true), '#c4a35c', '#d3b877');
    const at = (x) => [x * Math.cos(phi), 0, -x * Math.sin(phi)];
    for (const v of [-1, 1].sort((a, b) => V(...at(a * 0.95))[2] - V(...at(b * 0.95))[2])) {
      const q = at(v * 0.95), m = V(...q); seg(V(0, 0, 0), m, '#a9b0b3', 1.5);
      const gr = c.createLinearGradient(m[0] - 0.6 * k, m[1] - 0.6 * k, m[0] + 0.6 * k, m[1] + 0.6 * k); for (const [f, col] of face > 0 ? [[0, '#f2f4f5'], [0.45, '#8f979b'], [1, '#c8cdd0']] : [[0, '#a9cfc4'], [0.5, '#4d6d66'], [1, '#86aca1']]) gr.addColorStop(f, col);
      path(ring(...q, 0.64, phi), gr, '#dfe5e7');
      if (v === vane && on) { const spot = ring(q[0], 0, q[2] + 0.02, 0.5625, phi); path(spot, 'rgba(255,240,200,.65)'); path(hull(ring(lx, 0, L, 0.42), spot), 'rgba(255,236,190,.16)'); path(hull(spot, ring(q[0] + Math.sin(2 * phi) * 5, 0, q[2] + 5, 0.62)), 'rgba(255,236,190,.05)'); }
    }
    c.globalAlpha = 1;
    // jar
    const bw = 3.05 * k, bb = V(0, -3.1, 0), th = V(0, 3.9, 0)[1]; c.strokeStyle = 'rgba(200,220,225,.5)'; c.lineWidth = 1.2; c.fillStyle = 'rgba(170,200,210,.035)'; c.beginPath(); c.moveTo(bb[0] - bw, bb[1]); c.lineTo(bb[0] - bw, th + 1.4 * k); c.bezierCurveTo(bb[0] - bw, th - 0.3 * k, bb[0] + bw, th - 0.3 * k, bb[0] + bw, th + 1.4 * k); c.lineTo(bb[0] + bw, bb[1]); c.fill(); c.stroke(); seg([bb[0] - 0.86 * bw, bb[1] - 0.6 * k], [bb[0] - 0.86 * bw, th + 1.9 * k], 'rgba(230,240,245,.22)', 4);
    if (disc) { const q = [lx, 0, 4.2], f = Math.min(1, (temp.at(-1)?.[1] ?? 0) / 6), front = ring(...q, 0.665); if (lit) path(hull(ring(lx, 0, L, 0.42), ring(...q, 0.5)), 'rgba(255,236,190,.22)'); path(hull(front, ring(lx, 0, 3.84, 0.665)), '#3a3a3d', '#8a8a8a'); path(front, `rgb(${26 + 60 * f | 0},${24 + 14 * f | 0},24)`, '#8a8a8a'); if (lit) path(ring(...q, 0.5), 'rgba(255,226,170,.28)'); const m = V(lx, -0.6, 4); seg(m, [m[0], m[1] + 1.5 * k], '#b87333', 1.5); c.fillStyle = '#a3a3a3'; c.textAlign = 'left'; c.fillText('Silver disc', m[0] + 7, m[1] + 0.9 * k); }
    // lamp, nearest to us
    const back = ring(lx, 0, L + 2, 0.75), front = ring(lx, 0, L, 0.75); path(hull(back, front), '#242426', '#6a6a6a'); path(back, '#1d1d1f', '#6a6a6a');
    const lp = V(lx, 0.95, L + 1); c.fillStyle = '#a3a3a3'; c.textAlign = 'center'; c.fillText(w < 560 ? 'Arc lamp' : 'Arc lamp, shutter', Math.max(58, Math.min(w - 60, lp[0] - (w < 560 ? 22 : 58))), lp[1] - 8); c.textAlign = 'left'; c.fillText('Quartz fibre', top[0] + 8, top[1] + 0.9 * k);
  }
  function scale(c, x, y, w, h) {
    const X = (mm) => x + w / 2 + (mm / RANGE) * (w / 2 - 6); c.fillStyle = '#d9d2bf'; c.fillRect(x, y, w, h); const px = X(Math.max(-RANGE, Math.min(RANGE, s[0]))), gl = c.createLinearGradient(px - 16, 0, px + 16, 0); for (const [f, col] of [[0, 'rgba(255,200,90,0)'], [0.35, 'rgba(255,190,70,.75)'], [0.5, '#fffbe8'], [0.65, 'rgba(255,190,70,.75)'], [1, 'rgba(255,200,90,0)']]) gl.addColorStop(f, col); c.fillStyle = gl; c.fillRect(px - 16, y, 32, h);
    c.fillStyle = '#7a2a10'; c.fillRect(px - 0.5, y, 1, h); c.strokeStyle = c.fillStyle = '#2a2417'; c.lineWidth = 1; c.textAlign = 'center'; c.beginPath(); const one = w > 500 ? 1 : 5; for (let m = -RANGE + 5; m < RANGE; m += one) { const q = Math.round(X(m)) + 0.5; c.moveTo(q, y); c.lineTo(q, y + (m % 10 ? (m % 5 ? 5 : 8) : 12)); if (m % 20 === 0) c.fillText(String(m), q, y + h - 6); } c.stroke();
  }
  const view = ui.canvas({
    ratio: 1.75, minHeight: 420, label: 'Torsion balance with two small mirrors under a bell jar, an arc lamp, and the scale with its spot of light',
    caption: 'The turn of the balance is drawn 13 times too large. Below: the scale 105 cm away, in mm, with the spot of light from the balance.',
    draw(c, w, h) { c.fillStyle = '#070707'; c.fillRect(0, 0, w, h); scene(c, w, h - 48); scale(c, 8, h - 42, w - 16, 36); },
  });
  const chart = ui.canvas({
    ratio: 3, minHeight: 230, label: 'Reading against time',
    draw(c, w, h) {
      const dish = mode === 'disc', L = 56, R = 10, T = 12, B = 38, tm = dish ? HEAT : LONG, lo = dish ? 0 : -RANGE, hi = dish ? 6 : RANGE, X = (t) => L + (t / tm) * (w - L - R), Y = (v) => h - B - ((v - lo) / (hi - lo)) * (h - T - B);
      const row = (x0, y0, x1, y1) => { c.strokeStyle = '#2e2e2e'; c.lineWidth = 1; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke(); }; c.fillStyle = '#a3a3a3'; c.textAlign = 'right';
      for (let v = lo; v <= hi; v += dish ? 1 : 25) { row(L, Y(v), w - R, Y(v)); c.fillText(String(v), L - 7, Y(v) + 4); } c.textAlign = 'center'; for (let t = 0; t <= tm; t += dish ? 5 : 6) { row(X(t), T, X(t), h - B); if (w > 500 || t % (dish ? 10 : 12) === 0) c.fillText(String(t), X(t), h - B + 16); }
      c.fillText('Seconds', (L + w) / 2, h - 5); c.save(); c.translate(12, (T + h - B) / 2); c.rotate(-Math.PI / 2); c.fillText(dish ? 'Warmer by, \u00b0C' : 'Scale, mm', 0, 0); c.restore();
      if (!dish && clock !== null) { c.fillStyle = 'rgba(255,226,160,.12)'; c.fillRect(X(0), T, X(Math.min(used.open, clock, tm)) - X(0), h - T - B); }
      c.save(); c.beginPath(); c.rect(L, T, w - L - R, h - T - B); c.clip(); c.strokeStyle = ui.COLORS[0]; c.lineWidth = 2; c.beginPath(); (dish ? temp : trace).forEach(([t, v], i) => (i ? c.lineTo(X(t), Y(v)) : c.moveTo(X(t), Y(v)))); c.stroke(); c.restore();
      const dash = (x0, y0, x1, y1, col) => { c.strokeStyle = col; c.lineWidth = 1.2; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke(); c.setLineDash([]); };
      if (dish) { const e = Math.min(tm, hi / slope); dash(X(0), Y(0), X(e), Y(slope * e), '#fff'); } else [[rest, 'rest'], [turn, 'turning point']].forEach(([v, n], i) => { dash(L, Y(v), w - R, Y(v), i === held ? '#fff' : '#a3a3a3'); c.fillStyle = '#cfcfcf'; c.textAlign = 'right'; c.fillText(n, w - R - 4, Y(v) - 5); });
    },
    grab: (p) => mode !== 'disc' && [rest, turn].some((v) => Math.abs(p.h - 38 - (p.h - 50) * (v + RANGE) / (2 * RANGE) - p.y) < 22),
    drag(p) {
      if (p.type === 'up') return; const f = (p.h - 38 - p.y) / (p.h - 50);
      if (mode === 'disc') { const t = ((p.x - 56) / (p.w - 66)) * HEAT; if (t > 1) line.set(Math.max(0.02, Math.min(0.3, (f * 6) / t))); return; }
      const v = f * 2 * RANGE - RANGE; if (p.type === 'down') held = Math.abs(v - rest) < Math.abs(v - turn) ? 0 : 1; marks[held].set(v);
    },
  });

  ui.heading('Balance');
  ui.choice({ options: { R: 'Right mirror', L: 'Left mirror' }, value: 'R', onChange: (v) => { vane = v === 'R' ? 1 : -1; still(); } });
  ui.choice({ options: { S: 'Silver to the lamp', G: 'Glass to the lamp' }, value: 'S', onChange: (v) => { face = v === 'S' ? 1 : -1; still(); } });
  ui.slider({ label: 'Gas in the jar', min: 0.02, max: 100, log: true, value: gas, tip: 'In mm of mercury. Gas warmed by the mirror pushes too, slowly, and changes sign with the pressure and with the face.', format: (v) => `${v < 1 ? v.toFixed(2) : v.toFixed(v < 10 ? 1 : 0)} mm Hg`, onInput: (v) => { gas = v; still(); } });
  ui.slider({ label: 'Light on for', min: 2, max: 60, step: 1, value: open, format: (v) => `${v.toFixed(0)} s`, tip: 'A quarter of a swing is 6 s. The clock runs 3 times too fast.', onInput: (v) => { open = v; } });
  ui.buttons({ 'Open the shutter': () => { mode = 'balance'; heat = null; s = [0.8 * (rnd() - 0.5), 0]; g = 0; clock = 0; trace = []; used = { open, vane, face }; refresh(); }, 'Bring to rest': () => still() }, { main: 'Open the shutter' });
  ui.heading('Throw', 'Set one line on the place of rest and the other on the first turning point. Drag them in the chart or use the sliders.');
  const marks = ['Rest', 'Turning point'].map((n, i) => ui.slider({ label: n, min: -RANGE, max: RANGE, step: 0.2, value: i ? turn : rest, format: (v) => `${v.toFixed(1)} mm`, onInput: (v) => { if (i) turn = v; else rest = v; held = i; chart.redraw(); } }));
  const c1 = ui.buttons({ 'Note the throw': () => { const d = Math.abs(turn - rest), F = P.forceFrom(d, used.open); notes.push(F); book.add([used.vane > 0 ? 'right' : 'left', used.face > 0 ? 'silver' : 'glass', d.toFixed(1), (F * 1e5).toFixed(2)]); done(); }, Clear: () => { notes.length = 0; book.clear(); done(); } }, { main: 'Note the throw' });
  const book = ui.table(['Mirror', 'Face', 'Throw, mm', 'Force']);
  const force = ui.readout('Force, mean', 'In hundred-thousandths of a dyne, also in the table. From the throw, the stiffness of the fibre and the arm of the balance. How far a short push throws the balance is worked out for the time the light was on.');
  ui.heading('Power of the beam', 'A blackened silver disc of 4.80 g takes the place of the mirror. A thermocouple shows how much it warms. Lay the line along the start of the curve.');
  const c2 = ui.buttons({ 'Put the disc in the beam': () => { mode = 'disc'; clock = null; s = [0, 0]; heat = 0; temp = [[0, 0]]; refresh(); }, 'Note the slope': () => { watt = P.powerFrom(slope); done(); } });
  const line = ui.slider({ label: 'Line', min: 0.02, max: 0.3, step: 0.001, value: slope, format: (v) => `${v.toFixed(3)} \u00b0C/s`, onInput: (v) => { slope = v; chart.redraw(); } });
  const pow = ui.readout('Power'), want = ui.readout('Force to expect', '(1 + reflected share) x power / speed of light. The mirrors send back 92 per cent.'), ratio = ui.readout('Measured / expected', 'The error joins the scatter of your throws and 4 per cent for laying the line by eye, which is an estimate.');

  function still() { s = [0, 0]; g = 0; clock = null; heat = null; mode = 'balance'; lit = false; trace = []; refresh(); }
  function refresh() { c1['Note the throw'].disabled = mode !== 'balance' || clock === null || clock < 9; c2['Note the slope'].disabled = temp.length < 10 || mode !== 'disc'; view.redraw(); chart.redraw(); }
  function done() {
    const n = notes.length, m = n ? notes.reduce((p, q) => p + q, 0) / n : null, e = watt ? P.push(watt) : null; c1.Clear.disabled = !n;
    force(n ? `${(m * 1e5).toFixed(2)}` : '-'); pow(watt ? `${watt.toFixed(3)} W` : '-'); want(e ? `${(e * 1e5).toFixed(2)}` : '-'); ratio(n && e ? (m / e).toFixed(3) : 'needs both');
    if (n && e) { const sd = Math.sqrt(notes.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, n - 1) / n); ui.answer(m / e, n > 1 ? Math.hypot(sd, 0.04 * m) / e : null); }
  }
  still(); done();
  ui.loop((dt) => {
    const h = dt * FAST; flick += (-flick / 2) * h + 0.02 * Math.sqrt(h) * rnd.normal(); const w = P.POWER * (1 + flick); // the arc flickers
    if (mode === 'balance' && clock !== null && clock < LONG) {
      lit = clock < used.open; g = P.warm(g, lit, h); P.swing(s, vane * P.steady(P.push(w)) * ((lit ? 1 : 0) + face * P.gasShare(gas) * g), h); clock += h; trace.push([clock, s[0] + 0.15 * rnd.normal()]); if (clock >= LONG) lit = false; refresh();
    } else if (mode === 'disc' && heat !== null && heat < HEAT) { lit = true; heat += h; const q = temp.at(-1)[1]; temp.push([heat, q + h * (w / (P.DISC.grams * P.DISC.heat) - q / P.DISC.cool)]); if (heat >= HEAT) lit = false; refresh(); }
  });
}
