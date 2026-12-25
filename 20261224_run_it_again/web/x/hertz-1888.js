import * as P from './hertz-1888.physics.js';

const TAU = 2 * Math.PI, FAR = 8.8, X0 = 0.4;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), wall = [], send = [], marks = [];
  let side = 1, face = 1, job = null, fire = 0, glow = 0, clock = 0, shape = [], phase = 0;

  const view = ui.canvas({
    ratio: 2.35, minHeight: innerWidth < 660 ? 424 : 300, label: 'A dark room with a metal sheet, a sender with two spheres, and a wire ring with a spark gap',
    caption: 'The room, the sheet, the sender and the ring are to scale. The ring is shown again, enlarged.',
    draw(g, w, h) {
      const s = w < 620, text = (q, x, y, al = 'center', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(q, x, y); };
      const rw = s ? w : w * 0.73, m = (rw - 16) / P.ROOM, H = P.HEIGHT * m, ox = 8 + 0.45 * m, fl = s ? H + 14 : (h + H) / 2 - 12, X = (v) => ox + v * m, Y = (v) => fl - v * m, lit = 0.35 + 0.65 * fire;
      // room
      g.fillStyle = '#101217'; g.fillRect(8, fl - H, rw - 16, H);
      const sh = g.createRadialGradient(X(P.SENDER), Y(2.5), 0, X(P.SENDER), Y(2.5), 7.5 * m); sh.addColorStop(0, `rgba(130,150,200,${0.14 + 0.3 * fire})`); sh.addColorStop(1, 'rgba(100,120,180,0)'); g.fillStyle = sh; g.fillRect(8, fl - H, rw - 16, H);
      g.fillStyle = '#26231f'; g.fillRect(8, fl, rw - 16, 5); g.strokeStyle = '#2c2c2e'; g.lineWidth = 1; g.strokeRect(8.5, fl - H + 0.5, rw - 17, H);
      g.fillStyle = '#3a342c'; g.fillRect(8, fl - H, 0.45 * m - 3, H);
      g.fillStyle = `rgb(${[150, 158, 166].map((c) => Math.round(c * (0.55 + 0.45 * lit)))})`; g.fillRect(X(0) - 3, Y(4.5), 3, 4 * m);
      // the wave, if asked for
      if (wave.value) {
        const amp = 0.75 * m; g.lineWidth = 1; g.strokeStyle = 'rgba(51,140,237,.28)'; g.beginPath(); for (const q of [1, -1]) { for (let v = 0; v <= 12.4; v += 0.1) { let a = 0; for (let p = 0; p < 6; p++) a = Math.max(a, Math.abs(P.field(v, p * Math.PI / 6))); v ? g.lineTo(X(v), Y(2.5) - q * a * amp) : g.moveTo(X(0), Y(2.5)); } } g.stroke();
        g.strokeStyle = ui.COLORS[0]; g.lineWidth = 2; g.beginPath(); for (let v = 0; v <= 12.4; v += 0.05) g.lineTo(X(v), Y(2.5) - P.field(v, phase) * amp); g.stroke();
      }
      // sender: two spheres, 1 m apart, upright
      const sx = X(P.SENDER), sy = Y(2.5), ball = `rgb(${[120, 126, 134].map((c) => Math.round(c * (0.6 + 0.4 * lit)))})`;
      g.fillStyle = '#4a3b2a'; g.fillRect(sx + 0.24 * m, Y(3.1), Math.max(2, 0.07 * m), 3.1 * m); g.fillRect(sx - 0.02 * m, sy + 0.18 * m, 0.3 * m, 2); g.fillRect(sx - 0.02 * m, sy - 0.18 * m, 0.3 * m, 2);
      g.strokeStyle = '#b87a4a'; g.lineWidth = Math.max(1.5, 0.03 * m); g.beginPath(); g.moveTo(sx, sy - 0.5 * m); g.lineTo(sx, sy - 0.05 * m); g.moveTo(sx, sy + 0.05 * m); g.lineTo(sx, sy + 0.5 * m); g.stroke();
      g.fillStyle = ball; for (const q of [-1, 1]) { g.beginPath(); g.arc(sx, sy + q * 0.5 * m, 0.15 * m, 0, TAU); g.fill(); }
      if (fire > 0.15) { g.fillStyle = `rgba(225,232,255,${fire})`; g.beginPath(); g.arc(sx, sy, Math.max(2, 0.07 * m), 0, TAU); g.fill(); }
      // marks on the floor
      for (const q of marks) { g.fillStyle = '#e5ab3c'; g.fillRect(X(q) - 1, fl - 0.55 * m, 2, 0.55 * m); g.beginPath(); g.moveTo(X(q), fl - 0.55 * m); g.lineTo(X(q) + 0.35 * m, fl - 0.42 * m); g.lineTo(X(q), fl - 0.29 * m); g.fill(); }
      // observer and ring on its stand
      const rx = X(pos.value), k = 0.62 + 0.38 * lit, skin = `rgb(${Math.round(105 * k)},${Math.round(103 * k)},${Math.round(100 * k)})`, px = rx + 0.75 * m;
      g.fillStyle = '#5a4732'; g.fillRect(rx - 1, Y(2.5 - P.RING), 2, (2.5 - P.RING) * m); g.fillRect(rx - 0.25 * m, fl - 2, 0.5 * m, 2);
      g.fillStyle = skin; g.beginPath(); g.arc(px, Y(1.62), 0.12 * m, 0, TAU); g.fill(); g.beginPath(); g.moveTo(px - 0.17 * m, Y(1.45)); g.lineTo(px + 0.19 * m, Y(1.45)); g.lineTo(px + 0.24 * m, Y(0.62)); g.lineTo(px + 0.14 * m, fl); g.lineTo(px + 0.03 * m, fl); g.lineTo(px, Y(0.6)); g.lineTo(px - 0.05 * m, fl); g.lineTo(px - 0.16 * m, fl); g.closePath(); g.fill();
      g.strokeStyle = skin; g.lineWidth = Math.max(2, 0.1 * m); g.beginPath(); g.moveTo(px - 0.08 * m, Y(1.38)); g.lineTo(px - 0.45 * m, Y(1.55)); g.lineTo(rx + 0.12 * m, Y(2.12)); g.stroke();
      g.strokeStyle = '#d08a56'; g.lineWidth = s ? 1.5 : 2; g.beginPath(); g.arc(rx, Y(2.5), P.RING * m, 0, TAU); g.stroke();
      if (glow > 0.1) { g.fillStyle = `rgba(200,215,255,${glow})`; g.fillRect(rx - face * P.RING * m - 1.5, Y(2.5) - 1.5, 3, 3); }
      // scale and names
      g.fillStyle = '#6a6a6a'; for (let v = 0; v <= 13; v++) g.fillRect(X(v), fl + 5, 1, v % 5 ? 4 : 8); for (const v of [0, 5, 10]) text(v + ' m', X(v), fl + 26);
      text(s ? 'Sheet' : 'Zinc sheet', X(0) + 7, Y(5.1), 'left'); text('Sender', sx, Y(5.1)); text(pos.value.toFixed(2) + ' m', Math.max(rx, X(0) + 24), Y(3.15), 'center', '#ededed');

      // the ring enlarged
      const by = s ? fl + 38 : 0, bh = h - by, bx = s ? 0 : rw + 4, bw = w - bx, R = Math.min(bw * 0.27, bh * (s ? 0.33 : 0.27)), cx = bx + bw / 2, cy = by + bh * (s ? 0.46 : 0.45);
      g.strokeStyle = '#2e2e2e'; g.lineWidth = 1; g.beginPath(); if (s) { g.moveTo(0, by); g.lineTo(w, by); } else { g.moveTo(bx, 0); g.lineTo(bx, h); } g.stroke();
      const gp = 0.05 + micro.value / 60 * 0.2, tilt = Math.acos(Math.max(-1, Math.min(1, face))), fx = Math.cos(tilt); // gap half angle; the ring turns about its upright axis
      const at = (q) => [cx - R * Math.cos(q) * fx, cy + R * Math.sin(q)], line = (a, b) => { g.beginPath(); for (let i = 0; i <= 60; i++) g.lineTo(...at(a + (b - a) * i / 60)); g.stroke(); };
      g.strokeStyle = '#c98350'; g.lineWidth = 5; line(gp, TAU - gp);
      for (const q of [gp, -gp]) { const [a, b] = at(q); g.fillStyle = '#e0c8a8'; g.beginPath(); g.arc(a, b, 5, 0, TAU); g.fill(); }
      if (glow > 0.05 && Math.abs(fx) > 0.95) { const [a, b] = at(gp), [c, d] = at(-gp); g.strokeStyle = `rgba(190,210,255,${glow})`; g.lineWidth = 2; g.beginPath(); g.moveTo(a, b); shape.forEach((v, i) => { const t = (i + 1) / (shape.length + 1); g.lineTo(a + (c - a) * t + v * 5, b + (d - b) * t); }); g.lineTo(c, d); g.stroke(); const q = g.createRadialGradient(a, cy, 0, a, cy, 26); q.addColorStop(0, `rgba(170,190,255,${0.45 * glow})`); q.addColorStop(1, 'rgba(150,170,255,0)'); g.fillStyle = q; g.fillRect(a - 26, cy - 26, 52, 52); }
      text('Ring, 70 cm across', cx, by + (s ? 20 : 26), 'center', '#cfcfcf'); text('\u2190 sheet', bx + 10, cy + 4 - (s ? 0 : R + 18), 'left'); text('sender \u2192', w - 10, cy + 4 - (s ? 0 : R + 18), 'right');
      text(`Gap ${micro.value.toFixed(1)}`, cx, cy + 5, 'center', '#ededed');
      const st = glowing > 0.25 ? 'sparks' : 'no sparks'; text(st, cx, cy + 24, 'center', glowing > 0.25 ? '#c3d2ff' : '#8a8a8a');
    },
    drag(p) { if (job) return; const s = p.w < 620, rw = s ? p.w : p.w * 0.73, m = (rw - 16) / P.ROOM; if (p.x > rw || (s && p.y > P.HEIGHT * m + 40)) return; pos.set(Math.max(X0, Math.min(FAR, Math.round((p.x - 8 - 0.45 * m) / m * 20) / 20))); },
  });
  let glowing = 0;

  const order = (q) => [...q].sort((a, b) => a[0] - b[0]);
  const plot = ui.plot({
    x: 'Distance from the sheet, m', y: 'Longest spark, divisions', xlim: [0, 9], ylim: [0, 52], ratio: 2.5, minHeight: 230,
    series: () => [{ points: wall.length || send.length ? [[pos.value, 0], [pos.value, 3]] : [], color: '#cfcfcf' }, { points: order(wall), dots: true, line: true, color: ui.COLORS[0], name: 'Gap towards sheet' }, { points: order(send), dots: true, line: true, color: ui.COLORS[1], name: 'Gap towards sender' }, ...marks.map((q) => ({ points: [[q, 0], [q, 52]], color: '#e5ab3c', dash: true }))],
    click(x) { if (!job) pos.set(Math.max(X0, Math.min(FAR, x))); },
  });
  const paint = () => { view.redraw(); plot.redraw(); };

  ui.heading('Ring', 'A circle of wire with a tiny adjustable gap. The waves drive a current round it, and if the gap is small enough a spark jumps across.');
  const pos = ui.slider({ label: 'Distance', min: X0, max: FAR, step: 0.05, value: 0.5, format: (v) => v.toFixed(2) + ' m', onInput: paint });
  const b = ui.buttons({
    'Compare and step out': () => compare(true),
    'Compare here': () => compare(false),
  }, { main: 'Compare and step out' });
  function compare(step) { job = { on: step, x: pos.value, step: 0, t: 0, goal: [P.setting(pos.value, 1, rnd), P.setting(pos.value, -1, rnd)] }; able(); }
  const micro = ui.slider({ label: 'Gap', min: 0.5, max: 60, step: 0.5, value: 8, format: (v) => v.toFixed(1), tip: 'The micrometer screw, in divisions. Sparks jump only if the wave is strong enough for the gap. The compare buttons do this for you.', onInput: paint });
  const turn = ui.choice({ options: { 1: 'Gap towards sheet', '-1': 'Towards sender' }, value: 1, onChange: (v) => { side = +v; } });
  const r1 = ui.readout('Longest spark, sheet side'), r2 = ui.readout('Longest spark, sender side');

  ui.heading('Equal places', 'The ring feels the electric and the magnetic part of the wave. Turning it reverses one of them. Both sides spark alike only where one part vanishes, and that happens at every quarter of a wave.');
  const b2 = ui.buttons({
    'Mark: both sides equal': () => { marks.push(pos.value); marks.sort((x, y) => x - y); list(); },
    'Remove last mark': () => { let k = 0; marks.forEach((q, i) => { if (Math.abs(q - pos.value) < Math.abs(marks[k] - pos.value)) k = i; }); marks.splice(k, 1); list(); },
  });
  b2['Remove last mark'].textContent = 'Remove nearest mark';
  const rM = ui.readout('Marks');
  const b3 = ui.buttons({ 'Work out the wavelength': () => { const f = P.fromMarks(marks); book.add([f.quarter.toFixed(2), f.wavelength.toFixed(1), (f.wavelength * P.FREQUENCY / 1e8).toFixed(2)]); ui.answer(f.wavelength, f.err); }, Clear: () => { wall.length = send.length = marks.length = 0; book.clear(); list(); } }, { main: 'Work out the wavelength' });
  const book = ui.table(['Quarter wave, m', 'Wavelength, m', 'Speed, 10\u2078 m/s'], { empty: 'The speed is the wavelength times 35.7 million swings a second, which follows from the size of the sender.' });
  ui.heading('Look closer');
  const wave = ui.toggle({ label: 'Show the electric wave', tip: 'Calculated, not visible in the room. The arriving wave and the one thrown back by the sheet add up. At the sheet and at each half wave from it the electric part always stays small.', onChange: paint });

  function able() {
    const on = !job; pos.enable(on); micro.enable(on); b['Compare and step out'].disabled = b['Compare here'].disabled = !on; b2['Mark: both sides equal'].disabled = !on || wall.length < 3; b2['Remove last mark'].disabled = !marks.length; b3['Work out the wavelength'].disabled = marks.length < 2; b3.Clear.disabled = !wall.length || !on;
    for (const q of sides) q.disabled = !on;
  }
  function list() { rM(marks.length ? marks.map((q) => q.toFixed(2)).join(', ') + ' m' : '-'); able(); paint(); }
  const sides = [...document.querySelectorAll('#panel .seg button')];
  list();

  ui.loop((dt) => {
    if (job) {
      const want = job.step ? -1 : 1; if (side !== want) turn.set(String(want));
      if (Math.abs(face - side) < 0.05) { job.t += dt / 0.55; micro.set(Math.max(0.5, Math.min(60, job.goal[job.step] * Math.min(1, 0.35 + 0.65 * job.t))), true); }
      if (job.t >= 1) { const v = job.goal[job.step]; (job.step ? send : wall).push([job.x, v]); (job.step ? r2 : r1)(v.toFixed(1)); if (job.step) { const { on, x } = job; job = null; able(); if (on) pos.set(Math.min(FAR, x + 0.5)); } else { job.step = 1; job.t = 0; } plot.redraw(); }
    }
    face += Math.sign(side - face) * Math.min(Math.abs(side - face), dt * (ui.calm ? 100 : 7));
    clock += dt; fire = Math.max(0, fire - dt * 9); glow = Math.max(0, glow - dt * 10); phase = (phase + (ui.calm ? 0 : dt * 2.4)) % TAU;
    if (clock > 0.085) {
      clock = 0; fire = ui.calm ? 0.6 : 0.55 + 0.45 * rnd();
      const ok = Math.abs(face - side) < 0.05 && P.spark(pos.value, side) + 1.2 * rnd.normal() > micro.value; glowing += ((ok ? 1 : 0) - glowing) * 0.35;
      if (ok) { glow = 1; shape = Array.from({ length: 4 }, () => rnd() - 0.5); }
    }
    view.redraw();
  });
}
