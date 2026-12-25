import * as P from './bragg-1913.physics.js';

const TAU = 2 * Math.PI, rad = Math.PI / 180, LOW = 3, HIGH = 20, BIN = 0.05, COUNT = Math.round((HIGH - LOW) / BIN) + 1;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), zero = (rnd() < 0.5 ? -1 : 1) * (0.04 + 0.06 * rnd()); // the circle is set slightly wrong
  let leaf = 0, drift = 0, now = 0, on = false, scan = false, notes = [], store = {};
  const sg = () => (side.value === 'left' ? 1 : -1), key = () => face.value + side.value, bins = () => (store[key()] ??= Array.from({ length: COUNT }, () => [0, 0]));
  const truth = (a) => a - sg() * zero;

  const view = ui.canvas({
    ratio: 2.75, minHeight: 300, label: 'X-ray bulb, slits, crystal on its turning table and ionisation chamber, seen from above',
    caption: 'From above; angles are true, sizes are not. Round pictures: the layers of atoms with the longer path in orange, and the leaf of the electroscope.',
    draw(g, w, h) {
      const s = sg(), small = w < 560, a = truth(crystal.value) * rad, Q = [w * 0.44, s > 0 ? h * 0.8 : h * 0.2], arm = Math.min(w * 0.4, h * 0.86), col = '#a3a3a3';
      const at = (r, ang) => [Q[0] + r * Math.cos(ang), Q[1] - s * r * Math.sin(ang)], text = (t, x, y, al = 'center') => { g.fillStyle = col; g.textAlign = al; g.fillText(t, x, y); };
      const line = (p, q, c, wd = 1) => { g.strokeStyle = c; g.lineWidth = wd; g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke(); };
      // turning table with its circle in degrees
      const R = Math.min(h * 0.3, w * 0.12); g.strokeStyle = '#4a4a4a'; g.fillStyle = '#121212'; g.lineWidth = 1; g.beginPath(); g.arc(...Q, R, 0, TAU); g.fill(); g.stroke();
      for (let d = -90; d <= 90; d += 5) line(at(R, d * rad), at(R - (d % 10 ? 4 : 8), d * rad), '#6a6a6a');
      line(Q, at(arm, 2 * a), '#3a3a3a', small ? 5 : 9);
      // lead box, bulb, slits
      const bx = w * 0.03, bw = w * 0.13, bh = Math.min(h * 0.24, w * 0.14), src = [bx + bw * 0.5, Q[1]];
      g.fillStyle = '#17181a'; g.fillRect(bx, Q[1] - bh / 2, bw, bh); g.strokeStyle = '#7d8288'; g.lineWidth = 3; g.beginPath(); g.moveTo(bx + bw, Q[1] - 4); g.lineTo(bx + bw, Q[1] - bh / 2); g.lineTo(bx, Q[1] - bh / 2); g.lineTo(bx, Q[1] + bh / 2); g.lineTo(bx + bw, Q[1] + bh / 2); g.lineTo(bx + bw, Q[1] + 4); g.stroke();
      g.strokeStyle = '#8a9aa3'; g.lineWidth = 1; g.beginPath(); g.arc(...src, bh * 0.34, 0, TAU); g.stroke();
      // the target is a slanted face; the rays used leave it at a grazing angle
      g.save(); g.translate(...src); g.rotate(-s * 8 * rad); g.fillStyle = '#b5b8bb'; g.fillRect(-bh * 0.17, s > 0 ? 1 : -5, bh * 0.34, 4); g.restore();
      line([src[0], Q[1] - s * bh * 0.3], [src[0], Q[1] - s * bh * 0.2], '#b5b8bb', 3); if (on) line([src[0], Q[1] - s * bh * 0.2], src, 'rgba(120,150,190,.6)', 2);
      const ray = (p, q, k) => { line(p, q, `rgba(150,190,255,${0.2 * k})`, 7); line(p, q, `rgba(190,215,255,${0.95 * k})`, 1.6); };
      if (on) { ray(src, Q, 1); const k = Math.min(1, 0.06 + Math.sqrt(P.rate(truth(crystal.value), face.value) / 16)); ray(Q, at(arm, 2 * a), k); ray(Q, at(R * 0.92, 0), 0.35); }
      for (const x of [0.2, 0.31]) { g.fillStyle = '#9a9ea3'; g.fillRect(w * x, Q[1] - 17, 4, 15); g.fillRect(w * x, Q[1] + 2, 4, 15); }
      // crystal: its front face passes through the axis
      g.save(); g.translate(...Q); g.rotate(-s * a); g.fillStyle = 'rgba(178,205,222,.42)'; g.strokeStyle = '#cfe0ea'; g.lineWidth = 1; const cl = R * 0.62, ct = R * 0.34 * s;
      g.fillRect(-cl, 0, 2 * cl, ct); g.strokeRect(-cl, 0, 2 * cl, ct); g.strokeStyle = 'rgba(207,224,234,.35)'; for (let i = 1; i < 5; i++) { g.beginPath(); g.moveTo(-cl, ct * i / 5); g.lineTo(cl, ct * i / 5); g.stroke(); } g.restore();
      // slit and chamber on the arm
      g.save(); g.translate(...at(arm, 2 * a)); g.rotate(-s * 2 * a); const ch = small ? 20 : 34, cw = ch * 3 * (small ? 0.72 : 1); g.fillStyle = '#9a9ea3'; g.fillRect(-10, -14, 4, 12); g.fillRect(-10, 2, 4, 12);
      g.fillStyle = 'rgba(190,150,70,.28)'; g.fillRect(0, -ch / 2, cw, ch); g.strokeStyle = '#c09a4a'; g.lineWidth = 2; g.strokeRect(0, -ch / 2, cw, ch); g.strokeStyle = '#d8d8d8'; g.lineWidth = 1; g.beginPath(); g.moveTo(cw * 0.12, ch * 0.24); g.lineTo(cw * 1.1, ch * 0.24); g.stroke();
      if (on) { g.fillStyle = 'rgba(200,220,255,.9)'; for (let i = 0; i < Math.min(26, now * 2); i++) g.fillRect(rnd() * cw * 0.94, (rnd() - 0.5) * ch * 0.5, 1.5, 1.5); }
      g.restore();
      const cy = s > 0 ? Q[1] + bh / 2 + 17 : Q[1] - bh / 2 - 9; text(small ? 'Bulb' : 'Bulb in lead box', bx + bw / 2, cy); text('Slits', w * 0.257, s > 0 ? Q[1] + 33 : Q[1] - 25); text('Crystal', Q[0] + R + 6, Q[1] + s * 22 + 5, 'left');
      { const p = at(arm, 2 * a); text('Chamber', small ? w - 5 : p[0] + 40, p[1] + (s > 0 ? 1 : -1) * (small ? 28 : 42) + (s > 0 ? 6 : 2), small ? 'right' : 'center'); }

      // layers of atoms, true angle, enlarged
      const r = Math.min(h * 0.235, w * 0.135), I = [w * (small ? 0.46 : 0.4), s > 0 ? r + 8 : h - r - 8], corner = face.value === 'corner', d = r * 0.56 * P.FACES[face.value], row = corner ? d / 2 : d, dx = corner ? d * 1.22 : d;
      g.save(); g.beginPath(); g.arc(...I, r, 0, TAU); g.fillStyle = '#0b0d0f'; g.fill(); g.clip(); g.translate(...I); g.scale(1, s); g.rotate(-a); const top = -0.15 * r;
      for (let j = 0; j < 5; j++) { const y = top + j * row; g.strokeStyle = '#34383c'; g.lineWidth = 1; g.beginPath(); g.moveTo(-r, y); g.lineTo(r, y); g.stroke(); for (let i = -3; i <= 3; i++) { const cl2 = corner ? j % 2 === 0 : (i + j) % 2 === 0, x = (i + (corner && j % 2 ? 0.5 : 0)) * dx; g.fillStyle = cl2 ? '#6fae7d' : '#c9cdd1'; g.beginPath(); g.arc(x, y, r * (cl2 ? 0.075 : 0.05), 0, TAU); g.fill(); } }
      const e1 = [Math.cos(a), Math.sin(a)], e2 = [Math.cos(a), -Math.sin(a)], go = (p, e, t) => [p[0] + e[0] * t, p[1] + e[1] * t], x = d * Math.sin(a);
      for (const y of [top, top + d]) { const p = [0, y]; line(go(p, e1, -3 * r), p, 'rgba(170,205,255,.9)', 1.4); line(p, go(p, e2, 3 * r), 'rgba(170,205,255,.9)', 1.4); }
      { const p = [0, top + d]; line(go(p, e1, -x), p, '#e76624', 3); line(p, go(p, e2, x), '#e76624', 3); line([0, top], go(p, e1, -x), '#6a6a6a'); line([0, top], go(p, e2, x), '#6a6a6a'); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(...I, r, 0, TAU); g.stroke();

      // the leaf against its scale
      const L = [w * (small ? 0.16 : 0.13), I[1]]; g.save(); g.beginPath(); g.arc(...L, r, 0, TAU); g.fillStyle = '#14140f'; g.fill(); g.clip();
      const X = (q) => L[0] - r * 0.78 + (q / 60) * r * 1.56; for (let q = 0; q <= 60; q += 2) line([X(q), L[1] + r * 0.5], [X(q), L[1] + r * (q % 10 ? 0.4 : 0.32)], '#8a8a8a'); line([X(leaf) - 5, L[1] - r], [X(leaf), L[1] + r * 0.45], '#e8d9a0', 2); g.restore();
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(...L, r, 0, TAU); g.stroke();
    },
  });

  const graph = ui.plot({
    x: 'Crystal angle, degrees', y: 'Divisions per second', ratio: 3.3, minHeight: 230, xlim: [LOW, HIGH], ylim: () => (big.value ? [0, 5] : [0, 20]), label: 'Speed of the leaf against crystal angle. Click to set the crystal.',
    click: (x) => { stop(); crystal.set(Math.max(LOW, Math.min(HIGH, Math.round(x * 50) / 50))); },
    series: () => [{ name: 'Leaf speed', points: bins().map(([t, q], i) => [LOW + i * BIN, t > 0.02 ? q / t : NaN]) }, { name: 'Crystal now', color: '#8a8a8a', dash: true, points: [[crystal.value, 0], [crystal.value, 99]] },
      { name: 'Noted', color: ui.COLORS[1], dots: true, line: false, points: notes.filter((q) => q.face + q.side === key()).map((q) => [q.deg, big.value ? 0.25 : 1]) }],
  });

  ui.heading('Spectrometer');
  const face = ui.choice({ options: { cube: 'Cube face', corner: 'Corner face' }, value: 'cube', onChange: () => moved() });
  const side = ui.choice({ options: { left: 'Chamber to the left', right: 'To the right' }, value: 'left', onChange: () => moved() });
  const crystal = ui.slider({ label: 'Crystal', min: LOW, max: HIGH, step: 0.02, value: 4, format: (v) => `${v.toFixed(2)}\u00b0`, tip: 'Angle between the beam and the crystal face, as read on the circle. The chamber always stands at twice this angle. The circle may be set slightly wrong; readings on both sides cancel that.', onInput: () => { if (!moving) stop(); view.redraw(); graph.redraw(); } });
  const c = ui.buttons({ 'Rays on': () => power(!on), 'Scan 3\u00b0 to 20\u00b0': () => { if (scan) return stop(); power(true); scan = true; pos = LOW; c['Scan 3\u00b0 to 20\u00b0'].textContent = 'Stop'; } }, { main: 'Scan 3\u00b0 to 20\u00b0' });
  const speed = ui.readout('Leaf', 'Rays that enter the chamber make its gas conduct and the leaf moves. Its speed measures their strength. One second here stands for ten. Staying longer at one angle makes the reading steadier.');
  const big = ui.toggle({ label: 'Enlarge weak peaks', onChange: () => graph.redraw() });
  ui.heading('Peaks');
  const order = ui.choice({ options: [['1', '1st order'], ['2', '2nd'], ['3', '3rd']], value: '1' });
  const b = ui.buttons({
    'Peak is here: note it': () => { const n = +order.value, q = { deg: crystal.value, n, face: face.value, side: side.value }; notes.push(q); book.add([`${face.value}, ${side.value}`, String(n), q.deg.toFixed(2) + '\u00b0', Math.sin(q.deg * rad).toFixed(4), P.wavelength(q.deg, n, P.D_BOOK * P.FACES[q.face]).toFixed(4)]); done(); },
    Clear: () => { notes = []; book.clear(); done(); },
  });
  const book = ui.table(['Face', 'Order', 'Angle', 'Sine', 'Wavelength']);
  const gap = ui.readout('Layer spacing', 'Their value for the cube face, from the density of the salt (2.17 g/cm\u00b3) and the mass of its atoms. On the corner face, layers of the same kind are 2/\u221a3 times as far apart.');
  const res = ui.readout('Wavelength', '2 x spacing x sine of the angle / order, in angstrom. Needs two orders. Left and right readings of one order are averaged first.');
  let pos = LOW, moving = false, shown = 0;
  function power(v) { on = v; c['Rays on'].textContent = v ? 'Rays off' : 'Rays on'; if (!v) { stop(); now = 0; } view.redraw(); }
  function stop() { scan = false; c['Scan 3\u00b0 to 20\u00b0'].textContent = 'Scan 3\u00b0 to 20\u00b0'; }
  function moved() { stop(); gap(`${(P.D_BOOK * P.FACES[face.value]).toFixed(2)} angstrom`); view.redraw(); graph.redraw(); }
  function done() { const m = notes.length ? P.mean(notes) : null; res(m ? `${m.L.toFixed(4)} angstrom` : '-'); b.Clear.disabled = !notes.length; if (m && m.orders > 1) ui.answer(m.L, m.err); graph.redraw(); }
  moved(); done();

  ui.loop((dt, t) => {
    if (!on) { if (shown !== -1) { shown = -1; speed('-'); } return; }
    if (scan) { pos += 0.8 * dt; moving = true; crystal.set(Math.min(HIGH, pos)); moving = false; if (pos >= HIGH) stop(); }
    drift += (-drift / 6 + 0.03 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3)) / 2) * dt; // the bulb is not quite steady
    const q = P.rate(truth(scan ? pos : crystal.value), face.value) * (1 + drift), got = q * dt + 0.09 * Math.sqrt(dt) * rnd.normal();
    const cell = bins()[Math.max(0, Math.min(COUNT - 1, Math.round((crystal.value - LOW) / BIN)))]; cell[0] += dt; cell[1] += got;
    leaf += got; if (leaf > 60) leaf = 0; leaf = Math.max(0, leaf); now += (got / Math.max(dt, 1e-3) - now) * Math.min(1, dt * 3);
    if (t - shown > 0.06) { shown = t; speed(`${Math.max(0, now).toFixed(1)} divisions/s`); view.redraw(); graph.redraw(); }
  });
}
