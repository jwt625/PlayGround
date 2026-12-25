import * as P from './cherenkov-1934.physics.js';

const TAU = 2 * Math.PI, DEG = Math.PI / 180, BLUE = [120, 175, 255], DYE = [150, 220, 235];
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

export default function (ui) {
  let held = null; // the mark in hand
  let seed = Date.now() % 1e6, plate = null, notes = {}, clock = 0, shoot = 0, face = null, faceKey = '';
  const now = () => P.LIQUIDS[liquid.value], tint = () => (now().dye ? DYE : BLUE);

  const main = ui.canvas({
    ratio: 2.35, minHeight: 440, label: 'Left: waves from one fast electron in the liquid. Right: the vessel, the gamma beam and the conical mirror from above', caption: 'The waves one electron leaves behind, slowed down enormously, and the apparatus from above, not to scale. The camera hangs over it and looks down.',
    draw(g, w, h) {
      const tall = w < 620, A = tall ? [0, 0, w, h * 0.42] : [0, 0, w * 0.52, h], B = tall ? [0, h * 0.42, w, h * 0.58] : [w * 0.52, 0, w * 0.48, h];
      wave(g, ...A); above(g, ...B); g.strokeStyle = '#2e2e2e'; g.lineWidth = 1; g.beginPath(); tall ? (g.moveTo(0, A[3]), g.lineTo(w, A[3])) : (g.moveTo(B[0], 0), g.lineTo(B[0], h)); g.stroke();
    },
  });

  function wave(g, x0, y0, w, h) {
    const q = now(), cy = y0 + h / 2 + 6, D = 26, n = Math.ceil(w * 1.5 / D), run = w * 1.45, e = x0 - w * 0.05 + (clock * 0.16 % 1) * run; // electron, px
    g.save(); g.beginPath(); g.rect(x0, y0, w, h); g.clip(); g.fillStyle = '#04070c'; g.fillRect(x0, y0, w, h);
    if (q.dye) { // molecules struck by the electron shine later, each in its own time and evenly in all directions
      for (let i = 0; i < n; i++) { const x = x0 + i * D * 2, age = e - x - 20 - 260 * (Math.abs(Math.sin(i * 78.2 + 1) * 437.6) % 1); if (age < 0) continue; const r = age / (P.BETA * q.n), dy = Math.sin(i * 12.9) * 8; g.lineWidth = 1.2; for (let k = 0; k < 4; k++) { const rr = r - k * 9; if (rr > 0) { g.strokeStyle = rgba(DYE, 0.5 * Math.exp(-rr / 110)); g.beginPath(); g.arc(x, cy + dy, rr, 0, TAU); g.stroke(); } } g.fillStyle = rgba(DYE, 0.9); g.fillRect(x - 1.5, cy + dy - 1.5, 3, 3); }
    } else {
      const k = 1 / (P.BETA * q.n), th = Math.acos(k); // a wave travels k times as far as the electron
      for (let i = 0; i < n; i++) { const x = x0 + i * D, r = (e - x) * k; if (r <= 0) continue; g.strokeStyle = rgba(BLUE, 0.2); g.lineWidth = 1; g.beginPath(); g.arc(x, cy, r, 0, TAU); g.stroke(); }
      const L = Math.max(0, e - x0) * Math.sin(th); // the common front, square to the direction of the light
      for (const s of [-1, 1]) for (let j = 0; j < 3; j++) { const t = e - j * 9, l = Math.max(0, t - x0) * Math.sin(th); g.strokeStyle = rgba(BLUE, [0.95, 0.5, 0.22][j]); g.lineWidth = 2; g.beginPath(); g.moveTo(t, cy); g.lineTo(t - l * Math.sin(th), cy + s * l * Math.cos(th)); g.stroke(); }
      if (L > 110) for (const s of [-1, 1]) { const px = e - L * 0.55 * Math.sin(th), py = cy + s * L * 0.55 * Math.cos(th), dx = Math.cos(th), dy = s * Math.sin(th); g.strokeStyle = '#ededed'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(px, py); g.lineTo(px + 36 * dx, py + 36 * dy); const ax = px + 36 * dx, ay = py + 36 * dy; for (const v of [0.45, -0.45]) { const c = Math.cos(v), z = Math.sin(v); g.moveTo(ax, ay); g.lineTo(ax - 10 * (dx * c - dy * z), ay - 10 * (dy * c + dx * z)); } g.stroke(); }
    }
    g.strokeStyle = 'rgba(255,255,255,.25)'; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, cy); g.lineTo(e, cy); g.stroke(); g.fillStyle = '#fff'; g.beginPath(); g.arc(e, cy, 4, 0, TAU); g.fill();
    g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(`One electron in ${q.dye ? 'water with a dye' : q.name.toLowerCase()}`, x0 + 10, y0 + 18); g.restore();
  }

  function above(g, x0, y0, w, h) {
    const cx = x0 + w * 0.58, cy = y0 + h / 2 + 4, R = Math.min(w * 0.36, h * 0.38), V = R * 0.42, on = shoot > 0 ? 1 : 0.45, c = tint();
    // gamma beam from a source in lead
    const q = g.createLinearGradient(x0, 0, cx + V, 0); q.addColorStop(0, `rgba(190,235,150,${0.42 * on})`); q.addColorStop(1, `rgba(190,235,150,${0.1 * on})`);
    // conical mirror: a sloping ring that sends sideways light up to the camera
    const m = g.createRadialGradient(cx, cy, R * 0.86, cx, cy, R * 1.12); m.addColorStop(0, '#1a1c1f'); m.addColorStop(0.5, '#3b4046'); m.addColorStop(1, '#1d1f22'); g.fillStyle = m; g.beginPath(); g.arc(cx, cy, R * 1.12, 0, TAU); g.arc(cx, cy, R * 0.86, 0, TAU, true); g.fill(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; for (const r of [R * 0.86, R * 1.12]) { g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke(); }
    const turn = (k) => { const s = g.createConicGradient(0, cx, cy); for (let a = 0; a <= 360; a += 3) s.addColorStop(a / 360, rgba(c, k * on * P.round(a, liquid.value))); return s; };
    g.fillStyle = turn(0.95); g.beginPath(); g.arc(cx, cy, R * 1.06, 0, TAU); g.arc(cx, cy, R * 0.92, 0, TAU, true); g.fill(); g.fillStyle = turn(0.3); g.beginPath(); g.arc(cx, cy, R * 0.86, 0, TAU); g.fill();
    g.fillStyle = 'rgba(70,110,150,.22)'; g.strokeStyle = '#9fb4c4'; g.beginPath(); g.arc(cx, cy, V, 0, TAU); g.fill(); g.stroke();
    g.fillStyle = '#0d0d0d'; g.fillRect(cx - R * 1.14, cy - 9, R * 0.3, 18); // gap in the mirror for the beam
    g.fillStyle = q; g.fillRect(x0 + 34, cy - 5, cx + V - x0 - 34, 10);
    g.fillStyle = '#4a4d52'; g.fillRect(x0 + 6, cy - 26, 30, 21); g.fillRect(x0 + 6, cy + 5, 30, 21); g.fillRect(x0 + 6, cy - 6, 8, 12); g.fillStyle = '#e8f3b0'; g.fillRect(x0 + 15, cy - 4, 8, 8);
    const r = ui.random(5); g.strokeStyle = `rgba(255,255,255,${0.55 * on})`; g.lineWidth = 1.2; for (let i = 0; i < 9; i++) { const x = cx + (r() - 0.6) * V * 1.2, y = cy + (r() - 0.5) * 8, a = r.normal() * P.SPREAD * DEG, l = 10 + 9 * r(); g.beginPath(); g.moveTo(x, y); g.lineTo(x + l * Math.cos(a), y + l * Math.sin(a)); g.stroke(); }
    g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Radium', x0 + 6, cy + 42); g.fillText('in lead', x0 + 6, cy + 58); g.textAlign = 'center'; g.fillText('Conical mirror', cx, cy - R * 1.12 - 8); g.fillText('Liquid', cx, cy + V + 17);
  }

  // the photograph
  const geo = (w, h) => ({ cx: w / 2, cy: h / 2, R: Math.min(w * 0.5 - 40, h * 0.5 - 32) });
  const photo = ui.canvas({
    ratio: 2.1, minHeight: 330, label: 'Photograph of the ring-shaped mirror with a scale of degrees', caption: 'The photograph, printed light on dark. The beam runs from left to right. Drag the two lines onto the middle of the two patches.',
    draw(g, w, h) {
      const { cx, cy, R } = geo(w, h); g.fillStyle = '#0a0a0a'; g.fillRect(0, 0, w, h);
      if (plate) {
        const N = Math.round(2 * R + 24), key = `${plate.seed}|${N}`;
        if (key !== faceKey) { faceKey = key; face = document.createElement('canvas'); face.width = face.height = N; const f = face.getContext('2d'), im = f.createImageData(N, N), r = ui.random(plate.seed), grain = 0.2; for (let y = 0; y < N; y += 2) for (let x = 0; x < N; x += 2) { const dx = x - N / 2, dy = y - N / 2, q = Math.hypot(dx, dy) / R, a = Math.atan2(dy, dx) / DEG - plate.turn, edge = Math.min(1, Math.max(0, (q - 0.7) * 22)) * Math.min(1, Math.max(0, (0.97 - q) * 22)), gap = Math.abs(dy) < 8 && dx < 0 ? 0 : 1, v = P.blackening(P.round(a, plate.liquid) * edge * gap, plate.exposure), k = 16 + 214 * Math.max(0, Math.min(1, v + grain * (0.35 + Math.sqrt(v * (1 - v))) * (r() - 0.5))); for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]]) if (x + i < N && y + j < N) im.data.set([k, k, k * 0.96, 255], 4 * ((y + j) * N + x + i)); } f.putImageData(im, 0, 0); }
        g.save(); g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.clip(); g.drawImage(face, cx - N / 2, cy - N / 2); g.restore();
      } else { g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText(shoot > 0 ? 'Exposing' : 'No photograph yet', cx, cy + 4); }
      g.strokeStyle = '#8a8a8a'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke(); g.textAlign = 'center';
      for (let a = -180; a < 180; a += 5) { const c = Math.cos(a * DEG), s = Math.sin(a * DEG), l = a % 10 ? 4 : 8; g.beginPath(); g.moveTo(cx + R * c, cy + R * s); g.lineTo(cx + (R + l) * c, cy + (R + l) * s); g.stroke(); if (a % 30 === 0) g.fillText(Math.abs(a), cx + (R + 21) * c, cy + (R + 19) * s + 4); }
      if (plate) { g.strokeStyle = '#e76624'; g.lineWidth = 1.6; for (const a of [-up.value, down.value]) { g.beginPath(); g.moveTo(cx + R * 0.3 * Math.cos(a * DEG), cy + R * 0.3 * Math.sin(a * DEG)); g.lineTo(cx + R * Math.cos(a * DEG), cy + R * Math.sin(a * DEG)); g.stroke(); } }
    },
    grab: (p) => { const { cx, cy, R } = geo(p.w, p.h), a = Math.atan2(p.y - cy, p.x - cx) / DEG, r = Math.hypot(p.x - cx, p.y - cy); return r > R * 0.25 && r < R * 1.15 && Math.min(Math.abs(a + up.value), Math.abs(a - down.value)) < 14; },
    drag(p) { const { cx, cy } = geo(p.w, p.h), a = Math.atan2(p.y - cy, p.x - cx) / DEG; if (p.type === 'down') held = a < 0 ? up : down; if (p.type !== 'up') held.set(Math.max(0, Math.min(90, held === up ? -a : a))); },
  });

  const graph = ui.plot({ x: '1 / refractive index', y: 'Cosine of the angle', ratio: 2.8, minHeight: 220, xlim: [0.6, 0.8], ylim: [0.6, 1], series: () => {
    const all = list(), f = all.length > 1 ? P.speed(all.map((n) => [n.n, n.a])) : null;
    return [{ name: 'Your angles', dots: true, line: false, points: all.map((n) => [1 / n.n, Math.cos(n.a * DEG)]) }, ...(f ? [{ name: 'Line through zero', color: ui.COLORS[1], points: [[0.6, 0.6 * f.k], [0.8, 0.8 * f.k]] }] : []), { name: 'If they moved at the speed of light', color: '#8a8a8a', dash: true, points: [[0.6, 0.6], [0.8, 0.8]] }];
  } });

  ui.heading('Liquid and plate');
  const liquid = ui.choice({ options: Object.entries(P.LIQUIDS).sort((a, b) => !!b[1].dye - !!a[1].dye).map(([k, v]) => [k, v.name]), value: 'dye', onChange: () => { nOut(now().n.toFixed(4)); main.redraw(); } });
  const nOut = ui.readout('Refractive index', 'Light in the liquid is slower than in empty space by this factor.');
  const expo = ui.slider({ label: 'Exposure', min: 0.2, max: 12, log: true, value: 0.3, format: (v) => (v < 0.6 ? 'short' : v < 2.5 ? 'medium' : v < 6 ? 'long' : 'very long'), tip: 'Too short and the patches drown in the grain. Too long and the plate turns white all over.' });
  const go = ui.buttons({ 'Expose a plate': () => { shoot = 2.2; plate = null; go['Expose a plate'].disabled = true; if (ui.calm) shoot = 1e-6; read(); } }, { main: 'Expose a plate' });
  ui.heading('Reading');
  const deg = (v) => `${v.toFixed(1)}\u00b0`;
  const up = ui.slider({ label: 'Upper line', min: 0, max: 90, step: 0.1, value: 75, format: deg, onInput: () => read() }), down = ui.slider({ label: 'Lower line', min: 0, max: 90, step: 0.1, value: 75, format: deg, onInput: () => read() });
  const aOut = ui.readout('Half the opening', 'Half the angle between the two lines: the angle between the light and the beam.');
  const act = ui.buttons({ 'Note the angle': () => { const q = P.LIQUIDS[plate.liquid], a = (up.value + down.value) / 2; (notes[plate.liquid] ??= []).push(a); book.add([q.name, q.n.toFixed(4), a.toFixed(1)]); plate.noted = true; read(); done(); }, Clear: () => { notes = {}; book.clear(); done(); } }, { main: 'Note the angle' });
  const book = ui.table(['Liquid', 'Index', 'Angle, \u00b0']), vOut = ui.readout('Speed of the electrons', 'From the slope of the line through zero: the steeper, the slower. In units of the speed of light in empty space.');

  const list = () => Object.entries(notes).map(([k, v]) => ({ n: P.LIQUIDS[k].n, a: v.reduce((a, b) => a + b) / v.length }));
  function read() { aOut(plate ? deg((up.value + down.value) / 2) : '-'); act['Note the angle'].disabled = !plate || plate.noted || !!P.LIQUIDS[plate.liquid].dye; photo.redraw(); }
  function done() { const l = list(), f = l.length > 1 ? P.speed(l.map((n) => [n.n, n.a])) : null; act.Clear.disabled = !l.length; const e = f && Math.max(f.err, 0.008 / Math.sqrt(l.length)); vOut(f ? `${f.beta.toFixed(3)} \u00b1 ${e.toFixed(3)}` : '-'); if (f) ui.answer(f.beta, e); graph.redraw(); }
  let last = 0;
  ui.loop((_, t) => {
    const dt = Math.min(0.3, t - last); last = t; if (!ui.calm) clock += dt;
    if (shoot > 0) { shoot -= dt; if (shoot <= 0) { shoot = 0; const r = ui.random(seed += 13); plate = { liquid: liquid.value, exposure: expo.value, seed, turn: 1.2 * r.normal() }; go['Expose a plate'].disabled = false; up.set(75, true); down.set(75, true); read(); main.redraw(); } }
    if (!ui.calm || shoot > 0) main.redraw();
  });
  if (ui.calm) clock = 4.2;
  nOut(now().n.toFixed(4)); read(); done();
}
