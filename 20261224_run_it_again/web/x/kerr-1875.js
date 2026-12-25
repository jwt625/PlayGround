import * as P from './kerr-1875.physics.js';

const TAU = 2 * Math.PI, NAME = { glass: 'Glass', cs2: 'Carbon disulphide', oil: 'Olive oil' }, SHORT = { glass: 'Glass', cs2: 'Carbon dis.', oil: 'Olive oil' };
const TINT = { glass: '175,205,195', cs2: '205,205,190', oil: '190,180,90' };
const strain = (v) => (Math.abs(v) < 0.5 ? 'none' : `${Math.abs(Math.round(v))} ${v > 0 ? 'stretched' : 'squeezed'}`);

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), own = Object.fromEntries(Object.keys(NAME).map((k) => [k, (rnd() < 0.5 ? -1 : 1) * (4 + 7 * rnd())]));
  let now = 0, held = 0, notes = [];
  const phi = () => +turn.value, body = () => now + own[kind.value], all = () => body() + strip.value * P.PER_UNIT;

  const view = ui.canvas({
    ratio: 1.75, minHeight: 500, label: 'Flame, prism, block with two wires, glass strip, second prism; the flame as seen; the directions of prisms and field',
    caption: 'Above: the bench, not to scale. The bars across the ray show the direction in which the light swings. Below: the flame as the eye sees it between the wire ends, and the directions as seen from the eye.',
    draw(g, w, h) {
      const H = h * 0.52, small = w < 560, y = H * 0.5, A = H * 0.17, lx = w * 0.05, p1 = w * 0.2, bx = w * 0.45, sx = w * 0.66, p2 = w * 0.84, dw = w * 0.06, f = phi() * P.DEG, k = TAU / (w * (small ? 0.12 : 0.075));
      const label = (t, x, yy) => { g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText(t, x, yy); };
      // depth runs up to the right; that is the right-hand side for the eye at the right end
      const at = (x, d, u) => [x + d * 0.7 * A, y - d * 0.4 * A - u * A];
      const bar = (x, d, u, c) => { g.strokeStyle = c; g.beginPath(); g.moveTo(...at(x, -d, -u)); g.lineTo(...at(x, d, u)); g.stroke(); };
      const ray = (x) => { g.lineTo(...x); };
      g.fillStyle = '#1b1814'; g.fillRect(0, H * 0.93, w, H * 0.035);
      // paraffin lamp
      g.fillStyle = '#6d5a34'; g.fillRect(lx - 9, y + 16, 18, H * 0.93 - y - 16); g.fillStyle = '#ffd893'; g.beginPath(); g.ellipse(lx, y, 4, 15, 0, 0, TAU); g.fill();
      // prism mounts
      const ring = (x, d, u) => { g.strokeStyle = '#8b8f94'; g.lineWidth = 4; g.beginPath(); for (let q = 0; q <= 48; q++) ray(at(x, 1.25 * Math.cos(q * TAU / 48), 1.25 * Math.sin(q * TAU / 48))); g.stroke(); g.fillStyle = '#4b4f54'; g.fillRect(x - 3, y + A * 1.45, 6, H * 0.93 - y - A * 1.45); g.lineWidth = 3; bar(x, d * 1.15, u * 1.15, '#ededed'); };
      // the block, upright, wires from above and below
      const zx = 0.55, face = (d) => [at(bx - dw, d, 1.9), at(bx + dw, d, 1.9), at(bx + dw, d, -1.9), at(bx - dw, d, -1.9)], poly = (q) => { g.beginPath(); q.forEach((v, i) => g[i ? 'lineTo' : 'moveTo'](...v)); g.closePath(); }, t = TINT[kind.value];
      g.lineWidth = 1; g.strokeStyle = `rgba(${t},.35)`; g.fillStyle = `rgba(${t},.08)`; poly(face(zx)); g.fill(); g.stroke();
      const liquid = kind.value !== 'glass'; if (liquid) { g.fillStyle = `rgba(${t},.28)`; g.fillRect(bx - dw, y - A * 0.75, 2 * dw, A * 1.5); g.strokeStyle = `rgba(${t},.6)`; g.strokeRect(bx - dw, y - A * 0.75, 2 * dw, A * 1.5); }
      g.strokeStyle = '#c78b4c'; g.lineWidth = 3; g.beginPath(); g.moveTo(bx, y - A * 2.45); g.lineTo(bx, y - A * 0.62); g.moveTo(bx, y + A * 0.62); g.lineTo(bx, y + A * 2.35); g.stroke();
      const E = volts.value / 100; if (E > 0) { g.strokeStyle = g.fillStyle = `rgba(150,170,255,${0.35 + 0.6 * E})`; g.lineWidth = 1.2; for (const q of [-1, 0, 1]) { g.beginPath(); g.moveTo(bx, y - A * 0.6); g.quadraticCurveTo(bx + q * 14, y, bx, y + A * 0.6); g.stroke(); } }
      // light
      const c = 'rgba(255,216,147,.75)', st = small ? 4 : 5; g.lineWidth = 1.5;
      for (let x = p1 + 8; x < p2 - 4; x += st) { const q = body() * Math.max(0, Math.min(1, (x - bx + dw) / (2 * dw))) + (x > sx ? strip.value * P.PER_UNIT : 0), [d, u] = P.swing(phi(), q, (x - p1) * k); bar(x, d, u, c); }
      for (let x = p2 + 8; x < w - 4; x += st) { const m = P.through2(phi(), P.swing(phi(), all(), (x - p1) * k)); bar(x, m * Math.cos(f), -m * Math.sin(f), c); }
      g.strokeStyle = 'rgba(255,216,147,.9)'; g.lineWidth = 1; g.beginPath(); g.moveTo(lx + 5, y); g.lineTo(p2, y); g.stroke();
      ring(p1, Math.sin(f), Math.cos(f)); ring(p2, Math.cos(f), -Math.sin(f));
      g.lineWidth = 1; g.strokeStyle = `rgba(${t},.9)`; g.fillStyle = `rgba(${t},.07)`; poly(face(-zx)); g.fill(); g.stroke(); g.beginPath(); face(zx).forEach((v, i) => { g.moveTo(...v); g.lineTo(...face(-zx)[i]); }); g.stroke();
      // strip, held upright, with the pull or push on its ends
      const s = strip.value / 100; g.fillStyle = 'rgba(180,215,225,.22)'; g.strokeStyle = 'rgba(200,230,238,.9)'; poly([at(sx, -0.45, 1.45), at(sx, 0.45, 1.45), at(sx, 0.45, -1.45), at(sx, -0.45, -1.45)]); g.fill(); g.stroke();
      if (Math.abs(s) > 0.004) { g.strokeStyle = g.fillStyle = '#ededed'; g.lineWidth = 2; const l = 7 + 13 * Math.abs(s); for (const v of [-1, 1]) { const a = y + v * (A * 1.75), b = a + v * l, tip = s > 0 ? b : a, back = s > 0 ? -v * 6 : v * 6; g.beginPath(); g.moveTo(sx, a); g.lineTo(sx, b); g.stroke(); g.beginPath(); g.moveTo(sx, tip + (s > 0 ? v * 2 : -v * 2)); g.lineTo(sx - 5, tip + back); g.lineTo(sx + 5, tip + back); g.fill(); } }
      label(small ? 'Prism' : 'First prism', p1, 16); label(small ? SHORT[kind.value] : NAME[kind.value], bx, 16); label('Strip', sx, 16); label(small ? 'Prism' : 'Second prism', p2, 16); if (!small) label('Flame', lx + 4, y - 26);
      // what the eye sees: the flame edge on, between the wire ends
      const r = Math.min((h - H) * 0.44, w * 0.21), cx = w * 0.25, cy = small ? (H + h) / 2 : h - r - 8, pass = P.passed(phi(), all()) + 4e-5, v = (pass / (pass + 0.03)) ** 0.75 * 1.02;
      g.save(); g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.clip(); g.fillStyle = '#060606'; g.fillRect(cx - r, cy - r, 2 * r, 2 * r);
      const q = g.createLinearGradient(cx - r * 0.13, 0, cx + r * 0.13, 0), col = (a) => `rgba(255,${Math.round(205 + 35 * v)},${Math.round(130 + 70 * v)},${a * Math.min(1, v)})`; q.addColorStop(0, col(0)); q.addColorStop(0.35, col(1)); q.addColorStop(0.65, col(1)); q.addColorStop(1, col(0)); g.fillStyle = q; g.fillRect(cx - r * 0.13, cy - r * 0.42, r * 0.26, r * 0.84);
      g.fillStyle = '#2b2623'; g.fillRect(cx - r * 0.17, cy - r, r * 0.34, r * 0.58); g.fillRect(cx - r * 0.17, cy + r * 0.42, r * 0.34, r * 0.6); g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke();
      // directions seen from the eye
      const R = Math.min(w * 0.068, 46); [['Prism 1', Math.sin(f), Math.cos(f), '#ededed'], ['Field', 0, 1, '#96aaff'], ['Prism 2', Math.cos(f), -Math.sin(f), '#ededed']].forEach(([n, d, u, cc], i) => { const x = w * (0.57 + 0.165 * i); g.strokeStyle = '#5a5a5a'; g.lineWidth = 1; g.beginPath(); g.arc(x, cy, R, 0, TAU); g.stroke(); g.strokeStyle = cc; g.lineWidth = 3; g.beginPath(); g.moveTo(x - d * R * 0.85, cy + u * R * 0.85); g.lineTo(x + d * R * 0.85, cy - u * R * 0.85); g.stroke(); label(n, x, cy + R + 20); });
    },
  });
  const graph = ui.plot({ x: 'Voltage, % of full', y: 'Strip, from its zero', xlog: true, ylog: true, ratio: 2.8, minHeight: 210, xlim: [20, 110], ylim: [1, 150],
    series: () => { const p = P.shifts(notes), fit = P.power(p); return Object.keys(NAME).flatMap((k, i) => { const l = fit?.lines.find((q) => q.kind === k); return [{ name: NAME[k], points: p.filter((q) => q.kind === k && q.shift).map((q) => [q.volts, Math.abs(q.shift)]), dots: true, line: false, color: ui.COLORS[i] }, { points: l ? [[25, l.at(25)], [100, l.at(100)]] : [], color: ui.COLORS[i] }]; }); } });

  ui.heading('Between the prisms');
  const kind = ui.choice({ options: NAME, value: 'cs2', onChange: () => { now = 0; held = 0; volts.set(0); strip.set(0); } });
  ui.heading('Prisms', 'The angle of the first prism to the line between the wires. The second is always crossed with it.');
  const turn = ui.choice({ options: [[0, '0\u00b0'], [45, '45\u00b0'], [90, '90\u00b0']], value: '45', onChange: () => { sync(); view.redraw(); } });
  const volts = ui.slider({ label: 'Voltage', min: 0, max: 100, step: 5, value: 0, format: (v) => `${Math.round(v)} %`, tip: 'Kerr gave the length of the sparks, 20 to 25 cm, but no voltage. Full means the most his spark gap allowed.', onInput: () => { held = 0; if (!P.RISE[kind.value]) now = P.settled(kind.value, volts.value); sync(); view.redraw(); } });
  const clock = ui.readout('Time at this voltage');
  const wait = ui.buttons({ 'Wait 30 s': () => { step(30); view.redraw(); } });
  ui.heading('Glass strip', 'A strip of ordinary glass held in the ray, stretched or squeezed along the line between the wires. Its stress also acts on the light, by a known sense, and can undo what happened in the block.');
  const strip = ui.slider({ label: 'Stress', min: -100, max: 100, step: 1, value: 0, format: strain, tip: 'In equal steps of stress. The block has some strain of its own, so the darkest setting without voltage is not exactly none.', onInput: () => view.redraw() });
  ui.buttons({ 'Squeeze 1': () => strip.set(Math.max(-100, strip.value - 1)), 'Stretch 1': () => strip.set(Math.min(100, strip.value + 1)) });
  const b = ui.buttons({ 'Darkest: note it': () => { if (P.passed(phi(), all()) > 0.01) { hint.textContent = 'Not noted: the flame is still bright. Move the strip until it is darkest.'; hint.hidden = false; return; } hint.hidden = true; const n = { kind: kind.value, volts: Math.round(volts.value), strip: Math.round(strip.value) }; notes.push(n); book.add([SHORT[n.kind], `${n.volts} %`, strain(n.strip)]); done(); }, Clear: () => { notes = []; book.clear(); done(); } }, { main: 'Darkest: note it' });
  const hint = ui.text(''); hint.hidden = true; hint.setAttribute('role', 'status');
  const book = ui.table(['Between', 'Voltage', 'Strip']);
  const res = ui.readout('Power of the voltage', 'The effect grows as the voltage to this power. Needs one substance at zero voltage and at three other voltages. Each setting is taken as good to one step of the strip.');
  function sync() { b['Darkest: note it'].disabled = turn.value != 45; wait['Wait 30 s'].disabled = !P.RISE[kind.value]; }
  function step(dt) { held += dt; now = P.follow(now, P.settled(kind.value, volts.value), dt, P.RISE[kind.value]); }
  function done() { b.Clear.disabled = !notes.length; const f = P.power(P.shifts(notes)); res(f ? `${f.v.toFixed(2)} \u00b1 ${f.err.toFixed(2)}` : '-'); if (f) ui.answer(f.v, f.err); graph.redraw(); }
  ui.loop((dt) => { const old = now; step(dt); clock(`${Math.floor(held)} s`); if (Math.abs(now - old) > 1e-4) view.redraw(); });
  sync(); done();
}
