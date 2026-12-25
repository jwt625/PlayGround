import * as P from './michelson-morley-1887.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, SPAN = 200, MID = SPAN / 2; // the eyepiece shows 200 divisions

// colour of the white-light fringes against the distance from the central dark one, in fringes
const COLOUR = (() => {
  const n = 1400, max = 14, out = new Uint8Array((n + 1) * 3), waves = [];
  for (let nm = 400; nm <= 700; nm += 5) waves.push([nm * 1e-9, wavelengthRGB(nm).map((v) => (v / 255) ** 2.2)]);
  const sum = [0, 1, 2].map((k) => waves.reduce((t, w) => t + w[1][k], 0)), lamp = [1, 0.87, 0.62];
  for (let i = 0; i <= n; i++) for (let k = 0; k < 3; k++) {
    const x = (i / n) * max, v = waves.reduce((t, w) => t + w[1][k] * P.fringe(x, w[0]), 0) / sum[k];
    out[i * 3 + k] = 255 * Math.min(1, v * 1.25 * lamp[k]) ** (1 / 2.2);
  }
  return (x) => { const i = Math.min(n, Math.round((Math.abs(x) / max) * n)) * 3; return `rgb(${out[i]},${out[i + 1]},${out[i + 2]})`; };
})();

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  const store = { ours: [], ether: [] };
  let world = 'ours', phase = 'find', m = 0, stone = 0, wire = 40, readings = [], shimmer = 0, helper = 0, clock = 0, dirty = true;
  let offset = (rnd() < 0.5 ? -1 : 1) * (8.5 + 2 * rnd());
  let path = null;                                     // fringe positions of the running turn
  const wind = () => (world === 'ether' ? P.ORBIT : 0);
  const between = (r, x) => { const i = Math.min(15, Math.floor(x)); return r[i] + (r[i + 1] - r[i]) * (x - i); };
  const centre = () => (path ? between(path, Math.max(0, Math.min(16, stone))) : MID + (offset - screw.value) * P.FRINGE) + shimmer;
  let eye = { x: 0, y: 0, r: 1 }, holding = false;

  const view = ui.canvas({
    ratio: 1.85, minHeight: 550, label: 'Eyepiece with coloured fringes and a cross wire; the floating stone with its mirrors and the observer',
    caption: 'Eyepiece: drag the wire. The stone floats on mercury in an iron trough. Mirrors drawn larger than they were.',
    draw(g, w, h) {
      const small = w < 640;
      eye = small ? { x: w / 2, y: 136, r: 116 } : { x: w * 0.205, y: h * 0.47, r: Math.min(w * 0.187, h * 0.4) };
      if (small) stoneView(g, w / 2, h - 168, w / 4.9); else stoneView(g, w * 0.7, h * 0.44, Math.min(w * 0.165, h * 0.262));
      eyepiece(g, eye);
    },
    drag(p) {
      const inside = Math.hypot(p.x - eye.x, p.y - eye.y) < eye.r * 1.15;
      if (p.type === 'down') holding = inside && phase === 'read';
      if (!holding) return;
      wireAt.set(Math.max(0, Math.min(SPAN, MID + ((p.x - eye.x) / eye.r) * MID)));
      if (p.type === 'up') { holding = false; if (p.event.type !== 'pointercancel') note(); }
    },
  });

  function eyepiece(g, { x, y, r }) {
    const c = centre(), k = r / MID;
    g.save(); g.beginPath(); g.arc(x, y, r, 0, TAU); g.clip();
    for (let q = -Math.ceil(r); q < r; q++) { g.fillStyle = COLOUR((q / k + MID - c) / P.FRINGE); g.fillRect(x + q, y - r, 1.5, 2 * r); }
    const e = g.createRadialGradient(x, y, r * 0.55, x, y, r); e.addColorStop(0, 'rgba(0,0,0,0)'); e.addColorStop(1, 'rgba(0,0,0,.72)'); g.fillStyle = e; g.fillRect(x - r, y - r, 2 * r, 2 * r);
    const wx = x + (wire - MID) * k;
    g.strokeStyle = phase === 'read' ? '#fff' : 'rgba(255,255,255,.35)'; g.lineWidth = 3; g.globalAlpha = 0.35; g.beginPath(); g.moveTo(wx, y - r); g.lineTo(wx, y + r); g.stroke();
    g.globalAlpha = 1; g.strokeStyle = '#000'; g.lineWidth = 1; g.beginPath(); g.moveTo(wx, y - r); g.lineTo(wx, y + r); g.moveTo(wx - 12, y); g.lineTo(wx + 12, y); g.stroke();
    g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, r, 0, TAU); g.stroke();
    g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
    g.fillText(phase === 'find' ? 'No turn running' : phase === 'help' ? 'Helper is reading' : m > 16 ? 'Turn complete' : `Mark ${m % 16 || 16}, reading ${m + 1} of 17`, x, y + r + 19); g.textAlign = 'left';
  }

  function stoneView(g, cx, cy, S) {
    const tilt = 0.5, ct = Math.cos(tilt), X = (x) => cx + S * x, Y = (y, z) => cy + S * (y * Math.sin(tilt) - z * ct);
    const poly = (pts, fill, line) => { g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo : g.moveTo).call(g, X(p[0]), Y(p[1], p[2]))); g.closePath(); if (fill) { g.fillStyle = fill; g.fill(); } if (line) { g.strokeStyle = line; g.stroke(); } };
    const ring = (r, z, a0 = 0, a1 = TAU) => { g.ellipse(X(0), Y(0, z), S * r, S * r * Math.sin(tilt), 0, a0, a1); };
    const drum = (r, z0, z1, side, top, line) => { g.beginPath(); ring(r, z0, 0, Math.PI); g.lineTo(X(-r), Y(0, z1)); g.ellipse(X(0), Y(0, z1), S * r, S * r * Math.sin(tilt), 0, Math.PI, 0, true); g.closePath(); const q = g.createLinearGradient(X(-r), 0, X(r), 0); q.addColorStop(0, side[0]); q.addColorStop(0.4, side[1]); q.addColorStop(1, side[0]); g.fillStyle = q; g.fill(); g.strokeStyle = line; g.stroke(); g.beginPath(); ring(r, z1); g.fillStyle = top; g.fill(); g.stroke(); };
    g.lineWidth = 1;
    const a = -(TAU * stone) / 16, ca = Math.cos(a), sa = Math.sin(a), turn = (u, v, z) => [u * ca - v * sa, u * sa + v * ca, z];
    // floor: walking circle, and the direction of the motion
    g.strokeStyle = '#242424'; g.beginPath(); ring(1.75, -1.05); g.stroke();
    const face = Math.PI / 2 + a, px = 1.62 * Math.cos(face), py = 1.62 * Math.sin(face);
    const man = () => person(g, X(px), Y(py, -1.05), Y(py, 0.62), S, px);
    if (py < 0) man();
    // brick pier
    drum(0.62, -1.05, -0.3, ['#241a16', '#4d382f'], '#2b2b2b', '#5b463c');
    g.strokeStyle = 'rgba(0,0,0,.45)'; for (let i = 1; i < 6; i++) { g.beginPath(); ring(0.62, -1.05 + i * 0.125, 0, Math.PI); g.stroke(); }
    // trough, mercury, float
    drum(0.86, -0.3, -0.03, ['#1d1f21', '#4a4e52'], '#3a3d40', '#74797e');
    g.beginPath(); ring(0.83, -0.03); g.fillStyle = '#b9bfc4'; g.fill(); g.beginPath(); ring(0.775, -0.03); g.fillStyle = '#5a4630'; g.fill();
    drum(0.765, -0.03, 0.04, ['#46351f', '#8a6d47'], '#6b5334', '#8a6d47');
    // sixteen marks on the trough
    for (let i = 0; i < 16; i++) { const q = Math.PI / 2 - (TAU * i) / 16, on = i === Math.round(stone) % 16; g.fillStyle = on ? '#fff' : '#a3a3a3'; const u = X(0.86 * Math.cos(q)), v = Y(0.86 * Math.sin(q), -0.1); if (Math.sin(q) > -0.05) g.fillRect(u - 1, v, on ? 3 : 1.5, 8); }
    // stone
    const H = 0.75, z0 = 0.04, z1 = 0.34, cor = [[-H, -H], [H, -H], [H, H], [-H, H]];
    for (let i = 0; i < 4; i++) {
      const p = cor[i], q = cor[(i + 1) % 4], n = turn((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 0);
      if (n[1] <= 0) continue;
      const l = 62 + 46 * (n[1] / H) - 22 * (n[0] / H); poly([turn(...p, z0), turn(...q, z0), turn(...q, z1), turn(...p, z1)], `rgb(${l},${l * 0.97},${l * 0.9})`, '#8f8b82');
    }
    poly(cor.map((p) => turn(...p, z1)), '#8d8980', '#c4c0b6');
    for (let i = 0; i < 70; i++) { const p = turn(((i * 0.6180339) % 1 - 0.5) * 1.44, ((i * 0.7548776) % 1 - 0.5) * 1.44, z1); g.fillStyle = i % 2 ? 'rgba(0,0,0,.18)' : 'rgba(255,255,255,.13)'; g.fillRect(X(p[0]), Y(p[1], p[2]), 2, 1); }
    // light: the lamp, the two folded arms along the diagonals, the way to the telescope
    const zl = z1 + 0.1, D = 0.6, off = [-0.12, -0.04, 0.04, 0.12], line = (p, q) => { const s = turn(...p, zl), t = turn(...q, zl); g.beginPath(); g.moveTo(X(s[0]), Y(s[1], s[2])); g.lineTo(X(t[0]), Y(t[1], t[2])); g.stroke(); };
    const corner = (k, o) => { const s = Math.SQRT1_2, [u, v] = [[1, 1], [-1, 1], [-1, -1], [1, -1]][k]; return [u * D - v * o * 1.0 * s * 1.4, v * D + u * o * s * 1.4]; };
    const lampAt = [-0.82, 0.2], teleAt = [0.2, 0.86];
    g.save(); g.lineWidth = Math.max(1, S * 0.012); g.shadowBlur = 0;
    for (const k of [0, 1]) for (let i = 0; i < 4; i++) {
      g.strokeStyle = k ? 'rgba(255,226,150,.85)' : 'rgba(255,244,205,.85)';
      line(corner(k, off[i]), corner(k + 2, -off[i])); if (i < 3) line(corner(k + 2, -off[i]), corner(k, off[i + 1]));
    }
    g.strokeStyle = 'rgba(255,226,150,.9)'; g.lineWidth *= 1.8; line(lampAt, [0, 0]); line([0, 0], teleAt); g.restore();
    // standing parts, far ones first
    const parts = [];
    for (let k = 0; k < 4; k++) for (const o of off) { const [u, v] = corner(k, o * 1.05), p = turn(u, v, 0); parts.push([p[1], () => { const x = X(p[0]), y = Y(p[1], zl), r = S * 0.05; const an = Math.atan2(p[1], p[0]); g.save(); g.translate(x, y); g.fillStyle = '#2a2a2a'; g.fillRect(-1.5, 0, 3, S * 0.09); g.beginPath(); g.ellipse(0, 0, r * (0.35 + 0.65 * Math.abs(Math.sin(an))), r, 0, 0, TAU); g.fillStyle = Math.sin(an) < 0 ? '#e9ecee' : '#6d7276'; g.fill(); g.strokeStyle = '#26282a'; g.stroke(); g.restore(); }]); }
    parts.push([0.001, () => { const s = [turn(-0.06, -0.06, 0), turn(0.06, 0.06, 0)]; poly([[...s[0].slice(0, 2), z1], [...s[1].slice(0, 2), z1], [...s[1].slice(0, 2), z1 + 0.18], [...s[0].slice(0, 2), z1 + 0.18]], 'rgba(170,205,225,.55)', '#dfeaf0'); }]);
    const lp = turn(...lampAt, 0), tp = turn(...teleAt, 0), tq = turn(teleAt[0], teleAt[1] - 0.3, 0);
    parts.push([lp[1], () => { const x = X(lp[0]), y = Y(lp[1], z1); g.fillStyle = '#8a6d3a'; g.fillRect(x - S * 0.04, y - S * 0.06, S * 0.08, S * 0.1); g.fillStyle = 'rgba(200,215,225,.25)'; g.fillRect(x - S * 0.03, y - S * 0.27, S * 0.06, S * 0.21); g.fillStyle = '#ffe9b0'; g.beginPath(); g.ellipse(x, y - S * 0.12, S * 0.018, S * 0.05, 0, 0, TAU); g.fill(); }]);
    parts.push([tp[1], () => { g.lineCap = 'butt'; g.strokeStyle = '#caa75e'; g.lineWidth = S * 0.075; g.beginPath(); g.moveTo(X(tq[0]), Y(tq[1], zl)); g.lineTo(X(tp[0]), Y(tp[1], zl)); g.stroke(); g.strokeStyle = '#7f6532'; g.lineWidth = S * 0.05; g.beginPath(); g.moveTo(X(tp[0]), Y(tp[1], zl)); g.lineTo(X(tp[0] * 1.09), Y(tp[1] * 1.09, zl)); g.stroke(); g.lineWidth = 1; }]);
    parts.sort((p, q) => p[0] - q[0]).forEach((p) => p[1]());
    if (py >= 0) man();
    // arrow of the Earth's motion on the floor, along one arm of the stone at the first mark, where the expected shift is largest
    const ax = X(-1.55), ay = Y(1.55, -1.05), ux = S * 0.35, uy = -S * 0.35 * Math.sin(tilt); g.strokeStyle = g.fillStyle = '#a3a3a3'; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(ax - ux, ay - uy); g.lineTo(ax + ux, ay + uy); g.stroke(); g.save(); g.translate(ax + ux, ay + uy); g.rotate(Math.atan2(uy, ux)); g.beginPath(); g.moveTo(8, 0); g.lineTo(-3, -5); g.lineTo(-3, 5); g.fill(); g.restore();
    g.textAlign = 'center'; g.fillText("Earth's motion", ax, ay - uy + 18); g.textAlign = 'left'; g.lineWidth = 1;
  }
  // the observer: a plain figure 1.67 m tall, seen as a silhouette, bending to the eyepiece
  function person(g, x, foot, head, S, side) {
    const H = foot - head, lean = -Math.sign(side || 1) * Math.min(1, Math.abs(side)) * H * 0.1, step = phase === 'read' && Math.abs(stone - Math.round(stone)) > 0.02 || phase === 'help' ? Math.sin(stone * 9) * H * 0.05 : H * 0.025;
    g.save(); g.fillStyle = 'rgba(38,40,43,.93)'; g.strokeStyle = '#7d8186'; g.lineWidth = 1; g.lineJoin = 'round';
    g.beginPath(); g.moveTo(x - H * 0.075, foot - H * 0.5); g.lineTo(x - H * 0.055 - step, foot); g.lineTo(x - H * 0.01 - step, foot); g.lineTo(x, foot - H * 0.42); g.lineTo(x + H * 0.01 + step, foot); g.lineTo(x + H * 0.055 + step, foot); g.lineTo(x + H * 0.075, foot - H * 0.5); g.closePath(); g.fill(); g.stroke();
    g.beginPath(); g.moveTo(x - H * 0.095, foot - H * 0.4); g.lineTo(x - H * 0.115 + lean * 0.7, foot - H * 0.78); g.quadraticCurveTo(x + lean * 0.8, foot - H * 0.87, x + H * 0.115 + lean * 0.7, foot - H * 0.78); g.lineTo(x + H * 0.095, foot - H * 0.4); g.closePath(); g.fill(); g.stroke();
    g.beginPath(); g.ellipse(x + lean, foot - H * 0.92, H * 0.055, H * 0.07, 0, 0, TAU); g.fill(); g.stroke(); g.restore();
  }

  // results
  const turns = () => store[world];
  const curve = (s, n = 64) => Array.from({ length: n + 1 }, (_, i) => [(8 * i) / n, (s / 2) * Math.cos((TAU * i) / n)]);
  const plot = ui.plot({ x: 'Mark (opposite marks averaged)', y: 'Shift, fringe', xlim: [-0.3, 8.3], ylim: [-0.25, 0.25], ratio: 2.7, minHeight: 230, label: 'Fringe shift over half a turn, steady drift removed, with the expected curve and yours',
    series: () => {
      const t = turns(), f = t.length ? P.fold(t) : [];
      return [{ name: 'Expected', color: '#8a8a8a', dash: true, points: curve(P.expected(P.ORBIT)) }, { name: 'Your curve', color: ui.COLORS[1], points: curve(limit.value) },
        { name: 'Readings', color: ui.COLORS[0], dots: true, line: false, points: f.length ? [...f, [8, f[0][1], f[0][2]]] : [] }];
    } });

  ui.heading('Fringes', 'The screw moves one of the mirrors. Coloured fringes in white light appear only where the two arms are equal to within a few wavelengths; the darkest marks exact equality.');
  const screw = ui.slider({ label: 'Mirror screw', min: -14, max: 14, step: 0.05, value: 0, unit: 'fringes', format: (v) => v.toFixed(1), onInput: () => { dirty = true; check(); } });
  const wireAt = ui.slider({ label: 'Cross wire', min: 0, max: SPAN, step: 0.5, value: wire, format: (v) => v.toFixed(1), tip: 'Read on the divided head of the micrometer screw. One fringe is 50 divisions. After each reading the screw is spun, so that you set the wire afresh.', onInput: (v) => { wire = v; dirty = true; } });
  const go = ui.buttons({ 'Start the turn': start, 'Note reading': note, 'Helper reads five turns': help }, { main: 'Note reading' });
  const steady = ui.readout('Steady drift', 'The fringes creep as the temperature changes. A straight line through each turn is taken out before anything is plotted.');

  ui.heading('Readings');
  const book = ui.table(['Turn', 'Read by', 'Drift', 'Shift, fringe'], { empty: 'No complete turn yet' });
  const fitted = ui.readout('Fit to all turns', 'Size of the shift between the two arms being along and across the motion. The error is one standard error, from the scatter.');

  ui.heading('What do you still allow?', 'Judge it as they had to: how large a shift could hide in the scatter of your points? A common choice is two standard errors beyond the fit.');
  const limit = ui.slider({ label: 'Your curve', min: 0, max: 0.45, step: 0.005, value: 0.3, unit: 'fringe', format: (v) => v.toFixed(3) + ' fringe', onInput: judge });
  const away = ui.readout('Beyond the fit'), asWind = ui.readout('Ether wind', 'The wind that would cause the shift of your curve. The Earth moves round the Sun at about 30 km/s.');
  const say = ui.buttons({ 'This is the largest shift I allow': () => ui.answer(limit.value, null) }, { main: 'This is the largest shift I allow' })['This is the largest shift I allow'];

  ui.heading('World', 'The second choice shows what the instrument would have read if the Earth moved through an ether at rest, at its orbital speed. Those readings are kept apart.');
  ui.choice({ options: { ours: 'As it is', ether: 'With an ether wind' }, value: world, onChange(k) { world = k; stop(); paint(); } });

  function check() { go['Start the turn'].disabled = phase !== 'find' || Math.abs(offset - screw.value) > 0.7; go['Note reading'].disabled = phase !== 'read'; go['Helper reads five turns'].disabled = phase !== 'find' || !turns().length; screw.enable(phase === 'find'); wireAt.enable(phase === 'read'); }
  function stop() { if (path && phase !== 'find') settle(); phase = 'find'; helper = 0; readings = []; path = null; m = 0; stone = 0; dirty = true; check(); }
  function settle() { const c = path[16] ?? MID; offset = screw.value + (c - MID) / P.FRINGE; if (Math.abs(offset - screw.value) > 0.6) offset = screw.value + 0.3 * (rnd() - 0.5); }
  function start() { path = P.turnOfFringe(rnd, wind(), MID + (offset - screw.value) * P.FRINGE); m = 0; stone = 0; readings = []; phase = 'read'; spin(); check(); dirty = true; }
  function spin() { wireAt.set(Math.max(4, Math.min(SPAN - 4, MID + (rnd() < 0.5 ? -1 : 1) * (45 + 45 * rnd())))); }
  function note() {
    if (phase !== 'read' || Math.abs(stone - m) > 0.02) return;
    readings.push(wire); m++;
    if (m > 16) { const f = finish(readings, 'you'); settle(); stop(); return f; }
    spin(); dirty = true; if (ui.calm) stone = m;
  }
  function finish(r, by) { const f = P.fitTurn(r); f.by = by; turns().push(f); paint(); return f; }
  function help() { helper = 5; phase = 'help'; next(); check(); }
  function next() { path = P.turnOfFringe(rnd, wind(), MID + 8 * rnd.normal()); stone = 0; wire = path[0]; if (ui.calm) stone = 16; }
  function judge() {
    const t = turns(), c = t.length ? P.combine(t) : null, v = limit.value;
    away(c ? `${((v - Math.abs(c.shift)) / c.err).toFixed(1)} standard errors` : '-'); asWind(`${(P.windFor(v) / 1000).toFixed(1)} km/s`);
    say.disabled = world !== 'ours' || t.length < 1; plot.redraw();
  }
  function paint() {
    const t = turns(); book.clear(); t.forEach((f, i) => book.add([i + 1, f.by, f.drift.toFixed(1), f.shift.toFixed(3)]));
    const c = t.length ? P.combine(t) : null; fitted(c ? `${c.shift.toFixed(3)} \u00b1 ${c.err.toFixed(3)} fringe` : '-');
    steady(t.length ? `${t.at(-1).drift.toFixed(1)} divisions a turn` : '-'); judge(); check();
  }
  paint();

  ui.loop((dt) => {
    clock += dt;
    if (!ui.calm && clock > 0.05) { shimmer += (0.9 * rnd.normal() - shimmer) * 0.25; clock = 0; dirty = true; }
    if (phase === 'read' && stone < m) { stone = Math.min(m, stone + dt * 1.6); dirty = true; }
    if (phase === 'help') {
      stone = Math.min(16, stone + dt * 6.5); wire = between(path, stone); dirty = true;
      if (stone >= 16) { finish(path.map((x) => x + rnd.normal()), 'helper'); if (--helper) next(); else { settle(); stop(); } }
    }
    if (dirty) { dirty = false; view.redraw(); }
  });
}
