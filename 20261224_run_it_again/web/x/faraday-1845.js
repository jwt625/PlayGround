import * as P from './faraday-1845.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, G = P.DEG, NAME = { heavy: 'Heavy glass', flint: 'Flint glass', salt: 'Rock salt', water: 'Water', air: 'Air' };
const TINT = { heavy: '190,180,120', flint: '170,200,205', salt: '215,205,200', water: '70,140,175', air: null };
const COL = P.NM.map((l, i) => wavelengthRGB(l).map((v) => v * P.GLOW[i])), OPEN = [0, 1, 2].map((c) => COL.reduce((s, q) => s + q[c], 0));
const signed = (v, d = 1) => (v < 0 ? '\u2212' : '') + Math.abs(v).toFixed(d);

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), zero = Math.round(8 * (rnd() - 0.5) * 10) / 10 + 0.05; let flick = 0, wayNow = 0, notes = [], hold = null, last = 0;
  const a = () => dial.value - zero, theta = (nm) => P.turn(kind.value, +pieces.value, wayNow, nm);

  const view = ui.canvas({
    ratio: 1.8, minHeight: 500, label: 'Lamp, reflecting glass, electromagnet with the sample, eyepiece; the lamp as seen through it; the dial',
    caption: 'Above: the bench, not to scale; the angle at the glass sheet is not true. The bars across the ray show the direction in which the light swings. Below: the lamp through the eyepiece, and its dial. Drag the dial.',
    draw(g, w, h) {
      const H = h * 0.56, small = w < 560, ay = H * 0.36, A = H * 0.13, px = w * (small ? 0.16 : 0.15), ex = w * 0.86, two = +pieces.value === 2, half = w * (two ? 0.17 : 0.095), mx = w * 0.5, g0 = mx - half, g1 = mx + half, th = theta(589) * G, air = kind.value === 'air';
      g.fillStyle = '#1d1712'; g.fillRect(0, H * 0.93, w, H * 0.05);
      // lamp and the sheet of glass that polarises by reflection at 56.3 degrees; both lie in a level plane, so the light swings upright
      const d = Math.min(H * 0.34, (px - 24) / 1.077), lx = px - 1.077 * d, ly = ay + 0.415 * d; g.fillStyle = '#6d5a34'; g.fillRect(lx - 8, ly + 14, 16, H * 0.93 - ly - 14); g.fillRect(lx - 17, H * 0.89, 34, H * 0.04); g.strokeStyle = 'rgba(220,225,225,.5)'; g.lineWidth = 1; g.strokeRect(lx - 7, ly - 22, 14, 36);
      g.fillStyle = '#ffd893'; g.beginPath(); g.moveTo(lx, ly - 18); g.quadraticCurveTo(lx + 8, ly, lx, ly + 11); g.quadraticCurveTo(lx - 8, ly, lx, ly - 18); g.fill();
      g.fillStyle = 'rgba(180,215,225,.28)'; g.strokeStyle = 'rgba(200,230,238,.9)'; g.beginPath(); const u = H * 0.075; [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([q, v], i) => g[i ? 'lineTo' : 'moveTo'](px + q * u * 1.38, ay - q * u * 0.28 + v * H * 0.12)); g.closePath(); g.fill(); g.stroke(); g.fillStyle = '#4b4f54'; g.fillRect(px - 3, ay + H * 0.12, 6, H * 0.81 - ay);
      g.strokeStyle = 'rgba(255,216,147,.85)'; g.lineWidth = 3; g.beginPath(); g.moveTo(lx + 4, ly - 2); g.lineTo(px, ay); g.stroke();
      // electromagnet: two upright cores joined below, coils, poles just under the ray
      const pt = ay + A * 1.25, cw = Math.min(w * 0.07, 62), c0 = g0 + cw * 0.1, c1 = g1 - cw * 0.1; g.fillStyle = '#4b4f54'; g.fillRect(c0 - cw / 2, H * 0.84, c1 - c0 + cw, H * 0.09); for (const c of [c0, c1]) { g.fillStyle = '#5c6167'; g.fillRect(c - cw / 2, pt, cw, H * 0.85 - pt); g.fillStyle = '#8a5a2e'; const y0 = pt + H * 0.09, y1 = H * 0.82; g.fillRect(c - cw * 0.66, y0, cw * 1.32, y1 - y0); g.strokeStyle = '#4c2f16'; g.lineWidth = 1; for (let y = y0 + 3; y < y1; y += 5) { g.beginPath(); g.moveTo(c - cw * 0.66, y); g.lineTo(c + cw * 0.66, y - 2); g.stroke(); } }
      g.textAlign = 'center'; if (wayNow) { g.font = '600 14px system-ui, sans-serif'; g.fillStyle = '#ededed'; g.fillText(wayNow > 0 ? 'S' : 'N', c0, pt + H * 0.065); g.fillText(wayNow > 0 ? 'N' : 'S', c1, pt + H * 0.065); g.font = '13px system-ui, sans-serif'; }
      // sample lying on the poles, drawn as a box
      const zx = A * 0.75, zy = A * 0.45, box = (y0, y1, front) => { if (air) return; const t = TINT[kind.value], top = (y) => y; g.strokeStyle = `rgba(${t},.9)`; g.lineWidth = 1; if (!front) { g.fillStyle = `rgba(${t},.1)`; g.strokeStyle = `rgba(${t},.35)`; g.fillRect(g0 + zx, y0 - zy, g1 - g0, y1 - y0); g.strokeRect(g0 + zx, y0 - zy, g1 - g0, y1 - y0); return; } g.fillStyle = `rgba(${t},.16)`; g.fillRect(g0 - zx, y0 + zy, g1 - g0, y1 - y0); g.strokeRect(g0 - zx, y0 + zy, g1 - g0, y1 - y0); g.beginPath(); for (const x of [g0, g1]) for (const y of [y0, y1]) { g.moveTo(x - zx, top(y) + zy); g.lineTo(x + zx, y - zy); } if (two) { g.moveTo(mx - zx, y0 + zy); g.lineTo(mx - zx, y1 + zy); } g.stroke(); };
      box(ay - A * 0.62, ay + A * 0.7, false);
      if (wayNow) { g.strokeStyle = 'rgba(150,170,255,.6)'; g.fillStyle = 'rgba(150,170,255,.9)'; g.lineWidth = 1.2; for (const q of [0.5, 0.9, 1.35]) { const y = pt - (pt - ay) * q * 1.33; g.beginPath(); g.moveTo(c0, pt); g.bezierCurveTo(c0, y, c1, y, c1, pt); g.stroke(); const yy = pt + (y - pt) * 0.75, s = -wayNow * 5; g.beginPath(); g.moveTo(mx + s, yy); g.lineTo(mx - s, yy - 4); g.lineTo(mx - s, yy + 4); g.fill(); } }
      // light: bars across the ray. Depth runs up to the right; the observer on the right sees it as his right-hand side
      const bar = (x, ang, amp, c) => { const D = Math.cos(ang) * amp, Y = -Math.sin(ang) * amp; g.strokeStyle = c; g.beginPath(); g.moveTo(x - D * 0.75, ay + D * 0.45 + Y); g.lineTo(x + D * 0.75, ay - D * 0.45 - Y); g.stroke(); };
      g.lineWidth = 1.6; const angle = (x) => th * Math.max(0, Math.min(1, (x - g0) / (g1 - g0)));
      for (let x = px + 12; x < ex - 8; x += small ? 5 : 7) bar(x, angle(x) - TAU / 4, A * 0.92 * Math.cos((x - px) * TAU / (w * 0.11)), 'rgba(255,216,147,.62)');
      const an = a() * G, amp = A * 0.92 * Math.sin((theta(589) - a()) * G); for (let x = ex + 6; x < w - 4; x += small ? 5 : 7) bar(x, an, amp * Math.cos((x - px) * TAU / (w * 0.11)), 'rgba(255,216,147,.62)');
      g.strokeStyle = 'rgba(255,216,147,.9)'; g.lineWidth = 1; g.beginPath(); g.moveTo(px, ay); g.lineTo(ex, ay); g.stroke();
      box(ay - A * 0.62, ay + A * 0.7, true);
      // eyepiece ring with its open direction
      const ring = (r) => { g.beginPath(); for (let q = 0; q <= 40; q++) { const c = Math.cos(q * TAU / 40) * r, s = Math.sin(q * TAU / 40) * r; g[q ? 'lineTo' : 'moveTo'](ex + c * 0.75, ay - c * 0.45 - s); } g.stroke(); }; g.strokeStyle = '#c0a878'; g.lineWidth = 5; ring(A * 1.25); g.lineWidth = 3; bar(ex, an, A * 1.2, '#ededed'); g.fillStyle = '#6d5a34'; g.fillRect(ex - 4, ay + A * 1.35, 8, H * 0.93 - ay - A * 1.35);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Lamp', lx + 16, H * 0.86); g.textAlign = 'center'; g.fillText('Eyepiece', ex, Math.max(14, ay - A * 1.95)); g.fillText(`${NAME[kind.value]}, ${two ? 4 : 2} inches`, mx, Math.max(14, ay - A * 1.95)); if (!small) g.fillText('Glass sheet', px, Math.max(14, ay - A * 1.95));
      // through the eyepiece
      const r = Math.min((h - H) * 0.43, w * 0.215), cy = h - r - 10, cx = w * 0.27, k = P.NM.map((l) => P.passed(theta(l), a()) + P.FLOOR), rgb = [0, 1, 2].map((c) => COL.reduce((s, q, i) => s + q[c] * k[i], 0) / OPEN[c]), tone = rgb.map((v, c) => { const q = v * (1 + flick); return [255, 226, 160][c] * (q / (q + 0.012)) ** 0.7; });
      g.save(); g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.clip(); g.fillStyle = '#070706'; g.fillRect(cx - r, cy - r, 2 * r, 2 * r); const c = `rgb(${tone.map(Math.round)})`, dim = `rgb(${tone.map((v) => Math.round(v * 0.13 + 6))})`; g.fillStyle = dim; g.fillRect(cx - r * 0.3, cy - r * 0.75, r * 0.6, r * 1.6); g.fillStyle = c; g.beginPath(); g.moveTo(cx, cy - r * 0.62); g.bezierCurveTo(cx + r * 0.1, cy - r * 0.25, cx + r * 0.24, cy, cx + r * 0.17, cy + r * 0.42); g.lineTo(cx - r * 0.17, cy + r * 0.42); g.bezierCurveTo(cx - r * 0.24, cy, cx - r * 0.1, cy - r * 0.25, cx, cy - r * 0.62); g.fill(); g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke();
      // dial
      const dx = w * 0.73; g.fillStyle = '#17130d'; g.beginPath(); g.arc(dx, cy, r, 0, TAU); g.fill(); g.strokeStyle = '#c0a878'; g.stroke(); g.fillStyle = '#d6c19a'; g.textAlign = 'center'; g.font = '12px system-ui, sans-serif';
      for (let q = -90; q <= 90; q += 2) { const s = Math.sin(q * G), t = -Math.cos(q * G), l = q % 10 ? 0.05 : 0.1; g.lineWidth = q % 10 ? 0.7 : 1.3; g.beginPath(); g.moveTo(dx + s * r, cy + t * r); g.lineTo(dx + s * r * (1 - l), cy + t * r * (1 - l)); g.stroke(); if (q % 30 === 0) g.fillText(signed(q, 0), dx + s * r * 0.79, cy + t * r * 0.79 + 4); }
      const s = Math.sin(dial.value * G), t = -Math.cos(dial.value * G); g.strokeStyle = '#ededed'; g.lineWidth = 2; g.beginPath(); g.moveTo(dx - s * r * 0.25, cy - t * r * 0.25); g.lineTo(dx + s * r * 0.97, cy + t * r * 0.97); g.stroke(); g.fillStyle = '#c0a878'; g.beginPath(); g.arc(dx, cy, r * 0.09, 0, TAU); g.fill(); g.fillStyle = '#ededed'; g.font = '15px system-ui, sans-serif'; g.fillText(`${signed(Math.round(dial.value * 2) / 2)}\u00b0`, dx, cy + r * 0.45);
    },
    grab: (p) => { const r = Math.min(p.h * 0.44 * 0.43, p.w * 0.215); return Math.hypot(p.x - p.w * 0.73, p.y - (p.h - r - 10)) < r * 1.1; },
    drag(p) {
      const r = Math.min(p.h * 0.44 * 0.43, p.w * 0.215), cy = p.h - r - 10, x = p.x - p.w * 0.73, y = p.y - cy, q = Math.atan2(x, -y) / G; if (p.type === 'down') { hold = Math.hypot(x, y) < r * 1.1; last = q; return; } if (p.type === 'up') { hold = false; return; }
      if (hold) { let d = q - last; if (d > 180) d -= 360; if (d < -180) d += 360; dial.set(Math.max(-75, Math.min(75, dial.value + d))); last = q; }
    },
  });

  ui.heading('In the ray');
  const kind = ui.choice({ options: NAME, value: 'heavy', onChange: () => view.redraw() });
  const pieces = ui.choice({ options: [[1, '2 inches'], [2, '4 inches']], value: '1', onChange: () => view.redraw() });
  ui.heading('Magnet', 'Five pairs of Grove cells drove it. N marks the pole that seeks north. The field follows the ray through the sample.');
  const way = ui.choice({ options: { off: 'Off', on: 'On', back: 'Reversed' }, value: 'off' });
  ui.heading('Eyepiece', 'The zero of the dial is not exactly the dark position; find it with the magnet off. Clockwise counts as positive.');
  const dial = ui.slider({ label: 'Dial', min: -75, max: 75, step: 0.1, value: 14, format: (v) => `${signed(Math.round(v * 2) / 2)}\u00b0`, onInput: () => view.redraw() });
  ui.buttons({ '\u2212 0.5\u00b0': () => dial.set(Math.max(-75, dial.value - 0.5)), '+ 0.5\u00b0': () => dial.set(Math.min(75, dial.value + 0.5)) });
  const b = ui.buttons({
    'Darkest: note it': () => { const s = { off: 0, on: 1, back: -1 }[way.value], n = { kind: kind.value, pieces: +pieces.value, way: s, dial: Math.round(dial.value * 2) / 2 }; notes.push(n); book.add([NAME[n.kind], n.pieces * 2, s ? (s > 0 ? 'on' : 'reversed') : 'off', signed(n.dial)]); done(); },
    Clear: () => { notes = []; book.clear(); done(); },
  }, { main: 'Darkest: note it' });
  const book = ui.table(['In the ray', 'Inches', 'Magnet', 'Dial']);
  ui.heading('Turning for 2 inches', 'From all your notes together: one zero for the dial and one turning for each substance.');
  const out = Object.fromEntries(Object.entries(NAME).filter(([k]) => k !== 'air').map(([k, n]) => [k, ui.readout(n)])), rel = ui.readout('Heavy glass over water');
  function done() { b.Clear.disabled = !notes.length; const s = P.solve(notes), r = P.against(s); for (const k in out) out[k](s?.by[k] ? `${signed(s.by[k].turn)}\u00b0 \u00b1 ${s.by[k].err.toFixed(1)}\u00b0` : '-'); rel(r ? `${r.v.toFixed(1)} \u00b1 ${r.err.toFixed(1)}` : '-'); if (r) ui.answer(r.v, r.err); }

  let shown = 0;
  ui.loop((dt, t) => {
    const want = { off: 0, on: 1, back: -1 }[way.value]; flick += (-flick / 0.15 + 0.35 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3))) * dt; if (wayNow !== want) { wayNow = Math.abs(want - wayNow) < 0.02 ? want : wayNow + (want - wayNow) * Math.min(1, dt * 14); view.redraw(); } else if (t - shown > 0.07) { shown = t; view.redraw(); }
  });
  done();
}
