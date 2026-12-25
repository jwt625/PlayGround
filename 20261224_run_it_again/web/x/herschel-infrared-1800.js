import * as P from './herschel-infrared-1800.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, G = P.DEG, PACE = 1.5, X0 = -2.8, X1 = 2.2; // minutes per second; ends of the paper, inches
const LOW = 41, HIGH = 61, TUBE = 3.5; // scale of the thermometers; minutes to take up two thirds of a change
const inch = (x) => `${Math.abs(x).toFixed(2)} in ${Math.abs(x) < 0.005 ? 'at the edge' : x > 0 ? 'beyond' : 'before'}`;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), wander = (v, sd, tau, dt) => v * Math.exp(-dt / tau) + sd * Math.sqrt(1 - Math.exp(-2 * dt / tau)) * rnd.normal();
  let room = 47 + rnd.normal(), base = room, air = [0, 0, 0], sun = 0, slip = 0, T = [room, room, room], since = 0, runs = [], best = null;

  // the spectrum as a strip, one pixel per hundredth of an inch
  const strip = document.createElement('canvas'); strip.width = 500; strip.height = 64; { const g = strip.getContext('2d'), im = g.createImageData(500, 64); for (let i = 0; i < 500; i++) { const nm = P.colourAt(X0 + (i + 0.5) / 100), c = nm && nm > 380 && nm < 750 ? wavelengthRGB(nm, nm > 640 ? Math.max(0, 1 - (nm - 640) / 75) : 1) : [0, 0, 0]; for (let j = 0; j < 64; j++) { const v = Math.min(1, 1.5 * (1 - Math.abs((j - 31.5) / 32) ** 3)), o = 4 * (j * 500 + i); im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 235 * v * Math.min(1, Math.max(...c) / 60); } } g.putImageData(im, 0, 0); }

  const lay = (w, h) => { const side = Math.max(96, w * 0.17), k = (w - side) / (X1 - X0), r = P.BALL * k, y = h - 44 - Math.max(r, 24) - 8; return { side, k, r, y, X: (x) => (x - X0) * k }; };
  function glass(g, x, y, r, top, t, wide) { // one thermometer: ball at (x, y), scale upwards
    const y0 = y - r - 12, Y = (d) => y0 - (d - LOW) / (HIGH - LOW) * (y0 - top), s = wide ? 26 : 21;
    g.fillStyle = '#c9bfa6'; g.fillRect(x - s, top - 10, 2 * s, y0 - top + 14); g.fillStyle = '#3a352c'; g.strokeStyle = '#3a352c'; g.textAlign = 'left'; g.font = `${wide ? 12 : 11}px system-ui, sans-serif`;
    for (let q = LOW * 2; q <= HIGH * 2; q++) { const d = q / 2, l = q % 10 === 0 ? 13 : q % 2 ? 4 : 8; g.lineWidth = q % 10 ? 0.8 : 1.4; g.beginPath(); g.moveTo(x - 5, Y(d)); g.lineTo(x - 5 - l, Y(d)); g.stroke(); if (q % 10 === 0) g.fillText(d, x + 6, Y(d) + 4); }
    g.fillStyle = '#efece2'; g.fillRect(x - 3.5, top - 6, 7, y - top); g.strokeStyle = '#7d7768'; g.lineWidth = 1; g.strokeRect(x - 3.5, top - 6, 7, y - top - r + 4); g.fillStyle = '#30343a'; g.fillRect(x - 2, Y(t), 4, y - Y(t));
  }
  const stand = ui.canvas({
    ratio: 2, minHeight: 440, label: 'Paper with the spectrum, the exposed thermometer and two others in the shade',
    caption: 'The paper on the stand. Lines half an inch apart; the end of the visible red is kept on the first. Drag the thermometer.',
    draw(g, w, h) {
      const L = lay(w, h), { k, r, y, X, side } = L, W = w - side, b = Math.max(r, 24), x = X(spot.value), top = 26;
      g.fillStyle = '#1b1a17'; g.fillRect(0, 0, W, h); g.fillStyle = '#0a0a0a'; g.fillRect(W, 0, side, h);
      g.save(); g.beginPath(); g.rect(0, 0, W, h); g.clip(); g.imageSmoothingEnabled = true; g.drawImage(strip, X(X0) + slip * k, y - b * 1.25, W, b * 2.5);
      g.strokeStyle = '#8b867a'; g.lineWidth = 1; g.textAlign = 'center'; g.fillStyle = '#b5b0a3'; for (let q = 0; q < 5; q++) { const lx = X(q / 2); g.beginPath(); g.moveTo(lx, 10); g.lineTo(lx, h - 34); g.stroke(); g.fillText(['0', '\u00bd', '1', '1\u00bd', '2'][q], lx, h - 18); } g.textAlign = 'right'; g.fillText(w < 560 ? 'End of the red' : 'End of the visible red', X(0) - 12, h - 18);
      // exposed thermometer; its ball is blackened and stands in the light
      glass(g, x, y, r, top, T[0], w > 560); const s = g.createRadialGradient(x - r * 0.3, y - r * 0.35, r * 0.1, x, y, r); s.addColorStop(0, '#3b3b3b'); s.addColorStop(0.5, '#161616'); s.addColorStop(1, '#050505'); g.fillStyle = s; g.beginPath(); g.arc(x, y, r, 0, TAU); g.fill(); g.strokeStyle = '#5a5a5a'; g.lineWidth = 1; g.stroke(); g.restore();
      g.strokeStyle = '#3a3a3a'; g.beginPath(); g.moveTo(W, 0); g.lineTo(W, h); g.stroke();
      const rs = Math.min(r, side * 0.2); [0.27, 0.75].forEach((f, i) => { const q = W + side * f; glass(g, q, y, rs, top, T[i + 1], false); g.fillStyle = '#0f0f0f'; g.strokeStyle = '#5a5a5a'; g.lineWidth = 1; g.beginPath(); g.arc(q, y, rs, 0, TAU); g.fill(); g.stroke(); });
      g.font = '13px system-ui, sans-serif'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('In the shade', W + side / 2, h - 18);
    },
    drag(p) { const L = lay(p.w, p.h); if (p.type !== 'up' && p.x < p.w - L.side) spot.set(Math.max(-2.5, Math.min(1.75, p.x / L.k + X0))); },
  });

  // room from the side and the prism close up; the spread of colours is drawn wider than true
  const WIDER = 4, ALT = -12, seen = [400, 430, 460, 490, 520, 550, 580, 610, 640, 670, 700], dark = [800, 900, 1000, 1200, 1500], turnRed = P.prism(P.RED).turn;
  function fan(g, x, y, size, far, nm, wide) { // prism with its base parallel to the ray inside
    const inn = (ALT - (P.ENTRY - 30)) * G, t = [Math.cos(inn), -Math.sin(inn)], p = [t[1], -t[0]], hh = size * Math.sqrt(3) / 2, at = (a, b) => [x + a * t[0] + b * p[0], y + a * t[1] + b * p[1]], V = [at(0, hh * 0.5), at(size / 2, -hh * 0.5), at(-size / 2, -hh * 0.5)];
    const e = at(-size / 4, 0), u = [Math.cos(ALT * G), -Math.sin(ALT * G)]; g.lineWidth = wide; g.strokeStyle = '#fff3d6'; g.beginPath(); g.moveTo(e[0] - u[0] * 900, e[1] - u[1] * 900); g.lineTo(...e); g.stroke();
    g.fillStyle = 'rgba(170,205,215,.16)'; g.strokeStyle = '#b9cdd6'; g.lineWidth = 1.2; g.beginPath(); V.forEach((v, i) => (i ? g.lineTo(...v) : g.moveTo(...v))); g.closePath(); g.fill(); g.stroke();
    g.globalCompositeOperation = 'lighter'; const ends = [];
    for (const l of nm) { const q = P.prism(l), a1 = (ALT - (P.ENTRY - q.r1)) * G, d = [Math.cos(a1), -Math.sin(a1)], f = [V[1][0] - V[0][0], V[1][1] - V[0][1]], w0 = [V[0][0] - e[0], V[0][1] - e[1]], s = (w0[0] * f[1] - w0[1] * f[0]) / (d[0] * f[1] - d[1] * f[0]), z = [e[0] + s * d[0], e[1] + s * d[1]], a2 = (ALT - turnRed - WIDER * (q.turn - turnRed)) * G, o = [z[0] + far * Math.cos(a2), z[1] - far * Math.sin(a2)]; ends.push(o);
      const c = l > 750 ? [120, 120, 120] : wavelengthRGB(l); g.strokeStyle = `rgba(${c},${l > 750 ? 0.8 : 0.75})`; g.lineWidth = wide * 0.8; g.setLineDash(l > 750 ? [4, 5] : []); g.beginPath(); g.moveTo(...e); g.lineTo(...z); g.lineTo(...o); g.stroke(); }
    g.setLineDash([]); g.globalCompositeOperation = 'source-over'; return ends;
  }
  const side = ui.canvas({
    ratio: 2.9, minHeight: 260, label: 'Window, prism and table from the side, and the prism close up', caption: 'Left: the room from the side. Right: the prism. The colours are drawn spread four times wider than they were.',
    draw(g, w, h) {
      const sw = w * 0.56, k = Math.min((h - 8) / 62, sw / 68), wall = 9 * k, px = wall + 6 * k, py = 9 * k, lit = calc.value && best !== null; g.save(); g.beginPath(); g.rect(0, 0, sw, h); g.clip();
      const far = P.L * k, ends = fan(g, px, py, 5.5 * k, far, lit ? [...seen, ...dark] : seen, 2), a = (ALT - turnRed) * G, n = [-Math.sin(a), -Math.cos(a)], E = ends[seen.length - 1];
      g.fillStyle = '#4a443c'; g.fillRect(wall - 1.6 * k, 0, 1.6 * k, py - 4.2 * k); g.fillRect(wall - 1.6 * k, py + 1.8 * k, 1.6 * k, h); g.fillStyle = '#2c5a3e'; g.fillRect(wall, 0, 0.9 * k, py - 4.2 * k); g.fillRect(wall, py + 1.8 * k, 0.9 * k, 26 * k);
      const s = WIDER * k, q = [E[0] + n[0] * spot.value * s, E[1] + n[1] * spot.value * s]; g.strokeStyle = '#d9d3c0'; g.lineWidth = 3; g.beginPath(); g.moveTo(E[0] + n[0] * X0 * s, E[1] + n[1] * X0 * s); g.lineTo(E[0] + n[0] * X1 * s, E[1] + n[1] * X1 * s); g.stroke();
      const low = Math.max(E[1] + n[1] * X0 * s, E[1] + n[1] * X1 * s) + 2; g.fillStyle = '#5a4229'; g.fillRect(wall + 14 * k, low, sw - wall - 20 * k, 1.6 * k);
      g.fillStyle = '#111'; g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.2; g.beginPath(); g.arc(q[0] - Math.cos(a) * 5, q[1] + Math.sin(a) * 5, Math.max(4, P.BALL * s), 0, TAU); g.fill(); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(sw < 320 ? 'Window, prism' : 'Window, curtain and prism', px + 6 * k, 16); g.fillText('52 inches', px + 25 * k, py + 18 * k); g.restore();
      g.save(); g.beginPath(); g.rect(sw + 6, 0, w, h); g.clip(); g.fillStyle = '#080808'; g.fillRect(sw + 6, 0, w, h); const z = Math.min((w - sw) * 0.42, h * 0.5); fan(g, sw + (w - sw) * 0.42, h * 0.42, z, w, lit ? [...seen, ...dark] : seen, 2.5); g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Sunlight', sw + 16, 20); g.restore();
    },
  });
  const graph = ui.plot({ x: 'Inches from the end of the visible red', y: 'Rise, degrees', ratio: 2.7, minHeight: 230, xlim: [-2.6, 1.85], ylim: [-1, 11], series: () => [{ name: 'Your readings', points: runs, dots: true, line: false }, ...(calc.value && best !== null ? [{ name: 'Calculated for this prism', points: Array.from({ length: 90 }, (_, i) => [-2.6 + i * 0.05, P.rise(-2.6 + i * 0.05)]), color: '#8a8a8a', dash: true }] : [])] });

  ui.heading('Thermometer', 'The ball is half an inch across and blackened, so it takes up whatever falls on it. It needs several minutes to settle.');
  const spot = ui.slider({ label: 'Place', min: -2.5, max: 1.75, step: 0.05, value: -1.85, format: inch, tip: 'Middle of the ball, measured from the end of the visible red.', onInput: () => { since = 0; stand.redraw(); side.redraw(); } });
  ui.buttons({ Violet: () => spot.set(-1.2), Green: () => spot.set(-0.55), Red: () => spot.set(-0.25), '\u2212 \u00bc in': () => spot.set(Math.max(-2.5, spot.value - 0.25)), '+ \u00bc in': () => spot.set(Math.min(1.75, spot.value + 0.25)) });
  const clock = ui.readout('Since the last move', 'Three minutes of the experiment pass in two seconds.');
  const b = ui.buttons({
    'Read and note': () => { const q = (v) => Math.round(v * 4) / 4, s = (q(T[1]) + q(T[2])) / 2, d = q(T[0]) - s; runs.push([+spot.value.toFixed(2), d]); book.add([spot.value.toFixed(2).replace('-', '\u2212'), since.toFixed(0), q(T[0]).toFixed(2), s.toFixed(2), d.toFixed(2).replace('-', '\u2212')]); done(); },
    Clear: () => { runs = []; book.clear(); done(); },
  }, { main: 'Read and note' });
  const book = ui.table(['Inches', 'Min', 'Exposed', 'Shade', 'Rise']);
  const res = ui.readout('Greatest heat at', 'A parabola through your readings around the highest one. It needs a lower reading on both sides.');
  const calc = ui.toggle({ label: 'Show the calculated heat', tip: 'Appears once your own readings enclose a peak.', onChange: () => { graph.redraw(); side.redraw(); } });
  function done() {
    b.Clear.disabled = !runs.length; best = P.peak(runs); let err = null;
    if (best !== null) { const r = ui.random(5), t = []; for (let i = 0; i < 60; i++) { const v = P.peak(runs.map(([x, y]) => [x, y + 0.25 * r.normal()])); if (v !== null) t.push(v); } const m = t.reduce((p, q) => p + q, 0) / t.length; err = t.length > 9 ? Math.sqrt(t.reduce((p, q) => p + (q - m) ** 2, 0) / t.length) : null; }
    const inside = runs.some(([x]) => x < -0.1) && runs.length > 4; res(best === null ? '-' : `${best.toFixed(2)} in`); if (best !== null && inside) ui.answer(best, err); graph.redraw(); side.redraw();
  }
  let shown = 0;
  ui.loop((dt, t) => {
    const m = dt * PACE; since += m; base = wander(base - room, 0.4, 60, m) + room; air = air.map((v) => wander(v, 0.12, 4, m)); sun = wander(sun, 0.025, 25, m); slip = wander(slip, 0.025, 5, m);
    const goal = [P.rise(spot.value - slip) * (1 + sun), 0, 0]; T = T.map((v, i) => P.settle(v, base + air[i] + goal[i], m, i === 1 ? TUBE / 2 : TUBE)); stand.redraw();
    if (t - shown > 0.2) { shown = t; clock(`${since.toFixed(0)} min`); }
  });
  done();
}
