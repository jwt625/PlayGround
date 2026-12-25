import * as P from './optical-molasses-1985.physics.js';

const N = 3000, R = P.RADIUS, ON = 20, OFF = 8, D = (R * R) / (Math.PI ** 2 * P.LIFE); // ms shown per second with light and in the dark; diffusion fitted to the decay

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), x = new Float32Array(3 * N), v = new Float32Array(3 * N), held = new Uint8Array(N);
  let tune = -1.2, state = 'empty', t = 0, dark = 0, off = 10, before = 0, guess = 600, blocked = false, light = true; const shots = [], notes = [];
  const count = () => { let n = 0; for (let i = 0; i < N; i++) n += held[i]; return n; };

  function load() {
    for (let i = 0; i < N; i++) { let a, b, c; do { a = 2 * rnd() - 1; b = 2 * rnd() - 1; c = 2 * rnd() - 1; } while (a * a + b * b + c * c > 1); x[3 * i] = a * R; x[3 * i + 1] = b * R; x[3 * i + 2] = c * R; held[i] = 1; } light = true;
  }
  function step(ms) {
    if (light) { const hot = tune >= 0, s = Math.sqrt(2 * D * ms); for (let i = 0; i < N; i++) { if (!held[i]) { for (let k = 0; k < 3; k++) x[3 * i + k] += v[3 * i + k] * ms / 1000; v[3 * i + 1] -= P.G * ms / 1000; continue; }
      let r = 0; for (let k = 0; k < 3; k++) { x[3 * i + k] += s * rnd.normal() * (hot ? 6 : 1) + (blocked && k === 0 ? -0.09 * ms : 0); r += x[3 * i + k] ** 2; } if (r > R * R) { held[i] = 0; kick(i); if (blocked) v[3 * i] -= 90; } }
    } else for (let i = 0; i < N; i++) { for (let k = 0; k < 3; k++) x[3 * i + k] += v[3 * i + k] * ms / 1000; x[3 * i + 1] -= P.G * (ms / 1000) ** 2 / 2; v[3 * i + 1] -= P.G * ms / 1000; }
  }
  const kick = (i) => { const s = P.spread(Math.min(P.doppler(tune), 20000)); for (let k = 0; k < 3; k++) v[3 * i + k] = s * rnd.normal(); };
  function release() { before = count(); light = false; dark = 0; for (let i = 0; i < N; i++) if (held[i]) kick(i); state = 'dark'; }
  function recapture() { light = true; for (let i = 0; i < N; i++) if (held[i] && x[3 * i] ** 2 + x[3 * i + 1] ** 2 + x[3 * i + 2] ** 2 > R * R) held[i] = 0; const f = count() / before, e = Math.sqrt(Math.max(1e-4, f * (1 - f)) / before + 0.015 ** 2); shots.push({ tune, p: [off, Math.max(0, f + 0.015 * rnd.normal()), e] }); state = 'after'; t = 0; refresh(); }

  const YAW = 0.52, TIP = 0.3, cy = Math.cos(YAW), sy = Math.sin(YAW), ct = Math.cos(TIP), st = Math.sin(TIP);
  const view = ui.canvas({
    ratio: 1.75, minHeight: 400, label: 'Atoms glowing where six beams cross', caption: 'About to scale. Each dot stands for many atoms. In the dark the atoms are drawn blue; a camera would see nothing.',
    draw(g, w, h) {
      g.fillStyle = '#040405'; g.fillRect(0, 0, w, h); const k = Math.min(w / 3.6, h / 2.3), ox = w / 2, oy = h * 0.46, V = (a, b, c) => { const p = a * cy - c * sy, q = a * sy + c * cy; return [ox + p * k, oy - (b * ct - q * st) * k]; };
      if (light) { g.globalCompositeOperation = 'lighter'; const o = V(0, 0, 0), glow = 0.1; for (const [a, b, c] of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) for (const s of [-1, 1]) { const e = V(4 * a * s, 4 * b * s, 4 * c * s), l = Math.hypot(e[0] - o[0], e[1] - o[1]), nx = -(e[1] - o[1]) / l * R * k, ny = (e[0] - o[0]) / l * R * k; for (let j = 1; j <= 5; j++) { const f = j / 5; g.fillStyle = `rgba(255,150,30,${glow / (blocked && a ? 6 : 3)})`; g.beginPath(); g.moveTo(o[0] + nx * f, o[1] + ny * f); g.lineTo(e[0] + nx * f, e[1] + ny * f); g.lineTo(e[0] - nx * f, e[1] - ny * f); g.lineTo(o[0] - nx * f, o[1] - ny * f); g.fill(); } } g.globalCompositeOperation = 'source-over'; }
      if (state !== 'empty') { const b = Math.min(1, 0.35 + 0.9 * P.glow(tune)), z = Math.max(1.4, k / 190); if (light) g.globalCompositeOperation = 'lighter';
        for (const lit of [0, 1]) { g.fillStyle = light ? (lit ? `rgba(255,190,80,${0.75 * b})` : 'rgba(90,110,140,.35)') : 'rgba(110,165,235,.75)'; for (let i = 0; i < N; i++) { if (light ? held[i] !== lit : lit || !held[i]) continue; const a = x[3 * i], c = x[3 * i + 2], p = a * cy - c * sy, q = a * sy + c * cy; g.fillRect(ox + p * k - z / 2, oy - (x[3 * i + 1] * ct - q * st) * k - z / 2, z, z); } }
        g.globalCompositeOperation = 'source-over'; }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(state === 'dark' ? `Light off: ${dark.toFixed(1)} ms` : light ? 'Light on' : '', 12, 22); const u = 0.5 * k; g.fillRect(w - 14 - u, h - 16, u, 2); g.textAlign = 'right'; g.fillText('5 mm', w - 14, h - 22);
    },
  });
  const here = () => shots.filter((q) => q.tune === tune).map((q) => q.p);
  const graph = ui.plot({ x: 'Light off, ms', y: 'Share caught again', ratio: 2.8, minHeight: 230, xlim: [0, 42], ylim: [0, 1.08], series: () => [{ points: here(), dots: true, color: ui.COLORS[0], name: 'your shots' }, { points: Array.from({ length: 43 }, (_, i) => [i, P.kept(i, guess)]), line: true, dash: true, color: '#cfcfcf', name: 'curve for your temperature' }] });

  ui.heading('Light');
  const tuner = ui.slider({ label: 'Colour of light', min: -3, max: 0.5, step: 0.1, value: tune, tip: 'Distance from the sodium line, in widths of the line. Below the line a moving atom sees the beam it runs into shifted closer to its line, and is slowed.', format: (q) => `${Math.abs(q) < 0.05 ? 'on the line' : `${Math.abs(q).toFixed(1)} ${q < 0 ? 'below' : 'above'}`}`, onInput: (q) => { tune = Math.round(q * 10) / 10; start(); refresh(); } });
  const block = ui.toggle({ label: 'Block one beam', value: false, tip: 'The beam from the left is stopped. The one from the right goes on through and pushes alone.', onChange: (q) => { blocked = q; if (state === 'empty' || count() < N / 3) start(); refresh(); } });
  ui.heading('Release and catch', 'The atoms fly freely while the light is off. When it comes back, those still inside the beams glow again; the others are lost. The part of the glow that is left is noted. Every shot starts with fresh atoms.');
  ui.slider({ label: 'Light off for', min: 1, max: 40, step: 1, value: off, format: (q) => `${q.toFixed(0)} ms`, onInput: (q) => { off = q; } });
  const b = ui.buttons({ 'Release and catch': () => { load(); state = 'hold'; t = 0; refresh(); }, 'Clear shots': () => { for (let i = shots.length - 1; i >= 0; i--) if (shots[i].tune === tune) shots.splice(i, 1); refresh(); } }, { main: 'Release and catch' });
  const last = ui.readout('Last shot'), num = ui.readout('Shots at this colour');
  ui.heading('Temperature', 'Move the dashed curve until it runs through your points. The curve is for a ball of 0.2 cubic centimetres and includes the fall of the atoms.');
  ui.slider({ label: 'Of the curve', min: 40, max: 3000, log: true, value: guess, format: (q) => `${ui.num(q, 3)} \u00b5K`, onInput: (q) => { guess = q; refresh(false); } });
  const fast = ui.readout('Speed of the atoms', 'Spread of speed along one direction at the temperature of the curve.');
  const c = ui.buttons({ 'Take this temperature': () => { const e = P.margin(here(), guess); notes.push([tune, guess, e]); book.add([`${Math.abs(tune).toFixed(1)}`, String(here().length), guess.toFixed(0), e.toFixed(0)]); const m = notes.reduce((p, q) => (q[1] < p[1] ? q : p)); ui.answer(m[1], m[2]); } }, { main: 'Take this temperature' });
  const book = ui.table(['Below line', 'Shots', '\u00b5K', '\u00b1'], { empty: 'No temperature yet. The lowest one counts.' });

  function start() { load(); state = 'on'; t = 0; }
  function refresh(all = true) { const h = here(); last(h.length ? `${(100 * h.at(-1)[1]).toFixed(0)} % after ${h.at(-1)[0]} ms` : '-'); num(String(h.length)); fast(`${P.spread(guess).toFixed(0)} cm/s`); c['Take this temperature'].disabled = h.length < 4; b['Release and catch'].disabled = state === 'hold' || state === 'dark' || tune >= 0 || blocked; b['Clear shots'].disabled = !h.length; if (all) view.redraw(); graph.redraw(); }
  start(); refresh();
  ui.loop((dt) => {
    if (state === 'empty') return;
    if (state === 'dark') { const ms = Math.min(dt * OFF, off - dark); step(ms); dark += ms; if (dark >= off - 1e-6) recapture(); }
    else if (state === 'hold') { t += dt; if (t > 0.35) release(); } // still evenly filled when the light goes off, as the curve assumes
    else { step(dt * ON); t += dt; if ((state === 'on' || state === 'after') && count() < N * 0.04 && t > 1) { state = 'empty'; light = true; refresh(); if (tune < 0 && !blocked) start(); } }
    view.redraw();
  });
}
