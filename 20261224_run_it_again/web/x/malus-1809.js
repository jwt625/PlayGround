import * as P from './malus-1809.physics.js';

const rad = (d) => (d * Math.PI) / 180, TAU = 2 * Math.PI;
const add = (a, b, k = 1) => a.map((v, i) => v + k * b[i]), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
// linear light to a screen value, so that equal light looks equal and half the light is half the light
const grey = (v) => { const x = Math.max(0, Math.min(1, v)); return 255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055); };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  let flicker = 1, vals = [];

  // x runs along the beam between the plates, y up, z towards the viewer
  const AZ = rad(34), EL = rad(17), cam = [Math.sin(AZ) * Math.cos(EL), Math.sin(EL), Math.cos(AZ) * Math.cos(EL)], GAP = 3;
  const view = ui.canvas({
    ratio: 2.6, minHeight: 300, label: 'Lamp, first glass plate, second glass plate that turns about the beam, and eye',
    caption: 'The second plate turns about the beam between the plates, and the eye goes with it. Short strokes show the direction of vibration, as understood later.',
    draw(g, w, h) {
      const s = Math.min(w / 5.4, h / 4.15), ox = w / 2 - 1.27 * s, oy = h * 0.47;
      const to = ([x, y, z]) => { const near = x * Math.sin(AZ) + z * Math.cos(AZ), k = s * (1 + 0.035 * near); return [ox + (x * Math.cos(AZ) - z * Math.sin(AZ)) * k, oy - (y * Math.cos(EL) - near * Math.sin(EL)) * k - near * 0.12 * s]; };
      const path = (pts, close) => { g.beginPath(); pts.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...to(p))); if (close) g.closePath(); };
      const t = rad(tilt.value), f = rad(turn.value), c2 = Math.cos(2 * t), s2 = Math.sin(2 * t);
      const A = [0, 0, 0], B = [GAP, 0, 0], d0 = [-c2, -s2, 0], d2 = [-c2, -s2 * Math.cos(f), s2 * Math.sin(f)];
      const n1 = [Math.cos(t), Math.sin(t), 0], n2 = [-Math.cos(t), -Math.sin(t) * Math.cos(f), Math.sin(t) * Math.sin(f)];
      const v1 = [0, 0, 1], v2 = [0, Math.sin(f), Math.cos(f)], lamp = add(A, d0, -1.3), eye = add(B, d2, 1.5);
      const rel = P.seen(tilt.value, turn.value), out = Math.min(1, grey(rel) / 255);

      const plate = (c, n, v) => {
        const u = cross(n, v), q = [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => add(add(c, u, 0.6 * a), v, 0.42 * b)), back = q.map((p) => add(p, n, -0.07)), front = dot(n, cam) > 0;
        const face = (pts, fill) => { path(pts, true); g.fillStyle = fill; g.fill(); g.strokeStyle = '#8fa3ad'; g.lineWidth = 1; g.stroke(); };
        const body = () => {
          face(front ? back : q, 'rgba(12,14,15,.9)');
          q.forEach((p, i) => { const j = (i + 1) % 4; face([p, q[j], back[j], back[i]], 'rgba(60,78,86,.55)'); });
          face(front ? q : back, front ? 'rgba(70,96,108,.5)' : 'rgba(16,18,19,.72)');
        };
        return { front, body };
      };
      const beam = (a, b, k) => { if (k < 0.004) return; for (const [wd, al] of [[8, 0.1], [4.5, 0.25], [2, 0.95]]) { path([a, b]); g.lineWidth = wd; g.strokeStyle = `rgba(255,236,196,${al * k})`; g.stroke(); } };
      const stroke = (p, v, k) => { if (k < 0.02) return; path([add(p, v, -0.13 * k), add(p, v, 0.13 * k)]); g.strokeStyle = '#7fb6f2'; g.lineWidth = 2; g.stroke(); };
      const tube = (p, d, wd, fill) => { const [a, b] = [to(p), to(add(p, d, 0.34))]; g.lineCap = 'butt'; g.lineWidth = wd * s + 2; g.strokeStyle = '#8a8a8a'; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); g.lineWidth = wd * s; g.strokeStyle = fill; g.stroke(); return b; };

      // the graduated circle stands across the beam round the second plate
      const R = 0.95, on = (a, r) => [GAP, -r * Math.cos(rad(a)), r * Math.sin(rad(a))];
      const ring = (a0, a1) => { const pts = []; for (let a = a0; a <= a1; a += 5) pts.push(on(a, R)); path(pts); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.stroke(); for (let a = Math.ceil(a0 / 15) * 15; a < a1; a += 15) { path([on(a, R), on(a, a % 45 ? 0.89 : 0.84)]); g.stroke(); } };
      const outBeam = () => { beam(B, eye, out); stroke(add(B, d2, 0.75), v2, out); }, eyepiece = () => tube(eye, d2, 0.22, '#3a3a3a');
      const p1 = plate(A, n1, v1), p2 = plate(B, n2, v2), away = d2[2] < 0;

      ring(180, 360);
      if (away) eyepiece();
      if (p1.front) p1.body(); if (p2.front) p2.body();
      if (away) outBeam();
      beam(lamp, A, 1); beam(A, B, 0.85);
      { const m = add(A, d0, -0.75), u = cross(d0, v1); stroke(m, v1, 0.9); stroke(m, u, 0.9); }
      const rp = P.fresnel(tilt.value); for (const x of [1, 1.7]) { stroke([x, 0, 0], v1, 1); stroke([x, 0, 0], [0, 1, 0], Math.sqrt(rp.p / rp.s)); }
      if (!away) outBeam();
      if (!p1.front) p1.body(); if (!p2.front) p2.body();
      ring(0, 180); if (!away) eyepiece();
      tube(lamp, d0.map((v) => -v), 0.34, '#4a4336'); { const [x, y] = to(lamp); g.fillStyle = '#ffeec8'; g.beginPath(); g.arc(x, y, 0.07 * s, 0, TAU); g.fill(); }
      // index mark on the circle, at the place the eye has turned to
      path([on(turn.value, R), on(turn.value, R + 0.1)]); g.strokeStyle = '#ededed'; g.lineWidth = 3; g.stroke();

      g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      for (const a of [0, 90, 180, 270]) { const [x, y] = to(on(a, R + 0.2)); g.fillText(`${a}\u00b0`, x + (a ? 0 : 18), y + 4); }
      g.textAlign = 'left'; { const [x, y] = to(lamp); g.fillText('Lamp', x + 0.27 * s, y); }
      { const [x, y] = to([0, -0.78, 0]); g.textAlign = 'center'; g.fillText('First plate', x, y + 14); }
      g.fillStyle = '#cfcfcf'; { const [x, y] = to(add(eye, d2, 0.17)); g.fillText('Eye', x, y + 4); }
    },
    drag(p) { if (p.type === 'down') from = [p.x, turn.value]; else if (p.type === 'move') turn.set(Math.max(0, Math.min(360, Math.round(from[1] + (p.x - from[0]) * 0.5)))); },
  });
  let from = [0, 0];

  const field = ui.canvas({
    ratio: 5.4, minHeight: 180, label: 'Field of view, left half light from the plates, right half comparison lamp',
    caption: 'What the eye sees. Left half: light from the plates. Right half: a comparison lamp.',
    draw(g, w, h) {
      const r = h * 0.44, x = w / 2, y = h / 2, gain = dark.value ? 20 : 1;
      const half = (v, a, b) => { const k = grey(v * gain); g.fillStyle = `rgb(${k},${k * 0.95},${k * 0.85})`; g.beginPath(); g.arc(x, y, r, a, b); g.fill(); };
      half(P.seen(tilt.value, turn.value) * flicker, 0, TAU); half(level.value ** 2, -Math.PI / 2, Math.PI / 2);
      g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, r + 1, 0, TAU); g.stroke();
    },
  });

  const graph = ui.plot({ x: 'Turn of the second plate, degrees', y: 'Brightness', ratio: 2.8, minHeight: 200, xlim: [0, 90], ylim: [0, 1.2],
    series: () => { const q = now(), f = fit(); return [{ name: 'Your readings', points: q, dots: true, line: false }, ...(f ? [{ name: 'Cosine to your power', color: ui.COLORS[1], points: Array.from({ length: 91 }, (_, a) => [a, f.a * Math.max(0, Math.cos(rad(a))) ** f.k]) }] : [])]; } });

  const moved = () => { view.redraw(); field.redraw(); };
  ui.heading('Plates');
  const tilt = ui.slider({ label: 'Incidence', min: 40, max: 66, step: 0.1, value: 45, format: (v) => `${v.toFixed(1)}\u00b0`, tip: 'Angle between the beam and a line standing upright on the glass. Both plates are set to it together.', onInput: () => { moved(); update(); } });
  const turn = ui.slider({ label: 'Turn', min: 0, max: 360, step: 1, value: 0, format: (v) => `${v.toFixed(0)}\u00b0`, tip: 'Turns the second plate about the beam that reaches it. At 0\u00b0 the plates are parallel.', onInput: moved });
  const dark = ui.toggle({ label: 'Eye used to the dark', tip: 'Shows everything twenty times brighter. Useful for finding the darkest incidence, too bright for comparing.', onChange: () => field.redraw() });
  ui.heading('Brightness', 'The comparison lamp is an addition here. No measured brightnesses by Malus were found.');
  // the slider follows the square root of the light so that dim settings are as easy as bright ones
  const level = ui.slider({ label: 'Lamp', min: 0.02, max: 1.1, step: 0.002, value: 0.3, format: (v) => (v * v).toFixed(3), tip: 'Brightness of the comparison lamp. Set it so that the border between the halves disappears.', onInput: () => field.redraw() });
  const book = ui.table(['Incidence', 'Turn', 'Brightness']);
  const b = ui.buttons({
    'Halves match: note it': () => { vals.push([turn.value, level.value ** 2, tilt.value]); book.add([`${tilt.value.toFixed(1)}\u00b0`, `${turn.value.toFixed(0)}\u00b0`, (level.value ** 2).toFixed(3)]); update(true); },
    Clear: () => { vals = []; book.clear(); update(); },
  }, { main: 'Halves match: note it' });
  const res = ui.readout('Power of the cosine', 'Brightness is taken to follow the cosine of the turn, raised to some power. The power that fits your readings best is shown once you have four, one of them beyond 50\u00b0. Only readings at the present incidence count.');
  // turns beyond a quarter are folded back: the brightness repeats
  const now = () => vals.filter((v) => Math.abs(v[2] - tilt.value) < 0.05).map(([f, v]) => { const a = f % 180; return [a > 90 ? 180 - a : a, v]; });
  const fit = () => { const q = now(); return q.length >= 4 && q.some(([f]) => f >= 50 && f < 87) ? P.power(q) : null; };
  function update(fresh) { const f = fit(); res(f ? `${f.k.toFixed(2)}${f.err ? ` \u00b1 ${f.err.toFixed(2)}` : ''}` : '-'); b.Clear.disabled = !vals.length; if (f && fresh) ui.answer(f.k, f.err); graph.redraw(); }
  update();
  ui.loop((dt) => { flicker += ((1 - flicker) / 0.8 + 0.035 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3))) * dt; if (!ui.calm) field.redraw(); });
}
