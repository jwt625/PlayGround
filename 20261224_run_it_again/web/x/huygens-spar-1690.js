import * as P from './huygens-spar-1690.physics.js';

const EDGE = 28, PAPER = [207, 202, 187], INK = '#e76624', R = P.rhomb(), OUT = R.edge[0] / -R.edge[2]; // OUT: sideways run of the slanting edge per mm of height
const HX = EDGE * Math.cos(P.FACE / 2), HY = EDGE * Math.sin(P.FACE / 2);
const rgb = (k) => `rgb(${PAPER.map((v) => Math.round(v * k))})`;

export default function (ui) {
  const seed = ui.random(Date.now() % 1e6); let rows = [], grab = 0;
  const state = { t: 20, two: 'one', mark: 'dot', near: 'whole' };

  const view = ui.canvas({
    ratio: 1.6, minHeight: 330, label: 'Crystal on marked paper, seen from straight above',
    caption: 'From straight above, to scale. Drag to turn the crystal. C is the corner where three obtuse angles meet.',
    draw(g, w, h) {
      const s = h / (state.near === 'whole' ? 52 : 14), cx = w / 2, cy = h / 2, a = turn.value * P.DEG, b = turn2.value * P.DEG, two = state.two === 'two';
      const at = (x, y, q) => [cx + s * (x * Math.cos(q) - y * Math.sin(q)), cy - s * (x * Math.sin(q) + y * Math.cos(q))];
      const poly = (p) => { g.beginPath(); p.forEach((q, i) => (i ? g.lineTo(...q) : g.moveTo(...q))); g.closePath(); };
      // corner C of the upper face is at -x; the lower face is displaced further that way. The mark sits midway.
      const face = (t, q, up) => { const m = (up ? -1 : 1) * OUT * t / 2; return [[-HX, 0], [0, -HY], [HX, 0], [0, HY]].map(([x, y]) => at(x + m, y, q)); };
      const mark = (x, y) => { if (state.mark === 'dot') { g.beginPath(); g.arc(cx + s * x, cy - s * y, 0.45 * s, 0, 7); g.fill(); } else g.fillRect(-9, cy - s * y - 0.2 * s, w + 18, 0.4 * s); };
      g.fillStyle = rgb(1); g.fillRect(0, 0, w, h);
      if (state.mark === 'line') { g.fillStyle = rgb(0.12); mark(0, 0); }
      const lo = face(state.t, a, false), hi = face(state.t, a, true), draw2 = two && face(20, b, true);
      // side faces, then the upper face with the images of the mark in it
      g.fillStyle = rgb(0.80); for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; poly([lo[i], lo[j], hi[j], hi[i]]); g.fill(); }
      const inside = (p, light, im) => { g.save(); poly(p); g.clip(); g.fillStyle = rgb(light); g.fillRect(0, 0, w, h); g.globalCompositeOperation = 'difference'; for (const [x, y, k] of im) if (k > 0.004) { g.fillStyle = rgb(k * light * 0.9); mark(x, y); } g.restore(); };
      inside(hi, 0.93, P.images(state.t, turn.value));
      g.lineWidth = 1; g.strokeStyle = 'rgba(60,66,70,.45)'; poly(lo); g.stroke(); for (let i = 0; i < 4; i++) { g.beginPath(); g.moveTo(...lo[i]); g.lineTo(...hi[i]); g.stroke(); }
      if (two) { const l2 = face(20, b, false); g.fillStyle = 'rgba(150,147,136,.75)'; for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; poly([l2[i], l2[j], draw2[j], draw2[i]]); g.fill(); } inside(draw2, 0.87, P.images(state.t, turn.value, 20, turn2.value)); }
      g.strokeStyle = '#2c3236'; g.lineWidth = 1.6; poly(hi); g.stroke(); if (two) { poly(draw2); g.stroke(); }
      g.fillStyle = '#20262a'; g.textAlign = 'center'; if (state.near === 'whole') { const top = two ? draw2 : hi, c = top[0], q = Math.hypot(c[0] - cx, c[1] - cy) || 1; g.fillText('C', c[0] - (c[0] - cx) / q * 16, c[1] - (c[1] - cy) / q * 16 + 4); }
      if (!two) { g.strokeStyle = INK; g.lineWidth = 1.3; g.beginPath(); g.arc(cx, cy, compass.value * s, 0, 7); g.stroke(); }
      const L = state.near === 'whole' ? 10 : 2; g.fillStyle = rgb(1); g.fillRect(6, h - 32, L * s + 14, 27); g.fillStyle = '#20262a'; g.fillRect(12, h - 12, L * s, 2); g.fillRect(12, h - 16, 1, 6); g.fillRect(11 + L * s, h - 16, 1, 6); g.textAlign = 'left'; g.fillText(`${L} mm`, 12, h - 19);
    },
    grab: (p) => Math.hypot(p.x - p.w / 2, p.y - p.h / 2) < p.h * 0.36,
    drag(p) { const q = Math.atan2(p.h / 2 - p.y, p.x - p.w / 2) / P.DEG; if (p.type === 'down') grab = q - turn.value; else if (p.type === 'move') turn.set(((Math.round(q - grab) % 360) + 360) % 360); },
  });

  const side = ui.canvas({
    ratio: 2.9, minHeight: 200, label: 'Upright cut through the crystal with two rays, drawn from the compass opening',
    caption: 'Upright cut through C and the middle of the face, drawn from your compass opening. Both rays leave the crystal straight up.',
    draw(g, w, h) {
      g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h);
      const s = Math.min((h - 74) / 40, (w - 40) / 52), t = state.t, y0 = h - 26, y1 = y0 - t * s, x0 = w / 2, m = OUT * t / 2, X = (x) => x0 + x * s;
      g.fillStyle = 'rgba(190,205,215,.12)'; g.strokeStyle = '#8f979c'; g.lineWidth = 1; g.beginPath(); g.moveTo(X(-HX - m), y1); g.lineTo(X(HX - m), y1); g.lineTo(X(HX + m), y0); g.lineTo(X(-HX + m), y0); g.closePath(); g.fill(); g.stroke();
      g.fillStyle = '#cbc5b6'; g.fillRect(12, y0 + 1, w - 24, 3); g.fillStyle = '#e8e8e8'; g.fillRect(x0 - 3, y0 - 3, 6, 6);
      const ray = (x, c) => { g.strokeStyle = c; g.lineWidth = 1.8; g.beginPath(); g.moveTo(x0, y0); g.lineTo(X(x), y1); g.lineTo(X(x), 22); g.stroke(); };
      ray(0, '#cfcfcf'); if (compass.value > 0) ray(compass.value, INK);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('To the eye', x0, 14); g.fillText('C', X(-HX - m) - 10, y1 + 4); g.fillText('Paper', 34, y0 + 18); g.textAlign = 'left'; g.fillText(`${t} mm`, X(HX) + 12, (y0 + y1) / 2);
    },
  });

  const graph = ui.plot({ x: 'Thickness, mm', y: 'Separation, mm', xlim: [0, 45], ylim: [0, 6], ratio: 2.9, minHeight: 200,
    series: () => { const f = rows.length ? P.fit(rows) : null; return [{ name: 'Your readings', points: rows, dots: true, line: false }, ...(rows.length > 1 ? [{ name: 'Straight line through zero', points: [[0, 0], [45, 45 * f.m]], color: '#8a8a8a' }] : [])]; } });

  const paint = () => { view.redraw(); side.redraw(); };
  ui.heading('Crystal');
  ui.choice({ options: P.PIECES.map((t) => [t, `${t} mm`]), value: 20, onChange: (t) => { state.t = +t; paint(); } });
  const turn = ui.slider({ label: 'Turn', min: 0, max: 360, step: 1, value: 25, format: (v) => `${v}\u00b0`, onInput: () => view.redraw() });
  ui.choice({ options: { dot: 'Dot', line: 'Line' }, value: 'dot', onChange: (v) => { state.mark = v; view.redraw(); } });
  ui.choice({ options: { whole: 'Whole crystal', near: 'Close up' }, value: 'whole', onChange: (v) => { state.near = v; view.redraw(); } });
  ui.heading('Compass', 'Its point stands on the marked dot. Each noted reading carries a random error of 0.05 mm in the compass and 0.1 mm in the thickness, both assumed.');
  const compass = ui.slider({ label: 'Opening', min: 0, max: 6, step: 0.02, value: 1, format: (v) => `${v.toFixed(2)} mm`, onInput: paint });
  const book = ui.table(['Thickness, mm', 'Turned to', 'Separation, mm']);
  const act = ui.buttons({
    'Note separation': () => { const r = [state.t + 0.1 * seed.normal(), Math.max(0, compass.value + 0.05 * seed.normal())]; rows.push(r); book.add([r[0].toFixed(1), `${turn.value}\u00b0`, r[1].toFixed(2)]); done(); },
    Clear: () => { rows = []; book.clear(); done(); },
  }, { main: 'Note separation' });
  const ratio = ui.readout('Separation over thickness'), res = ui.readout('Angle between the rays', 'The angle whose tangent is separation over thickness. Shown after three readings on at least two pieces.');
  ui.heading('Second crystal', 'A piece 20 mm thick laid on the first. The compass is put away meanwhile. Two pieces of equal thickness turned opposite ways undo each other: the two images then fall together.');
  ui.choice({ options: { one: 'Off', two: 'On top' }, value: 'one', onChange: (v) => { state.two = v; turn2.enable(v === 'two'); act['Note separation'].disabled = v === 'two'; view.redraw(); } });
  const turn2 = ui.slider({ label: 'Turn the second', min: 0, max: 360, step: 1, value: 70, format: (v) => `${v}\u00b0`, onInput: () => view.redraw() });
  turn2.enable(false);
  function done() {
    const f = rows.length ? P.fit(rows) : null, ok = rows.length > 2 && new Set(rows.map((r) => Math.round(r[0]))).size > 1;
    ratio(f ? f.m.toFixed(4) : '-'); res(ok ? `${f.angle.toFixed(2)} \u00b1 ${f.err.toFixed(2)}\u00b0` : '-'); act.Clear.disabled = !rows.length; graph.redraw(); if (ok) ui.answer(f.angle, f.err);
  }
  done();
}
