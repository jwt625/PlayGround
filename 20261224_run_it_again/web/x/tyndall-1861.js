import * as P from './tyndall-1861.physics.js';

const NAME = { air: 'Dry air', olefiant: 'Olefiant gas', carbonic: 'Carbonic acid' }, TINT = { air: '120,130,140', olefiant: '0,168,136', carbonic: '210,142,5' };
const HEAT = '#e76624';

export default function (ui) {
  const r = ui.random(Date.now() % 1e6);
  let gas = 'air', inTube = 'air', p = 0, goal = 0, plate = false, fast = 0, slow = 0.3 * r.normal(), notes = [], shown = '', wasStill = null;
  const needle = { a: 0, v: 0 };
  const open = () => Math.max(0, Math.min(1, (hand.value + screw.value) / 100));
  const net = () => P.net({ gas: inTube, p, open: open(), plate }) + fast + slow;

  const bench = ui.canvas({
    ratio: 2.7, minHeight: 250, label: 'Two hot cubes, the brass tube, the thermopile between its two cones, and the screen',
    caption: 'From the side, not to scale. Heat rays are invisible and the gases colourless; the colours are added.',
    draw(g, w, h) {
      const u = w / 100, y = h * 0.42, t = h * 0.075, X = { c: 3, f: 12, s: 20, e: 62, p: 71, q: 80, h: 85, d: 90 };
      const rect = (x0, x1, a, b, fill, line = '#8a8a8a') => { g.fillStyle = fill; g.fillRect(x0 * u, a, (x1 - x0) * u, b - a); g.strokeStyle = line; g.lineWidth = 1; g.strokeRect(x0 * u, a, (x1 - x0) * u, b - a); };
      const ray = (pts, a) => { g.globalAlpha = Math.max(0, a); g.fillStyle = HEAT; g.beginPath(); pts.forEach(([x, yy], i) => (i ? g.lineTo(x * u, yy) : g.moveTo(x * u, yy))); g.fill(); g.globalAlpha = 1; };
      const left = 1 - P.absorbed(inTube, p) / P.TOTAL, k = open();
      // tube, gas and rays
      rect(X.f, X.s, y - t, y + t, '#141414'); rect(X.s, X.e, y - t, y + t, '#0a0a0a', '#b08d4a');
      if (p > 0) { g.fillStyle = `rgba(${TINT[inTube]},${0.08 + 0.3 * p / P.FULL})`; g.fillRect(X.s * u, y - t, (X.e - X.s) * u, 2 * t); }
      ray([[X.c + 7, y - t * 0.6], [X.s, y - t * 0.6], [X.s, y + t * 0.6], [X.c + 7, y + t * 0.6]], 0.75);
      const fade = g.createLinearGradient(X.s * u, 0, X.e * u, 0); for (let i = 0; i <= 12; i++) fade.addColorStop(i / 12, `rgba(231,102,36,${0.75 * left ** (i / 12)})`);
      g.fillStyle = fade; g.fillRect(X.s * u, y - t * 0.6, (X.e - X.s) * u, t * 1.2);
      ray([[X.e, y - t * 0.6], [X.p - 0.8, y - t * 0.25], [X.p - 0.8, y + t * 0.25], [X.e, y + t * 0.6]], 0.75 * left);
      const top = y + t * 1.3 - 2.6 * t * k; // lower edge region left free by the screen
      const wall = plate ? X.q + 1.6 : X.p + 0.8;
      ray([[X.d, y + t * 1.3], [X.h, y + t * 1.3], [X.h, top], [X.d, top]], 0.6);
      if (plate) ray([[X.h, y + t * 1.3], [wall, y + t], [wall, y + t - 2 * t * k], [X.h, top]], 0.6);
      else ray([[X.h, y + t * 1.3], [wall, y + t * 0.25], [wall, y + t * 0.25 - t * 0.5 * k], [X.h, top]], 0.6);
      // rock-salt plates
      for (const x of [X.s, X.e]) { g.fillStyle = 'rgba(200,220,235,.55)'; g.fillRect(x * u - 2, y - t * 1.25, 4, t * 2.5); }
      // cubes of boiling water with their flames
      for (const x of [X.c, X.d]) { rect(x, x + 7, y - h * 0.13, y + h * 0.13, '#5a3420', '#b08d4a'); g.fillStyle = '#4c86d8'; g.beginPath(); g.moveTo((x + 2.6) * u, y + h * 0.24); g.quadraticCurveTo((x + 2.2) * u, y + h * 0.18, (x + 3.5) * u, y + h * 0.145); g.quadraticCurveTo((x + 4.8) * u, y + h * 0.18, (x + 4.4) * u, y + h * 0.24); g.fill(); rect(x + 2.4, x + 4.6, y + h * 0.24, y + h * 0.36, '#1c1c1c'); }
      // cones and pile
      g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.5; for (const [a, b] of [[X.e + 1, X.p - 0.8], [X.q, X.p + 0.8]]) for (const s of [-1, 1]) { g.beginPath(); g.moveTo(a * u, y + s * t); g.lineTo(b * u, y + s * t * 0.35); g.stroke(); }
      rect(X.p - 0.8, X.p + 0.8, y - t * 0.55, y + t * 0.55, '#8a8a8a', '#e0e0e0');
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.moveTo(X.p * u - 3, y + t * 0.55); g.lineTo(X.p * u - 3, h * 0.79); g.moveTo(X.p * u + 3, y + t * 0.55); g.lineTo(X.p * u + 3, h * 0.79); g.stroke();
      // screen, lifted or lowered across the second beam; metal plate
      g.fillStyle = '#77706a'; g.fillRect(X.h * u - 2.5, top - 2.6 * t, 5, 2.6 * t);
      if (plate) { g.fillStyle = '#dfe6ea'; g.fillRect((X.q + 1.6) * u - 2, y - t * 1.6, 4, t * 3.2); }
      // mercury gauge: stands at 30 inches when the tube is empty
      const gx = 41, g0 = h * 0.93, g1 = h * 0.62, lift = (g0 - g1) * (1 - p / P.FULL);
      g.strokeStyle = '#6a6a6a'; g.beginPath(); g.moveTo(gx * u, y + t); g.lineTo(gx * u, g0); g.stroke(); g.fillStyle = '#0a0a0a'; g.fillRect(gx * u - 4, g1 - 6, 8, g0 - g1 + 6); g.strokeRect(gx * u - 4, g1 - 6, 8, g0 - g1 + 6); g.fillStyle = '#c4ccd2'; g.fillRect(gx * u - 3, g0 - lift, 6, lift);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; for (const q of [0, 10, 20, 30]) { const yy = g0 - (g0 - g1) * q / 30; g.fillRect(gx * u + 5, yy, 5, 1); g.fillText(q, gx * u + 14, yy + 4); }
      g.textAlign = 'right'; g.fillText('Mercury, inches', gx * u - 10, g0);
      const lab = (s, x, yy, al = 'center') => { g.textAlign = al; g.fillText(s, x, yy); };
      lab('Boiling water', 4, y - h * 0.17, 'left'); lab(p > 0.02 ? NAME[inTube] : 'Tube, empty', gx * u, y - t - 14); lab('Thermopile', X.p * u, h * 0.84 + 3); lab(w - 14 - g.measureText('Second cube').width < X.h * u ? 'Second' : 'Second cube', w - 4, y - h * 0.17, 'right');
      lab('Screen', X.h * u, h * 0.06 + 4); g.strokeStyle = '#4a4a4a'; g.beginPath(); g.moveTo(X.h * u, h * 0.06 + 8); g.lineTo(X.h * u, top - 2.6 * t - 2); g.stroke();
      if (plate) lab('Metal plate', (X.q + 1.6) * u, y + t * 1.6 + 17);
      if (w > 500) lab('Rock salt', X.s * u, y + t * 1.25 + 17); if (w > 500) lab('Rock salt', X.e * u, y + t * 1.25 + 17);
    },
  });

  const dial = ui.canvas({
    ratio: 2.7, minHeight: 250, label: 'Galvanometer dial with needle and a magnified part of the scale', caption: 'The galvanometer. Below, the scale near the orange line, enlarged. Drag the enlarged scale, or use the slider.',
    draw(g, w, h) {
      const cx = w / 2, cy = h * 0.62, R = Math.min(h * 0.5, w * 0.42), at = (d, q) => [cx + Math.sin(d * Math.PI / 180) * q, cy - Math.cos(d * Math.PI / 180) * q];
      const seg = (d, a, b, c, lw = 1) => { g.strokeStyle = c; g.lineWidth = lw; g.beginPath(); g.moveTo(...at(d, a)); g.lineTo(...at(d, b)); g.stroke(); };
      for (let d = -90; d <= 90; d += 2) seg(d, R * (d % 10 ? 0.94 : 0.9), R, '#8a8a8a');
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; for (let d = -90; d <= 90; d += 30) { const [x, y] = at(d, R * 0.8); g.fillText(Math.abs(d), x, y + 4); }
      seg(mark.value, R * 0.87, R * 1.04, HEAT, 2); seg(needle.a, 0, R * 0.95, '#e8e8e8', 1.6); g.fillStyle = '#b08d4a'; g.beginPath(); g.arc(cx, cy, 4, 0, 7); g.fill();
      g.textAlign = 'left'; g.fillStyle = '#a3a3a3'; const narrow = w < 500;
      g.fillText(narrow ? 'Second' : 'Second cube stronger', 6, 16); g.textAlign = 'right'; g.fillText(narrow ? 'Tube' : 'Tube side stronger', w - 6, 16);
      // enlarged scale, 6 degrees wide
      const y0 = h * 0.72, y1 = h - 4, k = (w - 20) / 6, sx = (d) => cx + (d - mark.value) * k;
      g.fillStyle = '#141414'; g.fillRect(10, y0, w - 20, y1 - y0); g.save(); g.beginPath(); g.rect(10, y0, w - 20, y1 - y0); g.clip();
      for (let i = Math.ceil((mark.value - 3) * 5); i <= (mark.value + 3) * 5; i++) { const d = i / 5; if (Math.abs(d) > 90) continue; const big = i % 5 === 0; g.fillStyle = '#8a8a8a'; g.fillRect(sx(d), y1 - (big ? 18 : 9), 1, big ? 18 : 9); if (big) { g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText(Math.abs(d), Math.min(w - 18, Math.max(18, sx(d))), y1 - 23); } }
      g.fillStyle = HEAT; g.fillRect(cx - 0.75, y0, 1.5, y1 - y0); g.fillStyle = '#e8e8e8'; g.fillRect(sx(needle.a) - 1.25, y0, 2.5, (y1 - y0) * 0.6);
      g.restore();
      if (Math.abs(needle.a - mark.value) > 3) { const s = Math.sign(needle.a - mark.value); g.fillStyle = '#cfcfcf'; g.textAlign = s > 0 ? 'right' : 'left'; g.fillText(s > 0 ? 'Needle \u2192' : '\u2190 Needle', s > 0 ? w - 16 : 16, y0 + 17); }
    },
    drag(q) { if (q.type === 'down') dial.from = [q.x, mark.value]; else if (dial.from) mark.set(Math.max(-90, Math.min(90, dial.from[1] - (q.x - dial.from[0]) * 6 / (q.w - 20)))); },
  });

  const graph = ui.plot({ x: 'Gas let in, inches of mercury', y: 'Heat cut off, units', ratio: 2.7, minHeight: 210, xlim: [0, 31], ylim: () => [0, Math.max(40, ...notes.filter((n) => n.gas).map((n) => n.u)) * 1.12],
    series: () => Object.keys(NAME).map((k, i) => ({ name: NAME[k], color: ['#a3a3a3', ui.COLORS[2], ui.COLORS[3]][i], dots: true, line: false, points: notes.filter((n) => n.gas === k).map((n) => [n.p, n.u]) })) });

  ui.heading('Balance', 'The screen covers part of the second cube. Bring the needle to 0 with the tube empty and the metal plate out. The sources drift a little, so look again before each gas.');
  const hand = ui.slider({ label: 'Screen, by hand', min: 40, max: 90, step: 0.5, value: 52, format: (v) => `${v.toFixed(1)} % open` });
  const screw = ui.slider({ label: 'Screen, screw', min: -1, max: 1, step: 0.01, value: 0, format: (v) => `${v.toFixed(2)} %` });
  ui.heading('Gas', 'Olefiant gas is now called ethylene, carbonic acid is carbon dioxide. Air fills the tube at 30 inches of mercury. The printed table for carbonic acid ends at 15 inches.');
  ui.choice({ options: NAME, value: 'air', onChange: (v) => { gas = v; amount.input.max = v === 'carbonic' ? 15 : 30; amount.set(amount.value); } });
  const amount = ui.slider({ label: 'Let in up to', min: 0.5, max: 30, step: 0.5, value: 30, format: (v) => `${v.toFixed(1)} in.`, onInput: () => state() });
  const flow = ui.buttons({ 'Let in gas': () => { inTube = gas; goal = amount.value; slow += 0.15 * r.normal(); state(); }, 'Pump out': () => { goal = 0; slow += 0.15 * r.normal(); state(); } }, { main: 'Let in gas' });
  const shut = ui.toggle({ label: 'Metal plate before the second cube', tip: 'Cuts off the second cube altogether. The needle then shows all the heat that comes through the tube.', onChange: (v) => { plate = v; state(); } });
  ui.heading('Reading', 'One unit is the heat that moves the needle from 0 to 1 degree. Up to 36 degrees all degrees are equal; above, each is worth more. The conversion uses the pairs of degrees and units printed in the paper.');
  const mark = ui.slider({ label: 'Orange line', min: -90, max: 90, step: 0.1, value: 0, format: (v) => `${Math.abs(v).toFixed(1)}\u00b0${v < -0.04 ? ' left' : v > 0.04 ? ' right' : ''}`, onInput: () => dial.redraw() });
  const worth = ui.table(['Tube', 'Inches', 'Needle', 'Units']);
  const act = ui.buttons({
    'Note reading': () => {
      if (Math.abs(needle.a - mark.value) > 1) { hint.textContent = 'Not noted: the orange line is not on the needle. Let the needle come to rest, then set the line on it.'; hint.hidden = false; return; } hint.hidden = true;
      const d = Math.round(mark.value * 10) / 10, u = P.units(d), whole = plate && p === 0, n = { u: whole ? u : -u, p, gas: !plate && p > 0 ? inTube : null, whole };
      notes.push(n); worth.add([p > 0 ? NAME[inTube] + (plate ? ', plate in' : '') : whole ? 'Empty, plate in' : 'Empty', p.toFixed(1), Math.abs(d).toFixed(1) + '\u00b0', Math.abs(u).toFixed(Math.abs(u) < 50 ? 1 : 0)]); done();
    }, Clear: () => { hint.hidden = true; notes = []; worth.clear(); done(); } }, { main: 'Note reading' });
  const hint = ui.text(''); hint.hidden = true; hint.setAttribute('role', 'status');
  const all = ui.readout('Whole heat, units', 'Mean of the readings with the tube empty and the metal plate in.');
  const out = { air: ui.readout('Dry air, full tube', 'Percent of the whole heat cut off.'), carbonic: ui.readout('Carbonic acid, highest pressure', 'Percent of the whole heat cut off, at the highest pressure you noted.'), olefiant: ui.readout('Olefiant gas, full tube', 'Percent of the whole heat cut off at 30 inches.') };
  const ratio = ui.readout('Olefiant gas over dry air', 'Both with the tube full. The air reading is so small that this ratio is rough.');

  function state() { flow['Let in gas'].disabled = p !== goal || (p > 0 && (inTube !== gas || amount.value <= p)); flow['Pump out'].disabled = p === 0 || goal === 0; act['Note reading'].disabled = p !== goal; bench.redraw(); }
  function done() {
    const w = notes.filter((n) => n.whole && n.u > 0).map((n) => n.u), pick = (k) => { const a = notes.filter((n) => n.gas === k), top = k === 'carbonic' ? Math.max(...a.map((n) => n.p)) : P.FULL; return a.filter((n) => n.p === top).map((n) => n.u); };
    const v = { air: pick('air'), carbonic: pick('carbonic'), olefiant: pick('olefiant') }; all(w.length ? P.mean(w).toFixed(0) : '-');
    for (const k in out) { const q = v[k].length && w.length && P.mean(v[k]) > 0 ? P.percent(v[k], w) : null; out[k](q ? `${q.value.toFixed(k === 'air' ? 2 : 1)} \u00b1 ${q.err.toFixed(k === 'air' ? 2 : 1)} %` : '-'); if (q && k === 'olefiant') ui.answer(q.value, q.err); }
    ratio(v.air.length && v.olefiant.length && P.mean(v.air) > 0.2 ? `${ui.num(P.mean(v.olefiant) / P.mean(v.air), 2)} times` : '-');
    act.Clear.disabled = !notes.length; graph.redraw();
  }
  needle.a = P.degrees(net());
  ui.loop((dt) => {
    // unsteady sources: a quick flutter and a slow wander
    fast += -fast * dt / 1.5 + 0.1 * Math.sqrt(2 * dt / 1.5) * r.normal(); slow += -slow * dt / 60 + 0.3 * Math.sqrt(2 * dt / 60) * r.normal();
    if (p !== goal) { const s = dt * 15; p = Math.abs(goal - p) <= s ? goal : p + Math.sign(goal - p) * s; if (p === goal) state(); }
    const t = P.degrees(net()); if (ui.calm) needle.a += (t - needle.a) * Math.min(1, dt * 4); else P.swing(needle, t, dt);
    const key = `${p}|${open()}|${plate}`; if (key !== shown) { shown = key; bench.redraw(); }
    if (wasStill === null || Math.abs(needle.a - wasStill) > 0.01) { wasStill = needle.a; dial.redraw(); }
  });
  state(); done();
}
