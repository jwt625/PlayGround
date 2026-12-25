import * as P from './penzias-wilson-1965.physics.js';

const LINE = '#8f979c', INK = '#a3a3a3', WARM = '#d28e05', COLD = '#338ced';

export default function (ui) {
  const rand = ui.random(Date.now() % 1e6), guide = P.GUIDE + 0.1 * Math.max(-2, Math.min(2, rand.normal())); // hidden calibration error of the load
  const marks = [], trace = []; let to = 'antenna', clock = 0, drift = 0, smooth = 0, wait = 0, last = '', moved = 0;

  // ---- horn in a parallel view: x along the horn, beam at right angles to it, turned about x
  const k0 = (w) => Math.max(46, w * 0.17);
  function horn(g, x0, y0, w, h) {
    const E = elev.value * Math.PI / 180, k = Math.min(w / 11.6, h / 9.8), ox = x0 + k0(w) , oy = y0 + h * 0.72, c = Math.cos(0.72), s = Math.sin(0.72), ct = Math.cos(0.2), st = Math.sin(0.2);
    const at = ([x, y, z]) => { const f = -s * x + c * y; return [ox + k * (c * x + s * y), oy - k * (z * ct - f * st), f * ct + z * st]; };
    // body coordinates: along the horn, across, towards the sky
    const B = (x, a, t) => [x, t * Math.cos(E) - a * Math.sin(E), t * Math.sin(E) + a * Math.cos(E)];
    const poly = (p, fill, stroke = LINE) => { g.beginPath(); p.forEach((q, i) => { const [x, y] = at(q); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = 1; g.stroke(); } };
    const G = -1.75, L = 5, a = 1.25, b = 0.12, end = L + 2 * a;
    poly([[-1.6, -2.2, G], [8.6, -2.2, G], [8.6, 3.2, G], [-1.6, 3.2, G]], '#15171a', '#33373b');
    // beam: from the opening to the sky
    const far = 4.2, col = 'rgba(210,142,5,.13)', O = (t) => [B(L, -a, t), B(end, -a, t), B(end, a, t), B(L, a, t)];
    const lo = O(a), hi = O(a + far), beam = () => { for (let i = 0; i < 4; i++) poly([lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]], col, null); };
    // supports
    for (const x of [L - 0.2, 0.2]) for (const y of [-1, 1]) { const p = at([x, 0, 0]), q = at([x, y, G]); g.strokeStyle = '#6a6a6a'; g.lineWidth = 2; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); }
    const mirror = [[-a, 0], [-a / 3, 0.12], [a / 3, 0.12], [a, 0]].map(([t, bulge]) => [L + t + a + bulge, t]); // slightly curved plate at 45 degrees
    const faces = [
      [[B(0, -b, -b), B(L, -a, -a), B(L, a, -a), B(0, b, -b)], '#3d4348'],
      [[B(0, -b, b), B(L, -a, a), B(L, a, a), B(0, b, b)], '#596168'],
      ...[-1, 1].map((m) => [[B(0, m * b, -b), B(L, m * a, -a), ...mirror.slice(1).map(([x, t]) => B(x, m * a, t)), B(L, m * a, a), B(0, m * b, b)], m < 0 ? '#4b5258' : '#525a60']),
      ...mirror.slice(1).map(([x, t], i) => [[B(mirror[i][0], -a, mirror[i][1]), B(x, -a, t), B(x, a, t), B(mirror[i][0], a, mirror[i][1])], '#717b83']),
    ].map(([p, f]) => [p, f, p.reduce((q, r) => q + at(r)[2], 0) / p.length]).sort((p, q) => p[2] - q[2]);
    const front = Math.cos(E) * c * ct + Math.sin(E) * st > 0; // the opening faces us
    if (!front) beam(); for (const [p, f] of faces) poly(p, f); if (front) { poly(lo, '#0c0e10'); beam(); }
    // cab
    const cab = (x1, x2, y1, y2, z1, z2) => { poly([[x1, y2, z1], [x2, y2, z1], [x2, y2, z2], [x1, y2, z2]], '#23272a'); poly([[x1, y1, z1], [x1, y2, z1], [x1, y2, z2], [x1, y1, z2]], '#1b1e21'); poly([[x1, y1, z2], [x2, y1, z2], [x2, y2, z2], [x1, y2, z2]], '#2d3236'); };
    cab(-1.5, 0, -0.7, 0.7, -0.8, 0.8);
    g.fillStyle = INK; g.textAlign = 'center'; const q = at([-0.7, 0.7, G]); g.fillText('Cab', Math.max(x0 + 18, q[0] - 4), q[1] + 16);
    const n = at([3.6, 1.6, G]); g.fillText('Horn', n[0], n[1] + 20);
    // path through the air, side view
    const X = x0 + 14, W = Math.min(110, w * 0.3), Y = y0 + 48, H = W / 2.95;
    g.fillStyle = '#1d2a36'; g.fillRect(X, Y, W, H); g.strokeStyle = '#6a6a6a'; g.beginPath(); g.moveTo(X, Y + H); g.lineTo(X + W, Y + H); g.stroke();
    const l = H / Math.sin(E); g.strokeStyle = WARM; g.lineWidth = 2; g.beginPath(); g.moveTo(X + 2, Y + H); g.lineTo(X + 2 + l * Math.cos(E), Y + H - l * Math.sin(E)); g.stroke();
    g.fillStyle = INK; g.textAlign = 'left'; g.fillText(`Path in air ${P.path(elev.value).toFixed(2)}`, X, Y - 9);
  }

  function radiometer(g, x0, y0, w, h) {
    const cx = x0 + w * 0.5, cy = y0 + h * 0.36, cold = to === 'load', bx = x0 + w * 0.2, r = 19;
    const pipe = (p, on, col) => { g.strokeStyle = on ? col : '#4a4f53'; g.lineWidth = on ? 4 : 2; g.beginPath(); p.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); };
    const box = (x, y, a, b, t) => { g.fillStyle = '#17181a'; g.strokeStyle = LINE; g.lineWidth = 1; g.fillRect(x - a / 2, y - b / 2, a, b); g.strokeRect(x - a / 2, y - b / 2, a, b); g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText(t, x, y + 4); };
    const ya = y0 + h * 0.1, yd = y0 + h * 0.86;
    pipe([[bx, ya + 12], [bx, cy], [cx - r, cy]], !cold, WARM); pipe([[cx, cy + r], [cx, yd - h * 0.17]], cold, COLD); pipe([[cx + r, cy], [x0 + w * 0.74, cy]], true, cold ? COLD : WARM);
    box(bx, ya, 74, 24, 'Horn');
    // switch: a half turn of the plane of polarization, drawn as a rotor
    g.fillStyle = '#17181a'; g.strokeStyle = LINE; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.fill(); g.stroke();
    g.strokeStyle = cold ? COLD : WARM; g.lineWidth = 4; g.beginPath(); if (cold) { g.moveTo(cx, cy + r); g.quadraticCurveTo(cx, cy, cx + r, cy); } else { g.moveTo(cx - r, cy); g.lineTo(cx + r, cy); } g.stroke();
    g.fillStyle = INK; g.textAlign = 'center'; g.fillText('Switch', cx, cy - r - 8);
    box(x0 + w * 0.82, cy, Math.min(64, w * 0.24), 28, 'Maser');
    g.fillStyle = INK; g.fillText('to the chart', x0 + w * 0.82, cy + 32);
    // dewar with liquid helium and the load at the bottom of its waveguide
    const dw = Math.min(64, w * 0.24), top = yd - h * 0.17, bot = y0 + h * 0.985;
    g.strokeStyle = LINE; g.lineWidth = 1; g.fillStyle = '#121416'; g.fillRect(cx - dw / 2, top, dw, bot - top); g.strokeRect(cx - dw / 2, top, dw, bot - top); g.fillStyle = 'rgba(51,140,237,.28)'; g.fillRect(cx - dw / 2 + 4, top + (bot - top) * 0.5, dw - 8, (bot - top) * 0.5 - 4);
    pipe([[cx, top], [cx, bot - 14]], cold, COLD); g.fillStyle = '#cfcfcf'; g.fillRect(cx - 5, bot - 18, 10, 11);
    box(cx, y0 + h * 0.575, 84, 24, 'Attenuator');
    g.fillStyle = INK; g.textAlign = 'left'; g.fillText('Liquid helium', cx + dw / 2 + 8, bot - 8); g.fillText('4.22 K', cx + dw / 2 + 8, bot - 24);
  }

  const scene = ui.canvas({ ratio: 2.1, minHeight: 400, label: 'Horn antenna, switch, helium-cooled load and maser', caption: 'Horn and receiver, not to scale. The horn turns about its long axis. Inset: the line of sight through the air.',
    draw(g, w, h) { if (w < 600) { horn(g, 0, 0, w, h * 0.5); radiometer(g, 0, h * 0.53, w, h * 0.46); } else { horn(g, 0, 0, w * 0.6, h); radiometer(g, w * 0.6, h * 0.08, w * 0.4, h * 0.88); } } });

  const SPAN = 12; // seconds of paper
  const chart = ui.canvas({ ratio: 3.6, minHeight: 200, label: 'Chart recorder trace', caption: 'Chart recorder, up is warmer. The middle line is the cold load at its present setting. Orange: horn. Blue: cold load.',
    draw(g, w, h) {
      const L = 46, R = 8, T = 10, B = 12, full = +scale.value, y = (v) => T + (h - T - B) * (0.5 - Math.max(-1, Math.min(1, v / full)) / 2), x = (t) => w - R - (clock - t) / SPAN * (w - L - R);
      g.lineWidth = 1; g.textAlign = 'right';
      for (let i = -2; i <= 2; i++) { const v = i * full / 2; g.strokeStyle = i ? '#2e2e2e' : '#6a6a6a'; g.beginPath(); g.moveTo(L, y(v)); g.lineTo(w - R, y(v)); g.stroke(); g.fillStyle = INK; g.fillText(`${v > 0 ? '+' : ''}${+v.toFixed(2)} K`, L - 5, y(v) + 4); }
      g.lineWidth = 1.5; let prev = null;
      for (const p of trace) { const X = x(p.t); if (X >= L && prev) { g.strokeStyle = p.to === 'load' ? COLD : WARM; g.beginPath(); g.moveTo(Math.max(L, x(prev.t)), y(prev.v)); g.lineTo(X, y(p.v)); g.stroke(); } prev = p; }
    } });

  const graph = ui.plot({ x: 'Path in air, 1/sin(elevation)', y: 'Horn temperature, K', xlim: [0, 3.1], ylim: [0, 13], ratio: 2.6, minHeight: 230,
    series: () => { const f = P.line(marks); return [{ name: 'Your balances', points: marks.map((p) => [p[0], p[1], 0.07]), dots: true, line: false, color: WARM }, ...(f ? [{ name: 'Straight line', points: [[0, f.a], [3.1, f.a + 3.1 * f.b]], color: '#cfcfcf' }] : [])]; } });

  ui.heading('Horn');
  const elev = ui.slider({ label: 'Elevation', min: 20, max: 90, step: 1, value: 90, format: (v) => `${v.toFixed(0)}\u00b0`, tip: '90 degrees is straight up. Near the horizon the line of sight crosses more air, and air itself gives off radio noise.', onInput: () => scene.redraw() });
  ui.heading('Receiver', 'The maser and what follows it add the same noise in both positions, so only the difference between them counts.');
  const sw = ui.choice({ options: { antenna: 'Horn', load: 'Cold load' }, value: 'antenna', onChange: (v) => { to = v; wait = 0; scene.redraw(); } });
  const auto = ui.toggle({ label: 'Keep switching', tip: 'Switches every 1.5 seconds. The original was switched by hand.', onChange: () => { wait = 0; } });
  const att = ui.slider({ label: 'Attenuator', min: 0, max: 0.115, step: 0.001, value: 0, format: (v) => `${v.toFixed(3)} dB`, tip: 'It stands at room temperature between the load and the switch. The more it absorbs, the more noise it gives off: 0.1 dB adds about 6.5 K to the load.' });
  const nudge = (d) => att.set(Math.max(0, Math.min(0.115, Math.round(att.value * 1000 + d) / 1000)));
  ui.buttons({ 'One step less': () => nudge(-1), 'One step more': () => nudge(1) });
  ui.text('Chart scale');
  const scale = ui.choice({ options: [['8', '\u00b18 K'], ['0.8', '\u00b10.8 K']], value: '8', onChange: () => chart.redraw() });
  const setting = () => `${elev.value} ${att.value}`;
  const tab = ui.table(['Elevation', 'Path', 'dB', 'Horn, K', 'Gap, K']);
  // horn less cold load as drawn on the chart since the last change of setting
  function gap() {
    const m = ['antenna', 'load'].map((k) => trace.filter((p) => p.key === setting() && p.to === k && p.settled).map((p) => p.v));
    if (m.some((v) => v.length < 15)) return 'not seen';
    const [a, b] = m.map((v) => v.reduce((s, q) => s + q, 0) / v.length), d = a - b; return `${d < -0.005 ? '\u2212' : d < 0.005 ? '' : '+'}${Math.abs(d).toFixed(2)}`;
  }
  const act = ui.buttons({
    'Note balance': () => { const T = P.load(att.value), x = P.path(elev.value); marks.push([x, T]); tab.add([`${elev.value.toFixed(0)}\u00b0`, x.toFixed(2), att.value.toFixed(3), T.toFixed(2), gap()]); done(); },
    'Undo last': () => { marks.pop(); const keep = tab.rows.slice(0, -1); tab.clear(); keep.forEach((r) => tab.add(r)); done(); },
  }, { main: 'Note balance' });
  ui.text('Gap: horn less cold load on the chart when noted. Near zero is a balance; undo the others.');
  ui.heading('Account');
  const total = ui.readout('Horn at the zenith', 'Your straight line read at path 1.'), air = ui.readout('Air overhead', 'The slope of your line: what one thickness of air adds.');
  const loss = ui.toggle({ label: 'Authors\u2019 horn losses, \u2212(0.8 \u00b1 0.4) K', tip: 'Calculated by the authors from the resistance of the metal in the tapers, the rotary joint and the horn. It cannot be measured on this page.', onChange: () => done() });
  const lobe = ui.toggle({ label: 'Authors\u2019 ground limit, \u22120.1 K', tip: 'The authors carried a small transmitter around the horn: response from behind was more than 30 dB below that of an antenna equal in all directions. They took the ground to add less than 0.1 K.', onChange: () => done() });
  const left = ui.readout('Zenith less air, losses, ground', 'Needs three balances and both subtractions. The errors are added directly, as the authors did: 0.3 K for the load, 0.4 K for the losses, and the error of your slope.');
  function done() {
    const f = P.line(marks), ok = f && marks.length >= 3;
    total(ok ? `${f.at.toFixed(2)} K` : '-'); air(ok ? `${f.b.toFixed(2)} \u00b1 ${f.err.toFixed(2)} K` : '-'); act['Undo last'].disabled = !marks.length;
    if (ok && loss.value && lobe.value) { const r = P.rest(f); left(`${r.value.toFixed(2)} \u00b1 ${r.err.toFixed(2)} K`); ui.answer(r.value, r.err); } else left('-');
    graph.redraw();
  }
  ui.loop((dt) => {
    clock += dt; wait += dt;
    if (auto.value && wait > 1.5) { sw.set(to === 'load' ? 'antenna' : 'load'); }
    drift += dt * (-drift * 0.3) + Math.sqrt(dt) * 0.02 * rand.normal();
    if (last !== `${setting()} ${to}`) { last = `${setting()} ${to}`; moved = clock; }
    const set = P.load(att.value, guide), want = (to === 'load' ? 0 : P.antenna(elev.value) - set) + drift;
    smooth += (want - smooth) * Math.min(1, dt * 14);
    trace.push({ t: clock, v: smooth + 0.04 * rand.normal(), to, key: setting(), settled: clock - moved > 0.5 }); while (trace.length && trace[0].t < clock - SPAN - 1) trace.shift();
    chart.redraw();
  });
  done();
}
