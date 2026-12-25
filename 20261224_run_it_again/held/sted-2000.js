import * as P from './sted-2000.physics.js';

const SPAN = 700, STEP = 20, PEAK = 400, DARK = 4, APART = 250, CELL = 10, NR = 40, NZ = SPAN / CELL + 1;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  let scan = null, before = null, pos = -SPAN, noted = [], shift = 0, held = null;
  const maps = {};
  const map = (key, f) => (maps[key] ??= Float32Array.from({ length: (NR + 1) * NZ }, (_, i) => f((i % (NR + 1)) * CELL, Math.floor(i / (NR + 1)) * CELL)));
  const at = (m, r, z) => { const a = Math.min(NR - 0.001, Math.abs(r) / CELL), b = Math.min(NZ - 1.001, Math.abs(z) / CELL), i = Math.floor(a), j = Math.floor(b), u = a - i, v = b - j, k = j * (NR + 1) + i; return (m[k] * (1 - u) + m[k + 1] * u) * (1 - v) + (m[k + NR + 1] * (1 - u) + m[k + NR + 2] * u) * v; };
  const centres = () => (kind.value === 'two' ? [-APART / 2, APART / 2] : [0]);
  const mean = (z) => DARK + PEAK * centres().reduce((s, c) => s + P.bead(z + c + shift, power.value, plate.value === 'in'), 0);

  let pic = null, picKey = '';
  function focus() {
    const key = `${power.value} ${plate.value}`; if (key === picKey) return pic; picKey = key;
    const G = map('green', P.green), R = map(plate.value, (r, z) => P.red(r, z, plate.value === 'in')), W = 350, H = 175, c = document.createElement('canvas'); c.width = W; c.height = H;
    const g = c.getContext('2d'), im = g.createImageData(W, H), k = power.value / P.FULL;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const z = (x + 0.5) * 4 - SPAN, r = (y + 0.5) * 4 - 350, a = at(G, r, z) ** 0.7, b = k ? (k * at(R, r, z)) ** 0.7 : 0, i = 4 * (y * W + x);
      im.data[i] = Math.min(255, 5 + 120 * a + 215 * b); im.data[i + 1] = Math.min(255, 5 + 205 * a + 22 * b); im.data[i + 2] = Math.min(255, 5 + 40 * a + 30 * b); im.data[i + 3] = 255;
    }
    g.putImageData(im, 0, 0); return (pic = c);
  }

  const view = ui.canvas({
    ratio: 2.7, minHeight: 190, label: 'Side view of the focus, with the bead on its way through it',
    caption: 'The focus from the side, to scale; depth runs left to right. First beam yellow-green, second beam red. White rings are beads.',
    draw(g, w, h) {
      const L = 62, W = w - 76, s = W / (2 * SPAN), cy = h / 2, X = (z) => L + (z + SPAN) * s;
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      g.save(); g.beginPath(); g.rect(L, 0, W, h); g.clip(); g.imageSmoothingEnabled = true; g.drawImage(focus(), L, cy - 350 * s, W, 700 * s); g.restore();
      g.strokeStyle = 'rgba(255,255,255,.25)'; g.lineWidth = 1; g.setLineDash([3, 5]); g.beginPath(); g.moveTo(L, cy); g.lineTo(L + W, cy); g.stroke(); g.setLineDash([]);
      for (const c of centres()) { const x = X(pos + c); if (x < L - 5 || x > L + W + 5) continue; g.strokeStyle = '#ffffff'; g.lineWidth = 1.5; g.beginPath(); g.arc(x, cy, Math.max(3, P.BEAD / 2 * s), 0, 2 * Math.PI); g.stroke(); }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Lens', 8, cy - 10); g.strokeStyle = '#a3a3a3'; g.beginPath(); g.moveTo(8, cy); g.lineTo(46, cy); g.moveTo(40, cy - 4); g.lineTo(46, cy); g.lineTo(40, cy + 4); g.stroke();
      const b = 200 * s, x0 = L + W - b - 8; g.strokeStyle = '#cfcfcf'; g.beginPath(); g.moveTo(x0, h - 10); g.lineTo(x0 + b, h - 10); g.stroke(); g.fillStyle = '#cfcfcf'; g.textAlign = 'right'; g.fillText('200 nm', L + W - 8, h - 17);
    },
  });

  const chart = ui.plot({
    x: 'Position of the bead, nm', y: 'Counts', ratio: 2.9, minHeight: 230, xlim: [-SPAN, SPAN], ylim: () => [0, scan?.kind === 'two' ? 760 : 520], label: 'Counts against position, with your marks',
    series: () => [
      { name: 'This scan', points: scan?.points ?? [], dots: true, line: true, color: ui.COLORS[0] },
      { name: 'Scan before', points: before?.points ?? [], color: '#6f6f6f' },
      { name: 'Your marks', points: scan ? [[a.value, 0], [a.value, 2000]] : [], color: ui.COLORS[1] },
      { points: scan ? [[b.value, 0], [b.value, 2000]] : [], color: ui.COLORS[1] },
      { name: 'Half of the top', points: scan ? [[-SPAN, peak.value / 2], [SPAN, peak.value / 2]] : [], color: '#cfcfcf', dash: true },
    ],
    // takes the mark under the pointer, otherwise the one that belongs to this side; keeps it while dragging
    click: (x, p) => { if (!scan?.done) return; const v = Math.max(-SPAN, Math.min(SPAN, x)), da = Math.abs(v - a.value), db = Math.abs(v - b.value); if (p.type === 'down' || !held) held = Math.min(da, db) < 25 ? (da < db ? a : b) : v < 0 ? a : b; held.set(v); },
  });
  const trend = ui.plot({ x: 'Second beam, GW/cm\u00b2', y: 'Width, nm', ratio: 3.6, minHeight: 180, xlim: [-0.1, 3], ylim: [0, 700], series: () => [{ name: 'Your widths', points: noted.filter((n) => n.plate === 'in').map((n) => [n.gw, n.d]), dots: true, line: false }] });

  const change = () => view.redraw();
  ui.heading('Beams');
  const power = ui.slider({ label: 'Second beam', min: 0, max: P.FULL, step: 0.1, value: 0, format: (v) => (v ? `${v.toFixed(1)} GW/cm\u00b2` : 'off'), tip: 'Peak intensity. Light of 765 nm that arrives just after the first beam and makes excited dye give up its energy before it can glow. The first beam is 560 nm.', onInput: change });
  const plate = ui.choice({ options: { in: 'Phase plate in', out: 'Phase plate out' }, value: 'in', onChange: change });
  ui.heading('Specimen', 'Beads 48 nm across, stained with a dye. The two beads lie 250 nm apart in depth.');
  const kind = ui.choice({ options: { one: 'One bead', two: 'Two beads' }, value: 'one', onChange: () => { view.redraw(); chart.redraw(); } });
  const go = ui.buttons({ Scan: start }, { main: 'Scan' });
  const rate = ui.readout('Counts at this step');
  ui.heading('Marks', 'Judge the top of the curve through the scatter. The dashed line is drawn at half of it. Put one mark on each side, where the curve crosses that line. The marks can also be dragged in the plot.');
  const mark = (o) => ui.slider({ step: 1, format: (v) => `${Math.round(v)} nm`, min: -SPAN, max: SPAN, ...o, onInput: moved });
  const peak = ui.slider({ label: 'Top of the curve', min: 20, max: 600, step: 1, value: 500, format: (v) => `${Math.round(v)} counts`, onInput: moved });
  const a = mark({ label: 'Left mark', value: -600 }), b = mark({ label: 'Right mark', value: 600 });
  const gap = ui.readout('Between the marks');
  const act = ui.buttons({
    'Note this width': () => { const d = Math.abs(b.value - a.value); noted.push({ gw: scan.gw, plate: scan.plate, d }); scan.noted = true; book.add([scan.gw ? scan.gw.toFixed(1) : 'off', scan.gw ? scan.plate : '-', Math.round(d)]); done(); },
    Clear: () => { noted = []; book.clear(); done(); },
  }, { main: 'Note this width' });
  const book = ui.table(['Second beam, GW/cm\u00b2', 'Plate', 'Width, nm']);
  const off = ui.readout('Second beam off'), on = ui.readout('Second beam full, plate in');

  function moved() { gap(`${Math.round(Math.abs(b.value - a.value))} nm`); chart.redraw(); }
  function lock(run) { for (const s of [power, peak, a, b]) s.enable(!run); document.querySelectorAll('.seg button').forEach((x) => { x.disabled = run; }); }
  function start() {
    if (scan && !scan.done) return;
    if (scan) before = scan;
    shift = 40 * (2 * rnd() - 1); pos = -SPAN; scan = { points: [], gw: power.value, plate: plate.value, kind: kind.value, done: false, wait: 0 };
    a.set(-600); b.set(600); peak.set(500); lock(true); go.Scan.disabled = true; state();
  }
  function state() { act['Note this width'].disabled = !scan?.done || scan.noted || scan.kind === 'two'; act.Clear.disabled = !noted.length; }
  const sum = (v) => { if (!v.length) return null; const m = P.mean(v); return { m: m.m, err: Math.max(12, Number.isFinite(m.err) ? m.err : 0) }; };
  function done() {
    const x = sum(noted.filter((n) => !n.gw).map((n) => n.d)), y = sum(noted.filter((n) => n.gw > P.FULL - 0.05 && n.plate === 'in').map((n) => n.d)), t = (q) => (q ? `${Math.round(q.m)} \u00b1 ${Math.round(q.err)} nm` : '-');
    off(t(x)); on(t(y)); if (y) ui.answer(y.m, y.err); state(); trend.redraw();
  }
  ui.loop((dt) => {
    if (!scan || scan.done) return;
    scan.wait += dt * 32; let n = 0;
    while (scan.wait >= 1 && !scan.done) { scan.wait -= 1; pos = -SPAN + scan.points.length * STEP; const c = rnd.poisson(mean(pos)); scan.points.push([pos, c]); rate(String(c)); n++; if (pos >= SPAN) { scan.done = true; lock(false); go.Scan.disabled = false; state(); } }
    if (n) { view.redraw(); chart.redraw(); }
  });
  moved(); state();
}
