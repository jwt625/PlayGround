import * as P from './pound-rebka-1960.physics.js';

const TAU = 2 * Math.PI, DAY = 24, PACE = 8; // hours of counting per second

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), offset = P.OFFSET + 2 * (rnd() - 0.5), book0 = [];
  let up = true, warm = 0.3, warmAim = 0.3, running = false, hours = 0, counts = [0, 0], heat = 0, phase = 0, rays = [], needle = 0, shown = 0;
  const COL = { up: ui.COLORS[1], down: ui.COLORS[0] };

  const view = ui.canvas({
    ratio: 1.55, minHeight: 440, label: 'Section of the tower with source and detector, the absorption line and the two counters',
    caption: 'Tower, helium bag and person: heights to scale, the apparatus drawn larger. The change of colour stands for the change of energy and is exaggerated beyond measure.',
    draw(g, w, h) {
      const s = w < 560, text = (t, x, y, al = 'left', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(t, x, y); };
      const tw = s ? 122 : Math.min(w * 0.36, 300), top = 62, bot = h - 60, cx = s ? 66 : tw * 0.52, L = bot - top, half = s ? 30 : 54;
      // tower: walls, floors, ground
      g.fillStyle = '#191817'; g.fillRect(cx - half, 14, 2 * half, h - 34);
      g.fillStyle = '#5a4238'; const wall = s ? 6 : 10;
      for (const k of [-1, 1]) { const x = k < 0 ? cx - half - wall : cx + half; g.fillStyle = '#4d3a32'; g.fillRect(x, 8, wall, h - 28); g.strokeStyle = '#2f2420'; g.lineWidth = 1; g.beginPath(); for (let y = 14; y < h - 20; y += 6) { g.moveTo(x, y + 0.5); g.lineTo(x + wall, y + 0.5); } g.stroke(); }
      g.fillStyle = '#4d3a32'; g.fillRect(cx - half - wall, 6, 2 * (half + wall), 8); g.fillStyle = '#2b2b29'; g.fillRect(0, h - 20, tw + 6, 20);
      g.fillStyle = '#35322f'; for (let i = 1; i < 5; i++) { const y = top + L * i / 5; g.fillRect(cx - half, y, half - (s ? 11 : 17), 4); g.fillRect(cx + (s ? 11 : 17), y, half - (s ? 11 : 17), 4); }
      // person, 1.75 m
      const ph = 1.75 / P.HEIGHT * L, px = cx + half * 0.7, py = h - 20; g.fillStyle = '#8b8b88'; g.beginPath(); g.arc(px, py - ph * 0.92, ph * 0.085, 0, TAU); g.fill(); g.fillRect(px - ph * 0.11, py - ph * 0.8, ph * 0.22, ph * 0.42); g.fillRect(px - ph * 0.1, py - ph * 0.4, ph * 0.08, ph * 0.4); g.fillRect(px + ph * 0.02, py - ph * 0.4, ph * 0.08, ph * 0.4);
      // helium bag
      const bw = s ? 8 : 12; g.fillStyle = 'rgba(190,210,220,.08)'; g.strokeStyle = 'rgba(190,210,220,.45)'; g.fillRect(cx - bw, top + 14, 2 * bw, L - 28); g.strokeRect(cx - bw, top + 14, 2 * bw, L - 28);
      // rays
      for (const r of rays) { const y = r.up ? bot - r.z * L : top + r.z * L, e = (r.up ? r.z : 1 - r.z), c = [90 + 165 * e, 150 - 50 * e, 255 - 185 * e]; g.strokeStyle = `rgb(${c.map(Math.round)})`; g.lineWidth = 1.6; g.beginPath(); const per = 2.1 + 1.7 * e; for (let i = -8; i <= 8; i += 0.5) g.lineTo(cx + r.x * bw + 3 * Math.exp(-i * i / 26) * Math.sin(i / per * TAU * 0.5), y + i); g.stroke(); }
      // source and detector
      const ys = up ? bot : top, yd = up ? top : bot, o = up ? 1 : -1, move = (ui.calm ? 0 : 3.5 * Math.sin(phase));
      g.fillStyle = '#44474a'; g.fillRect(cx - 13, ys + (o > 0 ? 10 : -26), 26, 16); g.fillStyle = '#8a8f92'; g.fillRect(cx - 3, ys + (o > 0 ? 2 : -12), 6, 10);
      g.fillStyle = '#e8c06a'; g.fillRect(cx - 11, ys - 2 - move, 22, 4);
      g.fillStyle = '#b9c4ca'; g.fillRect(cx - 17, yd + (o > 0 ? 6 : -9), 34, 3); g.fillStyle = '#5c6a72'; g.fillRect(cx - 17, yd + (o > 0 ? -2 : 0), 34, 6); g.fillStyle = '#3e4143'; g.fillRect(cx - 12, yd + (o > 0 ? -20 : 8), 24, 16);
      const lx = cx + half + wall + 8;
      if (!s) { text('Source', lx, ys + 4, 'left', '#cfcfcf'); text('Absorber', lx, yd - 4, 'left', '#cfcfcf'); text('and detector', lx, yd + 13, 'left', '#cfcfcf'); }
      else { text(up ? 'Detector' : 'Source', cx, 30, 'center', '#ededed'); text(up ? 'Source' : 'Detector', cx - half + 2, h - 5, 'left', '#ededed'); }
      const mx = lx + 5; if (!s) { g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.moveTo(mx, top + 26); g.lineTo(mx, bot - 26); g.moveTo(mx - 4, top + 26); g.lineTo(mx + 4, top + 26); g.moveTo(mx - 4, bot - 26); g.lineTo(mx + 4, bot - 26); g.stroke(); text('22.6 m', mx + 9, (top + bot) / 2 + 4); }

      // right: the line, with the source swinging between its flanks
      const x0 = tw + (s ? 14 : 52), x1 = w - 14, y0 = s ? 50 : 46, y1 = h * 0.5, X = (v) => (x0 + x1) / 2 + v / 230 * (x1 - x0) / 2, Y = (t) => y1 - 14 - (t - 0.76) / 0.25 * (y1 - y0 - 14);
      text(s ? 'Rays through' : 'Rays passing the absorber', x0, 20, 'left', '#cfcfcf'); if (s) text('the absorber', x0, 36, 'left', '#cfcfcf');
      for (const k of [-1, 1]) { g.fillStyle = k > 0 ? 'rgba(210,142,5,.25)' : 'rgba(0,168,136,.25)'; const a = X(k * P.SWING), b = X(k * P.SWING * Math.SQRT1_2); g.fillRect(Math.min(a, b), y0, Math.abs(a - b), y1 - y0); }
      g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y1); g.lineTo(x1, y1); g.moveTo(X(0), y1); g.lineTo(X(0), y1 + 5); g.stroke();
      g.strokeStyle = '#ededed'; g.lineWidth = 2; g.beginPath(); for (let v = -230; v <= 230; v += 4) g.lineTo(X(v), Y(P.transmitted(v))); g.stroke();
      const v = P.SWING * Math.cos(phase), c = Math.abs(v) < P.SWING * Math.SQRT1_2 ? '#8a8a8a' : v > 0 ? ui.COLORS[3] : ui.COLORS[2];
      g.fillStyle = c; g.beginPath(); g.arc(X(v), Y(P.transmitted(v)), 6, 0, TAU); g.fill();
      text(s ? 'away' : 'Source moving away', x0, y1 + 18, 'left', ui.COLORS[2]); text(s ? 'towards' : 'moving towards', x1, y1 + 18, 'right', ui.COLORS[3]);

      // two counters and the balance between them
      const yb = y1 + (s ? 44 : 52), cw = (x1 - x0 - 12) / 2;
      for (const k of [0, 1]) { const x = x0 + (k ? cw + 12 : 0), val = k ? counts[0] : counts[1], on = running && (k ? v > P.SWING * Math.SQRT1_2 : v < -P.SWING * Math.SQRT1_2);
        g.fillStyle = on ? '#22221f' : '#131313'; g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.fillRect(x, yb, cw, 38); g.strokeRect(x, yb, cw, 38); g.font = `600 ${s ? 14 : 20}px ui-monospace, Menlo, monospace`; text(String(val).replace(/\B(?=(\d{3})+$)/g, '\u2009'), x + cw - 8, yb + (s ? 24 : 26), 'right', k ? '#e5ab3c' : '#3fcdb1'); g.font = '13px system-ui, sans-serif'; }
      const r = Math.min(h - 26 - yb - 58, (x1 - x0) * 0.42), nx = (x0 + x1) / 2, ny = h - 24, span = 0.95;
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(nx, ny, r, -Math.PI / 2 - span, -Math.PI / 2 + span); g.stroke();
      for (let i = -4; i <= 4; i++) { const a = i / 4 * span, l = i ? 7 : 13; g.beginPath(); g.moveTo(nx + Math.sin(a) * r, ny - Math.cos(a) * r); g.lineTo(nx + Math.sin(a) * (r - l), ny - Math.cos(a) * (r - l)); g.stroke(); }
      const a = Math.max(-1.05, Math.min(1.05, needle / 0.02)) * span; g.strokeStyle = '#ededed'; g.lineWidth = 2; g.beginPath(); g.moveTo(nx, ny); g.lineTo(nx + Math.sin(a) * (r - 4), ny - Math.cos(a) * (r - 4)); g.stroke(); g.fillStyle = '#cfcfcf'; g.fillRect(nx - 4, ny - 4, 8, 8);
      text('Balance of the counters', nx, h - 5, 'center');
    },
  });

  const used = () => book0.map((p) => ({ ...p, v: p.set + (corr.value ? P.warmSpeed(p.warm) : 0) }));
  const plot = ui.plot({
    x: 'Slow speed of the source, \u00b5m/s', y: 'Imbalance, percent', xlim: [-13, 15], ylim: [-3, 2], ratio: 2.3, minHeight: 240, label: 'Imbalance of the counters against slow speed',
    series: () => {
      const q = used(), f = P.fit(q), r = [{ points: [[-13, 0], [15, 0]], color: '#777', dash: true }];
      for (const u of [true, false]) {
        const p = q.filter((z) => z.up === u), k = u ? 'up' : 'down'; if (!p.length) continue;
        r.push({ points: p.map((z) => [z.v, 100 * z.value, 100 * z.err]), dots: true, color: COL[k], name: u ? 'Rays going up' : 'Rays going down' });
        if (f?.[k]) r.push({ points: [-13, 15].map((v) => [v, 100 * f.slope * (v - f[k].zero)]), color: COL[k] });
      }
      return r;
    },
  });
  const paint = () => { view.redraw(); plot.redraw(); };

  ui.heading('Source', 'Cobalt-57 in an iron disc. It swings to and fro some tens of times a second, and a clock-driven cylinder adds a slow, steady motion.');
  const end = ui.choice({ options: { up: 'Source at the bottom', down: 'Source at the top' }, value: 'up', onChange: (k) => { up = k === 'up'; rays = []; fresh(); } });
  const speed = ui.slider({ label: 'Slow speed', min: -12, max: 12, step: 0.5, value: -6, format: (v) => (v > 0 ? '+' : '') + v.toFixed(1) + ' \u00b5m/s', tip: 'Positive is towards the absorber, which raises the frequency that arrives. At the right speed this makes up for everything that lowers it.', onInput: () => fresh() });
  const b = ui.buttons({ Count: () => {
    if (!running) { fresh(); running = true; heat = 0; } else {
      running = false; if (!(counts[0] + counts[1])) { able(); paint(); return; } // stopped before the first count
      const q = P.reading(counts), t = heat / hours + 0.03 * rnd.normal();
      book0.push({ set: speed.value, up, warm: t, ...q });
      book.add([up ? 'up' : 'down', speed.value.toFixed(1), (hours / DAY).toFixed(1), (t >= 0 ? '+' : '') + t.toFixed(2), `${(100 * q.value).toFixed(2)} \u00b1 ${(100 * q.err).toFixed(2)}`]);
    }
    able(); paint();
  } }, { main: 'Count' });
  const rT = ui.readout('Counting time', 'Eight hours pass in a second.'), rI = ui.readout('Imbalance', 'Counts while the source moves towards the absorber, minus counts while it moves away, as a share of all counts.'), rK = ui.readout('Source warmer by', 'From a thermocouple between source and absorber, good to 0.03 degrees.');
  const book = ui.table(['Rays', '\u00b5m/s', 'Days', 'Warmer, \u00b0C', 'Imbalance, %']);

  ui.heading('Balance', 'A line is fitted through each set of readings. Both lines have the same slope.');
  const corr = ui.toggle({ label: 'Correct for temperature', tip: 'Warm iron atoms move faster and emit at a slightly lower frequency: 2.2 parts in 10\u00b9\u2075 for each degree. Without the correction no error is given with your result. The correction moves each reading sideways by the equivalent speed.', onChange: () => { able(); plot.redraw(); } });
  const rU = ui.readout('Balanced, rays up', 'The slow speed at which the two counters agree. Most of it makes up for a difference between the iron of the source and of the absorber.'), rD = ui.readout('Balanced, rays down');
  const b2 = ui.buttons({ 'Compare the two lines': () => { const f = P.fit(used()); if (f?.err) ui.answer(f.value, corr.value ? f.err : null); }, Clear: () => { book0.length = 0; book.clear(); fresh(); able(); } }, { main: 'Compare the two lines' });

  const ends = [...document.querySelectorAll('#panel .seg button')];
  function fresh() { hours = 0; counts = [0, 0]; needle = 0; tell(); paint(); }
  function able() {
    const f = P.fit(used()), show = (q) => (q ? `${q.zero.toFixed(2)} \u00b1 ${q.err.toFixed(2)} \u00b5m/s` : '-');
    b.Count.textContent = running ? 'Stop and note' : 'Count'; speed.enable(!running); for (const x of ends) x.disabled = running;
    rU(show(f?.up)); rD(show(f?.down)); b2['Compare the two lines'].disabled = !f?.err; b2['Compare the two lines'].title = f?.err ? '' : 'Count at two speeds or more, from both ends'; b2.Clear.disabled = !book0.length;
  }
  function tell() { const q = P.reading(counts); rT((hours / DAY).toFixed(1) + ' days'); rI(counts[0] + counts[1] > 0 ? `${(100 * q.value).toFixed(2)} \u00b1 ${(100 * q.err).toFixed(2)} %` : '-'); rK((warm >= 0 ? '+' : '') + warm.toFixed(2) + ' \u00b0C'); }
  able(); tell();

  ui.loop((dt, t) => {
    if (running) {
      if (rnd() < dt / 2.5) warmAim = rnd() - 0.5;
      warm += (warmAim - warm) * Math.min(1, dt * 0.8);
      const n = P.count(dt * PACE, speed.value, { up, warm, offset }, rnd); counts[0] += n[0]; counts[1] += n[1]; hours += dt * PACE; heat += warm * dt * PACE;
    }
    const aim = hours > 2 ? P.reading(counts).value : 0; needle += (aim - needle) * Math.min(1, dt * 5);
    if (t - shown > 0.15) { shown = t; tell(); }
    if (ui.calm && !running) return;
    if (!ui.calm) {
      phase = (phase + dt * 3.2) % TAU;
      if (rnd() < dt * (running ? 14 : 4)) rays.push({ z: 0, up, x: rnd() * 1.2 - 0.6 });
      for (const r of rays) r.z += dt * 0.42; rays = rays.filter((r) => r.z < 1);
    }
    view.redraw();
  });
}
