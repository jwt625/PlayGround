import * as P from './rubens-planck-1900.physics.js';

const BODIES = { '-188': 'Liquid air', '-80': 'Dry ice', 20: 'Room', 250: '250 \u00b0C', 500: '500 \u00b0C', 750: '750 \u00b0C', 1000: '1000 \u00b0C', 1250: '1250 \u00b0C', 1500: '1500 \u00b0C' };
const glow = (T) => { const k = Math.max(0, Math.min(1, (T - 780) / 900)); return [Math.round(24 + 231 * Math.min(1, k * 1.5)), Math.round(24 + 176 * k ** 1.5), Math.round(26 + 90 * k ** 3)]; };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  let T = 293, open = false, spot = 0, drift = 0, still = 0, data = { salt: [], fluorite: [] };
  const target = () => (open ? P.signal(kind.value, T, faces.value) + P.leak(kind.value, T, faces.value) : 0);

  const view = ui.canvas({
    ratio: 1.9, minHeight: 320, label: 'Black body, reflecting crystals, thermopile and the galvanometer scale',
    caption: 'Top: the path of the heat, not to scale. Bottom: the galvanometer scale in millimetres; the spot is thrown by a small mirror.',
    draw(g, w, h) {
      const top = h * 0.62, bx = w * 0.1, by = top * 0.5, n = faces.value, x0 = w * 0.3, x1 = w * 0.78, [r, gg, b] = glow(T), narrow = w < 560;
      g.fillStyle = '#33302c'; g.fillRect(bx - w * 0.07, by - top * 0.24, w * 0.13, top * 0.48); g.strokeStyle = '#6a6a6a'; g.strokeRect(bx - w * 0.07, by - top * 0.24, w * 0.13, top * 0.48);
      const gr = g.createRadialGradient(bx, by, 0, bx, by, top * 0.2); gr.addColorStop(0, `rgb(${r},${gg},${b})`); gr.addColorStop(1, `rgba(${r},${gg},${b},.12)`); g.fillStyle = gr; g.fillRect(bx - w * 0.045, by - top * 0.15, w * 0.105, top * 0.3);
      // shutter
      const sx = w * 0.21, sy = by + top * 0.25 * (sx + 10 - bx - w * 0.06) / ((n > 1 ? x0 : (x0 + x1) / 2) - bx - w * 0.06); // opening on the line to the first crystal
      g.fillStyle = '#5b7689'; if (open) g.fillRect(sx - 3, sy - top * 0.42, 6, top * 0.24); else g.fillRect(sx - 3, sy - top * 0.13, 6, top * 0.26);
      g.fillStyle = '#454545'; g.fillRect(sx + 8, sy - top * 0.3, 4, top * 0.24); g.fillRect(sx + 8, sy + top * 0.06, 4, top * 0.14);
      // crystals, zigzag; the wide warm line is ordinary heat, the thin one the residual rays
      const pts = [[bx + w * 0.06, by]]; for (let i = 0; i < n; i++) pts.push([n > 1 ? x0 + (x1 - x0) * i / (n - 1) : (x0 + x1) / 2, by + (i % 2 ? -1 : 1) * top * 0.25]); pts.push([w * 0.92, by]);
      if (open) for (let i = 0; i + 1 < pts.length; i++) { const heat = 0.25 ** i; for (const [lw, c] of [[1 + 9 * heat, `rgba(210,110,60,${0.12 + 0.6 * heat})`], [2, '#cfcfcf']]) { g.lineWidth = lw; g.strokeStyle = c; g.beginPath(); g.moveTo(...pts[i]); g.lineTo(...pts[i + 1]); g.stroke(); } }
      g.lineWidth = 1;
      for (let i = 0; i < n; i++) { const [x, y] = pts[i + 1], [px, py] = pts[i], [qx, qy] = pts[i + 2], li = Math.hypot(x - px, y - py), lo = Math.hypot(qx - x, qy - y), cw = Math.min(54, (x1 - x0) / 7); g.save(); g.translate(x, y); g.rotate(Math.atan2((qy - y) / lo - (y - py) / li, (qx - x) / lo - (x - px) / li) + Math.PI / 2); // each face stands square to the middle between the two rays
        g.fillStyle = kind.value === 'salt' ? '#8fa3ad' : '#8c7fae'; g.fillRect(-cw / 2, 1, cw, 12); g.strokeStyle = '#d6dde0'; g.beginPath(); g.moveTo(-cw / 2, 0); g.lineTo(cw / 2, 0); g.stroke(); g.restore(); }
      g.fillStyle = '#1c1c1c'; g.strokeStyle = '#a3a3a3'; g.fillRect(w * 0.92, by - 20, 14, 40); g.strokeRect(w * 0.92, by - 20, 14, 40); g.fillStyle = '#c9a15a'; for (let k = 0; k < 6; k++) g.fillRect(w * 0.92 + 3, by - 17 + k * 6, 8, 3);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Black body', bx + 4, by + top * 0.24 + 18); g.fillText('Shutter', sx + 6, by + top * 0.3 + (narrow ? 34 : 18)); g.fillText(P.CRYSTALS[kind.value].name + (narrow ? '' : ' faces'), (x0 + x1) / 2, top * 0.97); g.textAlign = 'right'; g.fillText('Thermopile', w - 8, by + 38);
      // scale
      const y = h * 0.83, X = (v) => 30 + (v + 40) / 270 * (w - 60); g.strokeStyle = '#6a6a6a'; g.fillStyle = '#d9d3c0'; g.fillRect(X(-40), y - 14, X(230) - X(-40), 28);
      const wd = 9, s = g.createLinearGradient(X(spot) - wd, 0, X(spot) + wd, 0); s.addColorStop(0, 'rgba(255,190,60,0)'); s.addColorStop(0.5, 'rgba(255,150,10,.95)'); s.addColorStop(1, 'rgba(255,190,60,0)'); g.fillStyle = s; g.fillRect(X(spot) - wd, y - 14, 2 * wd, 28); g.fillStyle = '#111'; g.fillRect(X(spot) - 0.5, y - 14, 1, 28);
      g.textAlign = 'center'; for (let v = -40; v <= 230; v += 2) { const big = v % 50 === 0, m = v % 10 === 0; if (!m && w < 700) continue; g.fillStyle = '#333'; g.fillRect(X(v), y + 14 - (big ? 12 : m ? 8 : 4), 1, big ? 12 : m ? 8 : 4); if (big) { g.fillStyle = '#a3a3a3'; g.fillText(String(v), X(v), y + 30); } }
    },
  });
  const graph = ui.plot({ x: 'Temperature, \u00b0C', y: 'Deflection, mm', ratio: 2.2, minHeight: 240, xlim: [-273, 1600], ylim: [-60, 230], series: () => {
    const p = data[kind.value], at = p.find((q) => q[0] === 1273)?.[1], xs = Array.from({ length: 90 }, (_, i) => 60 + i * 20.5), s = [{ name: 'Your readings', points: p.map(([t, v]) => [t - 273, v]), dots: true, line: false, color: '#ededed' }];
    if (at) for (const [name, law, c] of [['Wien', P.wien, 0], ['Rayleigh', P.rayleigh, 3], ['Planck', P.planck, 2]]) s.push({ name, points: xs.map((t) => [t - 273, P.curve(law, kind.value, t, at)]), color: ui.COLORS[c] });
    return s;
  } });

  ui.heading('Crystal', 'Rock salt returns only a band near 51 \u00b5m, fluorite two bands near 24 and 32 \u00b5m. Both are far outside what the eye sees.');
  const kind = ui.choice({ options: { salt: 'Rock salt', fluorite: 'Fluorite' }, value: 'salt', onChange: (k) => { faces.input.max = P.CRYSTALS[k].full; faces.set(P.CRYSTALS[k].full); paint(); } });
  const faces = ui.slider({ label: 'Faces', min: 1, max: 6, step: 1, value: 6, format: (v) => String(v), onInput: () => { still = 0; view.redraw(); } });
  ui.heading('Black body');
  ui.choice({ options: Object.entries(BODIES).sort((a, b) => a[0] - b[0]), value: 20, onChange: (t) => { T = +t + 273; still = 0; view.redraw(); } });
  const b = ui.buttons({ 'Open shutter': () => { open = !open; still = 0; b['Open shutter'].textContent = open ? 'Close shutter' : 'Open shutter'; } });
  const reading = ui.readout('Spot', 'It takes a few seconds to settle and creeps a little.');
  const leakShare = ui.readout('Leaked heat', 'A plate of rock salt stops the wanted rays and lets 90 percent of the leaked heat through. That is how the leak was measured, and it is subtracted from what you note.');
  ui.heading('Notebook');
  const book = ui.table(['Body', 'Crystal', 'Spot, mm', 'Leak removed, mm']);
  const c = ui.buttons({
    'Note the reading': () => {
      const l = P.leak(kind.value, T, faces.value) * (1 + 0.1 * rnd.normal()), v = spot - l, p = data[kind.value], i = p.findIndex((q) => q[0] === T);
      const full = P.CRYSTALS[kind.value], scale = full.reflect ** (full.full - faces.value); // refer readings to the full set of faces
      i < 0 ? p.push([T, v * scale]) : (p[i][1] = v * scale); p.sort((q, r) => q[0] - r[0]);
      book.add([BODIES[T - 273], full.name, spot.toFixed(1), l.toFixed(1)]); c.Clear.disabled = false; paint();
    },
    Clear: () => { data = { salt: [], fluorite: [] }; book.clear(); c.Clear.disabled = true; paint(); },
  }, { main: 'Note the reading' }); c.Clear.disabled = true; c['Note the reading'].disabled = true;
  ui.heading('How far each formula misses', 'Root mean square distance between your readings and the curve through your 1000 \u00b0C reading.');
  const miss = Object.fromEntries([['Wien', P.wien], ['Rayleigh', P.rayleigh], ['Planck', P.planck]].map(([k, f]) => [k, [ui.readout(k), f]]));
  const got = ui.readout('hc/k, best fit of Planck');

  function paint() {
    const p = data[kind.value], at = p.find((q) => q[0] === 1273)?.[1], rest = p.filter((q) => q[0] !== 1273 && q[0] !== 293);
    for (const k in miss) { const [out, law] = miss[k]; out(at && rest.length ? `${Math.sqrt(rest.reduce((s, [t, v]) => s + (v - P.curve(law, kind.value, t, at)) ** 2, 0) / rest.length).toFixed(1)} mm` : '-'); }
    const f = rest.length > 3 && at ? P.fit(P.planck, kind.value, p.filter((q) => q[0] !== 293), 1000, 60000) : null;
    got(f ? `${ui.num(f.c2, 3)} \u00b1 ${ui.num(f.err, 1)} \u00b5m K` : '-'); if (f && f.err) ui.answer(f.c2, f.err);
    view.redraw(); graph.redraw();
  }
  let shown = 0;
  ui.loop((dt, t) => {
    drift += (-drift / 20 + 0.12 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3))) * dt;
    const want = target() + drift + 0.25 * rnd.normal() * Math.sqrt(dt * 10); spot += (want - spot) * Math.min(1, dt * 1.6); still = Math.abs(want - spot) < 1.5 ? still + dt : 0;
    if (t - shown > 0.2) { shown = t; reading(`${(+spot.toFixed(1) || 0).toFixed(1)} mm${open && still < 0.8 ? ', moving' : ''}`); const s = P.signal(kind.value, T, faces.value), l = P.leak(kind.value, T, faces.value); leakShare(open && T !== 293 ? `${(100 * l / (l + s)).toFixed(l / (l + s) < 0.1 ? 1 : 0)} %` : '-'); c['Note the reading'].disabled = !open || still < 0.8; }
    view.redraw();
  });
}
