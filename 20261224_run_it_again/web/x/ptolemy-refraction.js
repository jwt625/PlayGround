import * as P from './ptolemy-refraction.physics.js';

const TAU = 2 * Math.PI, G = P.DEG, FIELD = 2.3; // half the field of the eye, degrees
const half = (v) => Math.round(v * 2) / 2, show = (v) => (v === null ? '' : (v < 0 ? '\u2212' : '') + (Number.isInteger(2 * v) ? Math.abs(v).toFixed(1) : Math.abs(v).toFixed(2)));

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9); let level = 0.004 * rnd.normal(), kind = 'water', hold = null, last = 0;
  const got = { water: {}, glass: {} }, open = { water: false, glass: false };
  const mean = (a) => a.reduce((p, q) => p + q, 0) / a.length, mine = (k = kind) => P.SET.filter((i) => got[k][i]).map((i) => [i, mean(got[k][i])]);
  const h = () => (kind === 'water' ? level : level / 2); // a glass block is set, not poured
  const lay = (w, H) => { const tall = w < 560, sw = tall ? w : w * 0.62, sh = tall ? H - w * 0.5 - 40 : H, k = Math.min(sw / 3.3, sh / 3.28), r = tall ? w * 0.235 : Math.min(w * 0.165, H * 0.212), z = r; return { tall, sw, sh, k, cx: (sw - 3.3 * k) / 2 + 1.98 * k, cy: sh - 1.27 * k, r, ex: tall ? r + 8 : w * 0.81, ey: tall ? H - r - 12 : r + 30, z, zx: tall ? w - z - 8 : w * 0.81, zy: tall ? H - z - 12 : H - z - 14 }; };

  const view = ui.canvas({
    ratio: 1.85, minHeight: 540, label: 'Copper disc half under water, the pins as the eye sees them, and the arc read close up',
    caption: 'The disc from the front, the pins seen along the line of sight, and the arc at the rod. Drag the rod, or drag sideways in the small views for fine setting.',
    draw(g, w, H) {
      const L = lay(w, H), { k, cx, cy } = L, i = marker.value, rho = rod.value, X = (x) => cx + x * k, Y = (y) => cy - y * k, glass = kind === 'glass', lv = h();
      g.save(); g.beginPath(); g.rect(0, 0, L.sw, L.sh); g.clip();
      // disc
      const m = g.createLinearGradient(X(-1), Y(1), X(1), Y(-1)); m.addColorStop(0, '#6b4a26'); m.addColorStop(0.45, '#4a3219'); m.addColorStop(1, '#2f2010');
      g.fillStyle = m; g.beginPath(); g.arc(cx, cy, 1.08 * k, 0, TAU); g.fill(); g.strokeStyle = '#a5794a'; g.lineWidth = 1; g.stroke(); g.beginPath(); g.arc(cx, cy, 0.9 * k, 0, TAU); g.stroke();
      if (glass) { g.fillStyle = 'rgba(150,200,190,.28)'; g.strokeStyle = 'rgba(200,235,225,.8)'; g.beginPath(); g.arc(cx, Y(lv), P.GLASS * k, 0, Math.PI); g.closePath(); g.fill(); g.stroke(); }
      g.strokeStyle = '#d3a673'; g.fillStyle = '#e4c49a'; g.font = '12px system-ui, sans-serif'; g.textAlign = 'center';
      for (let a = 0; a < 360; a += k > 120 ? 1 : 2) { const s = Math.sin(a * G), c = Math.cos(a * G), l = a % 10 ? (a % 5 ? 0.03 : 0.055) : 0.08; g.lineWidth = a % 10 ? 0.6 : 1.2; g.beginPath(); g.moveTo(X(s), Y(c)); g.lineTo(X((1 - l) * s), Y((1 - l) * c)); g.stroke(); const q = a > 270 ? 360 - a : Math.abs(180 - a); if (((a > 270 || a === 0) || (a > 90 && a <= 180)) && a % (k > 130 ? 10 : 30) === 0) g.fillText(q === 180 ? 0 : q, X(0.835 * s), Y(0.835 * c) + 4); }
      g.strokeStyle = 'rgba(228,196,154,.35)'; g.beginPath(); g.moveTo(X(0), Y(0.78)); g.lineTo(X(0), Y(-0.78)); g.moveTo(X(-0.98), Y(0)); g.lineTo(X(0.98), Y(0)); g.stroke();
      // water in its basin
      if (!glass) { g.fillStyle = 'rgba(38,96,122,.42)'; g.fillRect(X(-1.22), Y(lv), 2.44 * k, 1.17 * k); g.strokeStyle = 'rgba(170,215,232,.8)'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(X(-1.22), Y(lv)); g.lineTo(X(1.22), Y(lv)); g.stroke(); g.strokeStyle = '#8a8a8a'; g.lineWidth = 3; g.beginPath(); g.moveTo(X(-1.23), Y(0.07)); g.lineTo(X(-1.23), Y(-1.18)); g.lineTo(X(1.23), Y(-1.18)); g.lineTo(X(1.23), Y(0.07)); g.stroke(); }
      // straight line through marker and centre; light from the rod to the eye
      const si = Math.sin(i * G), ci = Math.cos(i * G), E = [-P.EYE * si, P.EYE * ci];
      g.lineWidth = 1; g.strokeStyle = 'rgba(237,237,237,.55)'; g.setLineDash([5, 5]); g.beginPath(); g.moveTo(X(E[0]), Y(E[1])); g.lineTo(X(si), Y(-ci)); g.stroke(); g.setLineDash([]);
      const off = P.seenAt(i, rho, kind, lv), ray = P.sight(i, off, kind, lv);
      if (light.value && ray && Math.abs(ray.arc - rho) < 0.5) { g.strokeStyle = '#ffd98a'; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); ray.pts.forEach(([x, y], q) => (q ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.stroke(); }
      g.fillStyle = '#e76624'; g.beginPath(); g.arc(X(-si), Y(ci), 6, 0, TAU); g.fill(); g.fillStyle = '#fff'; g.beginPath(); g.arc(cx, cy, 5, 0, TAU); g.fill();
      const sr = Math.sin(rho * G), cr = Math.cos(rho * G); g.strokeStyle = '#8fd0a6'; g.lineWidth = 5; g.beginPath(); g.moveTo(X(0.94 * sr), Y(-0.94 * cr)); g.lineTo(X(1.14 * sr), Y(-1.14 * cr)); g.stroke();
      g.save(); g.translate(X(E[0]), Y(E[1])); g.rotate(Math.PI / 2 - i * G); g.fillStyle = '#ededed'; g.beginPath(); g.ellipse(0, 0, 11, 6.5, 0, 0, TAU); g.fill(); g.fillStyle = '#111'; g.beginPath(); g.arc(4, 0, 3.4, 0, TAU); g.fill(); g.restore();
      g.font = '13px system-ui, sans-serif'; g.fillStyle = '#b8b8b8'; g.textAlign = 'left'; const lx = L.tall ? L.sw - 104 : L.sw - 118; [['#e76624', 'Upper marker'], ['#fff', 'Centre pin'], ['#8fd0a6', 'Rod']].forEach(([c, t], q) => { g.fillStyle = c; g.fillRect(lx, 12 + 18 * q, 8, 8); g.fillStyle = '#b8b8b8'; g.fillText(t, lx + 14, 20 + 18 * q); });
      g.restore();

      // along the line of sight: the disc edge on, three pins standing out of it
      const { ex, ey, r } = L, s = r / (FIELD * G), t = P.through(i, P.N[kind]) ** 2; g.save(); g.beginPath(); g.arc(ex, ey, r, 0, TAU); g.clip();
      g.fillStyle = glass ? '#0c1614' : '#08161d'; g.fillRect(ex - r, ey - r, 2 * r, 2 * r); g.fillStyle = '#4a3219'; g.fillRect(ex - r, ey + r * 0.72, 2 * r, r);
      const a = P.seenAt(i, rho - 0.5, kind, lv) * s, b = P.seenAt(i, rho + 0.5, kind, lv) * s, mid = off * s;
      g.fillStyle = `rgba(143,208,166,${0.95 * t})`; g.fillRect(ex + a, ey - r * 0.72, Math.max(1, b - a), r * 1.44);
      g.fillStyle = '#e9e9e9'; g.fillRect(ex - 2.5, ey - r * 0.12, 5, r * 0.84); g.fillStyle = '#e76624'; g.fillRect(ex - 4, ey + r * 0.34, 8, r * 0.38);
      if (Math.abs(mid) > r * 0.93) { const d = Math.sign(mid); g.fillStyle = '#8fd0a6'; g.beginPath(); g.moveTo(ex + d * r * 0.9, ey); g.lineTo(ex + d * r * 0.76, ey - 9); g.lineTo(ex + d * r * 0.76, ey + 9); g.fill(); g.textAlign = 'center'; g.fillText('Rod out of view', ex, ey - r * 0.4); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(ex, ey, r, 0, TAU); g.stroke();
      // arc close up
      const { zx, zy, z } = L, u = z / 6; g.save(); g.beginPath(); g.rect(zx - z, zy - z, 2 * z, 2 * z); g.clip(); g.fillStyle = '#4a3219'; g.fillRect(zx - z, zy - z, 2 * z, 2 * z);
      const at = (q, d) => { const v = (q - rho) * G, B = u / G; return [zx + (B + d) * Math.sin(v), zy - z * 0.1 - B + (B + d) * Math.cos(v)]; };
      g.strokeStyle = '#e4c49a'; g.fillStyle = '#f0d9b8'; g.textAlign = 'center'; g.font = '14px system-ui, sans-serif';
      for (let q = Math.floor(rho) - 8; q <= rho + 8; q += 0.5) { if (q < 0 || q > 90) continue; const [x0, y0] = at(q, 0), [x1, y1] = at(q, -z * (q % 1 ? 0.12 : q % 5 ? 0.24 : 0.38)); g.lineWidth = q % 5 ? 1 : 2; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); if (q % 5 === 0) { const [x, y] = at(q, -z * 0.55); g.fillText(q, x, y + 4); } }
      g.fillStyle = '#8fd0a6'; g.fillRect(zx - 1.5, zy - z * 0.1, 3, z * 1.1); g.fillRect(zx - u / 2, zy + z * 0.12, u, z); g.restore(); g.strokeStyle = '#6a6a6a'; g.strokeRect(zx - z, zy - z, 2 * z, 2 * z);
      g.font = '13px system-ui, sans-serif'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Along the line of sight', ex, ey - r - 9); g.fillText('The arc at the rod', zx, zy - z - 9);
    },
    grab: (p) => { const L = lay(p.w, p.h); return p.y > L.cy && p.y < L.sh && Math.abs(Math.atan2(p.x - L.cx, p.y - L.cy) / G - rod.value) < 12; },
    drag(p) {
      const L = lay(p.w, p.h); if (p.type === 'down') { hold = Math.hypot(p.x - L.ex, p.y - L.ey) < L.r ? 'eye' : Math.abs(p.x - L.zx) < L.z && Math.abs(p.y - L.zy) < L.z ? 'arc' : p.x < L.sw && p.y < L.sh ? 'rod' : null; last = p.x; }
      if (p.type === 'up') { hold = null; return; } if (!hold) return;
      const v = hold === 'rod' ? Math.atan2(p.x - L.cx, p.y - L.cy) / G : rod.value + (p.x - last) * (hold === 'eye' ? 0.04 : -6 / L.z); last = p.x; if (hold !== 'rod' || p.y > L.cy) rod.set(Math.max(0, Math.min(89, v)));
    },
  });

  ui.heading('Disc');
  const stuff = ui.choice({ options: { water: 'Water', glass: 'Glass' }, value: kind, onChange: (k) => { kind = k; marker.set(P.SET.find((i) => !got[k][i]) ?? 10); fill(); } });
  const marker = ui.slider({ label: 'Marker', min: 10, max: 80, step: 10, value: 10, format: (v) => `${v}\u00b0`, tip: 'The upper marker: angle from the vertical.', onInput: () => view.redraw() });
  const rod = ui.slider({ label: 'Rod', min: 0, max: 89, step: 0.05, value: 14, format: (v) => `${half(v).toFixed(1)}\u00b0`, tip: 'Place along the lower arc from the vertical, read to half a degree.', onInput: () => view.redraw() });
  const nudge = ui.buttons({ '\u2212 0.2\u00b0': () => rod.set(Math.max(0, rod.value - 0.2)), '+ 0.2\u00b0': () => rod.set(Math.min(89, rod.value + 0.2)) });
  nudge['\u2212 0.2\u00b0'].setAttribute('aria-label', 'Rod back by 0.2 degrees'); nudge['+ 0.2\u00b0'].setAttribute('aria-label', 'Rod on by 0.2 degrees');
  const light = ui.toggle({ label: 'Show the path from rod to eye', value: true, onChange: () => view.redraw() });
  const b = ui.buttons({
    'Note the arc': () => { const i = marker.value; (got[kind][i] ??= []).push(half(rod.value)); level = 0.004 * rnd.normal(); if (i < 80) marker.set(i + 10); fill(); },
    Clear: () => { got[kind] = {}; open[kind] = false; marker.set(10); fill(); },
  }, { main: 'Note the arc' });
  ui.heading('Your readings', 'Step: how much the arc grows from the angle before. Change: how much that step differs from the step before.');
  const book = ui.table(['Marker', 'Arc', 'Step', 'Change']);
  const res = ui.readout('Sine ratio', 'Sine of the marker angle over sine of the arc angle, by a straight line through zero, from four readings on.');
  ui.heading('His table');
  const his = ui.table(['Marker', 'Arc', 'Step', 'Change'], { empty: 'Opens after six readings of your own' });
  const c = ui.buttons({ 'Open his table': () => { open[kind] = true; fill(); } });
  const rows = (t, r) => { t.clear(); r.forEach(([i, v], k) => { const s = (q) => (q > 0 && r[q][0] - r[q - 1][0] === 10 ? r[q][1] - r[q - 1][1] : null), a = s(k), d = a === null || k < 2 || s(k - 1) === null ? null : a - s(k - 1); t.add([`${i}\u00b0`, show(v), show(a), show(d)]); }); };
  const theirs = () => (open[kind] ? P.SET.map((i, k) => [i, P.TABLE[kind][k]]) : []);
  const diff = (r) => r.slice(1).map((v, k) => [v[0] - 5, v[0] - r[k][0] === 10 ? v[1] - r[k][1] : NaN]);
  const g1 = ui.plot({ x: 'Marker, degrees', y: 'Step of the arc, degrees', ratio: 2.7, minHeight: 230, xlim: [0, 85], ylim: [0, 10], series: () => [{ name: 'His steps', points: diff(theirs()), dots: true, line: true, color: ui.COLORS[1] }, { name: 'Your steps', points: diff(mine()).filter((v) => Number.isFinite(v[1])), dots: true, line: false, color: ui.COLORS[0] }] });
  const g2 = ui.plot({ x: 'Sine of the arc angle', y: 'Sine of the marker angle', ratio: 2.7, minHeight: 230, xlim: [0, 0.85], ylim: [0, 1.05], series: () => { const s = (r) => r.map(([i, v]) => [Math.sin(v * G), Math.sin(i * G)]), m = mine(), f = m.length > 3 ? P.ratio(m).k : 0; return [{ name: 'His', points: s(theirs()), dots: true, line: false, color: ui.COLORS[1] }, { name: 'Yours', points: s(m), dots: true, line: false, color: ui.COLORS[0] }, { name: 'Line through yours', points: f ? [[0, 0], [1.05 / f, 1.05]] : [], color: '#8a8a8a', dash: true }]; } });
  function fill() {
    const m = mine(), f = m.length > 3 ? P.ratio(m) : null; rows(book, m); rows(his, theirs()); res(f ? `${f.k.toFixed(3)} \u00b1 ${f.err.toFixed(3)}` : '-'); if (f && kind === 'water') ui.answer(f.k, f.err);
    b.Clear.disabled = !m.length; c['Open his table'].disabled = m.length < 6 || open[kind]; view.redraw(); g1.redraw(); g2.redraw();
  }
  fill();
}
