import * as P from './newton-prism-1672.physics.js';

const TAU = 2 * Math.PI, C = P.COLOURS, GAIN = 1.5, SPREAD = 5;
const srgb = (v) => 255 * (v < 0.0031308 ? 12.92 * Math.max(0, v) : 1.055 * Math.min(1, v) ** (1 / 2.4) - 0.055);
const word = (nm) => (nm < 455 ? 'violet' : nm < 490 ? 'blue' : nm < 555 ? 'green' : nm < 585 ? 'yellow' : nm < 615 ? 'orange' : 'red');
// linear colour to screen; parts a screen cannot show are cut
const show = (r, g, b) => { const m = Math.max(r, g, b, 1); return [srgb(r / m), srgb(g / m), srgb(b / m)]; };
const pure = (nm, a = 1) => { const c = C.reduce((p, q) => (Math.abs(q[0] - nm) < Math.abs(p[0] - nm) ? q : p)), m = Math.max(c[1], c[2], c[3]), k = show(c[1] / m, c[2] / m, c[3] / m).map(Math.round); return `rgba(${k},${a})`; };

export default function (ui) {
  const board = document.createElement('canvas'), wall = document.createElement('canvas');
  Object.assign(board, { width: 240, height: 130 }); Object.assign(wall, { width: 240, height: 130 });
  const BOARD = [-115, 115], WALL = [-65, 115]; // mm shown
  let turn = 8 * P.DEG, white = false, mark = -40, rays = [], patch = null, main = 550, boost = 1; const notes = [];

  function paint() {
    rays = P.selected(white ? null : turn); patch = rays.length ? P.patch(rays) : null;
    main = 0; let t = 0; for (const r of rays) { const w = r.share * C[r.k][4]; main += w * r.nm; t += w; } main /= t || 1;
    // second board: images of the Sun, one for every colour, side by side; narrower than high once the prism is turned
    let n = board.width, m = board.height, x = board.getContext('2d'), d = x.createImageData(n, m), px = (BOARD[1] - BOARD[0]) / n; const R = (P.SUN * P.TO_BOARD) / 2, soft = P.HOLE / 2, thin = white ? 1 : P.squeeze(550, turn);
    const at = C.map((c) => (white ? 0 : P.sideways(c[0], turn) * P.TO_BOARD));
    for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) {
      const u = BOARD[0] + (i + 0.5) * px, v = (j + 0.5 - m / 2) * px; let r = 0, g = 0, b = 0;
      for (let k = 0; k < C.length; k++) { const q = Math.hypot((u - at[k]) / thin, v), s = q < R - soft ? 1 : q > R + soft ? 0 : (R + soft - q) / 2 / soft; if (s) { r += C[k][1] * s; g += C[k][2] * s; b += C[k][3] * s; } }
      const c = show((white ? 0.8 : GAIN) * r + 0.012, (white ? 0.8 : GAIN) * g + 0.011, (white ? 0.8 : GAIN) * b + 0.01), q = 4 * (j * n + i); d.data[q] = c[0]; d.data[q + 1] = c[1]; d.data[q + 2] = c[2]; d.data[q + 3] = 255;
    }
    x.putImageData(d, 0, 0);
    // wall: one strip of colour, softened by the hole, given its height by the two holes
    n = wall.width; m = wall.height; x = wall.getContext('2d'); d = x.createImageData(n, m); px = (WALL[1] - WALL[0]) / n; const s = new Float32Array(3 * n), h = P.HOLE / 2 / px;
    for (const r of rays) { const c = (P.landing(r.nm, r.off) - WALL[0]) / px, a = Math.max(0, Math.round(c - h)), b = Math.min(n - 1, Math.round(c + h)); for (let i = a; i <= b; i++) for (let k = 0; k < 3; k++) s[3 * i + k] += r.share * C[r.k][k + 1]; }
    let top = 0; for (let i = 0; i < n; i++) top = Math.max(top, s[3 * i], s[3 * i + 1], s[3 * i + 2]);
    boost = top ? 0.95 * (top / 1.2) ** 0.3 / top : 1; // the eye adapts in the dark: faint patches are lifted, not to equal brightness
    for (let j = 0; j < m; j++) { const v = Math.abs(j + 0.5 - m / 2) * px, f = v < 13 ? Math.cos(v / 13 * Math.PI / 2) ** 2 : 0; for (let i = 0; i < n; i++) { const k = 3 * i, c = show(boost * f * s[k] + 0.012, boost * f * s[k + 1] + 0.011, boost * f * s[k + 2] + 0.01), q = 4 * (j * n + i); d.data[q] = c[0]; d.data[q + 1] = c[1]; d.data[q + 2] = c[2]; d.data[q + 3] = 255; } }
    x.putImageData(d, 0, 0);
  }

  const lay = (w, h) => { const small = w < 560, hp = small ? Math.round(h * 0.34) : Math.round(h * 0.55), bh = small ? (h - hp) / 2 : h - hp; return { small, hp, b: [0, hp, small ? w : w / 2, bh], w: small ? [0, hp + bh, w, bh] : [w / 2, hp, w / 2, bh] }; };
  const LEFT = 12, inner = ([x, y, w, h]) => [x + LEFT, y + 28, w - 2 * LEFT, h - 58];

  const corners = (x, y, s, a) => { const W = s * Math.tan(P.APEX / 2), c = Math.cos(a), t = -Math.sin(a); return [[-0.5 * s, 0], [0.5 * s, W], [0.5 * s, -W]].map(([u, v]) => [x + u * c - v * t, y + u * t + v * c]); };
  const face = (q, x, y, dx, dy) => { let best = Infinity; for (let i = 0; i < 3; i++) { const [ax, ay] = q[i], [bx, by] = q[(i + 1) % 3], ux = bx - ax, uy = by - ay, d = dx * uy - dy * ux, l = ((ax - x) * uy - (ay - y) * ux) / d, m = ((ax - x) * dy - (ay - y) * dx) / d; if (l > 0 && m >= 0 && m <= 1) best = Math.min(best, l); } return best < Infinity ? [x + best * dx, y + best * dy] : [x, y]; }; // where a ray from inside meets the glass
  function prism(g, x, y, s, a) { // a: direction from the refracting edge to the base
    const q = corners(x, y, s, a);
    g.beginPath(); q.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.closePath(); g.fillStyle = 'rgba(150,185,195,.22)'; g.fill(); g.strokeStyle = '#9fb6bb'; g.lineWidth = 1.2; g.stroke();
  }
  function plan(g, w, h) {
    const k = Math.min((w - 20) / 800, (h - 14) / 325), x1 = (w - 800 * k) / 2 + 150 * k, y = h - 46 * k - 6, x2 = x1 + 352 * k, x3 = x2 + 34 * k, L = 293 * k, wx = x3 + L * Math.cos(P.FIXED), wy = y - L * Math.sin(P.FIXED), s = 46 * k, B = 62 * k, rest = Math.PI / 2 - P.FIXED / 2, q1 = corners(x1, y + 0.05 * s, s, rest + turn), q3 = corners(x3, y + 0.05 * s, s, rest + P.FIXED), in1 = face(q1, x1, y, -Math.cos(P.FIXED), -Math.sin(P.FIXED)), in3 = face(q3, x3, y, -1, 0);
    g.lineCap = 'butt'; g.lineWidth = Math.max(2, 5 * k);
    if (white) { g.strokeStyle = 'rgba(255,246,224,.8)'; g.beginPath(); g.moveTo(x1 - 140 * k, y); g.lineTo(...in3); g.stroke(); } else {
      const c = Math.cos(P.FIXED), t = Math.sin(P.FIXED), l = 178 * k; g.strokeStyle = 'rgba(255,246,224,.8)'; g.beginPath(); g.moveTo(x1 - l * c, y - l * t); g.lineTo(...in1); g.stroke();
      const qx = x1 - l * 0.72 * c, qy = y - l * 0.72 * t; for (const v of [-1, 1]) { g.strokeStyle = '#8d8067'; g.lineWidth = 5 * k; g.beginPath(); g.moveTo(qx - t * v * 5 * k, qy + c * v * 5 * k); g.lineTo(qx - t * v * 42 * k, qy + c * v * 42 * k); g.stroke(); }
    }
    g.globalCompositeOperation = 'lighter'; g.lineWidth = Math.max(1.5, 4 * k);
    if (!white) for (let nm = 420; nm <= 680; nm += 20) { const e = P.sideways(nm, turn) * SPREAD * 352 * k; g.strokeStyle = pure(nm, 0.55); const ye = y - Math.max(-B, Math.min(B, e)); g.beginPath(); g.moveTo(...in1); g.lineTo(...face(q1, x1, y, x2 - x1, ye - y)); g.lineTo(x2, ye); g.stroke(); }
    const seen = new Map(); for (const r of rays) seen.set(r.nm, (seen.get(r.nm) || 0) + r.share);
    for (const [nm, a] of seen) if (nm % 20 === 0) { const q = P.FIXED + SPREAD * (P.landing(nm, 0) / P.TO_WALL); g.strokeStyle = pure(nm, Math.min(1, 0.12 + 0.6 * a * Math.min(1.5, boost))); g.beginPath(); g.moveTo(x2, y); g.lineTo(...in3); g.lineTo(...face(q3, x3, y, Math.cos(q), -Math.sin(q))); g.lineTo(x3 + L * Math.cos(q), y - L * Math.sin(q)); g.stroke(); }
    g.globalCompositeOperation = 'source-over';
    if (!white) prism(g, x1, y + 0.05 * s, s, rest + turn); prism(g, x3, y + 0.05 * s, s, rest + P.FIXED);
    g.fillStyle = '#b9ad90'; for (const [x, b] of [[x1 + 44 * k, 38 * k], [x2 - 5 * k, B]]) { g.fillRect(x, y - b, 5 * k, b - 3.5 * k); g.fillRect(x, y + 3.5 * k, 5 * k, Math.min(b, 46 * k) - 3.5 * k); }
    g.save(); g.translate(wx, wy); g.rotate(-P.FIXED); g.fillStyle = '#cfcfcf'; g.fillRect(0, -72 * k, 5 * k, 144 * k); g.restore();
    g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const up = y - B - 8;
    if (!white) g.fillText(w < 560 ? 'Prism 1' : 'First prism', x1 + (w < 560 ? 12 : 6), y - 46 * k - 4); g.fillText('Boards', w < 560 ? (x1 + x2) / 2 + 20 : x2 - 30 * k, up); g.fillText(w < 560 ? 'Prism 2' : 'Second prism', x3 + (w < 560 ? 34 : 74 * k), y + 14 * k + 4);
    g.textAlign = 'right'; g.fillText('Wall', Math.min(w - 8, wx + 66 * k), wy + 56 * k + 16);
  }
  function rule(g, [x, y, w, h], [a, b]) {
    const X = (v) => x + ((v - a) / (b - a)) * w; g.fillStyle = '#c9b98f'; g.fillRect(x, y + h, w, 22); g.strokeStyle = g.fillStyle = '#2a2417'; g.lineWidth = 1; g.textAlign = 'center'; g.beginPath();
    for (let v = Math.ceil(a / 10) * 10; v <= b; v += 10) { const q = Math.round(X(v)) + 0.5; g.moveTo(q, y + h); g.lineTo(q, y + h + (v % 50 ? 5 : 8)); if (v % 50 === 0) g.fillText(String(v), q, y + h + 20); } g.stroke(); return X;
  }

  const view = ui.canvas({
    ratio: 1.5, minHeight: 540, label: 'Plan of the dark room with two prisms and two boards; the second board and the wall seen close up',
    caption: 'Plan: angles of the beam are true, the spread of the colours is drawn 5 times too wide. Below: the second board with its hole, and the wall, with rules in mm.',
    draw(g, w, h) {
      const L = lay(w, h); plan(g, w, L.hp); g.imageSmoothingEnabled = true;
      for (const [box, pic, title] of [[L.b, board, 'Second board'], [L.w, wall, 'Wall, behind the second prism']]) { const [x, y, a, b] = inner(box); g.drawImage(pic, 0, 65 - Math.min(65, (b / a) * 120), 240, Math.min(130, (b / a) * 240), x, y, a, b); g.fillStyle = '#cfcfcf'; g.textAlign = 'left'; g.fillText(title, x, y - 9); }
      const p = inner(L.b), X = rule(g, p, BOARD), q = inner(L.w), Y = rule(g, q, WALL), s = p[2] / (BOARD[1] - BOARD[0]);
      g.fillStyle = '#000'; g.strokeStyle = '#8a8a8a'; g.beginPath(); g.arc(X(0), p[1] + p[3] / 2, Math.max(3, P.HOLE / 2 * s), 0, TAU); g.fill(); g.stroke();
      const a = Y(P.landing(690, 0)), b = Y(P.landing(410, 0)), c = q[1] + q[3] - 10; // where all of sunlight would lie
      if (!white) { g.strokeStyle = '#8a8a8a'; g.beginPath(); g.moveTo(a, c - 5); g.lineTo(a, c); g.lineTo(b, c); g.lineTo(b, c - 5); g.stroke(); g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('sunlight would reach this far', (a + b) / 2, c - 6); }
      const mx = Y(mark); g.strokeStyle = '#000'; g.lineWidth = 3; g.beginPath(); g.moveTo(mx, q[1]); g.lineTo(mx, q[1] + q[3] + 6); g.stroke(); g.strokeStyle = '#fff'; g.lineWidth = 1; g.stroke(); g.fillStyle = '#fff'; g.fillRect(mx - 5, q[1] + q[3] - 3, 10, 12); g.strokeStyle = '#000'; g.strokeRect(mx - 5, q[1] + q[3] - 3, 10, 12);
    },
    drag(p) { const q = inner(lay(p.w, p.h).w); if (p.type === 'down') p.event.target.dataset.on = p.x > q[0] - 10 && p.y > q[1] - 20 ? '1' : ''; if (p.event.target.dataset.on && p.type !== 'up') place.set(WALL[0] + ((p.x - q[0]) / q[2]) * (WALL[1] - WALL[0])); },
  });

  ui.heading('First prism', 'At the start of the scale light enters and leaves at equal angles, and the image is bent least. Turning it moves the colours across the hole in the second board.');
  const give = ui.choice({ options: { one: 'One colour', all: 'All of sunlight' }, value: 'one', onChange: (v) => { white = v === 'all'; turner.enable(!white); change(); } });
  const turner = ui.slider({ label: 'Turn', min: 2, max: 12.4, step: 0.05, value: 8, format: (v) => `${v.toFixed(2)}\u00b0`, onInput: (v) => { turn = v * P.DEG; change(); } });
  ui.heading('Wall', 'The second prism stays fixed. Set the mark on the middle of the patch: drag it, or use the slider and arrow keys.');
  const place = ui.slider({ label: 'Mark', min: WALL[0], max: WALL[1], step: 0.5, value: mark, format: (v) => `${v.toFixed(1)} mm`, onInput: (v) => { mark = v; read(); view.redraw(); } });
  const len = ui.readout('Length of the patch', 'Full length on the wall. A single colour cannot be cut out perfectly: the Sun is 31 minutes of arc wide, so neighbouring colours pass the holes too. That is why the patch is a little drawn out.');
  const bent = ui.readout('Bent by the second prism', 'From the place of the mark and the 10 feet to the wall.'), ind = ui.readout('Refractive index', 'From that bending, by the law of sines at both faces.');
  const b = ui.buttons({ 'Note this colour': () => { const n = value(); notes.push(n); book.add([word(main), `${(turn / P.DEG).toFixed(1)}\u00b0`, `${(P.bendAt(mark) / P.DEG).toFixed(2)}\u00b0`, n.toFixed(4)]); done(); }, Clear: () => { notes.length = 0; book.clear(); done(); } }, { main: 'Note this colour' });
  const book = ui.table(['Colour', 'Turn', 'Bent', 'Index']), diff = ui.readout('Largest minus smallest');
  const value = () => P.indexFrom(P.bendAt(mark), P.REST);
  function read() { bent(`${(P.bendAt(mark) / P.DEG).toFixed(2)}\u00b0`); ind(value().toFixed(4)); }
  function change() { paint(); len(patch ? `${patch.length.toFixed(0)} mm` : 'no light'); b['Note this colour'].disabled = white || !patch; read(); view.redraw(); }
  function done() { b.Clear.disabled = !notes.length; const d = Math.max(...notes) - Math.min(...notes); diff(notes.length > 1 ? d.toFixed(4) : 'needs two colours'); if (notes.length > 1 && d > 0.004) ui.answer(d); }
  change(); done();
}
