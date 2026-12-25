import * as P from './zernike-phase-contrast-1934.physics.js';

const TAU = 2 * Math.PI, Q = Math.PI / 2, N = P.N, SPAN = 128; // part of the focal plane that is drawn, in steps
const TURN = { ahead: -Q, behind: Q, same: 0 }, PASS = { 1: 1, 0.25: 0.25, 0.04: 0.04, 0.0011: 1 / 900 };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), narrow = matchMedia('(max-width:700px)').matches, [BLUE, ORANGE] = ui.COLORS;
  const maps = { cell: P.cell(ui.random(1934)), polished: P.polished(ui.random(3)) }, spectra = {}, planes = {};
  let F, out, notes = [], serial = 0, hold = null;
  const board = (w) => { const c = ui.el('canvas', { width: w, height: w }), g = c.getContext('2d'); return { c, g, im: g.createImageData(w, w) }; };
  const film = board(N), glow = board(SPAN * 2);
  const strip = () => (put.value ? { at: slide.value, pass: PASS[pass.value], turn: TURN[groove.value] } : null), back = () => P.empty(strip());

  // the focal plane behind the objective: diffracted light of every point of the slit
  function plane(name) {
    if (planes[name]) return planes[name]; const S = spectra[name], M = SPAN, a = new Float64Array(4 * M * M), h = Math.min(M, Math.ceil(P.CUT));
    for (let x = -h; x <= h; x++) { const line = new Float64Array(2 * N); for (let y = -N / 2; y < N / 2; y++) { const k = ((y + N) % N) * N + (x + N) % N; line[y + N] = S.re[k] ** 2 + S.im[k] ** 2; } for (let y = -M; y < M; y++) { let s = 0; for (let q = -P.SLIT; q <= P.SLIT; q++) s += line[y - q + N]; a[(y + M) * 2 * M + x + M] = s / (N ** 4); } }
    return (planes[name] = a);
  }
  function compute() {
    F = spectra[thing.value] ??= P.spectrum(maps[thing.value]); out = P.image(F, { strip: strip(), focus: focus.value });
    const d = film.im.data, b = back();
    for (let k = 0; k < N * N; k++) { const v = truth.value ? 60 + 150 * (thing.value === 'cell' ? maps.cell[k] / 0.4 : 0.5 + maps.polished[k] / 0.02) : 255 * Math.min(1, 0.42 * out.I[k] / b) ** 0.75; d[4 * k] = v * (truth.value ? 0.75 : 1); d[4 * k + 1] = v * (truth.value ? 0.9 : 0.985); d[4 * k + 2] = v * (truth.value ? 1 : 0.92); d[4 * k + 3] = 255; }
    film.g.putImageData(film.im, 0, 0);
    const p = plane(thing.value), e = glow.im.data; for (let k = 0; k < p.length; k++) { const v = Math.max(0, Math.min(1, (Math.log10(p[k] + 1e-12) + 9.5) / 7.5)) ** 1.3 * 255; e[4 * k] = v; e[4 * k + 1] = v * 0.94; e[4 * k + 2] = v * 0.8; e[4 * k + 3] = 255; }
    glow.g.putImageData(glow.im, 0, 0); show();
  }

  const lay = (w, h) => {
    const R = narrow ? Math.min(w / 2 - 12, h * 0.29) : Math.min(h / 2 - 24, w * 0.28), x = narrow ? w / 2 : 14 + R, y = 14 + R, r = narrow ? w * 0.21 : Math.min((w - 2 * R - 60) / 2, h * 0.25);
    return { R, x, y, r, fx: narrow ? 14 + r : 2 * R + 30 + (w - 2 * R - 30) / 2, fy: narrow ? 2 * R + 44 + r : 16 + r, bx: narrow ? 2 * r + 34 : 2 * R + 44, by: narrow ? 2 * R + 58 : 2 * r + 62, bw: narrow ? w - 2 * r - 46 : w - 2 * R - 62, bh: narrow ? 2 * r + 40 : h - 2 * r - 76 };
  };
  const zoom = (G) => 2 * G.R / 100, fz = (G) => G.r / (P.CUT * 1.08);
  const view = ui.canvas({
    ratio: 1.75, minHeight: narrow ? 610 : 440, label: 'Microscope image, light in the focal plane of the objective with the phase strip, and the path of the light',
    caption: 'Drag the ring to a detail, and the strip across the focal plane. The scale of brightness in the focal plane is logarithmic. The path of the light is not to scale.',
    draw(g, w, h) {
      const G = lay(w, h), z = zoom(G), k = fz(G), s = strip(); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
      // image
      g.save(); g.beginPath(); g.arc(G.x, G.y, G.R, 0, TAU); g.clip(); g.drawImage(film.c, G.x - G.R, G.y - G.R, 2 * G.R, 2 * G.R); g.restore();
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(G.x, G.y, G.R, 0, TAU); g.stroke();
      const px = G.x - G.R + rx.value * z, py = G.y + G.R - ry.value * z; g.strokeStyle = '#111'; g.lineWidth = 4; g.beginPath(); g.arc(px, py, 9, 0, TAU); g.stroke(); g.strokeStyle = ORANGE; g.lineWidth = 2; g.stroke();
      g.textAlign = 'center'; g.fillStyle = '#cfcfcf'; g.fillText(truth.value ? 'The delay itself: brighter is thicker' : 'What the eye sees', G.x, G.y + G.R + 20);
      const bar = 10 * z, qx = narrow ? w - 14 - bar : G.x + G.R - bar; g.fillRect(qx, G.y + G.R + 6, bar, 2); g.textAlign = 'right'; g.fillText('10 \u00b5m', qx + bar, G.y + G.R + 23);
      // focal plane
      g.save(); g.beginPath(); g.arc(G.fx, G.fy, G.r, 0, TAU); g.clip(); g.fillStyle = '#000'; g.fillRect(G.fx - G.r, G.fy - G.r, 2 * G.r, 2 * G.r); g.save(); g.beginPath(); g.arc(G.fx, G.fy, P.CUT * k, 0, TAU); g.clip(); g.drawImage(glow.c, G.fx - (SPAN + 0.5) * k, G.fy - (SPAN + 0.5) * k, 2 * SPAN * k, 2 * SPAN * k); g.restore();
      if (s) { const wide = Math.max(7, 2 * P.HALF * k), x = G.fx + s.at * k; g.fillStyle = `rgba(110,170,230,${0.22 + 0.5 * (1 - s.pass)})`; g.fillRect(x - wide / 2, G.fy - G.r, wide, 2 * G.r); g.strokeStyle = '#9cc4f0'; g.lineWidth = 1; g.beginPath(); for (const e of [-1, 1]) { g.moveTo(x + e * wide / 2, G.fy - G.r); g.lineTo(x + e * wide / 2, G.fy + G.r); } g.stroke(); if (Math.abs(s.at) <= P.HALF) { g.fillStyle = `rgba(255,244,214,${0.25 + 0.75 * Math.sqrt(s.pass)})`; g.fillRect(G.fx - 1, G.fy - P.SLIT * k, 2, 2 * P.SLIT * k); } }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(G.fx, G.fy, G.r, 0, TAU); g.stroke();
      g.textAlign = 'center'; g.fillStyle = '#cfcfcf'; g.fillText(narrow ? 'Focal plane' : 'Focal plane of the objective: slit image and strip', G.fx, G.fy + G.r + 19);
      // path of the light, from the slit at the bottom to the image at the top
      const X = G.bx + G.bw * (narrow ? 0.28 : 0), at = (u, v) => (narrow ? [X + v * G.bw * 0.34, G.by + G.bh * (1 - u)] : [G.bx + u * G.bw, G.by + G.bh / 2 + v * G.bh * 0.4]);
      const line = (pts, c, wd) => { g.strokeStyle = c; g.lineWidth = wd; g.beginPath(); pts.forEach(([u, v], i) => (i ? g.lineTo(...at(u, v)) : g.moveTo(...at(u, v)))); g.stroke(); }, U = [0, 0.2, 0.38, 0.56, 0.72, 1];
      const poly = (pts, c) => { g.fillStyle = c; g.beginPath(); pts.forEach(([u, v], i) => (i ? g.lineTo(...at(u, v)) : g.moveTo(...at(u, v)))); g.fill(); };
      poly([[U[0], 0], [U[1], 0.5], [U[3], 0.5], [U[4], 0], [1, 0.75], [1, -0.75], [U[4], 0], [U[3], -0.5], [U[1], -0.5]], 'rgba(255,236,190,.20)');
      for (const v of [-0.5, 0, 0.5]) line([[U[0], 0], [U[1], v], [U[3], v], [U[4], 0], [1, -v * 1.5]], 'rgba(255,236,190,.75)', 1);
      for (const v of [-0.62, -0.3, 0.3, 0.62]) line([[U[2], 0], [U[3], v], [U[4], v * 0.62], [1, 0]], BLUE, 1.3);
      const lens = (u) => { const [a, b] = at(u, 0); g.fillStyle = 'rgba(160,190,215,.25)'; g.strokeStyle = '#a3a3a3'; g.lineWidth = 1; g.beginPath(); narrow ? g.ellipse(a, b, G.bw * 0.22, 5, 0, 0, TAU) : g.ellipse(a, b, 6, G.bh * 0.31, 0, 0, TAU); g.fill(); g.stroke(); };
      lens(U[1]); lens(U[3]); const wall = (u, a, b, c, wd) => line([[u, a], [u, b]], c, wd);
      wall(0, -0.6, -0.05, '#8a8a8a', 3); wall(0, 0.05, 0.6, '#8a8a8a', 3); wall(U[2], -0.62, 0.62, '#cfcfcf', 1.5); wall(1, -0.8, 0.8, '#cfcfcf', 2);
      if (s) { const o = Math.max(-0.7, Math.min(0.7, s.at / P.CUT)); wall(U[4], -0.75, 0.75, '#5b7a99', 1.5); wall(U[4], o - 0.07, o + 0.07, '#9cc4f0', 5); }
      g.fillStyle = '#a3a3a3'; const names = ['Slit', 'Condenser', 'Specimen', 'Objective', 'Strip', 'Image']; names.forEach((n, i) => { if (narrow) { const [, y] = at(U[i], 0); g.textAlign = 'left'; g.fillText(n, X + G.bw * 0.27, y + 4); } else { const [x] = at(U[i], 0); g.textAlign = i === 5 ? 'right' : i ? 'center' : 'left'; g.fillText(n, i === 5 ? x + 4 : x, i % 2 ? G.by + G.bh / 2 - G.bh * 0.4 - 4 : G.by + G.bh / 2 + G.bh * 0.4 + 14); } });
    },
    drag(p) {
      const G = lay(p.w, p.h); if (p.type === 'down') hold = Math.hypot(p.x - G.x, p.y - G.y) < G.R ? 'ring' : Math.hypot(p.x - G.fx, p.y - G.fy) < G.r ? 'strip' : null;
      if (p.type === 'up' || !hold) return; if (hold === 'ring') { const z = zoom(G); rx.set(Math.max(5, Math.min(95, (p.x - G.x + G.R) / z)), true); ry.set(Math.max(5, Math.min(95, (G.y + G.R - p.y) / z)), true); show(); } else if (put.value) slide.set(Math.max(-30, Math.min(30, (p.x - G.fx) / fz(G))));
    },
  });
  view.canvas.addEventListener('touchstart', (e) => { const q = view.canvas.getBoundingClientRect(), G = lay(q.width, q.height), t = e.touches[0], x = t.clientX - q.left, y = t.clientY - q.top, z = zoom(G); if (Math.hypot(x - (G.x - G.R + rx.value * z), y - (G.y + G.R - ry.value * z)) < 32) e.preventDefault(); }, { passive: false });

  // the two parts of the light at the ring, added as arrows
  const arrows = ui.canvas({
    ratio: 3.4, minHeight: 210, label: 'Direct and diffracted light at the ring, added as arrows',
    caption: 'Light at the ring as arrows: length is strength, direction is the phase. The circle is the strength of the empty background. The diffracted light is drawn 3 times too strong. At right angles it hardly changes the length of the sum; in line it changes it fully.',
    draw(g, w, h) {
      const t = Math.sqrt(back()), a = at(out.strip), b = at(out.beside), aligned = Math.abs(slide.value) <= P.HALF || !put.value, dir = aligned ? a : b, dif = aligned ? b : a;
      const tri = [['Without the strip', ...free()], [put.value ? 'With the strip as set' : 'Strip is out', dir, dif, t]], L = Math.min(h * 0.28, w * 0.19);
      tri.forEach(([name, p, q, bg], i) => {
        const x = w * (i ? 0.72 : 0.24), y = h / 2 - 8, k = L / bg, to = (c) => [x + c[0] * k, y - c[1] * k], sum = [p[0] + 3 * q[0], p[1] + 3 * q[1]];
        g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, L, 0, TAU); g.stroke();
        const ar = (A, B, c, wd) => { const dx = B[0] - A[0], dy = B[1] - A[1], l = Math.hypot(dx, dy); if (l < 1) return; g.strokeStyle = g.fillStyle = c; g.lineWidth = wd; g.beginPath(); g.moveTo(...A); g.lineTo(...B); g.stroke(); const u = dx / l, v = dy / l, m = Math.min(9, l * 0.6); g.beginPath(); g.moveTo(B[0] + u, B[1] + v); g.lineTo(B[0] - m * u - m * 0.45 * v, B[1] - m * v + m * 0.45 * u); g.lineTo(B[0] - m * u + m * 0.45 * v, B[1] - m * v - m * 0.45 * u); g.fill(); };
        g.save(); g.beginPath(); g.rect(w * (i ? 0.48 : 0), 0, w * 0.52, h - 22); g.clip(); ar([x, y], to(sum), ORANGE, 2.5); ar([x, y], to(p), '#ffecbe', 2); ar(to(p), to(sum), BLUE, 3); g.restore();
        g.textAlign = 'center'; g.fillStyle = '#a3a3a3'; g.fillText(name, x, h - 8);
      });
      g.textAlign = 'left'; const names = [['Direct', '#ffecbe'], ['Diffracted', BLUE], ['Sum', ORANGE]]; if (w > 600) names.forEach(([n, c], i) => { g.fillStyle = c; g.fillRect(w * 0.43, 30 + i * 22, 14, 4); g.fillStyle = '#cfcfcf'; g.fillText(n, w * 0.43 + 20, 36 + i * 22); }); else { let x = 8; names.forEach(([n, c]) => { g.fillStyle = c; g.fillRect(x, 8, 12, 4); g.fillStyle = '#cfcfcf'; g.fillText(n, x + 16, 14); x += 30 + g.measureText(n).width; }); }
    },
  });
  const at = (f) => { const x = rx.value, y = 100 - ry.value; return [P.probe(f.re, x, y), P.probe(f.im, x, y)]; };
  let plain = null, plainKey = '';
  const free = () => { const key = `${thing.value} ${focus.value}`; if (key !== plainKey) { plainKey = key; plain = P.image(F, { focus: focus.value }); } return [at(plain.strip), at(plain.beside), 1]; };

  ui.heading('Specimen', 'Both let all light through and only delay it. The cell delays by up to about a twentieth of a wave. The polishing marks on the glass are one thousandth of a wave high.');
  const redo = () => compute(), reset = () => { compute(); };
  const thing = ui.choice({ options: { cell: 'Clear cell', polished: 'Polished glass' }, value: 'cell', onChange: reset });
  const focus = ui.slider({ label: 'Focus', min: -60, max: 60, step: 1, value: 0, format: (v) => `${v > 0 ? '+' : v < 0 ? '\u2212' : ''}${Math.abs(v).toFixed(0)} \u00b5m`, tip: 'Out of focus a transparent object shows, but with false outlines.', onInput: redo });
  ui.heading('Phase strip', 'A narrow groove etched in a glass plate. Light through the groove runs a quarter of a wave ahead of light through the rest of the plate. A raised strip would hold it back instead.');
  const put = ui.toggle({ label: 'Strip in the focal plane', onChange: redo });
  const slide = ui.slider({ label: 'Position', min: -30, max: 30, step: 0.5, value: 16, format: (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v * P.STEP_MM).toFixed(2)} mm`, onInput: redo });
  const groove = ui.choice({ options: { ahead: '\u00bc wave ahead', behind: '\u00bc wave behind', same: 'No shift' }, value: 'ahead', onChange: redo });
  ui.text('Light let through by the strip');
  const pass = ui.choice({ options: [['1', '100 %'], ['0.25', '25 %'], ['0.04', '4 %'], ['0.0011', '0.11 %']], value: '1', onChange: redo });
  ui.heading('Brightness at the ring');
  const mm = (v) => `${v.toFixed(1)} \u00b5m`, rx = ui.slider({ label: 'Ring, across', min: 5, max: 95, step: 0.5, value: 78, format: mm, onInput: () => show() }), ry = ui.slider({ label: 'Ring, up', min: 5, max: 95, step: 0.5, value: 78, format: mm, onInput: () => show() });
  const read = ui.readout('Against the background', 'Brightness inside the ring divided by the brightness of an empty place. The picture is shown with the same background brightness for every strip.');
  const b = ui.buttons({ 'Note the contrast': () => note(), Clear: () => { notes = []; book.clear(); gain('-'); } }, { main: 'Note the contrast' });
  const gain = ui.readout('Gain from 100 % to 25 %', 'Contrast at the same place with the 25 % strip, divided by that with the 100 % strip. Only pairs with the ring, the focus and the shift unchanged count, and only where the contrast is above 5 %.');
  const truth = ui.toggle({ label: 'Show the delay itself', tip: 'The map from which the picture is computed. No microscope of the time could show it directly.', onChange: redo });
  ui.heading('Notebook');
  const book = ui.table(['Strip', 'Shift', 'Focus', 'Contrast']);
  const value = () => P.probe(out.I, rx.value, 100 - ry.value) / back(), pc = (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(100 * v).toFixed(1)} %`;

  function note() {
    const c = value() * (1 + 0.004 * rnd.normal()) - 1, s = strip(), on = s && Math.abs(s.at) <= P.HALF; notes.push({ c, x: rx.value, y: ry.value, f: focus.value, thing: thing.value, turn: on ? groove.value : null, pass: on ? pass.value : null, n: ++serial });
    book.add([!s ? 'out' : on ? `${+(100 * s.pass).toFixed(2)} %` : 'beside', s ? { ahead: 'ahead', behind: 'behind', same: 'none' }[groove.value] : '-', `${focus.value}`.replace('-', '\u2212'), pc(c)]);
    const r = []; for (const q of notes) if (q.pass === '0.25' && q.turn !== 'same') { const m = notes.filter((o) => o.pass === '1' && o.turn === q.turn && o.thing === q.thing && o.f === q.f && Math.hypot(o.x - q.x, o.y - q.y) < 0.4 && Math.abs(o.c) > 0.05).at(-1); if (m) r.push(q.c / m.c); }
    if (!r.length) return; const m = r.reduce((a, v) => a + v, 0) / r.length, e = r.length > 1 ? Math.sqrt(r.reduce((a, v) => a + (v - m) ** 2, 0) / (r.length - 1) / r.length) : null;
    gain(`${m.toFixed(2)}${e ? ` \u00b1 ${e.toFixed(2)}` : ''}`); ui.answer(m, e);
  }
  function show() { read(`${value().toFixed(3)}`); view.redraw(); arrows.redraw(); }
  compute();
}
