import * as P from './fresnel-arago-spot-1819.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const WHITE = [440, 480, 520, 560, 600, 640];
const sum = WHITE.map((n) => wavelengthRGB(n)).reduce((s, c) => s.map((v, i) => v + c[i]), [0, 0, 0]);
const BEAM = { red: [[P.RED, [1, 0.13, 0.05]]], white: WHITE.map((n) => [n, wavelengthRGB(n).map((v, i) => v / sum[i])]) };
const tone = new Uint8Array(4097).map((_, i) => Math.round(255 * Math.min(1, (0.52 * i) / 1024) ** 0.62)); // open light is 1, the scale ends at 4
const shade = (v) => tone[Math.min(4096, (v * 1024) | 0)];

export default function (ui) {
  const seed = 1819;
  let kind = 'disc', light = 'red', field = 3.4, ex = 0.95, ey = -0.6, wire = 0, notes = [];
  const pic = document.createElement('canvas'), cut = document.createElement('canvas'), cg = cut.getContext('2d');
  cut.width = 260; cut.height = 151;
  let curves = null, rough = null, job = null, cutJob = null;

  const R = () => (kind === 'opening' ? P.OPENING / 2 : size.value / 2), b = () => far.value + fine.value / 1000;
  const top = () => R() * 2.6; // half height of the side view, mm

  /** Mixes the wavelengths into a pixel. v holds one brightness per wavelength. */
  const mix = (d, q, v) => { const B = BEAM[light]; let r = 0, g = 0, l = 0; for (let i = 0; i < B.length; i++) { const c = B[i][1]; r += c[0] * v[i]; g += c[1] * v[i]; l += c[2] * v[i]; } d[q] = shade(r); d[q + 1] = shade(g); d[q + 2] = shade(l); d[q + 3] = 255; };

  function compute() {
    const B = BEAM[light], z = b(), a = away.value; job = null; rough = null;
    if (kind === 'none') { curves = null; return; }
    const rmax = 6.5; curves = B.map(([nm]) => P.profile({ R: R(), nm, a, b: z, opening: kind === 'opening', source: wide.value, rmax, n: light === 'red' ? 560 : 420 }));
    if (kind === 'disc' && edge.value > 0) job = paintRough();
  }
  const smooth = (r, i) => { if (!curves) return 1; const { p, dr } = curves[i], q = Math.min(p.length - 1.001, r / dr), j = q | 0; return p[j] + (p[j + 1] - p[j]) * (q - j); };
  function outline(n) { let s = seed; return P.outline(R(), edge.value / 1000, n, () => (s = (s * 16807) % 2147483647) / 2147483647); }

  /** Picture for a rough edge: each point is a sum round the whole edge, so it is worked out a few rows at a time. */
  function* paintRough() {
    const B = BEAM[light], a = away.value, z = b(), sh = P.sourceShifts(wide.value, a, z, 40), half = field / 2;
    for (const N of light === 'red' ? [64, 200] : [48, 110]) {
      const e = outline(N < 70 ? 240 : 480), pad = Math.ceil((wide.value / 2 * z / a) / (2 * half / N)) + 1, M = N + 2 * pad, st = 2 * half / N;
      const val = B.map(() => new Float32Array(M * M)), ks = B.map(([nm]) => P.K(nm, a, z));
      for (let j = 0; j < M; j++) { for (let i = 0; i < M; i++) { const x = ex - half + (i - pad + 0.5) * st, y = ey - half + (j - pad + 0.5) * st; for (let c = 0; c < B.length; c++) val[c][j * M + i] = P.brightness(x, y, e, ks[c], a, z); if (i % 32 === 31) yield; } }
      const c = document.createElement('canvas'); c.width = c.height = N; const g = c.getContext('2d'), im = g.createImageData(N, N), v = [];
      const off = sh.map(([x, y]) => Math.round(y / st) * M + Math.round(x / st));
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const o = (j + pad) * M + i + pad; for (let q = 0; q < B.length; q++) { let s = 0; for (const f of off) s += val[q][o + f]; v[q] = s / off.length; } mix(im.data, 4 * (j * N + i), v); }
      g.putImageData(im, 0, 0); let mid = 0; for (const k of ks) for (const [x, y] of sh) mid += P.brightness(ex + wire + x, ey + y, e, k, a, z) / ks.length / sh.length;
      rough = { c, ex, ey, field, mid }; yield true;
    }
  }
  /** Side view: brightness in the plane through the axis, one column at a time. */
  function* paintCut() {
    const B = BEAM[light], a = away.value, W = cut.width, H = cut.height, v = [], op = kind === 'opening';
    for (const st of [6, 1]) for (let i = 0; i < W; i += st) {
      const z = 4 * (i + 0.5) / W, im = cg.createImageData(st, H), n = clamp(Math.round(P.K(500, a, z) * R() * top() * 5), 120, 600), e = P.outline(R(), 0, n), sh = P.sourceShifts(wide.value, a, z, 24);
      const ks = B.map(([nm]) => P.K(nm, a, z)), half = (H + 1) / 2, col = B.map(() => new Float32Array(half + 60));
      for (let j = 0; j < half + 60; j++) { const y = j / (half - 1) * top(); for (let c = 0; c < B.length; c++) col[c][j] = kind === 'none' ? 1 : P.brightness(y, 0, e, ks[c], a, z, op); if (j % 24 === 23) yield; }
      for (let j = 0; j < half; j++) { const y = j / (half - 1) * top(); for (let c = 0; c < B.length; c++) { let s = 0; for (const [p, q] of sh) { const u = Math.min(half + 58.9, Math.hypot(y - p, q) / top() * (half - 1)), k = u | 0; s += col[c][k] + (col[c][k + 1] - col[c][k]) * (u - k); } v[c] = s / sh.length; } for (let s = 0; s < st; s++) { mix(im.data, 4 * ((half - 1 + j) * st + s), v); mix(im.data, 4 * ((half - 1 - j) * st + s), v); } }
      cg.putImageData(im, i, 0); if (i % 12 === 0) yield true;
    }
  }

  const view = ui.canvas({
    ratio: 1.95, minHeight: 420, label: 'View through the eye lens, and a side view of the light behind the disc',
    caption: 'Drag inside the round view to move the eye lens sideways. Drag along the side view to move it nearer or farther. The side view is stretched several hundred times across.',
    draw(g, w, h) {
      const small = w < 600, r = small ? Math.min(w * 0.42, h * 0.3) : Math.min(h / 2 - 12, w * 0.25), cx = small ? w / 2 : r + 12, cy = small ? r + 8 : h / 2;
      const N = Math.round(Math.min(420, r * 1.7)), half = field / 2; view.lens = { cx, cy, r };
      g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
      g.save(); g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.clip();
      if (rough && rough.field === field) { const q = 2 * r, s = q / field; g.fillStyle = '#080202'; g.fillRect(cx - r, cy - r, q, q); g.drawImage(rough.c, cx - r + (rough.ex - ex) * s, cy - r + (rough.ey - ey) * s, q, q); }
      else {
        pic.width = pic.height = N; const pg = pic.getContext('2d'), im = pg.createImageData(N, N), v = [], n = BEAM[light].length;
        for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const d = Math.hypot(ex + ((i + 0.5) / N * 2 - 1) * half, ey + ((j + 0.5) / N * 2 - 1) * half); for (let c = 0; c < n; c++) v[c] = smooth(d, c); mix(im.data, 4 * (j * N + i), v); }
        pg.putImageData(im, 0, 0); g.drawImage(pic, cx - r, cy - r, 2 * r, 2 * r);
      }
      // wires: one fixed across, one moved by the micrometer screw
      const wx = cx + wire / half * r;
      for (const [c, lw] of [['rgba(0,0,0,.8)', 3], ['#cfcfcf', 1]]) { g.strokeStyle = c; g.lineWidth = lw; g.beginPath(); g.moveTo(cx - r, cy); g.lineTo(cx - r * 0.86, cy); g.moveTo(cx + r * 0.86, cy); g.lineTo(cx + r, cy); g.moveTo(wx, cy - r); g.lineTo(wx, cy - 5); g.moveTo(wx, cy + 5); g.lineTo(wx, cy + r); g.stroke(); }
      for (const q of notes) { const x = cx + (q - ex) / half * r; g.fillStyle = '#ededed'; g.fillRect(x - 1, cy + r * 0.62, 2, r * 0.12); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke();

      // side view
      const x0 = small ? 62 : cx + r + 86, x1 = w - 16, y0 = small ? 2 * r + 44 : h * 0.16, y1 = small ? h - 44 : h * 0.84, m = (y0 + y1) / 2, sc = (y1 - y0) / 2 / top(), X = (z) => x0 + z / 4 * (x1 - x0);
      view.side = { x0, x1, y0, y1 };
      g.drawImage(cut, x0, y0, x1 - x0, y1 - y0); g.strokeStyle = '#2e2e2e'; g.strokeRect(x0, y0, x1 - x0, y1 - y0);
      // light point and its cone up to the disc
      const sx = small ? 14 : x0 - 58, col = light === 'red' ? '255,60,40' : '255,246,230', gr = g.createLinearGradient(sx, 0, x0, 0);
      gr.addColorStop(0, `rgba(${col},.75)`); gr.addColorStop(1, `rgba(${col},.4)`); g.fillStyle = gr;
      g.beginPath(); g.moveTo(sx, m); g.lineTo(x0, y0); g.lineTo(x0, y1); g.closePath(); g.fill();
      g.fillStyle = '#fff'; g.beginPath(); g.arc(sx, m, 2 + wide.value, 0, TAU); g.fill();
      g.strokeStyle = '#050505'; g.lineWidth = 4; for (const q of [0.3, 0.42]) { const u = sx + (x0 - sx) * q; g.beginPath(); g.moveTo(u - 5, y1); g.lineTo(u + 5, y0); g.stroke(); }
      // glass plate with the disc, or a screen with the opening
      const Rp = R() * sc; g.lineWidth = 1; g.fillStyle = 'rgba(150,180,190,.35)'; if (kind === 'disc') g.fillRect(x0 - 5, y0, 4, y1 - y0);
      g.fillStyle = '#b9b2a4'; if (kind === 'disc') { g.beginPath(); g.moveTo(x0 - 1, m - Rp * 0.92); g.lineTo(x0 + 5, m - Rp); g.lineTo(x0 + 5, m + Rp); g.lineTo(x0 - 1, m + Rp * 0.92); g.fill(); } else if (kind === 'opening') { g.fillRect(x0 - 3, y0, 6, m - Rp - y0); g.fillRect(x0 - 3, m + Rp, 6, y1 - m - Rp); }
      // eye lens
      const lx = X(b()), ly = clamp(m + ey * sc, y0, y1), lh = Math.min(26, (y1 - y0) / 5); g.strokeStyle = '#050505'; g.lineWidth = 4; g.beginPath(); g.ellipse(lx, ly, 5, lh, 0, 0, TAU); g.stroke(); g.strokeStyle = '#ededed'; g.lineWidth = 1.5; g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; for (let z = 0; z <= 4; z++) g.fillText(z ? String(z) : '0', X(z), y1 + 17); g.fillText('Metres behind the ' + (kind === 'opening' ? 'opening' : 'disc'), (x0 + x1) / 2, y1 + 35);
      g.textAlign = 'center'; g.fillStyle = '#cfcfcf'; g.fillText('Eye lens', clamp(lx, x0 + 26, x1 - 26), y0 - 8);
      g.textAlign = 'left'; g.fillStyle = '#a3a3a3'; if (!small) { g.fillText('Point of light', sx - 8, y1 + 35); }
    },
    grab: (p) => Math.hypot(p.x - view.lens.cx, p.y - view.lens.cy) < view.lens.r,
    drag(p) {
      const L = view.lens, s = view.side;
      if (p.type === 'down') view.mode = Math.hypot(p.x - L.cx, p.y - L.cy) < L.r ? 'lens' : p.y > s.y0 - 20 && p.y < s.y1 + 20 && p.x > s.x0 - 10 ? 'side' : null;
      if (view.mode === 'lens' && p.type === 'move') { const k = field / 2 / L.r; across.set(clamp(ex - (p.x - view.px) * k, -2.5, 2.5)); up.set(clamp(-ey + (p.y - view.py) * k, -2.5, 2.5)); }
      if (view.mode === 'side' && p.type !== 'up') { fine.set(0, true); far.set(clamp((p.x - s.x0) / (s.x1 - s.x0) * 4, 0.3, 4)); }
      view.px = p.x; view.py = p.y;
    },
  });

  let dirty = 0;
  const change = (side = false, keep = false) => { if (!keep) { notes = []; state(); } dirty |= side ? 3 : 1; };
  const reset = () => change(true);
  ui.heading('In the beam');
  const what = ui.choice({ options: { disc: 'Disc', none: 'Nothing', opening: 'Round opening' }, value: 'disc', onChange(v) { kind = v; size.enable(v === 'disc'); edge.enable(v === 'disc'); screw.set(0); reset(); } });
  const size = ui.slider({ label: 'Disc diameter', min: 1, max: 4, step: 0.1, value: 2, format: (v) => v.toFixed(1) + ' mm', tip: 'Fresnel gives 2 mm for the metal disc, held on a glass plate with a little wax. The round opening is 2.01 mm wide.', onInput: reset });
  const colour = ui.choice({ options: { red: 'Red glass', white: 'White light' }, value: 'red', onChange(v) { light = v; reset(); } });
  ui.heading('Eye lens');
  const far = ui.slider({ label: 'Distance', min: 0.3, max: 4, step: 0.01, value: 1, format: (v) => v.toFixed(2) + ' m', onInput: () => change() });
  const fine = ui.slider({ label: 'Fine', min: -50, max: 50, step: 1, value: 0, format: (v) => v.toFixed(0) + ' mm', onInput: () => change() });
  const across = ui.slider({ label: 'Left or right', min: -2.5, max: 2.5, step: 0.01, value: ex, format: (v) => v.toFixed(2) + ' mm', onInput(v) { ex = v; change(false, true); } });
  const up = ui.slider({ label: 'Up or down', min: -2.5, max: 2.5, step: 0.01, value: -ey, format: (v) => v.toFixed(2) + ' mm', onInput(v) { ey = -v; change(false, true); } });
  const mag = ui.choice({ options: { 3.4: 'Wide view', 1.2: 'Close view' }, value: '3.4', onChange(v) { field = +v; screw.set(clamp(wire, -field / 2, field / 2)); change(false, true); } });
  const bright = ui.readout('Brightness at the wire', 'Open light, with nothing in the beam, is 1. This meter is an addition: the observers compared by eye.');

  ui.heading('Measure', 'Dark rings surround the point. Their size gives the wavelength of the light: 2 pi x disc radius x ring radius / (2.405 x distance).');
  const screw = ui.slider({ label: 'Wire', min: -1.7, max: 1.7, step: 0.002, value: 0, format: (v) => v.toFixed(3) + ' mm', onInput(v) { wire = v; if (Math.abs(v) > field / 2) { wire = Math.sign(v) * field / 2; } change(false, true); } });
  const B = ui.buttons({
    'Wire is on the first dark ring': () => {
      const x = ex + wire; if (notes.length === 2) notes = []; notes.push(x);
      if (notes.length === 2) { const r = Math.abs(notes[0] - notes[1]) / 2; if (r > 0.02) record('Ring, ' + (2 * r).toFixed(3) + ' mm wide', P.lambdaFromRing(R(), r, b())); else notes.pop(); }
      state(); view.redraw();
    },
    'Centre has just turned black': () => record('Opening, ' + Math.round(b() * 1000) + ' mm', P.lambdaFromBlack(P.OPENING / 2, away.value, b())),
    Clear: () => { vals.length = 0; notes = []; book.clear(); state(); view.redraw(); },
  }, { main: 'Wire is on the first dark ring' });
  const side = ui.readout('Ring sides noted'), book = ui.table(['Reading', 'Wavelength']), vals = [];
  function record(t, nm) { vals.push(nm); book.add([t, nm.toFixed(0) + ' nm']); const m = vals.reduce((p, q) => p + q) / vals.length; ui.answer(m, vals.length > 1 ? Math.sqrt(vals.reduce((p, q) => p + (q - m) ** 2, 0) / (vals.length - 1) / vals.length) : null); state(); }
  function state() { side(notes.length === 1 ? 'one, now the other side' : notes.length ? 'both' : 'none'); B['Wire is on the first dark ring'].disabled = kind !== 'disc' || light !== 'red'; B['Centre has just turned black'].disabled = kind !== 'opening' || light !== 'red'; B.Clear.disabled = !vals.length && !notes.length; }

  ui.heading('Spoil it', 'The point needs a small source and a clean round edge. At large sizes the least fault of the edge already disturbs the rings.');
  const wide = ui.slider({ label: 'Width of light', min: 0, max: 3, step: 0.05, value: 0.1, format: (v) => v.toFixed(2) + ' mm', tip: 'Sunlight through a very short lens made the point of light. Each part of a wide source makes its own bright point, and they blur together.', onInput: reset });
  const edge = ui.slider({ label: 'Rough edge', min: 0, max: 200, step: 5, value: 0, format: (v) => v.toFixed(0) + ' \u00b5m', tip: 'Root mean square height of the errors round the edge. The side view keeps showing a clean disc.', onInput: () => change() });
  const away = ui.slider({ label: 'Light to disc', min: 1, max: 6, step: 0.1, value: 4, format: (v) => v.toFixed(1) + ' m', onInput: reset });
  state();

  let need = false;
  function meter() {
    const v = kind === 'none' ? 1 : rough ? rough.mid : BEAM[light].reduce((s, _, i) => s + smooth(Math.hypot(ex + wire, ey), i), 0) / BEAM[light].length; bright(v.toFixed(2));
  }
  dirty = 3;
  ui.loop(() => {
    if (dirty) { if (dirty & 2) cutJob = paintCut(); dirty = 0; compute(); meter(); view.redraw(); return; }
    for (const which of ['job', 'cut']) {
      const j = which === 'job' ? job : cutJob; if (!j) continue;
      const t = performance.now(); let q; while (performance.now() - t < 6 && !(q = j.next()).done) if (q.value) need = true;
      if (q.done) { if (which === 'job') job = null; else cutJob = null; need = true; }
      if (need) { need = false; meter(); view.redraw(); } return;
    }
  });
}
