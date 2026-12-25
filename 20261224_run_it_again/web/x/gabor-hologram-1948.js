import * as P from './gabor-hologram-1948.physics.js';

const TAU = 2 * Math.PI, { N, FIELD } = P, CLOSE = 0.62; // mm across the close-up
const TONE = Array.from({ length: 256 }, (_, i) => { const v = i / 255; return [255 * v ** 1.9 * 0.86, 255 * v ** 0.92, 255 * v ** 1.6 * 0.62]; }); // green light on a dark ground

export default function (ui) {
  const rnd = ui.random(5), pic = document.createElement('canvas'); pic.width = pic.height = N;
  // the object: small dark lettering on clear film
  const t = document.createElement('canvas'); t.width = t.height = N; const q = t.getContext('2d', { willReadFrequently: true });
  q.fillStyle = '#fff'; q.fillRect(0, 0, N, N); q.fillStyle = '#000'; q.textAlign = 'center'; q.font = '700 86px Georgia, serif'; q.fillText('LIGHT', N / 2 - 10, 170); q.fillText('WAVE', N / 2 - 10, 272);
  const film = Float64Array.from({ length: N * N }, ((d) => (_, i) => d[4 * i] / 255)(q.getImageData(0, 0, N, N).data)), dust = P.speck(), wave = P.atPlate(film, dust), grain = Float32Array.from({ length: N * N }, () => 0.015 * rnd.normal());
  let hole = 3, plate, spec, mode = 'object', close = false, depth = 0, radius = 0.06; const notes = [], work = [new Float64Array(N * N), new Float64Array(N * N)];
  let fit = null;
  function record() { plate = P.expose(wave, { source: hole * 0.9e-3, grain }); spec = P.print(plate); }
  function picture() {
    const x = pic.getContext('2d'), d = x.createImageData(N, N), I = mode === 'object' ? null : mode === 'plate' ? plate : P.look(spec, depth, N, FIELD, work);
    for (let i = 0; i < N * N; i++) { const v = I === null ? 0.72 * film[i] * dust[i] + 0.02 : mode === 'plate' ? 0.52 + 0.85 * (I[i] - 1) : 0.62 * I[i] ** 0.75, c = TONE[Math.max(0, Math.min(255, v * 255)) | 0]; d.data[4 * i] = c[0]; d.data[4 * i + 1] = c[1]; d.data[4 * i + 2] = c[2]; d.data[4 * i + 3] = 255; }
    x.putImageData(d, 0, 0);
  }

  const lay = (w, h) => (w < 600 ? { s: w, x: 0, y: w, w, h: h - w } : { s: h, x: h, y: 0, w: w - h, h });
  function section(g, x, y, w, h) {
    const tall = h > 260, cy = y + (tall ? h * 0.42 : h * 0.5), B = Math.min(h * 0.27, 80), relit = mode === 'relit', X = (z) => x + w * (relit ? 0.5 : 0.8) + (z / 12) * w * (relit ? 0.42 : 0.68), px = X(0);
    g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip();
    g.fillStyle = 'rgba(110,200,90,.13)'; g.fillRect(x, cy - B, w, 2 * B); g.strokeStyle = 'rgba(150,230,120,.35)'; g.lineWidth = 1;
    for (let a = x + 6; a < (relit ? x + w : px); a += 12) { g.beginPath(); g.moveTo(a, cy - B); g.lineTo(a, cy + B); g.stroke(); }
    const waves = (z, dir) => { g.strokeStyle = 'rgba(190,255,160,.5)'; for (let r = 10; r < w; r += 12) { g.beginPath(); g.arc(X(z), cy - B * 0.2, r, -0.5 + (dir < 0 ? Math.PI : 0), 0.5 + (dir < 0 ? Math.PI : 0)); g.stroke(); } };
    g.save(); g.beginPath(); g.rect(relit ? px : x, y, relit ? w : px - x, h); g.clip(); waves(-P.OBJECT, 1); g.restore();
    if (relit) { g.setLineDash([3, 4]); g.save(); g.beginPath(); g.rect(x, y, px - x, h); g.clip(); waves(-P.OBJECT, 1); g.restore(); g.setLineDash([]); }
    g.fillStyle = '#d6dade'; g.fillRect(px - 2, cy - B - 8, 4, 2 * B + 16);
    g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Plate', px, cy - B - 14);
    if (!relit) {
      const a = X(-P.OBJECT); g.fillStyle = 'rgba(214,218,222,.4)'; g.fillRect(a - 1, cy - B - 4, 2, 2 * B + 8); g.fillStyle = '#f2f2f2'; for (let q = 0; q < 4; q++) g.fillRect(a - 3, cy - B * (0.5 - 0.16 * q), 6, B * 0.11); // clear plate, dark letters on it
      g.fillStyle = '#a3a3a3'; g.fillText('Lettering', Math.max(x + 34, a), cy - B - 14); const b0 = X(-8.2), b1 = X(-1.5), l = cy + B + 12; g.strokeStyle = '#6a6a6a'; g.beginPath(); g.moveTo(b0, l - 5); g.lineTo(b0, l); g.lineTo(b1, l); g.lineTo(b1, l - 5); g.stroke(); g.fillText('Speck, somewhere here', (b0 + b1) / 2, l + 16);
    } else {
      const f = X(-depth); g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.moveTo(f, cy - B); g.lineTo(f, cy + B); g.stroke();
      g.fillStyle = '#ededed'; g.fillText('Focus', Math.max(x + 24, Math.min(x + w - 24, f)), cy + B + 18); g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('behind', x + 8, cy + B + 36); g.textAlign = 'right'; g.fillText('in front', x + w - 8, cy + B + 36);
    }
    g.restore();
  }
  const view = ui.canvas({
    ratio: 1.55, minHeight: 540, label: 'The object, the plate or the relit image, with a section through the beam',
    caption: 'Left or top: 1.6 mm of the beam, enlarged. Section: distances to scale, widths not.',
    draw(g, w, h) {
      const L = lay(w, h), s = L.s; g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
      const cw = close ? CLOSE / FIELD * N : N, ox = close ? N / 2 + P.SPECK_AT[0] / P.STEP - cw / 2 : 0, oy = close ? N / 2 + P.SPECK_AT[1] / P.STEP - cw / 2 : 0;
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h); g.save(); g.beginPath(); g.rect(0, 0, s, s); g.clip(); g.fillRect(0, 0, s, s); g.drawImage(pic, ox, oy, cw, cw, 0, 0, s, s); g.restore();
      const mm = s / (close ? CLOSE : FIELD), bar = close ? 0.1 : 0.2; g.fillStyle = '#000'; g.fillRect(10, s - 32, bar * mm + 12, 24); g.fillStyle = '#ededed'; g.fillRect(16, s - 14, bar * mm, 2); g.textAlign = 'left'; g.fillText(`${bar} mm`, 16, s - 18);
      if (close && mode === 'plate') { for (const [c, l] of [['#000', 3.5], ['#fff', 1.3]]) { g.strokeStyle = c; g.lineWidth = l; g.beginPath(); g.arc(s / 2 + 0.5 * mm * P.STEP, s / 2 + 0.5 * mm * P.STEP, radius * mm, 0, TAU); g.stroke(); } }
      section(g, L.x + 1, L.y + 1, L.w - 1, L.h - 1);
    },
    drag(p) { const L = lay(p.w, p.h); if (!close || mode !== 'plate' || p.type === 'up' || (p.x > L.s || p.y > L.s)) return; circle.set(Math.hypot(p.x - L.s / 2, p.y - L.s / 2) / L.s * CLOSE); },
  });
  const graph = ui.plot({ x: 'Dark ring', y: 'Radius squared, mm\u00b2', ratio: 3.4, minHeight: 190, xlim: [0, 8], ylim: () => [0, Math.max(0.06, ...notes.map((v) => v[1] ** 2 * 1.15))], series: () => { const r = [{ points: notes.map(([m, v]) => [m, v * v]), dots: true }]; if (fit) r.push({ points: [0, 8].map((m) => [m, fit.cut + fit.slope * m]), line: true, dash: true, color: '#8a8a8a' }); return r; } });

  ui.heading('Look at');
  const what = ui.choice({ options: { object: 'Object', plate: 'Plate', relit: 'Relit plate' }, value: 'object', onChange: (v) => { mode = v; update(); } });
  const zoom = ui.choice({ options: { all: 'Whole field', near: 'Close to the speck' }, value: 'all', onChange: (v) => { close = v === 'near'; update(false); } });
  ui.slider({ label: 'Pinhole', min: 1, max: 40, step: 1, value: 3, tip: 'Width of the light source. Gabor used 3 micrometres. A wide one washes the fine rings out. The brightness is kept equal here; in truth a small hole meant exposures of some minutes.', format: (v) => `${v.toFixed(0)} \u00b5m`, onInput: (v) => { hole = v; record(); if (mode !== 'object') update(); } });
  ui.heading('Rings of the speck', 'Fit the circle to a dark ring: drag in the close-up of the plate, or use the slider and arrow keys. Count from the middle; if the middle is unclear, call the first clear ring 1. Only the steps from ring to ring count.');
  const circle = ui.slider({ label: 'Circle', min: 0.03, max: 0.3, step: 0.001, value: radius, format: (v) => `${v.toFixed(3)} mm`, onInput: (v) => { radius = v; if (mode !== 'plate') what.set('plate'); if (!close) zoom.set('near'); view.redraw(); } });
  const ring = ui.slider({ label: 'Dark ring', min: 1, max: 7, step: 1, value: 1, format: (v) => `number ${v.toFixed(0)}` });
  const b = ui.buttons({
    'Note this ring': () => { const m = Math.round(ring.value), i = notes.findIndex((v) => v[0] === m); if (i >= 0) notes.splice(i, 1); notes.push([m, radius]); notes.sort((p, r) => p[0] - r[0]); if (m < 7) ring.set(m + 1); write(); },
    Clear: () => { notes.length = 0; ring.set(1); write(); },
  }, { main: 'Note this ring' });
  const book = ui.table(['Dark ring', 'Radius, mm', 'Squared, mm\u00b2']);
  const far = ui.readout('Speck to plate', 'Radius squared grows from ring to ring by 2 x wavelength x distance. The wavelength is 546.1 nm.');
  ui.heading('Relit plate', 'The object is gone. Only the developed plate stands in the beam. Behind it the old wave is rebuilt; in front of it a second image forms, its twin.');
  const focus = ui.slider({ label: 'Focus', min: -12, max: 12, step: 0.05, value: 0, format: (v) => (Math.abs(v) < 0.03 ? 'on the plate' : `${Math.abs(v).toFixed(2)} mm ${v > 0 ? 'behind' : 'in front'}`), onInput: (v) => { depth = v; if (mode !== 'relit') what.set('relit'); else update(); } });

  function write() { book.clear(); for (const [m, v] of notes) book.add([String(m), v.toFixed(3), (v * v).toFixed(4)]); fit = notes.length > 1 ? P.fromRings(notes) : null; const ok = fit && fit.z > 0; far(ok ? `${fit.z.toFixed(2)} mm` : 'needs two rings'); if (ok) ui.answer(fit.z, fit.err); b.Clear.disabled = !notes.length; graph.redraw(); }
  function update(again = true) { if (again) picture(); view.redraw(); }
  record(); update(); write();
}
