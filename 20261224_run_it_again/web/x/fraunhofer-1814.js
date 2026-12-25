import * as P from './fraunhofer-1814.physics.js';

const TAU = 2 * Math.PI, { SEC, DEG } = P, FIELD = 9 * 60 * SEC;
const srgb = (v) => 255 * (v < 0.0031308 ? 12.92 * Math.max(0, v) : 1.055 * Math.min(1, v) ** (1 / 2.4) - 0.055);
const dms = (a) => { const s = Math.round(a / SEC), t = Math.abs(s); return `${Math.floor(t / 3600)}\u00b0 ${String(Math.floor(t / 60) % 60).padStart(2, '0')}\u2032 ${String(t % 60).padStart(2, '0')}\u2033`; };
const NAMES = ['B', 'C', 'D', 'E', 'b', 'F', 'G', 'H'];

export default function (ui) {
  let slit = 60 * SEC, i = 55.6 * DEG, lamp = false, at = P.bend(i, P.index(606)), line = 'D'; const notes = [];
  const strip = document.createElement('canvas'), eye = document.createElement('canvas'); strip.height = eye.height = 1;
  const ends = () => [P.bend(i, P.index(705)) - 0.002, P.bend(i, P.index(389))];

  // one row of the picture; the eye adapts to the brightest part of what it sees
  function row(c, from, width, count, even) {
    c.width = count; const v = P.view({ i, slit, from, step: width / count, count, lamp }), x = c.getContext('2d'), d = x.createImageData(count, 1); let top = 0; const near = new Float32Array(count);
    for (let q = 0; q < count; q++) { near[q] = Math.max(v.rgb[3 * q], v.rgb[3 * q + 1], v.rgb[3 * q + 2]); top = Math.max(top, near[q]); }
    const k = lamp ? 0.95 / (top || 1) : 0.95 * (top || 1) ** -0.75 * 0.02 ** -0.25 * 0.42;
    for (let q = 0; q < count; q++) { let g = Math.min(k, 0.72 / (top || 1)); if (even && !lamp) { let m = 0; const h = count / 14 | 0; for (let j = Math.max(0, q - h); j <= Math.min(count - 1, q + h); j += 3) m = Math.max(m, near[j]); let f = 0; for (let j = Math.max(0, q - 9); j <= Math.min(count - 1, q + 9); j++) f = Math.max(f, near[j]); g = 0.72 * (m / top) ** 0.35 / (m || 1) * f / (near[q] || 1); /* f fills the gaps: they are left for the telescope */ } for (let e = 0; e < 3; e++) d.data[4 * q + e] = srgb((v.rgb[3 * q + e] + 0.045 * near[q]) * g); d.data[4 * q + 3] = 255; }
    x.putImageData(d, 0, 0);
  }

  const lay = (w, h) => { const small = w < 600, sh = small ? 64 : 78, top = h - sh - 34; return small ? { small, r: Math.min(w * 0.44, 180), x: w / 2, y: Math.min(w * 0.44, 180) + 8, sh, top, p: [0, 2 * Math.min(w * 0.44, 180) + 14, w, top - 2 * Math.min(w * 0.44, 180) - 36] } : { small, r: Math.min((top - 26) / 2, w * 0.27), x: w * 0.28, y: (top - 18) / 2, sh, top, p: [w * 0.56, 0, w * 0.44, top - 18] }; };
  function room(g, [x, y, w, h]) {
    const cx = x + w * 0.52, cy = y + h * (h > 250 ? 0.42 : 0.4), R = Math.min(w * 0.3, h * 0.36), a = at, one = R / 100, T = 0.42 * R; // angles true, distances not
    g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke(); g.beginPath();
    for (let k = 0; k < 360; k += 5) { const q = k * DEG, l = k % 30 ? 0.95 : 0.9; g.moveTo(cx + R * Math.cos(q), cy + R * Math.sin(q)); g.lineTo(cx + l * R * Math.cos(q), cy + l * R * Math.sin(q)); } g.stroke();
    const b = i + Math.PI / 3, s = 0.3 * R, face = (q) => { let l = Infinity; for (const n of [b + Math.PI / 3, b - Math.PI / 3, b]) { const c = Math.cos(q - n - (n === b ? 0 : Math.PI)); if (c > 1e-6) l = Math.min(l, s / 2 / c); } return [cx + l * Math.cos(q), cy + l * Math.sin(q)]; }, into = face(Math.PI); // face: where a ray from the middle meets the glass
    const x0 = x + 12; g.strokeStyle = lamp ? 'rgba(255,205,110,.9)' : 'rgba(255,246,224,.85)'; g.lineWidth = 2.5; g.beginPath(); g.moveTo(x0, cy); g.lineTo(...into); g.stroke();
    g.globalCompositeOperation = 'lighter'; const [lo, hi] = ends(); for (let k = 0; k < 9; k++) { const q = lo + ((hi - lo) * k) / 8, c = [[200, 0, 0], [220, 60, 0], [200, 150, 0], [70, 190, 0], [0, 180, 70], [0, 130, 190], [0, 60, 220], [60, 0, 220], [80, 0, 170]][k]; if (lamp && k !== 2) continue; g.strokeStyle = `rgb(${c})`; g.lineWidth = 1.5; g.beginPath(); g.moveTo(...into); g.lineTo(...face(q)); g.lineTo(cx + 0.98 * R * Math.cos(q), cy + 0.98 * R * Math.sin(q)); g.stroke(); } g.globalCompositeOperation = 'source-over';
    // prism: b is the direction from its edge to its base, towards which the light is bent
    g.beginPath(); for (let k = 0; k < 3; k++) { const q = b + Math.PI + (k * TAU) / 3, px = cx + s * Math.cos(q), py = cy + s * Math.sin(q); k ? g.lineTo(px, py) : g.moveTo(px, py); } g.closePath(); g.fillStyle = 'rgba(150,185,195,.3)'; g.fill(); g.strokeStyle = '#b9cdd2'; g.lineWidth = 1.2; g.stroke();
    // telescope
    g.save(); g.translate(cx, cy); g.rotate(a); g.fillStyle = '#17130a'; g.strokeStyle = '#a98c4b'; g.lineWidth = 1.5; g.beginPath(); g.rect(R * 0.62, -9 * one - 3, T * 1.7, 18 * one + 6); g.rect(R * 0.62 + T * 1.7, -5 * one - 2, T * 0.5, 10 * one + 4); g.fill(); g.stroke(); g.restore();
    g.fillStyle = '#8d8067'; g.fillRect(x0 + 24, cy - 34, 5, 34 - 2); g.fillRect(x0 + 24, cy + 2, 5, 32);
    g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Slit', x0 + 27, cy - 41); g.fillText('Prism', cx, cy - 0.36 * R - 8); g.fillText(lamp ? 'Lamp' : 'Sun', x0 + 27, cy + 50); g.textAlign = 'right'; g.fillText('Telescope', Math.min(x + w - 10, cx + 0.8 * R + 76), Math.min(y + h - 6, cy + R * 1.18 + 26));
  }

  const view = ui.canvas({
    ratio: 1.5, minHeight: 560, label: 'Field of the telescope with cross-wire, the theodolite from above, and the whole spectrum',
    caption: 'Round field: 9 minutes of arc. Section: angles true, distances not. Strip: a map of the colours and places, without detail; the frame shows where the telescope points.',
    draw(g, w, h) {
      const L = lay(w, h), { x, y, r } = L; g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      row(eye, at - FIELD / 2, FIELD, Math.round(Math.min(700, 2 * r * 1.4)), false);
      g.save(); g.beginPath(); g.arc(x, y, r, 0, TAU); g.clip(); g.imageSmoothingEnabled = true; g.drawImage(eye, 0, 0, eye.width, 1, x - r, y - r, 2 * r, 2 * r);
      const v = g.createRadialGradient(x, y, r * 0.75, x, y, r); v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(0,0,0,.55)'); g.fillStyle = v; g.fillRect(x - r, y - r, 2 * r, 2 * r);
      for (const [c, l] of [['rgba(0,0,0,.8)', 3], ['rgba(255,255,255,.95)', 1]]) { g.strokeStyle = c; g.lineWidth = l; g.beginPath(); g.moveTo(x, y - r); g.lineTo(x, y - r * 0.12); g.moveTo(x, y + r * 0.12); g.lineTo(x, y + r); g.moveTo(x - r, y); g.lineTo(x - r * 0.12, y); g.moveTo(x + r * 0.12, y); g.lineTo(x + r, y); g.stroke(); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, r, 0, TAU); g.stroke();
      room(g, L.p);
      const [lo, hi] = ends(), n = Math.round(w - 24); row(strip, lo, hi - lo, n, true); g.drawImage(strip, 0, 0, n, 1, 12, L.top, w - 24, L.sh);
      const X = (d) => 12 + ((d - lo) / (hi - lo)) * (w - 24); g.fillStyle = '#cfcfcf'; g.textAlign = 'center';
      for (const s of NAMES) { const m = P.LINES.filter((q) => q[0] === s); g.fillText(s, X(m.reduce((p, q) => p + P.bend(i, P.index(q[1])), 0) / m.length), L.top - 7); }
      const fx = X(at), fw = Math.max(8, (FIELD / (hi - lo)) * (w - 24)); g.strokeStyle = '#000'; g.lineWidth = 3; g.strokeRect(fx - fw / 2, L.top - 2, fw, L.sh + 4); g.strokeStyle = '#fff'; g.lineWidth = 1.2; g.strokeRect(fx - fw / 2, L.top - 2, fw, L.sh + 4);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('red', 12, h - 8); g.textAlign = 'right'; g.fillText('violet', w - 12, h - 8);
    },
    drag(p) {
      const L = lay(p.w, p.h); if (p.type === 'up') { grab = null; return; }
      if (p.y > L.top - 24) { if (p.type === 'down' || grab === 'strip') { grab = 'strip'; const [lo, hi] = ends(); point(lo + ((p.x - 12) / (p.w - 24)) * (hi - lo)); } } else if (p.type === 'down') { if (Math.hypot(p.x - L.x, p.y - L.y) < L.r) grab = [p.x, at]; } else if (Array.isArray(grab)) point(grab[1] - ((p.x - grab[0]) / (2 * L.r)) * FIELD);
    },
  });
  let grab = null;

  ui.heading('Light');
  ui.choice({ options: { sun: 'Sunlight', lamp: 'Lamp flame' }, value: 'sun', onChange: (v) => { lamp = v === 'lamp'; view.redraw(); } });
  ui.slider({ label: 'Slit', min: 8, max: 70, step: 1, value: 60, tip: 'Width as seen from the prism, in seconds of arc.', format: (v) => `${v.toFixed(0)}\u2033`, onInput: (v) => { slit = v * SEC; view.redraw(); } });
  const table = ui.slider({ label: 'Turn prism', min: 52.5, max: 57, step: 0.02, value: 55.6, tip: 'Angle at which the light meets the prism. The view is sharp only where light enters and leaves at equal angles. That place differs a little for every colour.', format: (v) => `${v.toFixed(2)}\u00b0`, onInput: (v) => { const n = P.indexFrom(at, i); i = v * DEG; point(P.bend(i, n)); } });
  ui.heading('Telescope', 'Drag the round field or the frame in the strip, or use the sliders and arrow keys.');
  const swing = ui.slider({ label: 'Swing', min: 0, max: 1, step: 0.0005, value: 0.5, format: () => dms(at), onInput: (v) => { const [lo, hi] = ends(); at = lo + v * (hi - lo); base = at; fine.set(0, true); swing.set(v, true); shown(); } });
  const fine = ui.slider({ label: 'Fine', min: -120, max: 120, step: 0.5, value: 0, format: (v) => `${v.toFixed(1)}\u2033`, onInput: (v) => { at = base + v * SEC; const [lo, hi] = ends(); swing.set((at - lo) / (hi - lo), true); shown(); } });
  let base = at;
  function point(d) { const [lo, hi] = ends(); at = Math.max(lo, Math.min(hi, d)); base = at; fine.set(0, true); swing.set((at - lo) / (hi - lo), true); shown(); }
  const angle = ui.readout('Bent by', 'Angle between the straight beam and the telescope.');
  ui.heading('Line under the cross-wire', 'For D set the wire in the narrow gap between its two lines. For H take the middle of the two broad bands. For b take the middle of the group.');
  ui.choice({ options: Object.fromEntries(NAMES.map((s) => [s, s])), value: 'D', onChange: (v) => { line = v; } });
  const b = ui.buttons({ 'Note this line': () => { const n = P.indexFrom(at, i); notes.push({ line, lamp, n }); book.add([line, lamp ? 'lamp' : 'Sun', dms(at), n.toFixed(5)]); done(); }, Clear: () => { notes.length = 0; book.clear(); done(); } }, { main: 'Note this line' });
  const book = ui.table(['Line', 'Light', 'Bent by', 'Index']);
  const gap = ui.readout('Lamp minus Sun, for D', 'Difference of the two places, in seconds of arc. The index in the table is that of the glass for this line, from the bending and the position of the prism.');
  function shown() { angle(dms(at)); view.redraw(); }
  function done() {
    const f = (l) => notes.filter((q) => q.line === 'D' && q.lamp === l).map((q) => P.bend(P.evenIncidence(1.62), q.n) / SEC), A = f(false), B = f(true), mean = (v) => v.reduce((p, q) => p + q, 0) / v.length, va = (v) => (v.length > 1 ? v.reduce((p, q) => p + (q - mean(v)) ** 2, 0) / (v.length - 1) / v.length : NaN);
    b.Clear.disabled = !notes.length; if (!A.length || !B.length) { gap('needs both'); return; } const d = mean(B) - mean(A), e = Math.sqrt(va(A) + va(B)); gap(`${d.toFixed(1)}\u2033`); ui.answer(Math.abs(d) < 0.05 ? 0 : d, Number.isFinite(e) ? e : null);
  }
  point(at); done();
}
