import * as P from './maxwell-colour-photo-1861.physics.js';

const TAU = 2 * Math.PI, IW = 630, IH = 375, KEYS = ['red', 'green', 'blue'], DYES = ['black', 'red', 'yellow', 'green', 'white', 'blue', 'purple'], STRIPES = [1, 2, 3, 4, 5, 6, 1], GLASS = { red: '#c2261c', green: '#1f9a50', blue: '#2a50d8' };

// the ribbon tied in a bow: for each point the dye of the stripe and the shading of the folds
const [DYE, SHADE] = (() => {
  const d = new Uint8Array(IW * IH), s = new Float32Array(IW * IH).fill(1), put = (o, v, q) => { d[o] = STRIPES[Math.min(6, Math.floor((v + 1) / 2 * 7))]; s[o] = Math.max(0.12, Math.min(1, q)); };
  for (let j = 0; j < IH; j++) for (let i = 0; i < IW; i++) {
    const o = j * IW + i, x = (i - IW / 2) / IH, y = (j - IH * 0.4) / IH, a = Math.abs(x), m = x < 0 ? 1 : -1;
    const t = (y - 0.02) / 0.52; if (t > 0 && t < 1) { const c = 0.05 + 0.42 * t + 0.05 * Math.sin(t * 5 + m), v = (a - c) / (0.105 + 0.03 * t); if (Math.abs(v) < 1 && t < 0.93 + 0.07 * Math.abs(v)) put(o, v * m, 0.62 + 0.38 * Math.cos(t * 9 + v * 1.1 + m)); }
    const u = a / 0.74; if (u < 1) { const h = 0.34 * Math.sin(Math.PI * Math.min(1, u ** 0.62 * 0.97 + 0.03)) ** 0.75 + 0.012, c = -0.05 * Math.sin(u * 3), v = (y - c) / h; if (Math.abs(v) < 1) { const e = ((u - 0.62) / 0.26) ** 2 + ((v + 0.05) / 0.52) ** 2; if (e < 1) put(o, -v / 0.62 > 1 ? 1 : Math.max(-1, -v / 0.62), 0.24 + 0.2 * u + 0.1 * e); else put(o, v, 0.6 + 0.38 * Math.cos(v * 2.4 - 0.5) * (0.6 + 0.4 * u) + 0.13 * Math.sin(v * 16) * Math.max(0, 1 - 2.2 * u)); } }
    const k = Math.max(a / 0.075, Math.abs(y + 0.005) / 0.095); if (k < 1 && (a / 0.075) ** 4 + (Math.abs(y + 0.005) / 0.095) ** 4 < 1) put(o, x / 0.075, 0.68 + 0.32 * Math.cos((y + 0.03) * 24));
  }
  return [d, s];
})();

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), gray = {}, img = {}; let own = {}, at = {}, rows = [];
  const deal = () => { own = { red: Math.exp(0.12 * rnd.normal()), green: Math.exp(0.12 * rnd.normal()), blue: 1 }; at = { red: (rnd() < 0.5 ? -1 : 1) * (7 + 12 * rnd()), green: (rnd() < 0.5 ? -1 : 1) * (7 + 12 * rnd()), blue: 0 }; };
  deal();
  const pic = () => { const c = document.createElement('canvas'); c.width = IW; c.height = IH; const g = c.getContext('2d'); return { c, g, d: g.createImageData(IW, IH) }; }, sum = pic(), day = pic(); for (const k of KEYS) { gray[k] = new Float32Array(IW * IH); img[k] = pic(); }
  const times = (k) => (k === 'red' ? xr.value : k === 'green' ? xg.value : 1) * own[k], cut = () => !uv.value;
  const strength = (dye, k) => P.strength(dye, k, plate.value, cut(), times(k));
  const paint = (p, f) => { const a = p.d.data; for (let o = 0; o < IW * IH; o++) { const v = f(o); a[4 * o] = P.shown(v[0]); a[4 * o + 1] = P.shown(v[1]); a[4 * o + 2] = P.shown(v[2]); a[4 * o + 3] = 255; } p.g.putImageData(p.d, 0, 0); };
  { const mean = (dye, a, b) => { const l = P.NM.filter((q) => q >= a && q <= b); return l.reduce((s, q) => s + P.DYE[dye](q), 0) / l.length / 0.85; }, c = DYES.map((q) => [mean(q, 610, 670), mean(q, 510, 570), mean(q, 430, 480)]); paint(day, (o) => c[DYE[o]].map((v) => v * SHADE[o])); }
  function develop() { for (const k of KEYS) { const l = DYES.map((q) => Array.from({ length: 65 }, (_, i) => P.strength(q, k, plate.value, cut(), times(k), i / 64))); const a = gray[k]; for (let o = 0; o < a.length; o++) a[o] = l[DYE[o]][Math.round(SHADE[o] * 64)]; paint(img[k], (o) => [a[o], a[o], a[o]]); } project(); three.redraw(); }
  const slip = (k) => (k === 'blue' ? 0 : at[k] + (k === 'red' ? mr : mg).value);
  function project() {
    const s = KEYS.map((k) => Math.round(1.5 * slip(k))), L = KEYS.map((k) => P.LANTERN[k]), a = sum.d.data, gm = project.gm ??= Uint8ClampedArray.from({ length: 1025 }, (_, i) => P.shown(i / 1024));
    for (let j = 0; j < IH; j++) for (let i = 0; i < IW; i++) { let r = 0, g = 0, b = 0; for (let q = 0; q < 3; q++) { if (!on[KEYS[q]].value) continue; const x = i - s[q]; if (x < 0 || x >= IW) continue; const v = gray[KEYS[q]][j * IW + x]; r += v * L[q][0]; g += v * L[q][1]; b += v * L[q][2]; } const o = 4 * (j * IW + i); a[o] = gm[Math.min(1024, r * 1024) | 0]; a[o + 1] = gm[Math.min(1024, g * 1024) | 0]; a[o + 2] = gm[Math.min(1024, b * 1024) | 0]; a[o + 3] = 255; }
    sum.g.putImageData(sum.d, 0, 0); view.redraw();
  }

  const view = ui.canvas({
    ratio: 1.6, minHeight: 430, label: 'Three lanterns throwing three pictures of a ribbon on one screen', caption: 'Three lanterns seen from behind, each with a trough of coloured solution, and the screen. Round window: the white stripe on the screen, and a neutral white.',
    draw(g, w, h) {
      const small = w < 560, sw = Math.min(small ? w * 0.94 : w * 0.76, (h * 0.68) * IW / IH), sh = sw * IH / IW, sx = (w - sw) / 2, sy = 10, ly = h - (small ? 62 : 84), lw = small ? 50 : 84;
      const xs = KEYS.map((_, i) => w * (small ? [0.15, 0.4, 0.65][i] : [0.2, 0.4, 0.6][i])); g.globalCompositeOperation = 'lighter';
      KEYS.forEach((k, i) => { if (!on[k].value) return; const q = g.createLinearGradient(0, sy + sh, 0, ly), c = P.LANTERN[k].map((v) => Math.round(P.shown(v))); q.addColorStop(0, `rgba(${c},.10)`); q.addColorStop(1, `rgba(${c},.5)`); g.fillStyle = q; g.beginPath(); g.moveTo(xs[i] - 5, ly); g.lineTo(sx, sy + sh); g.lineTo(sx + sw, sy + sh); g.lineTo(xs[i] + 5, ly); g.fill(); }); g.globalCompositeOperation = 'source-over';
      g.fillStyle = '#000'; g.fillRect(sx - 4, sy - 4, sw + 8, sh + 8); g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.strokeRect(sx - 4, sy - 4, sw + 8, sh + 8); g.imageSmoothingQuality = 'high'; g.drawImage(sum.c, sx, sy, sw, sh);
      KEYS.forEach((k, i) => { const x = xs[i], b = small ? 34 : 50; g.fillStyle = '#6d5a34'; g.fillRect(x - 9, ly - 6, 18, 8); g.fillStyle = GLASS[k]; g.globalAlpha = on[k].value ? 1 : 0.35; g.fillRect(x - lw * 0.32, ly + 2, lw * 0.64, 8); g.globalAlpha = 1; g.strokeStyle = '#b9cdd6'; g.strokeRect(x - lw * 0.32, ly + 2, lw * 0.64, 8); g.fillStyle = '#2b2d31'; g.fillRect(x - lw / 2, ly + 12, lw, b - 12); g.strokeStyle = '#6a6a6a'; g.strokeRect(x - lw / 2, ly + 12, lw, b - 12); g.fillStyle = on[k].value ? '#ffe2a6' : '#3a3a3a'; g.fillRect(x - lw * 0.22, ly + 18, lw * 0.44, 4); g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText(k[0].toUpperCase() + k.slice(1), x, ly + b + 16); });
      const r = small ? 26 : 42, cx = small ? w - r - 10 : w * 0.84, cy = ly + (small ? 8 : 12), v = P.screen(...KEYS.map((k) => (on[k].value ? strength('white', k) : 0))), n = P.shown(P.slide(1)); g.fillStyle = `rgb(${v.map((q) => Math.round(P.shown(q)))})`; g.beginPath(); g.arc(cx, cy, r, Math.PI / 2, Math.PI * 1.5); g.fill(); g.fillStyle = `rgb(${n},${n},${n})`; g.beginPath(); g.arc(cx, cy, r, -Math.PI / 2, Math.PI / 2); g.fill();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; if (small) g.fillText('White', cx, cy + r + 16); else { g.textAlign = 'right'; g.fillText('Screen', cx - r - 8, cy + 4); g.textAlign = 'left'; g.fillText('Neutral', cx + r + 8, cy + 4); }
    },
  });
  const three = ui.canvas({
    ratio: 6.2, minHeight: matchMedia('(max-width:560px)').matches ? 250 : 130, label: 'The three grey pictures and the ribbon by daylight', caption: 'The three pictures as they go into the lanterns, and the ribbon itself by daylight.',
    draw(g, w, h) {
      const two = w < 560, n = two ? 2 : 4, pw = (w - 8 * (n + 1)) / n, ph = Math.min(pw * IH / IW, (two ? h / 2 : h) - 28), qw = ph * IW / IH; [...KEYS.map((k) => [img[k].c, `Through ${k}`]), [day.c, 'By daylight']].forEach(([c, t], i) => { const x = 8 + (i % n) * (pw + 8) + (pw - qw) / 2, y = 6 + Math.floor(i / n) * (ph + 26); g.drawImage(c, x, y, qw, ph); g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText(t, x + qw / 2, y + ph + 16); });
    },
  });

  let queued = false; const soon = (f) => { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; f(); }); };
  ui.heading('Plates', 'The exposure of the green and red plates is given against that of the blue one.');
  const plate = ui.choice({ options: { old: 'Plate of 1861', all: 'Answers to all colours' }, value: 'old', onChange: () => develop() });
  const uv = ui.toggle({ label: 'Ultraviolet reaches the plates', value: true, tip: 'Off: a clear screen in front of the camera stops everything below 400 nm. Maxwell had none.', onChange: () => develop() });
  const f = (v) => `${ui.num(v, v < 10 ? 2 : 3)} times`, tip = 'Against the exposure through the blue solution, which is already right.';
  const xg = ui.slider({ label: 'Green plate', min: 0.1, max: 1000, value: 1, log: true, format: f, tip, onInput: () => soon(develop) }), xr = ui.slider({ label: 'Red plate', min: 0.1, max: 1000, value: 1, log: true, format: f, tip, onInput: () => soon(develop) });
  ui.heading('Lanterns');
  const mg = ui.slider({ label: 'Green sideways', min: -30, max: 30, step: 0.5, value: 0, format: (v) => v.toFixed(1).replace('-', '\u2212'), onInput: () => soon(project) }), mr = ui.slider({ label: 'Red sideways', min: -30, max: 30, step: 0.5, value: 0, format: (v) => v.toFixed(1).replace('-', '\u2212'), onInput: () => soon(project) });
  const on = Object.fromEntries(KEYS.map((k) => [k, ui.toggle({ label: `${k[0].toUpperCase() + k.slice(1)} lantern lit`, value: true, onChange: () => project() })]));
  const b = ui.buttons({
    'White is neutral: note it': () => { rows.push({ old: plate.value === 'old' && uv.value, r: xr.value }); book.add([plate.value === 'old' ? '1861' : 'all colours', uv.value ? 'yes' : 'no', ui.num(xg.value, 2), ui.num(xr.value, 2)]); done(); },
    'New plates': () => { deal(); xg.set(1, true); xr.set(1, true); mg.set(0, true); mr.set(0, true); develop(); },
    Clear: () => { rows = []; book.clear(); done(); },
  }, { main: 'White is neutral: note it' });
  const book = ui.table(['Plate', 'UV', 'Green/blue', 'Red/blue']);
  function done() { b.Clear.disabled = !rows.length; const l = rows.filter((q) => q.old).map((q) => Math.log(q.r)); if (!l.length) return; const m = l.reduce((p, q) => p + q, 0) / l.length, sd = Math.sqrt(l.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, l.length - 1)); ui.answer(Math.exp(m), l.length > 1 && sd ? Math.exp(m) * sd / Math.sqrt(l.length) : null); }
  done(); develop();
}
