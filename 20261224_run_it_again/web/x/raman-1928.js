import * as P from './raman-1928.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, W = 1200, RATE = 10;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), grain = Float32Array.from({ length: 65536 }, () => rnd.normal());
  let exposure = 0, on = false, drawn = 0, shimmer = 0, set = P.lines('benzene');
  const rgb = (a, k = 1) => wavelengthRGB(a / 10, k), css = (a, o = 1) => `rgba(${rgb(a).join()},${o})`;
  const strip = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }, arcStrip = strip(W, 34), liqStrip = strip(W, 34), lens = strip(300, 80);
  const opts = () => ({ glow: impure.value ? 0.012 : 0 });
  // photographic negative: light blackens it
  function develop(c, x0, x1, get, seed) {
    const g = c.getContext('2d'), d = g.createImageData(c.width, c.height);
    for (let i = 0; i < c.width; i++) { const b = P.black(get(x0 + (i + 0.5) / c.width * (x1 - x0))); for (let j = 0; j < c.height; j++) { const n = grain[(i * 131 + j * 7919 + seed) & 65535], v = Math.max(0, Math.min(1, b + n * (0.018 + 0.07 * Math.sqrt(b * (1 - b))))), k = 4 * (j * c.width + i); d.data[k] = 206 - 188 * v; d.data[k + 1] = 201 - 184 * v; d.data[k + 2] = 188 - 170 * v; d.data[k + 3] = 255; } }
    g.putImageData(d, 0, 0);
  }
  const plates = () => { develop(arcStrip, P.LO, P.HI, (x) => 3 * P.light(x, P.ARC, { ground: 0 }), 5); develop(liqStrip, P.LO, P.HI, (x) => exposure * P.light(x, set, opts()), 77); magnify(); };
  const magnify = () => develop(lens, cross() - 40, cross() + 40, (x) => exposure * P.light(x, set, opts()), 1234);
  const cross = () => Math.max(P.LO, Math.min(P.HI, coarse.value + fine.value)), plate = () => mode.value === 'plate';

  let map = null;
  const view = ui.canvas({
    ratio: 1.75, minHeight: 430, label: 'A beam of light through a flask of liquid, seen from the side by eye or by a spectrograph',
    caption: 'Seen from above, not to scale. Below: what the eye or the photographic plate receives from the side of the flask.',
    draw(g, w, h) {
      const s = w < 560, text = (q, x, y, al = 'center', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(q, x, y); }, line = (a, b, c, d, col, l = 1.5) => { g.strokeStyle = col; g.lineWidth = l; g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); };
      const by = h * 0.24, fx = w * (s ? 0.66 : 0.6), R = s ? 34 : 46, split = h * 0.62, pl = plate(), f = filter.value, both = !pl && f === 'beam', one = !pl && f !== 'none';
      // source and beam
      const beam = pl ? '#5aa0ff' : one ? '#5a48ff' : '#fff3d6', t0 = s ? 48 : 90, hw = s ? 11 : 15, cl = w * (s ? 0.3 : 0.27), poly = (p, c, o) => { g.globalAlpha = o; g.fillStyle = c; g.beginPath(); p.forEach(([a, b]) => g.lineTo(a, b)); g.fill(); g.globalAlpha = 1; };
      const f1 = w * (s ? 0.4 : 0.38), f2 = w * (s ? 0.48 : 0.445), src = pl ? '#bcd4ff' : '#fff3d6';
      const hAt = (x) => hw * (x < cl ? 1 : Math.max(0.09, Math.abs(fx - x) / (fx - cl))), seg = (a, b, c, o) => poly([[a, by - hAt(a)], [b, by - hAt(b)], [b, by + hAt(b)], [a, by + hAt(a)]], c, o);
      if (pl) { // arc
        const q = g.createRadialGradient(t0 * 0.55, by, 0, t0 * 0.55, by, 60); q.addColorStop(0, 'rgba(200,222,255,.95)'); q.addColorStop(0.2, 'rgba(140,180,255,.4)'); q.addColorStop(1, 'rgba(90,130,255,0)'); g.fillStyle = q; g.fillRect(0, by - 60, t0 * 0.55 + 60, 120);
        g.strokeStyle = '#8a8a8a'; g.lineWidth = 1.5; g.strokeRect(t0 * 0.55 - 7, by - 34, 14, 68); g.fillStyle = 'rgba(225,238,255,.9)'; g.fillRect(t0 * 0.55 - 2.5, by - 22, 5, 44); poly([[t0 * 0.55, by - 3], [cl, by - hw], [cl, by + hw], [t0 * 0.55, by + 3]], src, 0.28);
      } else { g.fillStyle = '#5c5648'; g.fillRect(6, by - hw - 5, t0 - 6, 4); g.fillRect(6, by + hw + 1, t0 - 6, 4); g.fillStyle = 'rgba(170,205,225,.4)'; g.beginPath(); g.ellipse(12, by, 4, hw + 1, 0, 0, TAU); g.fill(); seg(0, cl, src, 0.45); }
      seg(cl, one || pl ? f1 : fx, src, pl ? 0.32 : 0.5); if (one || pl) seg(f1, both ? f2 : fx, beam, 0.55);
      if (!both) { g.globalAlpha = 0.5; g.fillStyle = beam; g.beginPath(); g.moveTo(fx, by); g.lineTo(fx + R * 2, by - hw * 0.8); g.lineTo(fx + R * 2, by + hw * 0.8); g.fill(); g.globalAlpha = 1; g.fillStyle = '#2a2a2a'; g.fillRect(fx + R * 2, by - 18, 6, 36); }
      g.fillStyle = 'rgba(170,205,225,.35)'; g.strokeStyle = '#c4dbe6'; g.lineWidth = 1; g.beginPath(); g.ellipse(cl, by, 5, hw + 8, 0, 0, TAU); g.fill(); g.stroke();
      const slab = (x, y, c, up) => { g.fillStyle = c; g.fillRect(up ? x - 3 : x - 20, up ? y - 25 : y - 3, up ? 6 : 40, up ? 50 : 6); };
      if (pl) slab(f1, by, 'rgba(60,80,230,.85)', true); else if (one) slab(f1, by, 'rgba(90,60,230,.85)', true); if (both) slab(f2, by, 'rgba(190,205,60,.85)', true);
      // flask with the bright track
      g.fillStyle = 'rgba(150,190,215,.10)'; g.strokeStyle = '#a9bfca'; g.lineWidth = 1.5; g.beginPath(); g.arc(fx, by, R, 0, TAU); g.fill(); g.stroke();
      if (!both) { const q = g.createLinearGradient(fx - R, 0, fx + R, 0); q.addColorStop(0, 'rgba(0,0,0,0)'); q.addColorStop(0.5, beam); q.addColorStop(1, 'rgba(0,0,0,0)'); g.globalAlpha = 0.9; g.fillStyle = q; g.fillRect(fx - R, by - 2, 2 * R, 4); g.globalAlpha = 1; }
      // sideways light
      const ey = split - (s ? 40 : 44);
      if (!both) poly([[fx - 5, by + 3], [fx + 5, by + 3], [fx + 8, ey - 14], [fx - 8, ey - 14]], pl ? '#5aa0ff' : f === 'eye' ? '#5a48ff' : beam, 0.28);
      if (!pl && f === 'eye') { const y = by + R + 14; g.fillStyle = '#050505'; g.fillRect(fx - 9, y, 18, ey - 14 - y); poly([[fx - 6, y], [fx + 6, y], [fx + 8, ey - 14], [fx - 8, ey - 14]], '#a8c23c', 0.3); slab(fx, by + R + 14, 'rgba(190,205,60,.85)', false); }
      text(pl ? 'Mercury arc' : s ? 'Sunlight' : 'Sunlight, telescope', 8, by - hw - (pl ? 32 : 14), 'left'); text('Lens', cl, by + hw + 26); text(pl ? (liquid.value === 'benzene' ? 'Benzene' : 'Carbon tetrachloride') : 'Liquid', fx, by - R - 9);
      if (pl) text(s ? 'Filter' : 'Cobalt glass', f1, by + 42 + (s ? 14 : 0)); else if (one) text(both ? 'Filters' : 'Filter 1', both ? (f1 + f2) / 2 : f1, by + 42 + (s ? 14 : 0)); if (!pl && f === 'eye') text('Filter 2', fx + 28, by + R + 19, 'left');
      const y0 = split + (s ? 24 : 26), y1 = h - 30, x0 = 12, x1 = w - 12;
      if (pl) {
        // prism, and rays to the places of the lines
        const X = (v) => x0 + (v - P.LO) / (P.HI - P.LO) * (x1 - x0); map = { x0, x1, y0, y1 };
        for (const [v, q] of set) if (v > P.LO && v < P.HI) { const o = q > 0.1 ? 0.55 : Math.min(0.5, P.black(exposure * q) * 0.6); if (o > 0.02) line(fx, ey, X(v), y0, css(v, o), q > 0.1 ? 1.6 : 1); }
        g.fillStyle = 'rgba(175,205,225,.45)'; g.strokeStyle = '#d5e4ec'; g.lineWidth = 1; g.beginPath(); g.moveTo(fx, ey - 17); g.lineTo(fx + 19, ey + 13); g.lineTo(fx - 19, ey + 13); g.closePath(); g.fill(); g.stroke(); text(s ? 'Prism' : 'Prism of the spectrograph', fx + 26, ey + 2, 'left');
        g.imageSmoothingEnabled = true; const hh = (y1 - y0) / 2 - 3; g.drawImage(arcStrip, x0, y0, x1 - x0, hh * 0.8); g.drawImage(liqStrip, x0, y0 + hh * 0.8 + 3, x1 - x0, hh * 1.2);
        text('Arc alone', x1 - 6, y0 + 15, 'right', '#3a3832'); text('Liquid', x1 - 6, y0 + hh * 0.8 + 18, 'right', '#3a3832');
        for (const v of s ? [4200, 4600, 5000] : [4100, 4200, 4300, 4400, 4500, 4600, 4700, 4800, 4900, 5000, 5100]) { g.fillStyle = '#6a6a6a'; g.fillRect(X(v), y1 - 2, 1, 6); text(String(v), X(v), y1 + 18); } text('\u00c5', x1, y1 + 18, 'right');
        const c = X(cross()); line(c, y0 - 5, c, y1 + 4, '#d6401a', 1.2);
      } else {
        map = null; // what the eye sees: the track in the liquid
        g.fillStyle = '#1b1712'; g.beginPath(); g.ellipse(fx, ey, 19, 10, 0, 0, TAU); g.fill(); g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.5; g.stroke(); g.fillStyle = '#cfcfcf'; g.beginPath(); g.arc(fx, ey - 3, 5, 0, TAU); g.fill(); text('Eye', fx + 28, ey + 4, 'left');
        g.fillStyle = '#020202'; g.fillRect(x0, y0, x1 - x0, h - 12 - y0); g.save(); g.beginPath(); g.rect(x0, y0, x1 - x0, h - 12 - y0); g.clip();
        const cy = (y0 + h - 12) / 2, a = both ? 0 : f === 'eye' ? 0.42 : f === 'one' ? 0.9 : 1, L = (x1 - x0) * 0.42, cx = (x0 + x1) / 2, col = { none: '196,216,255', one: '104,84,255', eye: '168,200,70', beam: '0,0,0' }[f];
        if (a) for (const [t, o] of [[34, 0.1], [17, 0.2], [7, 0.45], [2.5, 0.9]]) { const q = g.createLinearGradient(cx - L, 0, cx + L, 0), e = o * a * (0.94 + 0.06 * Math.sin(shimmer * 5 + t)); q.addColorStop(0, `rgba(${col},0)`); q.addColorStop(0.3, `rgba(${col},${e})`); q.addColorStop(0.7, `rgba(${col},${e})`); q.addColorStop(1, `rgba(${col},0)`); g.fillStyle = q; g.beginPath(); for (let i = 0; i <= 40; i++) g.lineTo(cx - L + i / 20 * L, cy - t * (0.25 + Math.abs(i / 20 - 1) * 0.75)); for (let i = 40; i >= 0; i--) g.lineTo(cx - L + i / 20 * L, cy + t * (0.25 + Math.abs(i / 20 - 1) * 0.75)); g.fill(); }
        g.restore(); g.strokeStyle = '#3a3a3a'; g.lineWidth = 1; g.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, h - 13 - y0);
        text('What the eye sees', x0 + 8, y0 + 18, 'left', '#cfcfcf');
      }
    },
    drag(p) { if (map && p.y > map.y0 - 10) { fine.set(0, true); coarse.set(Math.max(P.LO, Math.min(P.HI, P.LO + (p.x - map.x0) / (map.x1 - map.x0) * (P.HI - P.LO)))); } },
  });
  let grab = null;
  const glass = ui.canvas({
    ratio: 6.2, minHeight: 104, label: 'Magnified part of the plate around the cross-hair', caption: 'The plate through the measuring glass, 80 \u00c5 wide. Drag it, or use the sliders.',
    draw(g, w, h) { g.imageSmoothingEnabled = true; g.drawImage(lens, 0, 0, w, h - 24); g.strokeStyle = '#d6401a'; g.lineWidth = 1; g.beginPath(); g.moveTo(w / 2, 0); g.lineTo(w / 2, h - 18); g.stroke(); g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const c = cross(); for (let v = Math.ceil((c - 38) / 20) * 20; v < c + 38; v += 20) { const x = w / 2 + (v - c) / 80 * w; g.fillRect(x, h - 24, 1, 5); g.fillText(String(v), x, h - 6); } },
    drag(p) { if (p.type === 'down') grab = { x: p.x, c: cross() }; else if (p.type === 'move' && grab) { const c = grab.c - (p.x - grab.x) / p.w * 80; fine.set(0, true); coarse.set(Math.round(c * 2) / 2); } },
  });

  ui.heading('Look by eye or photograph');
  const mode = ui.choice({ options: { eye: 'Sunlight, by eye', plate: 'Mercury arc, on a plate' }, value: 'eye', onChange: () => { on = false; change(); } });
  const eyeBox = [], plateBox = [], panel = document.querySelector('#panel'), into = (box, f) => { const n = panel.children.length; const r = f(); box.push(...[...panel.children].slice(n)); return r; };
  const filter = into(eyeBox, () => { ui.heading('Two filters', 'Filter 1 passes only violet, filter 2 only yellow-green. Together they stop everything. If scattering left the colour alone, it would not matter where the second one stands.'); return ui.choice({ options: { none: 'None', one: 'Filter 1 only', beam: 'Both in the beam', eye: 'Filter 2 before the eye' }, value: 'none', onChange: () => view.redraw() }); });
  const [liquid, impure, b, clockOut] = into(plateBox, () => {
    ui.heading('Plate', 'Scattered light of unchanged colour is about a hundred times stronger than any new line, so it blackens the plate first.');
    const q = ui.choice({ options: { benzene: 'Benzene', tetra: 'Carbon tetrachloride' }, value: 'benzene', onChange: () => { set = P.lines(liquid.value); fresh(); } });
    const i = ui.toggle({ label: 'Not purified', tip: 'Impurities glow in a broad band that does not follow the exciting line. It drowns the new lines. Repeated purification removed the glow but not the lines.', onChange: () => fresh() });
    const r = ui.buttons({ Expose: () => { on = !on; able(); }, 'New plate': () => fresh() }, { main: 'Expose' });
    return [q, i, r, ui.readout('Exposure', 'In arbitrary units. Too short shows only the lines of the arc, too long fogs the plate.')];
  });
  const [coarse, fine, reading, b2] = into(plateBox, () => {
    ui.heading('Measure', 'The shift is the difference of the wave numbers, the number of waves in one centimetre. It is proportional to the energy given to the molecule.');
    const c = ui.slider({ label: 'Cross-hair', min: P.LO, max: P.HI, step: 0.5, value: 4400, format: (v) => v.toFixed(1) + ' \u00c5', onInput: () => moved() });
    const f = ui.slider({ label: 'Fine', min: -20, max: 20, step: 0.5, value: 0, format: (v) => (v > 0 ? '+' : '') + v.toFixed(1) + ' \u00c5', onInput: () => moved() });
    const r = ui.readout('Reading'); const l = ui.choice({ options: { 4046.56: 'From 4047', 4358.33: 'From 4358' }, value: 4358.33 });
    const z = ui.buttons({ 'Note this line': () => { const a = +l.value, v = P.shiftOf(a, cross()); rows.push({ from: a, shift: v, liquid: liquid.value }); t.add([liquid.value === 'benzene' ? 'Benzene' : 'CCl\u2084', cross().toFixed(1), Math.round(a), v.toFixed(0)]); const q = P.agreement(rows.filter((x) => x.liquid === 'benzene')); if (q && liquid.value === 'benzene' && (found === null || Math.abs(q.value - found) < 15)) { found = q.value; ui.answer(q.value, q.err); } able(); }, Clear: () => { rows.length = 0; found = null; t.clear(); able(); } }, { main: 'Note this line' });
    const t = ui.table(['Liquid', 'Line, \u00c5', 'From', 'Shift, cm\u207b\u00b9']); return [c, f, r, z];
  });
  const rows = []; let found = null; // the first line that agrees from both exciting lines is the result; others go in the table only

  function able() { b.Expose.textContent = on ? 'Stop' : 'Expose'; b['New plate'].disabled = !exposure; b2['Note this line'].disabled = !exposure; b2.Clear.disabled = !rows.length; }
  function fresh() { on = false; exposure = 0; able(); plates(); clockOut('0'); view.redraw(); glass.redraw(); }
  function moved() { reading(cross().toFixed(1) + ' \u00c5'); magnify(); view.redraw(); glass.redraw(); }
  function change() { const p = plate(); eyeBox.forEach((e) => { e.hidden = p; }); plateBox.forEach((e) => { e.hidden = !p || (e.matches('.scroll') && !rows.length) || (e.matches('p.by') && rows.length > 0); }); glass.figure.hidden = !p; able(); view.redraw(); glass.redraw(); }
  plates(); moved(); clockOut('0'); change();

  ui.loop((dt, t) => {
    shimmer = t;
    if (on) { exposure += dt * RATE; if (exposure >= 1500) { on = false; able(); } if (t - drawn > 0.12) { drawn = t; b['New plate'].disabled = false; b2['Note this line'].disabled = false; plates(); clockOut(exposure.toFixed(0)); view.redraw(); glass.redraw(); } } else if (!plate() && !ui.calm) view.redraw();
  });
}
