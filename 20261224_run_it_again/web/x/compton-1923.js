import * as P from './compton-1923.physics.js';

const TAU = 2 * Math.PI, rad = Math.PI / 180, ANGLES = [0, 45, 90, 135], RATE = 120;
const [G0, G1] = P.RANGE, BINS = Math.round((G1 - G0) / P.STEP) + 1;
const NAME = { 0: 'Direct beam', 45: '45\u00b0', 90: '90\u00b0', 135: '135\u00b0' };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  let angle = 0, arm = 0, crystal = G0, sweep = -1, bin = -1, now = 0, flow = 0, dirty = true, plotDirty = true;
  const data = Object.fromEntries(ANGLES.map((a) => [a, { bins: Array.from({ length: BINS }, (_, i) => [G0 + i * P.STEP, 0, 0]), mark: null, noted: null, sweeps: 0 }]));
  const cur = () => data[angle], l0 = () => data[0].noted;

  // the machine from above, true angles
  const view = ui.canvas({
    ratio: 2.1, minHeight: 350, label: 'X-ray tube, graphite, and the arm with slits, crystal and ionization chamber, from above',
    caption: 'From above, with true angles; sizes and layout assumed. The arm that turns round the graphite is our choice. The chamber turns twice as far as the crystal.',
    draw(g, w, h) {
      const small = w < 640, X = small ? w * 0.46 : w * 0.38, Y = h * 0.79, U = Math.min(h * 0.92, (w - X - 18) / (small ? 0.74 : 0.8)), at = -arm * rad;
      const pale = (a) => `rgba(205,225,240,${a})`;
      // circle of scattering angles
      g.strokeStyle = '#3a3a3a'; g.lineWidth = 1; const rc = U * 0.29; g.beginPath(); g.arc(X, Y, rc, -Math.PI * 0.82, 0.12); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; for (let a = 0; a <= 145; a += 5) { const c = Math.cos(a * rad), s = -Math.sin(a * rad), big = a % 45 === 0; g.beginPath(); g.moveTo(X + rc * c, Y + rc * s); g.lineTo(X + (rc + (big ? 9 : 4)) * c, Y + (rc + (big ? 9 : 4)) * s); g.stroke(); if (big && Math.abs(a - arm) > 12) g.fillText(a + '\u00b0', X + (rc + 23) * c, Y + (rc + 23) * s + (a ? 4 : 20)); }
      // tube in its lead box
      const tw = small ? X * 0.52 : U * 0.38, tx = small ? 8 : X - U * 0.42 - tw, th = U * 0.24; g.fillStyle = '#2a2d30'; g.strokeStyle = '#70767b'; g.fillRect(tx, Y - th / 2, tw, th); g.strokeRect(tx, Y - th / 2, tw, th);
      g.beginPath(); g.ellipse(tx + tw * 0.5, Y, tw * 0.42, th * 0.36, 0, 0, TAU); g.fillStyle = '#121a1e'; g.fill(); g.strokeStyle = '#8fa3ad'; g.stroke();
      const gx = tx + tw * 0.68; g.fillStyle = '#b9bec1'; g.beginPath(); g.moveTo(gx - th * 0.1, Y - th * 0.16); g.lineTo(gx + th * 0.16, Y - th * 0.16); g.lineTo(gx + th * 0.16, Y + th * 0.16); g.lineTo(gx + th * 0.08, Y + th * 0.16); g.closePath(); g.fill();
      g.fillStyle = '#e0a25a'; g.fillRect(tx + tw * 0.16, Y - th * 0.1, 4, th * 0.2); g.strokeStyle = 'rgba(126,195,255,.6)'; g.setLineDash([3, 4]); g.lineDashOffset = -flow * 40; g.beginPath(); g.moveTo(tx + tw * 0.18, Y); g.lineTo(gx, Y); g.stroke(); g.setLineDash([]);
      g.fillStyle = '#050505'; g.fillRect(tx + tw - 1, Y - 3, 3, 6);
      // beams: tube to graphite, straight on, and along the arm
      const beam = (x0, y0, x1, y1, a, wd) => { g.strokeStyle = pale(a * 0.45); g.lineWidth = wd; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.strokeStyle = pale(Math.min(1, a * 1.3)); g.lineWidth = Math.max(1, wd * 0.4); g.setLineDash([9, 7]); g.lineDashOffset = -flow * 60; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.setLineDash([]); };
      beam(tx + tw, Y, X, Y, 0.85, 5); if (arm > 1) beam(X, Y, Math.min(w - 8, X + U * 0.62), Y, 0.35, 4);
      if (arm > 1) for (let i = 0; i < 24; i++) { const a = (i / 24) * TAU + 0.13; g.strokeStyle = pale(0.12); g.lineWidth = 1; g.beginPath(); g.moveTo(X + 14 * Math.cos(a), Y + 14 * Math.sin(a)); g.lineTo(X + U * 0.17 * Math.cos(a), Y + U * 0.17 * Math.sin(a)); g.stroke(); }
      // the arm
      g.save(); g.translate(X, Y); g.rotate(at); const c0 = U * 0.5, gl = crystal * rad, cu = U * 0.21;
      g.fillStyle = 'rgba(70,74,78,.38)'; g.strokeStyle = '#5b6165'; g.lineWidth = 1; g.fillRect(0, -U * 0.045, c0, U * 0.09); g.strokeRect(0, -U * 0.045, c0, U * 0.09);
      g.beginPath(); g.arc(c0, 0, U * 0.105, 0, TAU); g.fillStyle = '#17191b'; g.fill(); g.stroke();
      g.save(); g.translate(c0, 0); g.rotate(-2 * gl); g.fillStyle = 'rgba(70,74,78,.38)'; g.fillRect(0, -U * 0.035, cu * 0.6, U * 0.07); g.restore();
      beam(0, 0, c0, 0, arm > 1 ? 0.45 : 0.85, 3.5);
      const bright = Math.min(1, 0.06 + now); g.save(); g.translate(c0, 0); g.rotate(-2 * gl); beam(0, 0, cu * 0.62, 0, bright, 3.5);
      const r0 = cu * 0.62, cl = U * 0.17, ch = U * 0.085; g.fillStyle = '#4a4438'; g.strokeStyle = '#b39f74'; g.lineWidth = 1; g.fillRect(r0, -ch / 2, cl, ch); g.strokeRect(r0, -ch / 2, cl, ch); g.fillStyle = `rgba(240,214,140,${0.08 + 0.8 * Math.min(1, now)})`; g.fillRect(r0 + 4, -ch / 2 + 4, cl - 8, ch - 8); g.strokeStyle = '#e2d6b4'; g.beginPath(); g.moveTo(r0 + 10, 0); g.lineTo(r0 + cl + 6, 0); g.stroke(); g.restore();
      for (const q of [0.2, 0.4]) { g.fillStyle = '#a5abb0'; g.fillRect(U * q, -U * 0.055, 5, U * 0.055 - 3); g.fillRect(U * q, 3, 5, U * 0.055 - 3); }
      g.save(); g.translate(c0, 0); g.rotate(-gl); g.fillStyle = '#d7e3ea'; g.strokeStyle = '#fff'; g.fillRect(-U * 0.055, 0, U * 0.11, U * 0.026); g.restore(); g.restore();
      // graphite
      if (arm > 1) { g.fillStyle = '#3f4246'; g.strokeStyle = '#a5abb0'; g.lineWidth = 1; g.beginPath(); g.arc(X, Y, 10, 0, TAU); g.fill(); g.stroke(); } else { g.strokeStyle = '#6a6a6a'; g.setLineDash([3, 3]); g.beginPath(); g.arc(X, Y, 10, 0, TAU); g.stroke(); g.setLineDash([]); }
      // names
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('X-ray tube', tx + tw / 2, Y + th / 2 + 18); g.fillText(arm > 1 ? 'Graphite' : 'Graphite out', X, Y + 30 + (arm > 1 ? 0 : 6));
      const lab = (t, r, off) => { const c = Math.cos(at), s = Math.sin(at), px = X + r * U * c, py = Y + r * U * s, ox = -s * off, oy = c * off; g.textAlign = Math.abs(ox) > Math.abs(oy) * 0.5 ? (ox > 0 ? 'left' : 'right') : 'center'; g.fillText(t, px + ox, py + oy + (oy > 0 ? 10 : 0)); };
      if (Math.abs(arm - angle) < 0.5) { lab('Slits', 0.3, U * 0.075 + 4); lab('Crystal', 0.5, U * 0.12 + 5); lab('Chamber', small && !angle ? 0.62 : 0.7, small && !angle ? -U * 0.17 : U * 0.05); }
      if (!small) crystalView(g, w - Math.min(w * 0.2, 190) - 4, h * 0.17, Math.min(w * 0.2, 190), gl);
      g.textAlign = 'left'; g.lineWidth = 1;
    },
  });
  function crystalView(g, x, y, s, gl) {
    g.save(); g.lineWidth = 1; const W = s * 0.92;
    for (let i = 0; i < 4; i++) { const v = y + i * 15; g.strokeStyle = '#4d5d67'; g.beginPath(); g.moveTo(x, v); g.lineTo(x + W, v); g.stroke(); g.fillStyle = '#b8cbd6'; for (let k = 0; k < 9; k++) g.fillRect(x + 4 + (k * (W - 10)) / 8 - 1, v - 1.5, 3, 3); }
    g.lineWidth = 2; const cx = x + W / 2, L = W / 2; for (let i = 0; i < 3; i++) { const v = y + i * 15, dy = L * Math.tan(gl); g.strokeStyle = `rgba(205,225,240,${1 - 0.2 * i})`; g.beginPath(); g.moveTo(cx - L, v - dy); g.lineTo(cx, v); g.stroke(); g.strokeStyle = `rgba(205,225,240,${Math.min(1, 0.15 + now) * (1 - 0.2 * i)})`; g.beginPath(); g.moveTo(cx, v); g.lineTo(cx + L, v - dy); g.stroke(); }
    g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Planes of the crystal', cx, y + 68); g.fillStyle = '#ededed'; g.fillText(`${crystal.toFixed(2)}\u00b0`, cx, y - L * Math.tan(gl) - 9); g.restore();
  }

  // four spectra under one another, one common axis
  let geo = null;
  const spec = ui.canvas({
    ratio: 1.75, minHeight: 440, label: 'Four spectra: direct beam, and scattered at 45, 90 and 135 degrees, against the angle of the crystal',
    caption: 'Chamber reading against the angle of the crystal. Drag the mark in the bright field.',
    draw(g, w, h) {
      const L = 14, R = 14, T = 24, B = 40, ph = (h - T - B) / 4, sx = (v) => L + ((v - G0) / (G1 - G0)) * (w - L - R); geo = { L, R, w, T, ph };
      g.fillStyle = '#a3a3a3'; g.strokeStyle = '#242424'; g.lineWidth = 1; g.textAlign = 'center';
      ANGLES.forEach((a, i) => { if (a === angle) { g.fillStyle = '#1b1b1b'; g.fillRect(L, T + i * ph, w - L - R, ph); } });
      for (let v = 6; v <= 7.51; v += 0.25) { g.beginPath(); g.moveTo(sx(v), T); g.lineTo(sx(v), h - B); g.stroke(); g.fillStyle = '#a3a3a3'; if (w > 560 || Math.abs(v * 2 - Math.round(v * 2)) < 0.01) g.fillText(v.toFixed(2) + '\u00b0', sx(v), h - B + 16); }
      g.fillText('Angle of the crystal', w / 2, h - 7); for (const l of w > 560 ? [0.62, 0.64, 0.66, 0.68, 0.7, 0.72, 0.74, 0.76, 0.78] : [0.64, 0.68, 0.72, 0.76]) g.fillText(l.toFixed(2) + (l === 0.62 || (w <= 560 && l === 0.64) ? ' \u00c5' : ''), sx(P.glancing(l)), 15);
      if (l0()) { const x = sx(P.glancing(l0())); g.strokeStyle = '#a3a3a3'; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(x, T); g.lineTo(x, h - B); g.stroke(); g.setLineDash([]); }
      ANGLES.forEach((a, i) => {
        const y0 = T + (i + 1) * ph, d = data[a], v = d.bins.map((b) => (b[2] ? b[1] / b[2] : NaN)), top = Math.max(1, ...v.filter(Number.isFinite)) * 1.12, sy = (q) => y0 - 3 - (q / top) * (ph - 12);
        g.strokeStyle = '#3a3a3a'; g.beginPath(); g.moveTo(L, y0); g.lineTo(w - R, y0); g.stroke();
        g.fillStyle = a === angle ? '#ededed' : '#a3a3a3'; g.textAlign = 'left'; g.fillText(NAME[a], L + 8, y0 - ph + 18);
        g.fillStyle = ui.COLORS[0]; g.globalAlpha = a === angle ? 1 : 0.75; d.bins.forEach((b, k) => { if (b[2]) g.fillRect(sx(b[0]) - 2, sy(v[k]) - 2, 4, 4); }); g.globalAlpha = 1;
        const mark = a === angle ? d.mark : d.noted; if (mark === null || !d.sweeps) return;
        const f = P.fitLines(d.bins, l0() ?? P.KA, mark, a);
        if (f) { g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.5; g.beginPath(); const from = P.glancing(P.KA) - 0.24; for (let q = from; q <= G1; q += 0.005) (q === from ? g.moveTo : g.lineTo).call(g, sx(q), sy(f.at(q))); g.stroke(); g.lineWidth = 1; }
        const x = sx(P.glancing(mark)); g.strokeStyle = ui.COLORS[1]; g.lineWidth = d.noted === mark ? 2.5 : 1.5; g.beginPath(); g.moveTo(x, y0 - ph + 4); g.lineTo(x, y0); g.stroke(); g.fillStyle = ui.COLORS[1]; g.beginPath(); g.moveTo(x - 6, y0 - ph + 2); g.lineTo(x + 6, y0 - ph + 2); g.lineTo(x, y0 - ph + 11); g.fill(); g.lineWidth = 1;
      });
      if (sweep >= 0 || cur().sweeps === 0) { const i = ANGLES.indexOf(angle); g.fillStyle = 'rgba(255,255,255,.4)'; g.fillRect(sx(crystal), T + i * ph, 1, ph); }
    },
    drag(p) { if (p.type === 'up' || !geo || !cur().sweeps) return; const g = G0 + ((p.x - geo.L) / (geo.w - geo.L - geo.R)) * (G1 - G0); place.set(Math.max(+place.input.min, Math.min(+place.input.max, P.wavelength(g)))); },
  });
  const points = () => (l0() ? ANGLES.slice(1).filter((a) => data[a].noted !== null).map((a) => [a, data[a].noted - l0()]) : []);
  const shifts = ui.plot({ x: '1 \u2212 cosine of the scattering angle', y: 'Shift, \u00c5', xlim: [0, 2], ylim: [-0.005, 0.05], ratio: 3, minHeight: 210, label: 'Shift of the line against one minus the cosine of the scattering angle',
    series: () => { const p = points(), f = p.length ? P.slope(p) : null; return [{ name: 'If the wavelength stayed', color: '#8a8a8a', dash: true, points: [[0, 0], [2, 0]] }, ...(f ? [{ name: 'Line through your shifts', color: '#cfcfcf', points: [[0, 0], [2, 2 * f.value]] }] : []), { name: 'Shifts', color: ui.COLORS[1], dots: true, line: false, points: p.map(([a, s]) => [1 - Math.cos(a * rad), s]) }]; } });

  ui.heading('Arm', 'Angle between the direct beam and the rays that enter the slits. For the direct beam the graphite is taken out.');
  const pick = ui.choice({ options: NAME, value: 0, onChange(k) { angle = +k; sweep = -1; if (ui.calm) arm = angle; load(); } });
  ui.heading('Crystal', 'The crystal passes on only the wavelength that fits its angle. Each time it is set to an angle the chamber collects there, so repeated sweeps make the points steadier.');
  const turn = ui.slider({ label: 'Angle', min: G0, max: G1, step: P.STEP, value: G0, format: (v) => v.toFixed(2) + '\u00b0', onInput: (v) => { sweep = -1; crystal = v; bin = Math.round((v - G0) / P.STEP); collect(bin, 0.5); dirty = plotDirty = true; } });
  const b1 = ui.buttons({ 'Sweep the crystal': () => { sweep = 0; bin = -1; check(); } }, { main: 'Sweep the crystal' });
  const waveOut = ui.readout('Selects', 'Wavelength from the glancing angle and the spacing of the calcite planes, 3.029 \u00c5.'), done = ui.readout('Sweeps at this arm angle');

  ui.heading('Position of the line', 'The curve is an unshifted line plus a shifted one at your mark. Their heights are fitted to the points; the position is yours. The dashed vertical line shows the unshifted place.');
  const place = ui.slider({ label: 'Mark', min: 0.69, max: 0.775, step: 0.0005, value: 0.7, format: (v) => v.toFixed(4) + ' \u00c5', onInput: (v) => { cur().mark = v; plotDirty = true; check(); } });
  const b2 = ui.buttons({ 'Note this line': note, 'Clear this angle': () => { const d = cur(); d.bins.forEach((b) => { b[1] = b[2] = 0; }); d.sweeps = 0; d.mark = d.noted = null; load(); result(); } }, { main: 'Note this line' });
  const book = ui.table(['Arm', 'Line, \u00c5', 'Shift, \u00c5'], { empty: 'No line noted yet' });

  function collect(i, time) { const b = cur().bins[i]; if (!b) return; const m = P.intensity(b[0], angle); b[1] += rnd.poisson(RATE * time * m) / RATE * 100; b[2] += time * 100; }
  function load() { const d = cur(); place.set(d.mark ?? (angle ? 0.77 : 0.695), true); check(); dirty = plotDirty = true; }
  function check() {
    const d = cur(); b1['Sweep the crystal'].disabled = sweep >= 0 || Math.abs(arm - angle) > 0.5; place.enable(d.sweeps > 0);
    b2['Note this line'].disabled = !d.sweeps || d.mark === null || (angle > 0 && !l0()); b2['Clear this angle'].disabled = !d.sweeps; done(String(d.sweeps));
  }
  function note() { cur().noted = cur().mark; result(); plotDirty = true; }
  function result() {
    book.clear(); for (const a of ANGLES) if (data[a].noted !== null) book.add([NAME[a], data[a].noted.toFixed(4), a ? (l0() ? (data[a].noted - l0()).toFixed(4) : '-') : '0']);
    const p = points(); shifts.redraw(); if (p.length) { const f = P.slope(p); ui.answer(f.value, f.err); }
    check(); plotDirty = true;
  }
  load(); waveOut('-');

  ui.loop((dt) => {
    if (Math.abs(arm - angle) > 0.01) { arm += Math.max(-dt * 110, Math.min(dt * 110, angle - arm)); if (Math.abs(arm - angle) < 0.02) arm = angle; dirty = true; check(); }
    else if (sweep >= 0) {
      sweep += dt / 4.5; const to = Math.min(BINS - 1, Math.floor(sweep * BINS)); while (bin < to) collect(++bin, 1);
      crystal = G0 + bin * P.STEP; turn.set(crystal, true); if (sweep >= 1) { sweep = -1; cur().sweeps++; check(); } dirty = plotDirty = true;
    }
    const want = Math.abs(arm - angle) < 0.5 ? P.intensity(crystal, angle) * 0.95 : 0; if (Math.abs(want - now) > 0.004) { now += (want - now) * Math.min(1, dt * 14); dirty = true; }
    if (!ui.calm) { flow += dt; dirty = true; }
    if (dirty) { dirty = false; waveOut(P.wavelength(crystal).toFixed(4) + ' \u00c5'); view.redraw(); }
    if (plotDirty) { plotDirty = false; spec.redraw(); }
  });
}
