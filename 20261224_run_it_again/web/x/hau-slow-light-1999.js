import * as P from './hau-slow-light-1999.physics.js';

const T0 = -5, T1 = 22, GX = 220, GY = 84, VIEW = 640; // grid of the picture; width of the view in um
const [CR, CG, CB] = [255, 168, 40]; // sodium yellow, 589 nm

export default function (ui) {
  let held = null; // the mark in hand
  let seed = Date.now() % 1e6, cloud = null, signal = [], pic = [], clock = null, notes = [], noted = true, gain = 1;
  const small = document.createElement('canvas'); small.width = GX; small.height = GY; const sg = small.getContext('2d'), im = sg.createImageData(GX, GY);
  const speck = (() => { const r = ui.random(8); return Array.from({ length: 1500 }, () => [r.normal(), r.normal(), r()]); })();

  const main = ui.canvas({
    ratio: 2.6, minHeight: 270, label: 'Cloud of cold sodium atoms with the probe pulse from the left and the coupling beam from above', caption: 'Slowed down about 400 000 times. Outside the cloud the pulse is hundreds of metres long, so the whole beam brightens and fades at once. Inside, it is short.',
    draw(g, w, h) {
      const sw = w * 0.8, k = sw / VIEW, cy = h * 0.52, cx = sw / 2, now = cloud ?? { L: P.cloudLength(temp.value), delay: 0, out: { height: 0, s: P.S0 }, I: +coupling.value }, I = clock === null ? +coupling.value : now.I, L = clock === null ? P.cloudLength(temp.value) : now.L, sz = L / 2.3548, sr = sz * 21 / 69, vh = h / k;
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      if (I) { const q = g.createLinearGradient(0, 0, 0, h), a = I > 20 ? 0.3 : 0.13; q.addColorStop(0, `rgba(${CR},${CG},${CB},${a})`); q.addColorStop(1, `rgba(${CR},${CG},${CB},${a * 0.7})`); g.fillStyle = q; g.fillRect(0, 0, sw, h); }
      if (clock !== null) { // light in the plane of the beam: each point shows the pulse as it was when it passed the front
        const d = im.data, loss = I ? 2 / P.DEPHASE : 0;
        const col = Array.from({ length: GX }, (_, i) => P.gathered(((i + 0.5) / GX - 0.5) * VIEW, L));
        for (let y = 0; y < GY; y++) { const r = ((y + 0.5) / GY - 0.52) * vh, f = Math.exp(-r * r / (2 * sr * sr)); for (let x = 0; x < GX; x++) { const c = col[x] * f, o = 4 * (y * GX + x); let v; if (I) { const t = now.delay * c, s2 = P.S0 ** 2 + 2 * P.A * t / P.rabi(I) ** 2; v = P.S0 ** 2 / s2 * Math.exp(-loss * t - (clock - t) ** 2 / (2 * s2)); } else v = Math.exp(-P.OPAQUE * c - clock * clock / (2 * P.S0 ** 2)); d[o] = 255; d[o + 1] = 214; d[o + 2] = 110; d[o + 3] = 235 * Math.sqrt(v) * v ** 0.15; } }
        sg.putImageData(im, 0, 0); g.imageSmoothingEnabled = true; g.drawImage(small, 0, 0, sw, h);
      }
      for (const [a, b, c] of speck) { const x = cx + a * sz * k, y = cy + b * sr * k; if (x < 0 || x > sw) continue; g.fillStyle = `rgba(170,205,235,${0.25 + 0.5 * c})`; g.fillRect(x, y, 1.6, 1.6); }
      // pinhole and photomultiplier
      g.fillStyle = '#0d0d0d'; g.fillRect(sw, 0, w - sw, h); g.strokeStyle = '#2e2e2e'; g.lineWidth = 1; g.beginPath(); g.moveTo(sw, 0); g.lineTo(sw, h); g.stroke();
      const gap = Math.max(5, 15 * k / 2), px = sw + (w - sw) * 0.2, dx = sw + (w - sw) * 0.45, lit = clock === null ? 0 : P.pulse(clock, now.out, now.delay);
      if (lit > 0.002) { g.fillStyle = `rgba(255,214,110,${Math.min(1, 0.15 + Math.sqrt(lit))})`; g.fillRect(sw, cy - gap / 2, dx - sw, gap); }
      g.fillStyle = '#9a9a9a'; g.fillRect(px, cy - h * 0.2, 4, h * 0.2 - gap / 2); g.fillRect(px, cy + gap / 2, 4, h * 0.2 - gap / 2);
      g.fillStyle = '#1b2024'; g.strokeStyle = '#8a8a8a'; g.fillRect(dx, cy - h * 0.1, (w - sw) * 0.45, h * 0.2); g.strokeRect(dx, cy - h * 0.1, (w - sw) * 0.45, h * 0.2); g.fillStyle = '#c9b27a'; g.fillRect(dx, cy - h * 0.08, 4, h * 0.16);
      g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; const m = (sw + w) / 2; g.fillText('Pinhole', m, cy - h * 0.2 - 10); if (w > 620) g.fillText('Photomultiplier', m, cy + h * 0.2 + 22); else g.fillText('Detector', m, cy + h * 0.2 + 22);
      const tag = (t, x, y, a = 'left') => { g.textAlign = a; g.lineWidth = 3; g.strokeStyle = 'rgba(5,5,5,.75)'; g.strokeText(t, x, y); g.fillStyle = '#ededed'; g.fillText(t, x, y); };
      const arrow = (x, y, dx, dy) => { g.strokeStyle = '#ededed'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, y); g.lineTo(x + dx, y + dy); g.lineTo(x + dx * 0.7 - dy * 0.2, y + dy * 0.7 - dx * 0.2); g.moveTo(x + dx, y + dy); g.lineTo(x + dx * 0.7 + dy * 0.2, y + dy * 0.7 + dx * 0.2); g.stroke(); };
      tag('Probe pulse', 10, cy - 12); arrow(12, cy, 34, 0); tag(I ? 'Coupling beam' : 'Coupling beam off', cx + 14, 22); if (I) arrow(cx, 10, 0, 28);
      g.fillStyle = '#ededed'; g.fillRect(12, h - 16, 100 * k, 2); tag('0.1 mm', 12, h - 22); tag(clock === null ? '' : `${clock.toFixed(1)} \u00b5s`, sw - 10, h - 14, 'right');
    },
  });

  const scope = ui.plot({ x: 'Time after the peak of the pulse without atoms, \u00b5s', y: 'Light at the detector', ratio: 3.4, minHeight: 220, xlim: [T0, 18], ylim: [-0.15, 1.15], label: 'Oscilloscope trace: pulse without and with atoms',
    series: () => { const upto = clock ?? 99, r = signal.filter((p) => p[0] <= upto).map(([t, v]) => [t, v * gain]); return [{ name: 'Without atoms', color: '#8a8a8a', points: Array.from({ length: 231 }, (_, i) => [T0 + i * 0.1, P.pulse(T0 + i * 0.1, { height: 1, s: P.S0 })]) }, { name: `Through the cloud${gain > 1 ? `, enlarged ${gain} times` : ''}`, color: ui.COLORS[3], points: r }, ...(cloud && clock === null && cloud.I ? [{ name: 'Your mark', color: '#ededed', dash: true, points: [[peak.value, -0.15], [peak.value, 1.15]] }] : [])]; },
    click: (t) => peak.set(Math.max(0, Math.min(16, t))) });
  scope.figure.append(ui.el('figcaption', { textContent: 'Drag the mark onto the middle of the delayed pulse.' }));

  const HALF = 300, camera = ui.canvas({
    ratio: 4.6, minHeight: 200, label: 'Camera picture of the cloud with its brightness profile', caption: 'The cloud on the camera, and its profile along the beam, in micrometres. Drag both marks to where the profile crosses the line at half height.',
    draw(g, w, h) {
      const X = (z) => (z / HALF + 1) / 2 * w, H = h - 24, top = H * 0.36; if (!pic.length) { g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText('No cloud yet', w / 2, H / 2); }
      else {
        const r = ui.random(cloud.seed), sz = cloud.L / 2.3548, sr = sz * 21 / 69, k = w / (2 * HALF); for (let x = 0; x < w; x += 3) for (let y = 0; y < top; y += 3) { const a = Math.exp(-((x / k - HALF) ** 2) / (2 * sz * sz) - ((y - top / 2) / k) ** 2 / (2 * sr * sr)), v = Math.max(0, 205 - 175 * a + 22 * (r() - 0.5)); g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(x, y, 3, 3); }
        const Y = (v) => H - 6 - v * (H - top - 16); g.strokeStyle = '#5a5a5a'; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(0, Y(0.5)); g.lineTo(w, Y(0.5)); g.stroke(); g.setLineDash([]);
        g.strokeStyle = ui.COLORS[0]; g.lineWidth = 1.6; g.beginPath(); pic.forEach(([z, v]) => g.lineTo(X(z), Y(v))); g.stroke(); g.strokeStyle = '#e76624'; for (const z of [left.value, right.value]) { g.beginPath(); g.moveTo(X(z), 0); g.lineTo(X(z), H); g.stroke(); }
      }
      g.strokeStyle = '#6a6a6a'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; for (let z = -HALF; z <= HALF; z += 50) { g.beginPath(); g.moveTo(X(z), H); g.lineTo(X(z), H + (z % 100 ? 4 : 7)); g.stroke(); if (z % 100 === 0) { g.textAlign = z === -HALF ? 'left' : z === HALF ? 'right' : 'center'; g.fillText(z, X(z) - 6 * Math.sign(z) * (Math.abs(z) === HALF), h - 5); } }
    },
    drag(p) { const z = Math.max(-HALF, Math.min(HALF, (p.x / p.w * 2 - 1) * HALF)); if (p.type === 'down') held = z < (left.value + right.value) / 2 ? left : right; if (p.type !== 'up') held.set(held === left ? Math.min(0, z) : Math.max(0, z)); },
  });

  const graph = ui.plot({ x: 'Temperature, nK', y: 'Speed, m/s', ratio: 3, minHeight: 220, xlog: true, ylog: true, xlim: [40, 1250], ylim: [8, 900], series: () => [12, 52].map((I, i) => ({ name: `${I} mW/cm\u00b2`, points: notes.filter((n) => n[2] === I).map((n) => [n[0], n[1]]), dots: true, line: false, color: ui.COLORS[i] })) });

  ui.heading('Cloud and beams');
  const temp = ui.slider({ label: 'Temperature', min: 50, max: 1000, step: 5, value: 800, format: (v) => `${v.toFixed(0)} nK`, tip: 'In billionths of a degree above absolute zero (nanokelvin). Below 435 nK a growing part of the atoms forms a condensate, all in the same state, and the cloud becomes denser.', onInput: () => main.redraw() });
  const coupling = ui.choice({ options: [['0', 'Coupling off'], ['12', '12 mW/cm\u00b2'], ['52', '52 mW/cm\u00b2']], value: '0', onChange: () => main.redraw() });
  const go = ui.buttons({ 'Send a pulse through a new cloud': () => fire() }, { main: 'Send a pulse through a new cloud' });
  const seenOut = ui.readout('Pulse');
  ui.heading('Reading');
  const us = (v) => `${v.toFixed(2)} \u00b5s`, um = (v) => `${v.toFixed(0)} \u00b5m`;
  const peak = ui.slider({ label: 'Delay', min: 0, max: 16, step: 0.05, value: 14, format: us, onInput: () => read() });
  const left = ui.slider({ label: 'Left end', min: -HALF, max: 0, step: 1, value: -280, format: um, onInput: () => read() }), right = ui.slider({ label: 'Right end', min: 0, max: HALF, step: 1, value: 280, format: um, onInput: () => read() });
  const vOut = ui.readout('Length divided by delay');
  const act = ui.buttons({ 'Note the speed': () => { const v = value(); notes.push([cloud.T, v, cloud.I]); book.add([cloud.T.toFixed(0), String(cloud.I), (right.value - left.value).toFixed(0), peak.value.toFixed(2), ui.num(v, 3)]); noted = true; read(); done(); }, Clear: () => { notes = []; book.clear(); done(); } }, { main: 'Note the speed' });
  const book = ui.table(['nK', 'mW/cm\u00b2', '\u00b5m', '\u00b5s', 'm/s']), slow = ui.readout('Slowest so far', 'The mean of your readings at the setting with the lowest mean.');

  const value = () => (right.value - left.value) / peak.value, usable = () => cloud && cloud.I && clock === null;
  function fire() {
    const r = ui.random(seed += 17); cloud = { ...P.cloud(temp.value, +coupling.value, r), seed }; signal = P.trace(cloud, r); gain = cloud.I ? Math.max(1, Math.round(0.8 / cloud.out.height)) : 1;
    const off = 12 * (r() - 0.5); pic = Array.from({ length: 201 }, (_, i) => { const z = (i / 100 - 1) * HALF; return [z, Math.exp(-((z - off) ** 2) / (2 * (cloud.L / 2.3548) ** 2)) + 0.018 * r.normal()]; });
    peak.set(14, true); left.set(-280, true); right.set(280, true); noted = false; clock = T0; go['Send a pulse through a new cloud'].disabled = true; temp.enable(false); if (ui.calm) land(); read();
  }
  function land() { clock = null; go['Send a pulse through a new cloud'].disabled = false; temp.enable(true); main.redraw(); }
  function read() { seenOut(!cloud ? '-' : clock !== null ? 'on its way' : cloud.I ? 'arrived' : 'nothing arrived'); vOut(usable() && peak.value > 0.2 ? `${ui.num(value(), 3)} m/s` : '-'); act['Note the speed'].disabled = noted || !usable() || peak.value <= 0.2; scope.redraw(); camera.redraw(); }
  function done() {
    const by = {}; for (const [T, v, I] of notes) (by[`${T}|${I}`] ??= []).push(v); act.Clear.disabled = !notes.length;
    const all = Object.values(by).map((v) => { const m = v.reduce((a, b) => a + b) / v.length; return { m, n: v.length, e: v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length) : null }; }).sort((a, b) => a.m - b.m)[0];
    slow(all ? `${ui.num(all.m, 3)} m/s` : '-'); if (all && notes.length > 1) ui.answer(all.m, all.e); graph.redraw();
  }
  let last = 0;
  ui.loop((_, now) => { const dt = Math.min(0.3, now - last); last = now; if (clock === null) return; clock += dt * 2.6 * (clock > (cloud.I ? cloud.delay + 6 : 6) ? 4 : 1); if (clock >= 18) land(); else main.redraw(); clock === null ? read() : scope.redraw(); });
  read(); done();
}
