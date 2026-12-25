import * as P from './zeeman-1896.physics.js';

const TAU = 2 * Math.PI, FULL = { D2: 1, D1: 0.6 }, LO = -0.2, HI = 1.235; // eyepiece scale, mm; D2 stands at 0
const AT = { D2: 0, D1: P.GAP * P.DISPERSION };
const enc = (v) => { const x = Math.max(0, Math.min(1, v)); return x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055; };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), off = 0.03 * (rnd() - 0.5); // where the lines happen to stand on the scale
  let flick = 1, notes = [];
  const B = () => P.field(amp.value), along = () => side.value === 'along', facing = () => (along() ? (back.value ? -1 : 1) : null);
  const light = (mm) => ['D2', 'D1'].reduce((v, l) => v + FULL[l] * P.profile(l, (mm - off - AT[l]) / P.DISPERSION, B(), facing()), 0) * flick;
  const strip = (g, x0, x1, y0, y1, toMM) => { for (let x = x0; x < x1; x++) { const v = light(toMM(x + 0.5)); g.fillStyle = `rgb(${Math.round(255 * enc(v))},${Math.round(255 * enc(v * 0.6))},${Math.round(255 * enc(v * 0.04))})`; g.fillRect(x, y0, 1.5, y1 - y0); } };

  const plan = ui.canvas({
    ratio: 2.7, minHeight: 290, label: 'Magnet with flame, slit, concave grating and eyepiece, seen from above',
    caption: 'From above, not to scale; angles as calculated for the grating. Slit, grating and eyepiece stand on one circle, whose width is the radius of the grating.',
    draw(g, w, h) {
      const small = w < 560, D = w * (small ? 0.6 : 0.53), G = [w * 0.92, h * (small ? 0.8 : 0.87)], E = [G[0] - D, G[1]], a = P.ANGLE, r = D * Math.cos(a), S = [G[0] - r * Math.cos(a), G[1] - r * Math.sin(a)];
      const u = [Math.cos(a), Math.sin(a)], M = [S[0] - u[0] * w * 0.17, S[1] - u[1] * w * 0.17], on = B();
      const text = (t, x, y, al = 'left', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(t, x, y); };
      // the circle
      g.strokeStyle = '#333'; g.lineWidth = 1; g.setLineDash([3, 5]); g.beginPath(); g.arc((G[0] + E[0]) / 2, G[1], D / 2, 0, TAU); g.stroke(); g.setLineDash([]);
      // light: flame, slit, grating, eyepiece. The grating surface is an arc about the eyepiece.
      const half = 0.075, edge = (s) => [E[0] + D * Math.cos(s * half), E[1] - D * Math.sin(s * half)], e1 = edge(1), e2 = edge(-1), tone = 'rgba(255,196,60,';
      g.fillStyle = tone + '.16)'; g.beginPath(); g.moveTo(...S); g.lineTo(...e1); g.arc(E[0], E[1], D, -half, half); g.closePath(); g.fill();
      g.beginPath(); g.moveTo(...E); g.lineTo(...e1); g.arc(E[0], E[1], D, -half, half); g.closePath(); g.fill();
      g.strokeStyle = tone + '.75)'; g.lineWidth = 1.2; for (const p of [e1, e2]) { g.beginPath(); g.moveTo(...S); g.lineTo(...p); g.lineTo(...E); g.stroke(); }
      g.strokeStyle = tone + '.9)'; g.lineWidth = 2; g.beginPath(); g.moveTo(...M); g.lineTo(...S); g.stroke();
      g.strokeStyle = '#cfcfcf'; g.lineWidth = 5; g.beginPath(); g.arc(E[0], E[1], D + 3, -half * 1.15, half * 1.15); g.stroke();
      // magnet in its own frame: poles along the local x axis
      const k = w * (small ? 0.00115 : 0.00085);
      g.save(); g.translate(...M); g.rotate(a + (along() ? 0 : Math.PI / 2));
      for (const s of [1, -1]) {
        g.save(); g.scale(s, 1);
        g.fillStyle = '#4d5156'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1;
        g.beginPath(); g.moveTo(9 * k, -7 * k); g.lineTo(30 * k, -19 * k); g.lineTo(100 * k, -19 * k); g.lineTo(100 * k, 19 * k); g.lineTo(30 * k, 19 * k); g.lineTo(9 * k, 7 * k); g.closePath(); g.fill(); g.stroke();
        const c = on ? 0.35 + 0.65 * on : 0.35; g.fillStyle = `rgb(${190 * c},${112 * c},${62 * c})`; g.fillRect(38 * k, -34 * k, 54 * k, 68 * k);
        g.strokeStyle = 'rgba(0,0,0,.55)'; g.lineWidth = Math.max(1, 1.4 * k); for (let x = 43; x < 92; x += 6) { g.beginPath(); g.moveTo(x * k, -34 * k); g.lineTo(x * k, 34 * k); g.stroke(); }
        if (along()) { g.fillStyle = '#0a0a0a'; g.fillRect(9 * k, -3.5 * k, 91 * k, 7 * k); if (s > 0) { g.fillStyle = tone + '.9)'; g.fillRect(0, -1, 100 * k, 2); } }
        g.restore();
      }
      if (on) { const d = back.value ? -1 : 1, y = 48 * k, L = 44 * k; g.strokeStyle = g.fillStyle = '#9cc4f0'; g.lineWidth = 2; g.beginPath(); g.moveTo(-L * d, y); g.lineTo(L * d, y); g.stroke(); g.beginPath(); g.moveTo(L * d + 9 * d, y); g.lineTo(L * d, y - 5); g.lineTo(L * d, y + 5); g.fill(); }
      g.restore();
      const fl = 6.5 * Math.max(k, 0.55) * (1 + 0.6 * (flick - 1)); g.fillStyle = '#ffb52e'; g.beginPath(); g.arc(...M, fl, 0, TAU); g.fill(); g.fillStyle = '#ffe9a8'; g.beginPath(); g.arc(...M, fl * 0.5, 0, TAU); g.fill();
      // slit: two jaws across the beam
      g.save(); g.translate(...S); g.rotate(a); g.fillStyle = '#cfcfcf'; g.fillRect(-1.5, -15, 3, 13); g.fillRect(-1.5, 2, 3, 13); g.restore();
      // eyepiece, and in front of it the analyser
      g.fillStyle = '#3a3a3a'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.fillRect(E[0] - 34, E[1] - 8, 34, 16); g.strokeRect(E[0] - 34, E[1] - 8, 34, 16); g.fillRect(E[0] - 42, E[1] - 11, 8, 22); g.strokeRect(E[0] - 42, E[1] - 11, 8, 22);
      if (along()) {
        const x = E[0] + 16; g.fillStyle = 'rgba(140,190,235,.35)'; g.strokeStyle = '#a9c9e6'; g.beginPath(); g.moveTo(x, E[1] - 11); g.lineTo(x + 26, E[1] - 11); g.lineTo(x + 32, E[1] + 11); g.lineTo(x + 6, E[1] + 11); g.closePath(); g.fill(); g.stroke(); g.beginPath(); g.moveTo(x, E[1] - 11); g.lineTo(x + 32, E[1] + 11); g.stroke();
        g.fillStyle = 'rgba(140,190,235,.6)'; g.fillRect(x + 42, E[1] - 13, 4, 26); text(small ? 'Nicol, plate' : 'Nicol prism, quarter-wave plate', x, E[1] + 30);
      }
      text('Eyepiece', E[0] - 40, E[1] - 18, small ? 'left' : 'right'); text('Slit', S[0] + 9, S[1] - 14); text('Grating', G[0] + 12, e1[1] - 12, small ? 'right' : 'center');
      text(along() ? 'Magnet, poles pierced' : 'Magnet', small ? 8 : M[0] + 125 * k, small ? h - 10 : along() ? M[1] - 30 * k : 24); text('10 feet', (E[0] + G[0]) / 2, G[1] + D * 0.04 + 18, 'center');
    },
  });

  let grab = 0;
  const set = (v) => wire.set(Math.max(LO, Math.min(HI, v)));
  const ZOOM = 0.34, eye = ui.canvas({
    ratio: 4, minHeight: 250, label: 'Two yellow lines in the eyepiece with a cross wire, and the part round the wire enlarged',
    caption: 'In the eyepiece. Above: both lines. Below: the part round the wire, enlarged. Drag either picture.',
    draw(g, w, h) {
      const y1 = h * 0.36, y2 = h * 0.45, X = (mm) => ((mm - LO) / (HI - LO)) * w, Z = (mm) => w / 2 + ((mm - wire.value) / ZOOM) * w;
      strip(g, 0, w, 0, y1, (x) => LO + (x / w) * (HI - LO)); strip(g, 0, w, y2, h - 24, (x) => wire.value + (x / w - 0.5) * ZOOM);
      g.strokeStyle = '#9cc4f0'; g.lineWidth = 1; for (const [x, a, b] of [[X(wire.value), 0, y1], [w / 2, y2, h - 24]]) { g.beginPath(); g.moveTo(Math.round(x) + 0.5, a); g.lineTo(Math.round(x) + 0.5, b); g.stroke(); }
      g.strokeStyle = '#4a4a4a'; g.beginPath(); g.moveTo(X(wire.value - ZOOM / 2), y1); g.lineTo(0, y2); g.moveTo(X(wire.value + ZOOM / 2), y1); g.lineTo(w, y2); g.stroke();
      g.strokeStyle = '#8a8a8a'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      for (let i = Math.ceil((wire.value - ZOOM / 2) * 100); i <= (wire.value + ZOOM / 2) * 100; i++) { const x = Z(i / 100); g.beginPath(); g.moveTo(x, h - 24); g.lineTo(x, h - (i % 5 ? 20 : 16)); g.stroke(); if (i % 10 === 0 && x > 24 && x < w - 24) g.fillText(`${(i / 100).toFixed(1)} mm`, x, h - 3); }
    },
    drag(p) { if (p.type === 'up') return; const top = p.y < p.h * 0.4; if (p.type === 'down') { grab = top ? null : [p.x, wire.value]; } set(grab ? grab[1] - ((p.x - grab[0]) / p.w) * ZOOM : LO + (p.x / p.w) * (HI - LO)); },
  });

  const moved = () => { plan.redraw(); eye.redraw(); says(); };
  ui.heading('Magnet');
  const amp = ui.slider({ label: 'Current', min: 0, max: 36, step: 1, value: 0, format: (v) => `${v.toFixed(0)} A`, tip: 'He used 27 A, at most 36 A.', onInput: () => moved() });
  const back = ui.toggle({ label: 'Reverse the current', onChange: () => moved() });
  const gauss = ui.readout('Field', 'About 10 000 gauss at 27 A, as he gave it. The values at other currents are assumed. 10 000 gauss are 1 tesla.');
  ui.heading('View');
  const side = ui.choice({ options: { across: 'Across the field', along: 'Along it, with analyser' }, value: 'across', onChange: () => moved() });
  const sense = ui.readout('Analyser', 'Quarter-wave plate and Nicol prism together are set to pass only light that leaves the flame turning anticlockwise, seen from the slit. In a field that points at you, a negative charge circles anticlockwise more easily, a positive one clockwise. Easier means faster, and faster means shorter waves, to the left here.');
  ui.heading('Cross wire');
  const wire = ui.slider({ label: 'Position', min: LO, max: HI, step: 0.001, value: 0.5, format: (v) => `${v.toFixed(3)} mm`, onInput: () => eye.redraw() });
  ui.buttons({ '\u2212 0.002': () => set(wire.value - 0.002), '+ 0.002': () => set(wire.value + 0.002) });
  const b = ui.buttons({
    'Note this edge': () => {
      const mm = wire.value, line = mm < (AT.D2 + AT.D1) / 2 ? 'D2' : 'D1', s = mm < AT[line] + off ? 'left' : 'right';
      notes.push({ line, side: s, amp: amp.value, mm }); book.add([line === 'D2' ? 'left line' : 'right line', s, `${amp.value.toFixed(0)} A`, mm.toFixed(3)]); done();
    },
    Clear: () => { notes = []; book.clear(); done(); },
  }, { main: 'Note this edge' });
  const book = ui.table(['Line', 'Edge', 'Current', 'mm']);
  const gap = ui.readout('Between the lines', 'From the middle of one line to the middle of the other, without field. Needs both edges of both lines.'), wide = ui.readout('Each edge moved', 'Mean of the lines for which you have both edges, with and without field.'), part = ui.readout('Shift as a part of the gap');
  const ratio = ui.readout('Charge over mass', 'The lines are 5.97 angstrom apart. That turns the shift into a wavelength. Lorentz: charge over mass = 4 pi x change of frequency / field. In units of 10⁷ electromagnetic units per gram.');
  function done() {
    const r = P.result(notes); gap(Number.isFinite(r.gap) ? `${r.gap.toFixed(3)} mm` : '-'); wide(Number.isFinite(r.shift) ? `${r.shift.toFixed(3)} mm` : '-');
    const ok = Number.isFinite(r.value); part(ok && r.shift > 0 ? `1 in ${(r.gap / r.shift).toFixed(0)}` : '-'); ratio(ok ? r.value.toFixed(2) : '-'); b.Clear.disabled = !notes.length; if (ok) ui.answer(r.value, r.err);
  }
  function says() {
    gauss(`${B() ? ui.num(Math.round(B() * 1000) * 10, 4) : 0} gauss${B() && along() ? (back.value ? ', away from you' : ', towards you') : ''}`);
    sense(along() ? 'passes anticlockwise light' : 'not in use'); b['Note this edge'].disabled = along();
  }
  says(); done();
  let last = 0;
  ui.loop((dt, t) => { flick += ((1 - flick) / 0.4 + 0.07 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3))) * dt; if (!ui.calm && t - last > 0.05) { last = t; eye.redraw(); plan.redraw(); } });
}
