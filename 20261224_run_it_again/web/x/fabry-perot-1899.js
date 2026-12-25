import * as P from './fabry-perot-1899.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, FIELD = 3.2 * Math.PI / 180, SIZE = 640, WEDGE = 0.9e-3; // telescope field; picture size; gap difference in mm across the plate for a full turn of a screw
const LAMPS = { sodium: { lines: P.SODIUM, tint: [255, 196, 64], name: 'Sodium flame' }, mercury: { lines: P.MERCURY, tint: wavelengthRGB(546.1), name: 'Mercury lamp' } };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), narrow = matchMedia('(max-width:700px)').matches, start = 8 + 4 * rnd(), bad = [(0.4 + 0.3 * rnd()) * (rnd() < 0.5 ? -1 : 1), (0.4 + 0.3 * rnd()) * (rnd() < 0.5 ? -1 : 1)];
  const pic = ui.el('canvas', { width: SIZE, height: SIZE }), pg = pic.getContext('2d'), im = pg.createImageData(SIZE, SIZE), RAD = SIZE / 2, STEPS = 1200;
  const far = Float32Array.from({ length: SIZE * SIZE }, (_, k) => Math.hypot(k % SIZE - RAD + 0.5, Math.floor(k / SIZE) - RAD + 0.5) / RAD * STEPS), angles = Float64Array.from({ length: STEPS + 2 }, (_, i) => i / STEPS * FIELD);
  let profile = angles, noted = [], hold = null;
  const tilt = () => [(sx.value - bad[0]) * WEDGE, (sy.value - bad[1]) * WEDGE], gap = () => Math.max(0, coarse.value + fine.value * 1e-3);

  function compute() {
    const [a, b] = tilt(), L = LAMPS[lamp.value], e = gap() + (a * ex.value + b * ey.value) / 2; profile = P.rings(L.lines, Math.max(0, e), silver.value, Math.hypot(a, b) * 0.03, angles);
    const d = im.data, c = L.tint, g = 1 / Math.max(...profile) ** 0.8, lut = new Uint8ClampedArray((STEPS + 2) * 3); for (let i = 0; i < STEPS + 2; i++) { const v = Math.max(0, profile[i] * g) ** 0.85; for (const q of [0, 1, 2]) lut[3 * i + q] = c[q] * v + 60 * Math.max(0, v - 0.8); }
    for (let k = 0; k < far.length; k++) { const r = far[k]; if (r > STEPS) { d[4 * k + 3] = 0; continue; } const i = 3 * Math.round(r); d[4 * k] = lut[i]; d[4 * k + 1] = lut[i + 1]; d[4 * k + 2] = lut[i + 2]; d[4 * k + 3] = 255; }
    pg.putImageData(im, 0, 0); where(`${(start + coarse.value + fine.value * 1e-3).toFixed(3)} mm`); view.redraw(); plot.redraw();
  }

  const lay = (w, h) => { const R = narrow ? Math.min(w / 2 - 12, h * 0.285) : Math.min(h / 2 - 22, w * 0.275); return { R, x: narrow ? w / 2 : 14 + R, y: narrow ? 12 + R : h / 2 - 8, ax: narrow ? 10 : 2 * R + 38, ay: narrow ? 2 * R + 44 : 14, aw: narrow ? w - 20 : w - 2 * R - 52, ah: narrow ? h - 2 * R - 54 : h - 28 }; };
  const view = ui.canvas({
    ratio: 1.75, minHeight: narrow ? 640 : 440, label: 'Rings of light in the telescope, and the two silvered plates seen from the side',
    caption: 'The rings in the telescope: drag across them to move the eye over the plates. The plates from the side: gap and tilt are drawn far too large, and a frosted glass spreads the light of the lamp.',
    draw(g, w, h) {
      const G = lay(w, h), L = LAMPS[lamp.value], c = (a) => `rgba(${L.tint},${a})`, [ta, tb] = tilt();
      g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.fillStyle = '#000'; g.beginPath(); g.arc(G.x, G.y, G.R, 0, TAU); g.fill(); g.drawImage(pic, G.x - G.R, G.y - G.R, 2 * G.R, 2 * G.R); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(G.x, G.y, G.R, 0, TAU); g.stroke();
      g.textAlign = 'center'; g.fillStyle = '#cfcfcf'; g.fillText('Rings in the telescope', G.x, G.y + G.R + 19);
      // side view: lamp, plates, telescope
      const { ax, ay, aw, ah } = G, ph = Math.min(ah * 0.5, narrow ? 118 : 230), cy = ay + (narrow ? 22 : 34) + ph / 2, thick = aw * 0.075, room = aw * 0.2, open = 12 + (room - 12) * Math.sqrt(Math.min(1, gap() / 2)), x1 = ax + aw * 0.36, x2 = x1 + open, lean = Math.max(-0.12, Math.min(0.12, tb / WEDGE * 0.075));
      const f = silver.value, T = Math.max(0, 1 - f), mid = cy - ey.value * ph * 0.36;
      // light bouncing between the faces
      g.save(); g.lineCap = 'butt'; const lampX = ax + 18; g.fillStyle = c(0.10); g.beginPath(); const fx = x1 - thick - 16; g.moveTo(lampX, cy); g.lineTo(fx, cy - ph * 0.42); g.lineTo(x1, cy - ph * 0.42); g.lineTo(x1, cy + ph * 0.42); g.lineTo(fx, cy + ph * 0.42); g.fill(); g.fillStyle = 'rgba(214,220,224,.55)'; g.fillRect(fx - 1.5, cy - ph * 0.44, 3, ph * 0.88);
      const slope = 0.09, rise = open * slope + 2.4; let y = mid + rise * 5, s = 1; g.lineWidth = 2;
      g.strokeStyle = c(0.95); g.beginPath(); g.moveTo(lampX, cy); g.lineTo(fx, y + thick * slope * 0.67 + 16 * slope); g.lineTo(x1 - thick, y + thick * slope * 0.67); g.lineTo(x1, y); g.stroke();
      const ex1 = ax + aw - (narrow ? 58 : 74); for (let k = 0; k < 14 && s > 0.02; k++) { const out = s ** 0.6; g.strokeStyle = c(out); g.beginPath(); g.moveTo(x1, y); g.lineTo(x2, y - rise); g.stroke(); g.strokeStyle = c(out * (0.12 + 0.85 * Math.sqrt(T))); g.lineWidth = 1.5; g.beginPath(); g.moveTo(x2, y - rise); g.lineTo(x2 + thick, y - rise - 2); g.lineTo(ex1, y - rise - 2 - (ex1 - x2 - thick) * slope * 0.5); g.stroke(); s *= f; g.strokeStyle = c(s ** 0.6); g.lineWidth = 2; g.beginPath(); g.moveTo(x2, y - rise); g.lineTo(x1, y - 2 * rise); g.stroke(); y -= 2 * rise; s *= f; if (y < cy - ph * 0.46) break; }
      g.restore();
      // plates
      const plate = (x, dir, a) => { g.save(); g.translate(x, cy); g.rotate(a); g.fillStyle = 'rgba(150,185,205,.17)'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.fillRect(dir < 0 ? -thick : 0, -ph / 2, thick, ph); g.strokeRect(dir < 0 ? -thick : 0, -ph / 2, thick, ph); g.fillStyle = `rgba(232,236,240,${0.15 + 0.85 * f})`; const q = 1 + 4 * Math.max(0, (f - P.GLASS) / 0.9); g.fillRect(dir < 0 ? -q / 2 : -q / 2, -ph / 2, q, ph); g.restore(); };
      plate(x1, -1, 0); plate(x2, 1, lean);
      // flame, telescope, carriage with scale
      if (lamp.value === 'sodium') { const q = g.createRadialGradient(lampX, cy + 4, 1, lampX, cy, 26); q.addColorStop(0, c(1)); q.addColorStop(0.5, c(0.55)); q.addColorStop(1, c(0)); g.fillStyle = q; g.beginPath(); g.moveTo(lampX, cy - 34); g.bezierCurveTo(lampX + 19, cy - 4, lampX + 13, cy + 21, lampX, cy + 21); g.bezierCurveTo(lampX - 13, cy + 21, lampX - 19, cy - 4, lampX, cy - 34); g.fill(); g.fillStyle = '#5a5a5a'; g.fillRect(lampX - 4, cy + 20, 8, ph / 2 - 16); } else { g.fillStyle = c(0.8); g.fillRect(lampX - 4, cy - 32, 8, 64); g.strokeStyle = '#a3a3a3'; g.lineWidth = 1; g.strokeRect(lampX - 7.5, cy - 38.5, 15, 77); }
      const ty = mid - 10; g.fillStyle = '#2b2b2b'; g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.fillRect(ex1, ty - 17, 40, 34); g.strokeRect(ex1, ty - 17, 40, 34); g.fillRect(ex1 + 40, ty - 10, narrow ? 14 : 28, 20); g.strokeRect(ex1 + 40, ty - 10, narrow ? 14 : 28, 20);
      const by = cy + ph / 2 + 12; g.fillStyle = '#262626'; g.strokeStyle = '#6a6a6a'; g.fillRect(x2 - 14, by, thick + 40, 14); g.strokeRect(x2 - 14, by, thick + 40, 14); g.fillStyle = '#3a3a3a'; g.fillRect(x1 - thick - 12, by, thick + 14, 14); g.strokeRect(x1 - thick - 12, by, thick + 14, 14);
      const sy0 = by + 24; g.strokeStyle = '#8a8a8a'; g.beginPath(); g.moveTo(x1 - thick - 12, sy0 - 5); g.lineTo(ax + aw - 6, sy0 - 5); for (let x = x1 - thick - 12, q = 0; x < ax + aw - 6; x += 9, q++) { g.moveTo(x, sy0 - 5); g.lineTo(x, sy0 + (q % 5 ? 0 : 5)); } g.stroke(); g.strokeStyle = '#ededed'; g.lineWidth = 2; g.beginPath(); g.moveTo(x2 + thick / 2, by + 14); g.lineTo(x2 + thick / 2, sy0 + 6); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(narrow || g.measureText(L.name).width > x1 - thick - 16 - ax ? 'Lamp' : L.name, ax, by + 10); g.textAlign = 'center'; g.fillText('Silvered plates', (x1 + x2) / 2, cy - ph / 2 - 9); g.textAlign = 'right'; g.fillText('Telescope', ax + aw, ty - 25);
      g.textAlign = 'left'; g.fillStyle = '#ededed'; g.font = '600 15px system-ui, sans-serif'; g.fillText(`Scale: ${(start + coarse.value + fine.value * 1e-3).toFixed(3)} mm`, x1 - thick - 12, sy0 + 27); g.font = '13px system-ui, sans-serif';
      // positions noted so far
      if (!narrow || noted.length) { const x0 = narrow ? ax + 6 : ax + 6, W = aw - 12, y0 = sy0 + (narrow ? 52 : 74), X = (v) => x0 + (v - start) / 2.2 * W; g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0 + W, y0); for (let q = 0; q <= 22; q++) { g.moveTo(x0 + q / 22 * W, y0); g.lineTo(x0 + q / 22 * W, y0 + (q % 5 ? 4 : 8)); } g.stroke(); g.fillStyle = ui.COLORS[0]; for (const v of noted) g.fillRect(X(v) - 3.5, y0 - 12, 7, 11); g.fillStyle = '#ededed'; g.fillRect(X(start + coarse.value) - 1, y0 - 16, 2, 26); g.fillStyle = '#a3a3a3'; if (!narrow) { g.textAlign = 'left'; g.fillText('Coincidences noted along the scale, 0.1 mm to a mark', x0, y0 + 26); } }
    },
    grab: (p) => { const G = lay(p.w, p.h); return Math.hypot(p.x - G.x - ex.value * G.R, p.y - G.y + ey.value * G.R) < 40; },
    drag(p) { const G = lay(p.w, p.h); if (p.type === 'down') hold = Math.hypot(p.x - G.x, p.y - G.y) < G.R; if (hold && p.type !== 'up') { ex.set(Math.max(-1, Math.min(1, (p.x - G.x) / G.R)), true); ey.set(Math.max(-1, Math.min(1, (G.y - p.y) / G.R)), true); compute(); } },
  });
  const plot = ui.plot({ x: 'Angle from the centre of the rings, degrees', y: 'Brightness', xlim: [0, 3.2], ylim: () => [0, 1.05 * Math.max(0.05, P.peak(silver.value))], ratio: 3.6, minHeight: 200, series: () => [{ points: Array.from(profile, (v, i) => [angles[i] * 180 / Math.PI, v]), color: `rgb(${LAMPS[lamp.value].tint})` }] });

  ui.heading('Lamp', 'Sodium sends out two yellow waves of almost the same length, and so two sets of rings. The green light of mercury is treated here as a single wave.');
  const lamp = ui.choice({ options: { sodium: 'Sodium', mercury: 'Mercury, green' }, value: 'sodium', onChange: () => compute() });
  ui.heading('Plates');
  const redo = () => compute(), silver = ui.slider({ label: 'Light reflected', min: P.GLASS, max: 0.94, step: 0.01, value: P.GLASS, format: (v) => `${(100 * v).toFixed(0)} %`, tip: 'At each silvered face. 4 % is bare glass. More silver means more bounces and sharper rings, but it also absorbs light.', onInput: redo });
  const turn = (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(2)} turns`, sx = ui.slider({ label: 'Screw, across', min: -1, max: 1, step: 0.01, value: 0, format: turn, tip: 'Tilts one plate. When the plates are parallel, the rings stay as they are while the eye moves.', onInput: redo }), sy = ui.slider({ label: 'Screw, up', min: -1, max: 1, step: 0.01, value: 0, format: turn, onInput: redo });
  const pos = (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(2)}`, ex = ui.slider({ label: 'Eye, across', min: -1, max: 1, step: 0.02, value: 0, format: pos, tip: 'Place on the plates through which the eye looks, from edge to edge. Dragging across the rings does the same.', onInput: redo }), ey = ui.slider({ label: 'Eye, up', min: -1, max: 1, step: 0.02, value: 0, format: pos, onInput: redo });
  ui.heading('Gap');
  const coarse = ui.slider({ label: 'Carriage', min: 0.02, max: 2.2, step: 0.002, value: 0.12, format: (v) => `${(start + v).toFixed(3)} mm`, tip: 'Position on the scale. The plates touch at an unknown reading, so only differences count.', onInput: redo });
  const fine = ui.slider({ label: 'Water bag', min: -2, max: 2, step: 0.01, value: 0, format: (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(2)} \u00b5m`, tip: 'A bag of water under slight pressure bends the holder by a few thousandths of a millimetre, smoothly enough to watch single rings.', onInput: redo });
  const where = ui.readout('Scale');
  const b = ui.buttons({ 'Rings coincide: note it': () => add(), Undo: () => { noted.pop(); list(); }, Clear: () => { noted = []; list(); } }, { main: 'Rings coincide: note it' });
  const dist = ui.readout('Between coincidences', 'Mean change of the gap from one coincidence to the next, from a straight line through all notes. Skipped ones are recognised by the larger step.'), num = ui.readout('In fringes', 'Twice the change of the gap, divided by the mean wavelength 589.3 nm.'), diff = ui.readout('Difference of the two waves', 'Wavelength squared, divided by twice the change of the gap.');
  ui.heading('Notebook');
  const book = ui.table(['Coincidence', 'Scale, mm', 'Step, mm']);
  function add() { const v = start + coarse.value + fine.value * 1e-3; if (lamp.value !== 'sodium' || noted.some((q) => Math.abs(q - v) < 0.05)) return; noted.push(v); list(); }
  function list() {
    const f = P.fit(noted); book.clear(); const s = [...noted].sort((x, y) => x - y); s.forEach((v, i) => book.add([String((f?.k[i] ?? 0) + 1), v.toFixed(3), i ? (v - s[i - 1]).toFixed(3) : '-'])); b.Undo.disabled = b.Clear.disabled = !noted.length;
    if (!f) { dist('-'); num('-'); diff('-'); } else { const e = (q) => (f.err ? ` \u00b1 ${q}` : ''), n = P.fringes(f.slope), en = f.err && P.fringes(f.err), nm = P.splitting(f.slope) * 1e6; dist(`${f.slope.toFixed(4)}${e(f.err?.toFixed(4))} mm`); num(`${n.toFixed(0)}${e(en?.toFixed(0))}`); diff(`${nm.toFixed(3)}${e((nm * f.err / f.slope).toFixed(3))} nm`); if (noted.length > 2) ui.answer(n, en); }
    view.redraw();
  }
  list(); compute();
}
