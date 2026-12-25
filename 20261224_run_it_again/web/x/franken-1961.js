import * as P from './franken-1961.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, LEFT = -13.5, RIGHT = 8.5, LAMP = [253.7, 313.2, 365.0, 404.7, 435.8, 546.1, 579.1];

export default function (ui) {
  let plate = null, count = 0, notes = [], doses = [], flash = 0, printed = false; const seed = Date.now() % 1e6;

  const bench = ui.canvas({
    ratio: 2.7, minHeight: 230, label: 'Ruby laser, lens, crystal, prism and photographic plate',
    caption: 'The bench from above, not to scale. Ultraviolet light is invisible; it is drawn pale violet.',
    draw(g, w, h) {
      const y = h * 0.42, u = w / 100, on = flash > 0, glow = Math.min(1, flash * 2.5), px = 69 * u, s = Math.min(h * 0.17, 9 * u);
      const box = (x0, x1, half, fill) => { g.fillStyle = fill; g.fillRect(x0 * u, y - half, (x1 - x0) * u, 2 * half); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.strokeRect(x0 * u, y - half, (x1 - x0) * u, 2 * half); };
      const beam = (p, col, a) => { g.globalAlpha = a; g.fillStyle = col; g.beginPath(); p.forEach(([x, yy], i) => (i ? g.lineTo(x, yy) : g.moveTo(x, yy))); g.fill(); g.globalAlpha = 1; };
      // light: parallel to the lens, focus in the sample, collected by the second lens, through the prism, onto the plate
      const hot = 'rgb(255,40,30)', bw = h * 0.045, inP = px - s * 0.52, outP = px + s * 0.52, end = 95 * u;
      const uv = on && plate?.sample === 'quartz' ? Math.min(0.85, 0.2 + 0.65 * plate.dose) : 0;
      const yr = y + h * 0.20, yu = y + h * 0.33, yp = y - s * 0.02, yq = y + s * 0.12;
      if (on) {
        beam([[17 * u, y - bw], [27 * u, y - bw], [40 * u, y], [27 * u, y + bw], [17 * u, y + bw]], hot, 0.85 * glow);
        beam([[40 * u, y], [53 * u, y - bw], [inP, y - bw * 0.9], [inP, y + bw * 0.9], [53 * u, y + bw]], hot, 0.6 * glow);
        beam([[inP, y - bw * 0.9], [outP, yp - bw * 0.7], [outP, yp + bw * 1.1], [inP, y + bw * 0.9]], hot, 0.5 * glow);
        beam([[outP, yp - bw * 0.7], [end, yr - 2], [end, yr + 2], [outP, yp + bw * 1.1]], hot, 0.6 * glow);
        if (uv) {
          beam([[40 * u, y], [53 * u, y - bw * 0.55], [inP, y - bw * 0.5], [inP, y + bw * 0.5], [53 * u, y + bw * 0.55]], '#c9b0ff', uv * glow);
          beam([[inP, y - bw * 0.5], [outP, yq - bw * 0.5], [outP, yq + bw * 0.7], [inP, y + bw * 0.5]], '#c9b0ff', uv * glow);
          beam([[outP, yq - bw * 0.5], [end, yu - 2], [end, yu + 2], [outP, yq + bw * 0.7]], '#c9b0ff', uv * glow);
        }
      }
      box(3, 17, h * 0.15, '#17181a'); g.fillStyle = on ? '#ff5a4a' : '#7a2430'; g.fillRect(5 * u, y - h * 0.035, 10 * u, h * 0.07);
      g.strokeStyle = on ? '#ffffff' : '#8f979c'; g.lineWidth = 2; g.beginPath(); for (let k = 0; k <= 120; k++) { const x = (5 + k / 12) * u, yy = y + Math.sin(k / 120 * TAU * 6) * h * 0.085; k ? g.lineTo(x, yy) : g.moveTo(x, yy); } g.stroke();
      const lens = (x) => { g.fillStyle = 'rgba(170,205,225,.35)'; g.strokeStyle = '#9fb4c0'; g.lineWidth = 1; g.beginPath(); g.moveTo(x * u, y - h * 0.11); g.quadraticCurveTo((x + 1.8) * u, y, x * u, y + h * 0.11); g.quadraticCurveTo((x - 1.8) * u, y, x * u, y - h * 0.11); g.fill(); g.stroke(); };
      lens(27); lens(53);
      if (sample.value !== 'none') { g.fillStyle = sample.value === 'quartz' ? 'rgba(215,230,240,.25)' : 'rgba(150,190,165,.22)'; g.strokeStyle = '#cfcfcf'; g.beginPath(); const a = 40 * u, d = h * 0.075, l = 3.6 * u; g.rect(a - l, y - d, 2 * l, 2 * d); g.fill(); g.stroke(); }
      g.fillStyle = 'rgba(170,205,225,.18)'; g.strokeStyle = '#9fb4c0'; g.beginPath(); g.moveTo(px, y - s); g.lineTo(px + s * 1.05, y + s * 0.8); g.lineTo(px - s * 1.05, y + s * 0.8); g.closePath(); g.fill(); g.stroke();
      g.fillStyle = '#d9d3c0'; g.fillRect(end, y + h * 0.08, 4, h * 0.36);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const t = (s2, x, yy) => g.fillText(s2, x, yy);
      t('Ruby and flash lamp', Math.max(66, 10 * u), y - h * 0.2); t({ quartz: 'Quartz', glass: 'Glass', none: 'Nothing' }[sample.value], 40 * u, y - h * 0.13); t('Prism', px, y - s - 8); g.textAlign = 'right'; t('Plate', w - 6, y + h * 0.04);
    },
  });

  const X = (mm, w) => 12 + (mm - LEFT) / (RIGHT - LEFT) * (w - 24);
  const film = ui.canvas({
    ratio: 3.2, minHeight: 230, label: 'Developed photographic plate with a wavelength scale', caption: 'The developed plate, dark where light fell. Below it, lines of a mercury lamp and the scale in nanometres. Drag the orange line.',
    draw(g, w, h) {
      const H = h - 62; g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h);
      g.fillStyle = plate ? '#cbc5b6' : '#1a1a1a'; g.fillRect(12, 6, w - 24, H);
      if (!plate) { g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText('Fire the laser to expose a plate', w / 2, 6 + H / 2); } else {
        g.save(); g.beginPath(); g.rect(12, 6, w - 24, H); g.clip();
        const r = ui.random(plate.seed); for (let k = 0; k < w * H / 14; k++) { const v = r(); g.fillStyle = v < 0.5 ? 'rgba(60,50,40,.16)' : 'rgba(255,250,235,.14)'; g.fillRect(12 + r() * (w - 24), 6 + r() * H, 1.5, 1.5); }
        const mm = (w - 24) / (RIGHT - LEFT), cy = 6 + H * 0.5, spot = (x, rx, ry, a) => { const q = g.createRadialGradient(0, 0, 0, 0, 0, 1); q.addColorStop(0, `rgba(24,20,17,${a})`); q.addColorStop(0.62, `rgba(24,20,17,${a * 0.92})`); q.addColorStop(1, 'rgba(24,20,17,0)'); g.save(); g.translate(x, cy); g.scale(rx, ry); g.fillStyle = q; g.beginPath(); g.arc(0, 0, 1, 0, TAU); g.fill(); g.restore(); };
        const e = plate.joules / P.FULL; spot(X(P.place(P.RED) + plate.slip, w), mm * (0.75 + 1.25 * e), H * (0.24 + 0.2 * e), 1);
        const b = P.black(plate.dose); if (b > 0 && !printed) spot(X(P.place(P.RED / 2) + plate.slip, w), Math.max(2.4, mm * 0.14), Math.max(4, H * 0.055), b);
        for (const [x, y, s] of plate.dust) { g.fillStyle = 'rgba(30,25,20,.7)'; g.beginPath(); g.ellipse(X(x, w), 6 + y * H, s, s * 0.7, x * 9, 0, TAU); g.fill(); }
        g.restore();
        if (printed) { const x = X(P.place(P.RED / 2), w); g.strokeStyle = '#111'; g.fillStyle = '#111'; g.lineWidth = 2; g.beginPath(); g.moveTo(x, cy - H * 0.36); g.lineTo(x, cy - H * 0.12); g.stroke(); g.beginPath(); g.moveTo(x, cy - H * 0.07); g.lineTo(x - 5, cy - H * 0.16); g.lineTo(x + 5, cy - H * 0.16); g.fill(); }
      }
      LAMP.forEach((nm) => { g.fillStyle = nm < 400 ? '#8f86b8' : `rgb(${wavelengthRGB(nm)})`; g.fillRect(X(P.place(nm), w) - 0.75, H + 10, 1.5, 12); });
      g.strokeStyle = '#8a8a8a'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; g.textAlign = 'center'; let last = -99;
      for (let nm = 250; nm <= 750; nm += 10) { const x = X(P.place(nm), w); if (x < 12 || x > w - 12) continue; g.beginPath(); g.moveTo(x, H + 26); g.lineTo(x, H + (nm % 50 ? 31 : 36)); g.stroke(); if (nm % 50 === 0 && x - last > 34) { last = x; g.fillText(nm, Math.max(24, Math.min(w - 24, x)), H + 52); } }
      const x = X(line.value, w); g.strokeStyle = '#e76624'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x, 6); g.lineTo(x, 6 + H * 0.36); g.moveTo(x, 6 + H * 0.64); g.lineTo(x, H + 24); g.stroke();
    },
    drag(p) { line.set(Math.max(LEFT, Math.min(RIGHT, LEFT + (p.x - 12) / (p.w - 24) * (RIGHT - LEFT)))); },
  });

  const graph = ui.plot({ x: 'Pulse energy, J', y: 'Light in the mark', xlog: true, ylog: true, ratio: 3, minHeight: 190, xlim: [0.8, 4], ylim: [0.03, 2],
    series: () => [{ name: 'Your plates', points: doses, dots: true, line: false }, ...(doses.length ? [{ name: 'In step with energy', points: [[0.8, 0.8 / 3], [4, 4 / 3]], color: '#8a8a8a' }, { name: 'Energy squared', points: [[0.8, (0.8 / 3) ** 2], [4, (4 / 3) ** 2]], color: ui.COLORS[1] }] : [])] });

  ui.heading('Shot');
  const sample = { value: 'quartz' };
  ui.choice({ options: { quartz: 'Quartz', glass: 'Glass', none: 'Nothing' }, value: 'quartz', onChange: (v) => { sample.value = v; bench.redraw(); } });
  const energy = ui.slider({ label: 'Pulse energy', min: 1, max: 3, step: 0.1, value: 3, format: (v) => `${v.toFixed(1)} J`, tip: 'About 3 joules in a pulse of about a thousandth of a second was the full output of the laser used.' });
  const fire = ui.buttons({ 'Fire and develop': () => {
    const r = ui.random(seed + 101 * ++count), joules = energy.value * (1 + 0.03 * r.normal());
    plate = { sample: sample.value, joules, dose: P.harmonic(joules, sample.value), slip: 0.02 * r.normal(), seed: seed + count * 17, dust: Array.from({ length: 3 + Math.floor(r() * 4) }, () => [LEFT + 0.4 + r() * 15, 0.08 + r() * 0.84, 1 + r() * 1.6]) };
    printed = false; flash = 1; fire['Fire and develop'].disabled = true; read();
  } }, { main: 'Fire and develop' });
  ui.heading('Plate', 'Dust leaves specks too, in a new place on each plate. Light through the prism always lands at half height, level with the red.');
  const line = ui.slider({ label: 'Line', min: LEFT, max: RIGHT, step: 0.01, value: -2, format: (v) => `${P.wavelengthAt(v).toFixed(1)} nm`, onInput: () => film.redraw() });
  const book = ui.table(['Plate', 'Through', 'Energy, J', 'Mark at, nm']);
  const act = ui.buttons({
    'Note this mark': () => { const nm = P.wavelengthAt(line.value); notes.push(nm); book.add([count, sample.value, plate.joules.toFixed(2), nm.toFixed(1)]); if (plate.dose > 0) { const r = ui.random(plate.seed + 5); doses.push([plate.joules, plate.dose * (1 + 0.05 * r.normal())]); } plate.noted = true; read(); done(); },
    'No mark': () => { book.add([count, plate.sample, plate.joules.toFixed(2), 'none']); plate.noted = true; read(); },
    Clear: () => { notes = []; doses = []; book.clear(); done(); },
  }, { main: 'Note this mark' });
  const res = ui.readout('Mean of the marks'), ratio = ui.readout('Red over mark', 'The laser line, 694.3 nm, divided by your value.'), pow = ui.readout('Light grows as energy to the power', 'Fire at full, medium and low energy to find it. The darkness of each noted mark is turned into an amount of light.');
  const page = ui.buttons({ 'See it as printed': () => { printed = !printed; page['See it as printed'].textContent = printed ? 'See the plate' : 'See it as printed'; film.redraw(); } });
  page['See it as printed'].disabled = true;
  function read() { const ok = plate && !plate.noted && flash <= 0; act['Note this mark'].disabled = act['No mark'].disabled = !ok; film.redraw(); }
  function done() {
    const f = notes.length ? P.mean(notes) : null, err = f ? (Number.isFinite(f.err) ? Math.max(f.err, 0.1) : 0.4) : 0, k = P.power(doses);
    res(f ? `${f.m.toFixed(1)} \u00b1 ${err.toFixed(1)} nm` : '-'); ratio(f ? (P.RED / f.m).toFixed(3) : '-'); pow(Number.isFinite(k) ? k.toFixed(2) : '-');
    act.Clear.disabled = !notes.length; page['See it as printed'].disabled = !notes.length; if (notes.length) ui.answer(f.m, err); graph.redraw();
  }
  ui.loop((dt) => { if (flash > 0) { flash -= dt * 1.1; bench.redraw(); if (flash <= 0) { fire['Fire and develop'].disabled = false; read(); } } });
  read(); done();
}
