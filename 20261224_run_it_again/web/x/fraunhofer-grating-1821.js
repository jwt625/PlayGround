import * as P from './fraunhofer-grating-1821.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const LIMIT = 100, BIG = 12, NAME = { fine: 'Fine', coarse: 'Coarse' };
const dms = (min) => { const s = Math.round(Math.abs(min) * 60), d = Math.floor(s / 3600); return `${d ? d + '\u00b0\u00a0' : ''}${String(Math.floor(s / 60) % 60).padStart(d ? 2 : 1, '0')}'\u00a0${String(s % 60).padStart(2, '0')}"`; };

export default function (ui) {
  const r = ui.random(Date.now() % 1e6), zero = (100 + 80 * r()) * 60; // circle reading of the straight beam
  let left = null, right = null, pairs = [];
  const at = () => turn.value + screw.value / 60;

  // colour seen at an angle: all spectra added
  function colour(a, k) {
    const c = [0, 0, 0], s = Math.abs(a), x = P.period(k) * Math.sin(s * P.MIN) * 1e6;
    const mid = Math.exp(-4 * Math.LN2 * (s / P.blur(550)) ** 2); for (let i = 0; i < 3; i++) c[i] = 255 * mid;
    for (let m = 1; m <= 6; m++) {
      const nm = x / m; if (nm < 380 || nm > 750) continue;
      const b = (P.envelope(m, k) / P.envelope(1, k) / m * P.sun(nm, m, k)) ** 0.5, q = wavelengthRGB(nm);
      for (let i = 0; i < 3; i++) c[i] = Math.hypot(c[i], q[i] * b);
    }
    return `rgb(${c.map((v) => Math.min(255, Math.round(v)))})`;
  }

  const view = ui.canvas({
    ratio: 2.1, minHeight: 300, label: 'View in the telescope: spectra with dark lines and a cross-wire', caption: 'Above, the view in the telescope, shown upright. Below it, everything the telescope can reach; the frame marks the view. Drag either.',
    draw(g, w, h) {
      const H = h - 58, a = at(), f = field(w), k = grating.value, c = w / 2, R = w * 0.49;
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      g.save(); g.beginPath(); g.rect(0, 0, w, H); g.clip(); g.beginPath(); g.arc(c, H / 2, R, 0, 7); g.clip(); g.fillStyle = '#0b0b0b'; g.fillRect(0, 0, w, H);
      for (let x = 0; x < w; x += 0.5) { g.fillStyle = colour(a + (x + 0.25 - c) / w * f, k); g.fillRect(x, 0, 0.6, H); }
      // cross-wire, open in the middle so that the line stays visible
      for (const [col, t] of [['#000', 3], ['#e8e8e8', 1]]) { g.strokeStyle = col; g.lineWidth = t; g.beginPath(); g.moveTo(c, 0); g.lineTo(c, H * 0.36); g.moveTo(c, H * 0.6); g.lineTo(c, H - 26); g.stroke(); }
      if (names.value) for (const m of [-2, -1, 1, 2]) for (const n in P.NAMED) {
        const x = c + (Math.sign(m) * P.angle(P.NAMED[n], Math.abs(m), k) - a) / f * w; if (x < 12 || x > w - 12) continue;
        g.fillStyle = '#050505'; g.fillRect(x - 8, H - 24, 16, 18); g.fillStyle = '#e8e8e8'; g.textAlign = 'center'; g.fillText(n, x, H - 10);
      }
      g.restore();
      const y = H + 10; for (let x = 0; x < w; x += 0.5) { g.fillStyle = colour((x / w - 0.5) * 2 * LIMIT, k); g.fillRect(x, y, 0.6, 26); }
      const q = f / (2 * LIMIT) * w; g.strokeStyle = '#e8e8e8'; g.lineWidth = 1; g.strokeRect(c + a / (2 * LIMIT) * w - q / 2, y - 3, q, 32);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Left', 4, h - 5); g.textAlign = 'center'; g.fillText('Straight on', c, h - 5); g.textAlign = 'right'; g.fillText('Right', w - 4, h - 5);
    },
    drag(p) {
      if (p.type === 'down') { hold = { x: p.x, a: at(), low: p.y > p.h - 58 }; if (!hold.low) return; }
      if (p.type === 'up' || !hold) { hold = null; return; }
      point(hold.low ? (p.x / p.w - 0.5) * 2 * LIMIT : hold.a - (p.x - hold.x) / p.w * field(p.w));
    },
  });
  let hold = null; const field = (w) => (w < 600 ? 10 : 16);
  function point(a) { a = Math.max(-LIMIT, Math.min(LIMIT, a)); turn.set(Math.round(a * 4) / 4, true); screw.set((a - turn.value) * 60, true); moved(); }

  const bench = ui.canvas({
    ratio: 3.1, minHeight: 210, label: 'Slit, wire grating and telescope from above', caption: `From above. Not to scale; angles are drawn ${BIG} times too large. The slit stood 463 1/2 Paris inches (12.5 m) away.`,
    draw(g, w, h) {
      const y = h / 2, gx = w * 0.4, sx = w * 0.06, L = w * 0.57, k = grating.value, dir = (a) => a * BIG * P.MIN;
      const ray = (a, len, col, al, t) => { g.globalAlpha = al; g.strokeStyle = col; g.lineWidth = t; g.beginPath(); g.moveTo(gx, y); g.lineTo(gx + len * Math.cos(dir(a)), y + len * Math.sin(dir(a))); g.stroke(); g.globalAlpha = 1; };
      g.fillStyle = 'rgba(255,255,255,.3)'; g.beginPath(); g.moveTo(sx, y - 1); g.lineTo(gx, y - 11); g.lineTo(gx, y + 11); g.lineTo(sx, y + 1); g.fill();
      for (const m of [1, 2]) for (let nm = 400; nm <= 700; nm += 6) for (const s of [-1, 1]) ray(s * P.angle(nm, m, k), L, `rgb(${wavelengthRGB(nm)})`, m === 1 ? 0.6 : 0.3, 1.5);
      ray(0, L, '#fff', 0.9, 2);
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(gx, y, w * 0.1, 0, 7); g.stroke();
      for (let i = 0; i < 72; i++) { const b = i * Math.PI / 36, q = w * 0.1; g.beginPath(); g.moveTo(gx + q * Math.cos(b), y + q * Math.sin(b)); g.lineTo(gx + (q - 5) * Math.cos(b), y + (q - 5) * Math.sin(b)); g.stroke(); }
      g.fillStyle = '#cfcfcf'; for (let i = -5; i <= 5; i++) { g.beginPath(); g.arc(gx, y + i * (k === 'fine' ? 3 : 5), k === 'fine' ? 1.1 : 1.6, 0, 7); g.fill(); }
      g.strokeStyle = '#cfcfcf'; g.lineWidth = 3; g.beginPath(); g.moveTo(sx, y - 34); g.lineTo(sx, y - 2); g.moveTo(sx, y + 2); g.lineTo(sx, y + 34); g.stroke();
      // telescope on its arm, always pointing at the grating
      g.save(); g.translate(gx, y); g.rotate(dir(at())); g.strokeStyle = '#8a8a8a'; g.lineWidth = 1;
      g.fillStyle = 'rgba(20,21,23,.88)'; g.fillRect(w * 0.2, -9, w * 0.18, 18); g.strokeRect(w * 0.2, -9, w * 0.18, 18); g.fillRect(w * 0.38, -5, w * 0.035, 10); g.strokeRect(w * 0.38, -5, w * 0.035, 10);
      g.fillStyle = 'rgba(170,205,225,.6)'; g.beginPath(); g.ellipse(w * 0.2, 0, 3, 11, 0, 0, 7); g.fill(); g.restore();
      const b = dir(at()), tx = gx + w * 0.29 * Math.cos(b), ty = y + w * 0.29 * Math.sin(b) + (b < 0 ? -28 : 30);
      g.fillStyle = 'rgba(13,13,13,.85)'; g.fillRect(tx - 34, ty - 13, 68, 18); g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText('Telescope', tx, ty);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Seen on the left', gx + w * 0.06, 16); g.fillText('Seen on the right', gx + w * 0.06, h - 8); g.fillText('Slit', 6, y - 44); g.textAlign = 'center'; g.fillText('Grating on the circle', gx, y - w * 0.1 - 10);
    },
  });

  const graph = ui.plot({ x: 'Spectrum number / wire spacing, per mm', y: 'Sine of half angle x 1000', ratio: 2.8, minHeight: 210, xlim: [0, 42], ylim: [0, 27],
    series: () => Object.keys(P.NAMED).map((n) => ({ name: n, color: `rgb(${wavelengthRGB(P.NAMED[n]).map((v) => Math.max(v, 70))})`, dots: true, line: false, points: pairs.filter((p) => p.n === n).map((p) => [p.m / P.period(p.k), Math.sin(p.half * P.MIN) * 1000]) })) });

  const spacing = (k) => `opening ${P.GRATINGS[k].gap.toFixed(6)}, wire ${P.GRATINGS[k].wire.toFixed(6)} Paris inch, together ${P.period(k).toFixed(5)} mm`;
  ui.heading('Grating', `Fine: ${spacing('fine')}. Coarse: ${spacing('coarse')}. A Paris inch is 27.070 mm.`);
  const grating = ui.choice({ options: { fine: 'Fine wires', coarse: 'Coarse wires' }, value: 'fine', onChange: () => { order.set('1', true); fresh(); view.redraw(); bench.redraw(); } });
  const gap = ui.readout('Wire spacing', 'One opening and one wire together.');
  ui.heading('Telescope');
  const turn = ui.slider({ label: 'Turn', min: -LIMIT, max: LIMIT, step: 0.25, value: 0, format: (v) => (v ? `${Math.abs(v).toFixed(1)}' ${v < 0 ? 'left' : 'right'}` : 'middle'), tip: 'Rough position in minutes of arc. Sixty minutes make a degree. Take the angle from the circle.', onInput: () => moved() });
  const screw = ui.slider({ label: 'Fine screw', min: -60, max: 60, step: 0.5, value: 0, format: (v) => `${v.toFixed(1)}"`, tip: 'Seconds of arc. Sixty seconds make a minute.', onInput: () => moved() });
  const circle = ui.readout('Circle', 'The divided circle has its own zero, so one reading alone says nothing. Each noted reading scatters by about 2 seconds, which is assumed.');
  const names = { value: true }; const t = ui.toggle({ label: 'Name the dark lines', value: true, onChange: (v) => { names.value = v; view.redraw(); } });
  ui.heading('Reading', 'Say which line and which spectrum is under the wire. The first spectrum is the one next to the white middle.');
  const line = ui.choice({ options: { C: 'C', D: 'D', E: 'E', F: 'F', G: 'G', H: 'H' }, value: 'D', onChange: () => fresh() });
  const order = ui.choice({ options: [['1', 'First spectrum'], ['2', 'Second spectrum']], value: '1', onChange: () => fresh() });
  ui.buttons({ 'Note on the left': () => note(-1), 'Note on the right': () => note(1) }, { main: 'Note on the left' });
  const L = ui.readout('Left'), R = ui.readout('Right');
  const book = ui.table(['Line', 'Spectrum', 'Wires', 'Half angle', 'Length, nm']);
  const res = ui.readout('Line D, mean', 'Wire spacing times the sine of the half angle, divided by the number of the spectrum. The error allows 3 seconds of arc for each half angle, or more if your values scatter more.');
  const clear = ui.buttons({ Clear: () => { pairs = []; book.clear(); fresh(); done(); } });

  function moved() { circle(dms(zero + at())); view.redraw(); bench.redraw(); }
  function fresh() { left = right = null; L('-'); R('-'); gap(`${P.period(grating.value).toFixed(5)} mm`); }
  function note(side) {
    if (left !== null && right !== null) fresh();
    const v = zero + at() + P.READ * r.normal(); if (side < 0) { left = v; L(dms(v)); } else { right = v; R(dms(v)); }
    if (left === null || right === null) return;
    const half = (right - left) / 2, m = +order.value, k = grating.value;
    if (half < 5) { fresh(); R('Set the line on the other side'); return; }
    const nm = P.length(half, m, k); pairs.push({ n: line.value, m, k, half, nm }); book.add([line.value, m, NAME[k], dms(half), nm.toFixed(1)]); done();
  }
  function done() {
    const d = pairs.filter((p) => p.n === 'D'); clear.Clear.disabled = !pairs.length; graph.redraw();
    if (!d.length) { res('-'); return; }
    const f = P.mean(d.map((p) => [p.nm, P.error(p.m, p.k)])); res(`${f.m.toFixed(1)} \u00b1 ${f.err.toFixed(1)} nm`); ui.answer(f.m, f.err);
  }
  fresh(); moved(); done();
}
