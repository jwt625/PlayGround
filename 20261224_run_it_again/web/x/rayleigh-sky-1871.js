import * as P from './rayleigh-sky-1871.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const LO = 445, HI = 695, HALF = 4, SKY = 0.4, KEYS = Object.keys(P.LINES);
// dark lines of sunlight in view, nm: lettered ones and the close companions seen beside them
const DARK = [[656.28, 0.3], [589.0, 0.13], [589.59, 0.13], [518.36, 0.13], [517.27, 0.13], [516.8, 0.13], [486.13, 0.25]];
const css = (nm, light) => { const k = P.level(light); return `rgb(${wavelengthRGB(nm).map((v) => Math.round(v * k))})`; };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), notes = { clear: [], hazy: [] };
  let wander = 1 + P.WANDER * rnd.normal(), moved = false, grip = null;
  const lam = () => P.LINES[line.value], hazy = () => sky.value === 'hazy';
  // light of each half at any wavelength, on the scale where the sky at the chosen line is SKY (the eye adapts)
  const need = (nm) => P.match(nm, hazy()) * wander, skyAt = (nm) => SKY * need(nm) / need(lam()), sunAt = () => SKY * open.value / need(lam());

  const view = ui.canvas({
    ratio: 2.05, minHeight: 330, label: 'View through the telescope: sunlight above, sky light below, with a dark line across both',
    caption: 'Through the telescope: a narrow piece of both spectra around one dark line. Below, the whole of both spectra, with the piece in view marked. Drag sideways in the round field to change the opening; touch the spectrum to choose a line.',
    drag(p) { // sideways: the opening; a touch on the spectrum: the nearest line
      if (p.type === 'down') {
        grip = null;
        if (p.y > p.h * 0.8) { const nm = LO + (p.x - 12) / (p.w - 24) * (HI - LO); line.set(KEYS.reduce((a, k) => (Math.abs(P.LINES[k] - nm) < Math.abs(P.LINES[a] - nm) ? k : a))); } else grip = [p.x, open.value];
      } else if (p.type === 'move' && grip && Math.abs(p.x - grip[0]) > 2) open.set(Math.max(5, Math.min(100, grip[1] * 20 ** ((p.x - grip[0]) / p.w / 1.5))));
    },
    draw(g, w, h) {
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      const sh = 2 * Math.round(h * 0.065), sy = h - sh - 14, r = Math.round(Math.min(h * 0.355, w * 0.4)), cx = Math.round(w / 2), cy = 12 + r, l0 = lam();
      const strip = (x0, x1, a, b, y0, y1, step, wide) => {
        const sun = sunAt(), ym = (y0 + y1) / 2;
        for (let x = x0; x < x1; x += step) {
          const nm = a + (x + step / 2 - x0) / (x1 - x0) * (b - a); let t = 1;
          for (const [d, s] of DARK) t *= 1 - 0.88 * Math.exp(-(((nm - d) / (s * wide)) ** 2));
          g.fillStyle = css(nm, sun * t); g.fillRect(x, y0, step + 0.5, ym - y0);
          g.fillStyle = css(nm, skyAt(nm) * t); g.fillRect(x, ym, step + 0.5, y1 - ym);
        }
      };
      g.save(); g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.clip(); strip(cx - r, cx + r, l0 - HALF, l0 + HALF, cy - r, cy + r, 1, 1); g.restore();
      g.strokeStyle = '#4a4a4a'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, r + 1, 0, 2 * Math.PI); g.stroke();
      strip(12, w - 12, LO, HI, sy, sy + sh, 1, 3);
      const X = (nm) => 12 + (nm - LO) / (HI - LO) * (w - 24);
      g.textAlign = 'center'; for (const k of KEYS) { g.fillStyle = k === line.value ? '#ffffff' : '#a3a3a3'; g.fillText(k, X(P.LINES[k]), sy - 10); }
      g.strokeStyle = '#ffffff'; g.lineWidth = 1; g.strokeRect(X(l0 - HALF) - 1, sy - 4, X(l0 + HALF) - X(l0 - HALF) + 2, sh + 8);
      g.fillStyle = '#cfcfcf'; g.textAlign = 'left';
      if (w > 560) { g.textAlign = 'right'; g.fillText('Sunlight through paper', cx - r - 12, cy - r * 0.45); g.fillText('Light of the sky', cx - r - 12, cy + r * 0.45 + 5); } else { g.fillText('Sun', 10, 22); g.fillText('Sky', 10, cy + r - 2); }
    },
  });

  const bench = ui.canvas({
    ratio: 2.9, minHeight: 235, label: 'Side view of mirror, paper, opening, slit, prism and telescope',
    caption: 'The instrument from the side, not to scale; its form is assumed. The telescope turns the picture upside down, so the sky, which enters above, is seen below.',
    draw(g, w, h) {
      const u = w / 100, y = h * 0.52, a = h * 0.055, F = 13 * u, xs = 43 * u, xl = xs + F, xo = 78 * u, F2 = 9 * u, R = h * 0.15;
      const seg = (x0, y0, x1, y1, col, lw = 1) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); };
      const arrow = (x, yy, dx, dy, col) => { g.fillStyle = col; g.beginPath(); g.moveTo(x + dx * 6, yy + dy * 6); g.lineTo(x - dx * 3 - dy * 4, yy - dy * 3 + dx * 4); g.lineTo(x - dx * 3 + dy * 4, yy - dy * 3 - dx * 4); g.fill(); };
      const blue = '#a9c6e8', white = '#e8e4da', col = css(lam(), 0.9), mx = 25 * u, my = y - a * 1.9, px = 11 * u, py = y + a * 2.6, gap = a * (0.25 + 1.35 * open.value / 100), xi = 34 * u;
      // sky: down to the mirror, along to the upper half of the slit
      const turn = Math.PI / 4 + Math.atan2(y - a * 0.5 - my, xs - mx) / 2, mc = Math.cos(turn), ms = Math.sin(turn);
      for (const d of [-1, 0, 1]) { const x = mx + d * a * 0.8 * mc, yy = my + d * a * 0.8 * ms, X = xs - x, Y = y - a * 0.5 + d * a * 0.35 - yy, q = X * mc + Y * ms, ix = 2 * q * mc - X, iy = 2 * q * ms - Y; seg(x - ix / iy * (yy - 22), 22, x, yy, blue); seg(x, yy, xs, yy + Y, blue); }
      arrow(mx, my - h * 0.17, 0, 1, blue);
      // sun: slanting down onto the back of the paper, scattered through it and on by the opening to the lower half
      for (const d of [-1, 0, 1]) { const o = d * a * 0.9; seg(Math.max(2, px - 8 * u), py + o - 8 * u * 1.3, px, py + o, white); }
      arrow(px - 4 * u, py - 4 * u * 1.3, 0.61, 0.79, white);
      const yi = py + (y + a * 0.5 - py) * (xi - px) / (xs - px);
      for (const d of [-1, 0, 1]) { const yy = yi + d * gap * 0.9; seg(px, py + d * a * 0.4, xi, yy, white); seg(xi, yy, xs, y + a * 0.5, white); }
      seg(mx - a * 1.5 * mc, my - a * 1.5 * ms, mx + a * 1.5 * mc, my + a * 1.5 * ms, '#9fb4c0', 3); seg(px, py - a * 1.5, px, py + a * 1.5, '#f2efe6', 4);
      seg(xi, yi - gap - a * 1.1, xi, yi - gap, '#cfcfcf', 3); seg(xi, yi + gap, xi, yi + gap + a * 1.6, '#cfcfcf', 3);
      seg(xs, y - R * 1.3, xs, y - a, '#cfcfcf', 3); seg(xs, y + a, xs, y + R * 1.3, '#cfcfcf', 3);
      // each slit half to a point of the image: ideal lenses, parallel light between them
      for (const s of [-0.55, 0.55]) for (const d of [-1, 0, 1]) {
        const y0 = s * a, slope = -y0 / F, yl = d * R * 0.6, yo = yl + slope * (xo - xl), pale = s < 0 ? blue : white;
        seg(xs, y + y0, xl, y + yl, pale); seg(xl, y + yl, 67 * u, y + yl + slope * (67 * u - xl), pale); seg(67 * u, y + yl + slope * (67 * u - xl), xo, y + yo, col); seg(xo, y + yo, xo + F2, y + slope * F2, col);
        const xe = 92 * u, k = (slope * F2 - yo) / F2; seg(xo + F2, y + slope * F2, xe, y + slope * F2 + k * (xe - xo - F2), col);
      }
      const lens = (x, r) => { g.fillStyle = 'rgba(170,205,225,.3)'; g.strokeStyle = '#9fb4c0'; g.lineWidth = 1; g.beginPath(); g.moveTo(x, y - r); g.quadraticCurveTo(x + u * 1.6, y, x, y + r); g.quadraticCurveTo(x - u * 1.6, y, x, y - r); g.fill(); g.stroke(); };
      lens(xl, R); lens(xo, R); lens(92 * u, R * 0.6);
      g.fillStyle = 'rgba(170,205,225,.16)'; g.strokeStyle = '#9fb4c0'; g.fillRect(62 * u, y - R * 1.25, 10 * u, R * 2.5); g.strokeRect(62 * u, y - R * 1.25, 10 * u, R * 2.5); seg(67 * u, y - R * 1.25, 67 * u, y + R * 1.25, '#9fb4c0');
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; const t = (s, x, yy) => g.fillText(s, x, yy), lo = py + a * 1.5 + 20;
      t('Sunlight', Math.max(30, px - 4 * u), py - 8 * u * 1.3 - a - 8); t('Sky light', mx + u, 15); t('Mirror', mx + a * 1.2 + 24, my - a * 0.9); t('Paper', px, lo); t('Opening', xi - u, lo); t('Slit', xs + u, y - R * 1.3 - 8); t('Prism', 67 * u, y - R * 1.25 - 8); t(w > 560 ? 'Telescope' : 'Tele-', 85 * u, w > 560 ? y + R * 1.3 + 18 : y + R + 18); if (w <= 560) t('scope', 85 * u, y + R + 33); t('Eye', 96 * u, y + 4);
    },
  });

  const graph = ui.plot({ x: 'Wavelength, nm', y: 'Opening at the match, %', xlim: [470, 675], ylim: [0, 110], ratio: 2.7, minHeight: 210,
    series: () => {
      const c = notes.clear, f = P.power(c), S = [{ name: 'Clear sky', points: c.map((q) => [q[0], q[1]]), dots: true, line: false }];
      if (notes.hazy.length) S.push({ name: 'Hazy sky', points: notes.hazy.map((q) => [q[0], q[1]]), dots: true, line: false, color: ui.COLORS[3] });
      if (enough(c)) { S.push({ name: 'Your power', color: '#8a8a8a', points: Array.from({ length: 42 }, (_, i) => [475 + i * 4.8, f.c * ((475 + i * 4.8) / P.LINES.C) ** f.n]) }, { name: 'Printed in 1871, scaled at C', color: ui.COLORS[1], dots: true, line: false, points: KEYS.map((k) => [P.LINES[k], P.PRINTED[k] / 25 * f.c]) }); }
      return S;
    } });
  const enough = (v) => new Set(v.map((q) => q[0])).size === 4;

  ui.heading('Match');
  const line = ui.choice({ options: { C: 'C red', D: 'D yellow', b: 'b green', F: 'F blue-green' }, value: 'C', onChange: () => fresh() });
  const open = ui.slider({ label: 'Opening in front of the paper', min: 5, max: 100, value: 9, log: true, format: (v) => `${v.toFixed(1)} %`, tip: 'Share of the paper\'s light let through to the slit. A wider opening brightens the upper half. The arrow keys move it in fine steps.', onInput: () => { moved = true; show(); } });
  const act = ui.buttons({ 'Note this match': () => { notes[sky.value].push([lam(), open.value]); book.add([line.value, lam().toFixed(0), open.value.toFixed(1), hazy() ? 'hazy' : 'clear']); wander = 1 + P.WANDER * rnd.normal(); fresh(); done(); }, Clear: () => { notes.clear = []; notes.hazy = []; book.clear(); done(); } }, { main: 'Note this match' });
  const sky = ui.choice({ options: { clear: 'Clear sky', hazy: 'Hazy sky' }, value: 'clear', onChange: () => fresh() });
  ui.heading('Notebook', 'After each note the opening is moved away, so that every match is a new one, and the sky changes a little.');
  const book = ui.table(['Line', 'nm', 'Opening, %', 'Sky']);
  const pow = ui.readout('Power, clear sky', 'Slope of a straight line through the logarithms of opening and wavelength. The opening at the match is the brightness of the sky as a share of the brightness of the paper. Needs all four lines. The error comes from the scatter of your readings, and is never taken as less than 1.5 percent for one match.');
  const powH = ui.readout('Power, hazy sky');
  function show() { act['Note this match'].disabled = !moved; view.redraw(); bench.redraw(); }
  function fresh() { open.set(5 * 20 ** rnd(), true); moved = false; show(); }
  function done() {
    const say = (v) => { if (!enough(v)) return '-'; const f = P.power(v); return `${f.n.toFixed(2)} \u00b1 ${f.err.toFixed(2)}`; };
    pow(say(notes.clear)); powH(say(notes.hazy)); act.Clear.disabled = !notes.clear.length && !notes.hazy.length;
    if (enough(notes.clear)) { const f = P.power(notes.clear); ui.answer(f.n, f.err); }
    graph.redraw();
  }
  show(); done();
}
