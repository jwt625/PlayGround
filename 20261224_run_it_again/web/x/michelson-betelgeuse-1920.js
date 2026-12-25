import * as P from './michelson-betelgeuse-1920.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, N = 240, HALF = 0.27e-3; // eyepiece image: pixels, and half its width at the focus in metres
const STARS = { betelgeuse: { name: 'Betelgeuse', size: P.DIAMETER, tint: [255, 178, 112] }, procyon: { name: 'Procyon', size: 0, tint: [255, 248, 232] } };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), narrow = matchMedia('(max-width:700px)').matches, p1 = rnd() * TAU, p2 = rnd() * TAU, tilt = 0.03 * (rnd() - 0.5);
  let phase = 0, wx = 0, wy = 0, notes = [];
  // the paths change a little whenever the mirrors move: the beam bends, the slides are not perfect
  const offset = () => 0.85 * Math.sin(gap.value / 45 + p1) + 0.25 * Math.sin(gap.value / 19 + p2) + (star.value === 'procyon' ? tilt : 0);
  const path = () => (wedge.value - offset()) * P.PATH_PER_TURN;

  // eyepiece images, computed point by point
  const pic = () => { const c = ui.el('canvas', { width: N, height: N }); return { c, g: c.getContext('2d'), im: new ImageData(N, N) }; };
  const main = pic(), ref = pic(), disk = new Float32Array(N * N), cross = new Float32Array(N), pos = (i) => (i - N / 2 + 0.5) / N * 2 * HALF;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) disk[j * N + i] = P.airy(Math.hypot(pos(i), pos(j)));
  for (let i = 0; i < N; i++) cross[i] = P.airy(pos(i));
  const grain = Float32Array.from({ length: 8192 }, () => rnd.normal());
  const colours = Array.from({ length: N }, (_, j) => { const nm = 500 + 150 * j / N; return [nm, wavelengthRGB(nm)]; });
  function paint(t, V, shift, spread) {
    const d = t.im.data, tint = STARS[star.value].tint, col = new Float32Array(N); let q = Math.floor(rnd() * 8192);
    if (!spread) for (let i = 0; i < N; i++) col[i] = (1 + V * Math.cos(TAU * pos(i) / P.FRINGE + shift)) / 2;
    for (let j = 0; j < N; j++) {
      const [nm, rgb] = colours[j], c = spread ? rgb : tint;
      if (spread) { const v = P.contrast(STARS[star.value].size, gap.value * P.INCH, nm * 1e-9), s = TAU * path() / (nm * 1e-9) + phase * P.WAVE / (nm * 1e-9); for (let i = 0; i < N; i++) col[i] = cross[i] * (1 + v * Math.cos(TAU * pos(i) * P.WAVE / (nm * 1e-9) / P.FRINGE + s)) / 2; }
      for (let i = 0; i < N; i++) {
        const b = spread ? col[i] * 0.9 : disk[j * N + i] * col[i], n = b + 0.045 * Math.sqrt(b) * grain[q = (q + 1) & 8191], v = 1.25 * Math.sqrt(Math.max(0, n)), k = 4 * (j * N + i);
        d[k] = c[0] * v; d[k + 1] = c[1] * v; d[k + 2] = c[2] * v; d[k + 3] = 255;
      }
      q = (q + 37) & 8191;
    }
    t.g.putImageData(t.im, 0, 0);
  }

  const lay = (w, h) => {
    const tw = narrow ? w : w * 0.6, th = narrow ? h * 0.5 : h, R = narrow ? Math.min(w * 0.3, (h - th) / 2 - 24) : Math.min((w - tw) / 2 - 18, h * 0.285), r = R * (narrow ? 0.5 : 0.44);
    return { tw, th, R, r, k: (tw - 28) / 252, cx: tw / 2, beam: th * (narrow ? 0.24 : 0.22), ex: narrow ? 14 + R : tw + (w - tw) / 2, ey: narrow ? th + 14 + R : 18 + R, fx: narrow ? w - 14 - r : tw + (w - tw) / 2, fy: narrow ? th + 14 + R : h - r - 34 };
  };
  const view = ui.canvas({
    ratio: 1.62, minHeight: narrow ? 610 : 440, label: 'Four mirrors on a steel beam across the telescope, and the star image in the eyepiece',
    caption: 'Drag an outer mirror along the beam. Section through the telescope: widths to scale, height shortened. The star images are as calculated for 6-inch openings.',
    draw(g, w, h) {
      const G = lay(w, h), { k, cx, beam, th, tw, R, r } = G, X = (inch) => cx + inch * k, S = STARS[star.value], c = (a) => `rgba(${S.tint},${a})`, B = gap.value / 2, I = 22.5, m = 3 * k;
      const prim = th * 0.89, sec = th * (narrow ? 0.46 : 0.38), flat = th * 0.76, foc = X(66);
      // tube
      g.strokeStyle = '#333'; g.lineWidth = 1; for (const s of [-1, 1]) { g.beginPath(); g.moveTo(X(56 * s), beam + 14); g.lineTo(X(56 * s), prim + 12); g.moveTo(X(59 * s), beam + 14); g.lineTo(X(59 * s), prim + 12); for (let y = beam + 14, q = 0; y < prim + 10; y += 26, q++) { g.moveTo(X((q % 2 ? 56 : 59) * s), y); g.lineTo(X((q % 2 ? 59 : 56) * s), Math.min(prim + 12, y + 26)); } g.stroke(); }
      // light: down to the outer mirrors, inwards, down to the large mirror, up, down, out to the side
      const beamPath = (s, o) => { const a = s * o; return [[X(s * B + a), 0], [X(s * B + a), beam - a * s * k], [X(s * I + a), beam - a * s * k], [X(s * I + a), prim - 9 + 0.0], [X(s * 5.5 + a * 0.25), sec], [X(s * 1.6 + a * 0.08), flat], [foc, flat]]; };
      for (const s of [-1, 1]) {
        g.fillStyle = c(0.13); const e1 = beamPath(s, -3), e2 = beamPath(s, 3).reverse(); g.beginPath(); [...e1, ...e2].forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.fill();
        g.strokeStyle = c(0.8); g.lineWidth = 1.3; g.beginPath(); beamPath(s, 0).forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.stroke();
      }
      // steel beam with a scale in feet
      const by = beam + m + 5; g.fillStyle = '#262626'; g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.fillRect(X(-123), by, 246 * k, 11); g.strokeRect(X(-123) + 0.5, by + 0.5, 246 * k, 11);
      g.strokeStyle = '#8a8a8a'; g.beginPath(); for (let f = -10; f <= 10; f++) { g.moveTo(X(f * 12), by); g.lineTo(X(f * 12), by + (f % 5 ? 4 : 11)); } g.stroke();
      // mirrors
      const mirror = (x, lean, bright) => { g.strokeStyle = bright; g.lineWidth = 4; g.beginPath(); g.moveTo(X(x) - m * 1.25, beam + lean * m * 1.25); g.lineTo(X(x) + m * 1.25, beam - lean * m * 1.25); g.stroke(); };
      mirror(-B, -1, '#fff'); mirror(B, 1, '#fff'); mirror(-I, -1, '#9a9a9a'); mirror(I, 1, '#9a9a9a');
      // the spacing
      g.strokeStyle = '#a3a3a3'; g.lineWidth = 1; const dy = by + 26; g.beginPath(); g.moveTo(X(-B), dy); g.lineTo(X(B), dy); for (const s of [-1, 1]) { g.moveTo(X(s * B), dy - 5); g.lineTo(X(s * B), dy + 5); } g.stroke();
      g.textAlign = 'center'; g.font = '600 15px system-ui, sans-serif'; const lab = `${gap.value.toFixed(0)} inches`, lw = g.measureText(lab).width; g.fillStyle = '#050505'; g.fillRect(cx - lw / 2 - 6, dy - 9, lw + 12, 18); g.fillStyle = '#ededed'; g.fillText(lab, cx, dy + 5); g.font = '13px system-ui, sans-serif';
      // telescope mirrors
      g.fillStyle = '#5a5a5a'; g.beginPath(); g.moveTo(X(-50), prim - 13); g.quadraticCurveTo(cx, prim + 1, X(50), prim - 13); g.lineTo(X(50), prim + 9); g.lineTo(X(-50), prim + 9); g.fill();
      g.strokeStyle = '#cfcfcf'; g.lineWidth = 2; g.beginPath(); g.moveTo(X(-50), prim - 13); g.quadraticCurveTo(cx, prim + 1, X(50), prim - 13); g.stroke();
      g.fillStyle = '#5a5a5a'; g.fillRect(X(-12), sec - 9, 24 * k, 8); g.strokeStyle = '#cfcfcf'; g.beginPath(); g.moveTo(X(-12), sec - 2); g.quadraticCurveTo(cx, sec + 5, X(12), sec - 2); g.stroke();
      g.lineWidth = 3; g.beginPath(); g.moveTo(X(-5), flat - 5 * k); g.lineTo(X(5), flat + 5 * k); g.stroke();
      // wedge and eyepiece
      const wx0 = X(40), sh = wedge.value * 2.4; g.fillStyle = 'rgba(150,190,220,.35)'; g.strokeStyle = '#a3a3a3'; g.lineWidth = 1; g.beginPath(); g.moveTo(wx0 - 4, flat - 15 + sh); g.lineTo(wx0 + 4, flat - 15 + sh); g.lineTo(wx0 + 1, flat + 15 + sh); g.lineTo(wx0 - 1, flat + 15 + sh); g.closePath(); g.fill(); g.stroke();
      g.fillStyle = '#2b2b2b'; g.strokeStyle = '#8a8a8a'; g.fillRect(foc - 3, flat - 7, 20, 14); g.strokeRect(foc - 2.5, flat - 6.5, 19, 13);
      g.strokeStyle = '#4a4a4a'; if (!narrow) { g.beginPath(); g.moveTo(foc + 17, flat - 5); g.lineTo(G.ex - R * 0.95, G.ey + R * 0.3); g.moveTo(foc + 17, flat + 5); g.lineTo(G.ex - R * 0.55, G.ey + R * 0.835); g.stroke(); }
      g.fillStyle = '#a3a3a3'; g.fillText('100-inch mirror', cx, prim + 25); g.textAlign = 'left'; g.fillText('Glass wedge', narrow ? X(62) : wx0 - 12, flat + (narrow ? 26 : 34)); { const q = `Light of ${S.name}`; g.fillStyle = '#050505'; g.fillRect(4, 4, g.measureText(q).width + 8, 19); g.fillStyle = '#a3a3a3'; g.fillText(q, 8, 18); } if (!narrow) g.fillText('Steel beam, 20 feet', X(-123), by + 28 + (B > 60 ? 20 : 0));
      // eyepiece
      const show = (t, x, y, q, text) => { g.save(); g.beginPath(); g.arc(x, y, q, 0, TAU); g.clip(); g.fillStyle = '#000'; g.fillRect(x - q, y - q, 2 * q, 2 * q); g.drawImage(t.c, x - q + wx * q, y - q + wy * q, 2 * q, 2 * q); g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, q, 0, TAU); g.stroke(); g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText(text, x, y + q + 19); };
      const V = P.contrast(S.size, gap.value * P.INCH) * P.envelope(path());
      paint(main, V, TAU * path() / P.WAVE + phase, prism.value); show(main, G.ex, G.ey, R, `${S.name} through the outer mirrors`);
      paint(ref, 0.9, phase * 0.8, false);
      show(ref, G.fx, G.fy, r, 'Comparison fringes');
    },
    drag(p) { const G = lay(p.w, p.h); if (p.type === 'down') view.on = p.y < G.beam + 46 && p.x < G.tw; if (view.on && p.type !== 'up') gap.set(Math.max(52, Math.min(234, Math.round(2 * Math.abs(p.x - G.cx) / G.k)))); },
  });

  const draw = () => { if (ui.calm) view.redraw(); };
  ui.heading('Star', 'In 1920 Procyon showed fringes at once where Betelgeuse did not. Here it is treated as a point, so its fringes stay strong at every setting and show whether the instrument is right.');
  const star = ui.choice({ options: { betelgeuse: 'Betelgeuse', procyon: 'Procyon, for checking' }, value: 'procyon', onChange: draw });
  ui.heading('Interferometer');
  const gap = ui.slider({ label: 'Outer mirrors', min: 52, max: 234, step: 1, value: 60, format: (v) => `${v.toFixed(0)} inches`, tip: 'Distance between the two outer mirrors. The inner ones stay 45 inches apart, so the width of the fringes never changes, only their contrast.', onInput: draw });
  const wedge = ui.slider({ label: 'Glass wedge', min: -3, max: 3, step: 0.01, value: 0, format: (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(2)} turns`, tip: 'Both light paths must be equal to about a hundredth of a millimetre. Fringes last for only a third of a turn, and the place shifts when the mirrors move.', onInput: draw });
  const by = (d) => () => wedge.set(Math.max(-3, Math.min(3, wedge.value + d)));
  ui.buttons({ '\u2212 0.05 turn': by(-0.05), '+ 0.05 turn': by(0.05) });
  const prism = ui.toggle({ label: 'Prism in the eyepiece', tip: 'Spreads the star into its colours, red at the bottom. With unequal paths the fringes lean over; turn the wedge until they stand upright. Easier than searching in white light.', onChange: draw });
  ui.heading('What do you see?', 'Compare with the fringes in the small circle, made by a second pair of openings that is always in order.');
  const b = ui.buttons({ 'Fringes': () => note(true), 'No fringes': () => note(false), Clear: () => { notes = []; book.clear(); state('-'); size('-'); } });
  const state = ui.readout('Checked with Procyon', 'If Betelgeuse shows no fringes, the star may be wide or the instrument out of order. Only fringes on Procyon at the same setting, within 3 inches, can tell.');
  const size = ui.readout('Diameter of Betelgeuse', '1.22 times the wavelength (575 nm) divided by the mirror distance at which the fringes vanish, for an evenly bright disk. Several settings are averaged.');
  ui.heading('Notebook');
  const book = ui.table(['Star', 'Inches', 'Fringes']);

  function note(seen) {
    const n = { star: star.value, inch: gap.value, seen }; notes.push(n); book.add([STARS[n.star].name, n.inch.toFixed(0), seen ? 'yes' : 'no']);
    const gone = notes.filter((q) => q.star === 'betelgeuse' && !q.seen), good = gone.filter((q) => notes.some((c) => c.star === 'procyon' && c.seen && Math.abs(c.inch - q.inch) <= 3));
    state(gone.length ? `${good.length} of ${gone.length} settings` : '-'); if (!good.length) { size('-'); return; }
    const at = good.map((q) => q.inch), mid = at.reduce((p, q) => p + q, 0) / at.length, spread = at.length > 1 ? Math.max(1, (Math.max(...at) - Math.min(...at)) / 2) : null, a = P.diameter(mid * P.INCH), e = spread && a * spread / mid;
    size(`${a.toFixed(4)}${e ? ` \u00b1 ${e.toFixed(4)}` : ''}\u2033`); ui.answer(a, e);
  }
  if (!ui.calm) ui.loop((dt) => {
    const s = Math.sqrt(Math.max(dt, 1e-4)); phase += -phase * dt * 1.2 + 2.2 * s * rnd.normal(); wx += -wx * dt * 5 + 0.035 * s * rnd.normal(); wy += -wy * dt * 5 + 0.035 * s * rnd.normal(); view.redraw();
  });
}
