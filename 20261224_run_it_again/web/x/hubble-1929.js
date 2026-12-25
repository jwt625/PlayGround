import * as P from './hubble-1929.physics.js';

const A = 3872, B = 4040, TAU = 2 * Math.PI, NEED = 6;

export default function (ui) {
  const strip = document.createElement('canvas'); let stripKey = '';
  const seed = Date.now() % 1e6, notes = new Map(); let at = 0, moved = {}, added = false, photo = null, from = null;
  // one spectrum and one photograph per nebula, each with its own error
  const plates = P.TABLE.map((t, i) => { const r = ui.random(seed + 37 * i); return { v: t.v + 40 * r.normal(), m: t.ms && t.ms + 0.1 * r.normal(), seed: seed + 91 * i }; });
  const X = (l, w) => 10 + (l - A) / (B - A) * (w - 20);

  const spec = ui.canvas({
    ratio: 3.6, minHeight: 210, label: 'Spectrum of the nebula between two helium spectra', caption: 'Spectrum of the nebula between two lamp spectra, violet to the left. Drag the orange pair onto the two dark bands.',
    draw(g, w, h) {
      const p = plates[at], r = ui.random(p.seed), top = 28, H = h - 66, a = top + H * 0.24, b = top + H * 0.76, dv = P.shift(p.v), dh = P.shift(p.v, P.H);
      g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h); g.fillStyle = '#050505'; g.fillRect(10, top, w - 20, H);
      const dip = (l, c, s, d) => d * Math.exp(-(((l - c) / s) ** 2) / 2);
      // the grain is worked out once for each plate and size, not on every move of the lines
      const y0 = Math.round(a) + 4, key = `${at}|${w}|${h}`;
      if (key !== stripKey) {
        stripKey = key; strip.width = Math.ceil(w - 20); strip.height = Math.max(1, Math.ceil((b - 4 - y0) / 2));
        const q = strip.getContext('2d'), im = q.createImageData(strip.width, strip.height);
        for (let x = 0; x < strip.width; x++) {
          const l = A + x / (w - 20) * (B - A), f = (0.55 + 0.25 * (l - A) / (B - A)) * (1 - dip(l, P.K + dv, 3.4, 0.62) - dip(l, P.H + dh, 3.6, 0.6));
          for (let y = 0; y < strip.height; y++) { const k = 4 * (y * strip.width + x); im.data[k] = im.data[k + 1] = im.data[k + 2] = 255 * Math.max(0, Math.min(1, f + 0.17 * r.normal())); im.data[k + 3] = 255; }
        }
        q.putImageData(im, 0, 0);
      }
      g.imageSmoothingEnabled = false; g.drawImage(strip, 10, y0, strip.width, 2 * strip.height);
      g.fillStyle = '#dcdcdc'; for (const l of P.HELIUM) { g.fillRect(X(l, w) - 1, top, 2, H * 0.24); g.fillRect(X(l, w) - 1, b, 2, H * 0.24); }
      g.textAlign = 'center'; g.lineWidth = 1;
      for (let l = 3880; l <= 4040; l += 10) { const x = X(l, w); g.strokeStyle = '#8a8a8a'; g.beginPath(); g.moveTo(x, top + H + 3); g.lineTo(x, top + H + (l % 50 ? 7 : 12)); g.stroke(); if (l % 50 === 0) { g.fillStyle = '#a3a3a3'; g.fillText(l + (l === 4000 ? ' \u00c5' : ''), x, top + H + 29); } }
      // rest places of the two bands
      g.strokeStyle = '#a3a3a3'; g.setLineDash([3, 4]); for (const l of [P.K, P.H]) { g.beginPath(); g.moveTo(X(l, w), top); g.lineTo(X(l, w), a + 2); g.moveTo(X(l, w), b - 2); g.lineTo(X(l, w), top + H); g.stroke(); } g.setLineDash([]);
      g.strokeStyle = '#e76624'; g.fillStyle = '#e76624'; g.lineWidth = 1.5;
      for (const [l, n] of [[P.K, 'K'], [P.H, 'H']]) { const x = X(l * (1 + pair.value / P.K), w); g.beginPath(); g.moveTo(x, top - 6); g.lineTo(x, a + H * 0.13); g.moveTo(x, b - H * 0.13); g.lineTo(x, top + H); g.stroke(); g.fillText(n, x, top - 11); }
    },
    drag(p) { if (p.type === 'down') from = { x: p.x, s: pair.value }; if (from) pair.set(from.s + (p.x - from.x) / (p.w - 20) * (B - A)); if (p.type === 'up') from = null; },
  });

  // stars on a negative: the brighter, the larger the black disc
  const size = (m) => 2 + 2.6 * Math.max(0, 21.5 - m);
  const disc = (g, x, y, r) => { const q = g.createRadialGradient(x, y, 0, x, y, r * 1.25); q.addColorStop(0, 'rgba(20,18,16,1)'); q.addColorStop(0.68, 'rgba(20,18,16,.95)'); q.addColorStop(1, 'rgba(20,18,16,0)'); g.fillStyle = q; g.beginPath(); g.arc(x, y, r * 1.25, 0, TAU); g.fill(); };
  const grain = (g, r, x, y, w, h, n) => { for (let k = 0; k < n; k++) { g.fillStyle = r() < 0.5 ? 'rgba(50,45,40,.2)' : 'rgba(255,252,240,.2)'; g.fillRect(x + r() * w, y + r() * h, 1.4, 1.4); } };
  const sky = ui.canvas({
    ratio: 2.5, minHeight: 240, label: 'Photograph of the nebula and two enlarged stars', caption: 'Negative: stars are black, brighter ones larger. The nebula is a drawing, not a photograph.',
    draw(g, w, h) {
      const t = P.TABLE[at], p = plates[at], W = Math.round(w * 0.52);
      if (!photo || photo.at !== at || photo.w !== W || photo.h !== h) {
        const c = document.createElement('canvas'), s = Math.min(2, devicePixelRatio || 1); c.width = W * s; c.height = h * s; const q = c.getContext('2d'), r = ui.random(p.seed + 7); q.scale(s, s);
        q.fillStyle = '#cbc5b6'; q.fillRect(0, 0, W, h); const R = Math.min(W, h) * 0.44, tilt = 0.45 + 0.5 * r(), turn = r() * TAU, wind = 2.2 + 1.5 * r();
        q.save(); q.translate(W / 2, h / 2); q.rotate(turn); q.scale(1, tilt);
        const core = q.createRadialGradient(0, 0, 0, 0, 0, R); core.addColorStop(0, 'rgba(30,26,22,.95)'); core.addColorStop(0.12, 'rgba(50,45,38,.6)'); core.addColorStop(0.5, 'rgba(70,62,52,.2)'); core.addColorStop(1, 'rgba(70,62,52,0)'); q.fillStyle = core; q.beginPath(); q.arc(0, 0, R, 0, TAU); q.fill();
        for (let k = 0; k < 1500; k++) { const u = r(), arm = k % 2 * Math.PI, e = R * (0.12 + 0.85 * u), f = arm + wind * Math.log(1 + 5 * u) + 0.22 * r.normal(); q.fillStyle = `rgba(35,30,26,${0.16 * (1 - u * 0.7)})`; q.beginPath(); q.arc(e * Math.cos(f), e * Math.sin(f), 1 + 2.6 * r(), 0, TAU); q.fill(); }
        q.restore(); const f = 1.1 + r() * 1.2, star = [W / 2 + R * 0.72 * Math.cos(f), h / 2 + R * 0.72 * Math.sin(f)];
        if (t.ms) { for (let k = 0; k < 16; k++) { const b = r() * TAU, e = R * (0.35 + 0.6 * r()); disc(q, W / 2 + e * Math.cos(b), h / 2 + e * Math.sin(b) * tilt, size(Math.min(21.3, p.m + 0.8 + 1.8 * r())) * 0.28); } disc(q, ...star, size(p.m) * 0.33); }
        grain(q, r, 0, 0, W, h, W * h / 12); photo = { at, w: W, h, c, star };
      }
      g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h); g.drawImage(photo.c, 0, 0, W, h);
      const x0 = W + 10, w0 = w - x0, half = w0 / 2; g.textAlign = 'center';
      if (!t.ms) { g.fillStyle = '#a3a3a3'; ['No star magnitude printed.', 'His distance is used:', `${t.r} million parsecs`].forEach((s, i) => g.fillText(s, x0 + half, h / 2 - 20 + 20 * i, w0 - 8)); return; }
      g.strokeStyle = '#e76624'; g.lineWidth = 1.5; g.beginPath(); g.arc(...photo.star, 11, 0, TAU); g.stroke();
      const y = 30, H = h - 42; g.fillStyle = '#cbc5b6'; g.fillRect(x0, y, w0, H); const r = ui.random(p.seed + 9), k = Math.min(1.7, w0 / 90, H / 60);
      disc(g, x0 + half * 0.55, y + H / 2, size(p.m) * k); disc(g, x0 + half * 1.45, y + H / 2, size(mag.value) * k); grain(g, r, x0, y, w0, H, w0 * H / 16);
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.moveTo(x0 + half, y); g.lineTo(x0 + half, y + H); g.stroke();
      g.fillStyle = '#cfcfcf'; g.fillText('In the ring', x0 + half / 2, 20, half - 4); g.fillText('Known star', x0 + half * 1.5, 20, half - 4);
    },
  });

  const points = (own) => [...notes.values()].filter((n) => n.own === own).map((n) => [n.r, n.v]);
  let result = null;
  const graph = ui.plot({ x: 'Distance, million parsecs', y: 'Velocity, km/s', ratio: 2.2, minHeight: 250, xlim: [0, 2.4], ylim: [-400, 1300],
    series: () => [{ name: 'Your readings', points: points(true), dots: true, line: false }, { name: 'From his table', points: points(false), dots: true, line: false, color: '#a3a3a3' }, { name: 'Best line', points: result ? [[0, result.v0], [2.4, result.v0 + 2.4 * result.k]] : [], color: ui.COLORS[1] }] });

  ui.heading('Nebula'); const name = ui.readout('On the plates');
  const go = (d) => { at = (at + d + P.TABLE.length) % P.TABLE.length; pair.set(0, true); mag.set(21, true); moved = {}; show(); };
  ui.buttons({ Previous: () => go(-1), Next: () => go(1) });
  ui.heading('Spectrum', 'The dark bands are the H and K lines of calcium. Dashed lines: where they lie for a source at rest. Shift to the red, right, means moving away.');
  const pair = ui.slider({ label: 'Shift of K', min: -10, max: 20, step: 0.1, value: 0, format: (v) => `${v.toFixed(1)} \u00c5`, onInput: () => { moved.line = true; spec.redraw(); read(); } });
  const vel = ui.readout('Velocity', 'Shift divided by 3933.66 angstrom, times the speed of light.');
  ui.heading('Brightest star');
  const mag = ui.slider({ label: 'Known star, magnitude', min: 16, max: 21, step: 0.1, value: 21, format: (v) => v.toFixed(1), tip: 'A larger magnitude is a fainter star.', onInput: () => { moved.star = true; sky.redraw(); read(); } });
  const dist = ui.readout('Distance', 'Taken from the paper: the brightest stars of every nebula have absolute magnitude -6.3, the magnitude they would show at 10 parsecs. This one number sets the scale of all distances measured here.');
  const act = ui.buttons({ 'Note this nebula': () => { const t = P.TABLE[at]; notes.set(at, { own: true, r: t.ms ? P.distance(mag.value) : t.r, v: P.velocity(pair.value) }); done(); } }, { main: 'Note this nebula' });
  ui.heading('Notebook'); const book = ui.table(['Nebula', 'Distance', 'km/s', 'By'], { empty: `Note at least ${NEED} nebulae` });
  const more = ui.buttons({ 'Add the rest from his table': () => { added = !added; done(); }, Clear: () => { notes.clear(); added = false; done(); } });
  let free = false; ui.choice({ options: { zero: 'Line through zero', free: 'Free line' }, value: 'zero', onChange: (k) => { free = k === 'free'; done(); } });
  const slope = ui.readout('Slope', 'Least squares, all points with equal weight. The error comes from the scatter of the points about the line.'), scatter = ui.readout('Scatter about the line');
  function read() {
    const t = P.TABLE[at]; vel(`${Math.round(P.velocity(pair.value))} km/s`); dist(t.ms ? `${P.distance(mag.value).toFixed(2)} million parsecs` : `${t.r} million parsecs, his`);
    act['Note this nebula'].disabled = !moved.line || !(moved.star || !t.ms);
  }
  function show() { const t = P.TABLE[at]; name(`${t.name}, ${at + 1} of ${P.TABLE.length}`); mag.enable(!!t.ms); spec.redraw(); sky.redraw(); read(); }
  function done() {
    for (const [i, n] of notes) if (!n.own) notes.delete(i);
    const own = notes.size; if (own < NEED) added = false;
    if (added) P.TABLE.forEach((t, i) => { if (!notes.has(i)) notes.set(i, { own: false, r: t.r, v: t.v }); });
    book.clear(); for (const [i, n] of notes) book.add([P.TABLE[i].name.replace('Magellanic', 'Mag.'), n.r.toFixed(2), Math.round(n.v), n.own ? 'you' : 'him']);
    result = own >= NEED ? P.fit([...notes.values()].map((n) => [n.r, n.v]), free) : null;
    more['Add the rest from his table'].disabled = own < NEED || own === P.TABLE.length; more['Add the rest from his table'].textContent = added ? 'Take his values out' : 'Add the rest from his table'; more.Clear.disabled = !own;
    slope(result ? `${Math.round(result.k)} \u00b1 ${Math.round(result.err)} km/s per million parsecs` : '-'); scatter(result ? `${Math.round(result.scatter)} km/s` : '-');
    if (result) ui.answer(result.k, result.err); graph.redraw();
  }
  show(); done();
}
