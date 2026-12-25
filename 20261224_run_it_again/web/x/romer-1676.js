import * as P from './romer-1676.physics.js';

const TAU = 2 * Math.PI, FAST = 40, MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');
const two = (v) => String(Math.floor(v)).padStart(2, '0');
const day = (jd) => { const c = P.calendar(P.toParis(jd)); return `${c.d} ${MONTHS[c.m - 1]}`; };
const clock = (jd, s = true) => { const h = P.calendar(P.toParis(jd)).h + 0.5 / 3600; return `${two(h)}:${two(h * 60 % 60)}${s ? ':' + two(h * 3600 % 60) : ''}`; };
const late = (s) => { const a = Math.round(Math.abs(s)); return `${s < 0 ? '-' : '+'}${Math.floor(a / 60)} min ${two(a % 60)} s`; };

// Jupiter as a small telescope shows it: a flattened disc, darker at the edge, with a few belts. South is on top.
function drawJupiter(size) {
  const c = document.createElement('canvas'); c.width = c.height = size; const g = c.getContext('2d'), im = g.createImageData(size, size), R = size / 2 - 1.5;
  const belts = [[0.27, 0.075, 0.42], [-0.2, 0.085, 0.5], [0.52, 0.04, 0.2], [-0.5, 0.04, 0.22], [0.0, 0.02, 0.08], [0.95, 0.2, 0.35], [-0.95, 0.2, 0.35]];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = (x + 0.5 - size / 2) / R, v = (y + 0.5 - size / 2) / R / 0.935, q = u * u + v * v, k = 4 * (y * size + x); if (q > 1.06) continue;
    const mu = Math.sqrt(Math.max(0, 1 - q)), wave = 0.012 * Math.sin(9 * u + 5 * v) + 0.008 * Math.sin(23 * u - 7);
    let dark = 0; for (const [at, wide, deep] of belts) dark += deep * Math.exp(-(((v + wave - at) / wide) ** 2));
    const l = (0.3 + 0.7 * mu ** 0.75) * (1 - 0.75 * dark);
    im.data[k] = 246 * l; im.data[k + 1] = 226 * l * (1 - 0.1 * dark); im.data[k + 2] = 190 * l * (1 - 0.3 * dark); im.data[k + 3] = 255 * Math.min(1, Math.max(0, (1.03 - Math.sqrt(q)) * R / 1.6));
  }
  g.putImageData(im, 0, 0); return c;
}

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), nights = P.season(), disc = drawJupiter(200);
  let k = 0, now = null, running = false, noted = false, tail = 0, shift = null, shake = [0, 0], twinkle = 0, end = 0;
  const notes = [], N = () => nights[k];
  const wrong = nights.map(() => (20 / 86400) * rnd.normal()); // how far each night's clock is off
  const rough = (90 * (rnd() - 0.5)) / 86400;                  // before the table is set it is only roughly right
  const expect = () => N().at + (shift ?? nights[0].seen - nights[0].at + rough);
  const others = [[9.4, 3.551181], [14.97, 7.154553], [26.33, 16.689017]].map(([r, d], i) => [r, d, i * 0.31 + 0.13]);

  function eyepiece(g, x, y, r) {
    const u = r / 4.4, s = now === null ? -1e4 : (now - N().seen) * 86400, night = now ?? N().seen - 300 / 86400;
    g.save(); g.beginPath(); g.arc(x, y, r, 0, TAU); g.clip();
    const sky = g.createRadialGradient(x, y, u, x, y, r); sky.addColorStop(0, '#15151a'); sky.addColorStop(0.45, '#0a0a0e'); sky.addColorStop(1, '#070709'); g.fillStyle = sky; g.fillRect(x - r, y - r, 2 * r, 2 * r);
    const cx = x - 0.5 * u + shake[0], cy = y + shake[1];
    const dot = (px, b, rad) => { const gr = g.createRadialGradient(px, cy, 0, px, cy, rad * 4); gr.addColorStop(0, `rgba(255,246,222,${b})`); gr.addColorStop(0.28, `rgba(255,240,205,${0.75 * b})`); gr.addColorStop(0.5, `rgba(255,232,190,${0.14 * b})`); gr.addColorStop(1, 'rgba(255,232,190,0)'); g.fillStyle = gr; g.fillRect(px - rad * 4, cy - rad * 4, rad * 8, rad * 8); };
    for (const [d, T, f] of others) { const a = TAU * ((night - 2333500) / T + f), q = d * Math.sin(a), px = q > 0 && q < 4 ? -q : q; if (Math.abs(px) > 1.1 || Math.cos(a) < 0) dot(cx + px * u, 0.85, u * 0.085); }
    g.drawImage(disc, cx - u, cy - u, 2 * u, 2 * u);
    const b = P.brightness(s, N().rj) * (1 + 0.18 * twinkle);
    if (b > 0.004) dot(cx + P.ioPlace(s, N().phase) * u, Math.min(1, b), u * 0.095);
    g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, r, 0, TAU); g.stroke();
  }

  // plan from above, turned so that Jupiter stays on the right; both orbits to one scale
  function plan(g, x0, y0, w, h) {
    const n = N(), u = Math.min(w / 7.5, h / 2.9), sx = x0 + 1.25 * u, sy = y0 + h / 2, a = n.lead * Math.PI / 180, re = Math.hypot(n.e[0], n.e[1]);
    const ex = sx + re * u * Math.cos(a), ey = sy - re * u * Math.sin(a), jx = sx + n.rj * u, first = notes.length ? nights[notes[0].k] : null;
    g.lineWidth = 1; g.strokeStyle = '#4a4a4a'; g.beginPath(); g.arc(sx, sy, u, 0, TAU); g.stroke();
    const half = Math.asin(Math.min(0.95, h / 2 / (n.rj * u))); g.beginPath(); g.arc(sx, sy, n.rj * u, -half, half); g.stroke();
    const sh = g.createLinearGradient(jx, 0, jx + 1.1 * u, 0); sh.addColorStop(0, '#000'); sh.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = '#4a4a4a'; g.fillRect(jx, sy - 5, 0.95 * u, 10); g.fillStyle = '#000'; g.fillRect(jx, sy - 4, 0.95 * u, 8);
    g.strokeStyle = '#6a6a6a'; g.beginPath(); g.arc(jx, sy, 15, 0, TAU); g.stroke();
    const from = [jx + 14, sy - 6];
    g.lineWidth = 2; g.strokeStyle = 'rgba(255,226,160,.85)'; g.beginPath(); g.moveTo(...from); g.lineTo(ex, ey); g.stroke();
    if (first && n.dist - first.dist > 0.02) { const f = (n.dist - first.dist) * u, l = Math.hypot(from[0] - ex, from[1] - ey), px = (from[0] - ex) / l, py = (from[1] - ey) / l; g.strokeStyle = ui.COLORS[1]; g.lineWidth = 4; g.beginPath(); g.moveTo(ex, ey); g.lineTo(ex + px * f, ey + py * f); g.stroke(); }
    for (const [px, py, r, c] of [[sx, sy, 7, '#ffe9a8'], [ex, ey, 5, '#7fb2ea'], [jx, sy, 7, '#d9c39a'], [...from, 2.5, '#fff6de']]) { g.fillStyle = c; g.beginPath(); g.arc(px, py, r, 0, TAU); g.fill(); }
    g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Sun', sx, sy + 22); g.fillText('Jupiter', jx, sy + 32);
    const below = ey > sy - 0.35 * u; g.fillText('Earth', ex + (below ? 0 : 0), ey + (below && n.lead < 90 ? 20 : -11)); g.fillText('Io', from[0] + 9, from[1] - 6);
    if (first && n.dist - first.dist > 0.25) { g.fillStyle = ui.COLORS[1]; const f = (n.dist - first.dist) / n.dist * 0.5; g.fillText('extra path', ex + (from[0] - ex) * f + (w < 260 ? 10 : 24), ey + (from[1] - ey) * f - 12); }
  }

  function dial(g, x, y, r) {
    const t = now ?? expect() - 180 / 86400, h = P.calendar(P.toParis(t)).h;
    g.fillStyle = '#d8d2c2'; g.beginPath(); g.arc(x, y, r, 0, TAU); g.fill(); g.strokeStyle = '#8d8067'; g.lineWidth = 3; g.stroke();
    g.fillStyle = '#222'; g.strokeStyle = '#222'; g.font = `${Math.round(r * 0.19)}px Georgia, serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
    ['XII', 'I', 'II', 'III', 'IIII', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI'].forEach((s, i) => { const a = i * TAU / 12; g.fillText(s, x + 0.72 * r * Math.sin(a), y - 0.72 * r * Math.cos(a)); });
    g.lineWidth = 1; g.beginPath(); for (let i = 0; i < 60; i++) { const a = i * TAU / 60, q = i % 5 ? 0.92 : 0.87; g.moveTo(x + q * r * Math.sin(a), y - q * r * Math.cos(a)); g.lineTo(x + 0.96 * r * Math.sin(a), y - 0.96 * r * Math.cos(a)); } g.stroke();
    const hand = (a, l, wd, c) => { g.strokeStyle = c; g.lineWidth = wd; g.beginPath(); g.moveTo(x - 0.12 * r * Math.sin(a), y + 0.12 * r * Math.cos(a)); g.lineTo(x + l * r * Math.sin(a), y - l * r * Math.cos(a)); g.stroke(); };
    const e = P.calendar(P.toParis(expect())).h; hand(e * TAU, 0.95, 2, '#338ced');
    hand(h * TAU / 12, 0.48, 4, '#222'); hand(h * TAU, 0.78, 2.5, '#222'); hand(h * 60 * TAU, 0.86, 1, '#a33');
    g.textBaseline = 'alphabetic'; g.font = '13px system-ui, sans-serif';
  }

  const view = ui.canvas({
    ratio: 1.95, minHeight: 540, label: 'Jupiter and its moons in the telescope, a clock, and a plan of the orbits',
    caption: 'Telescope: upside down, as simple astronomical telescopes show it, so east is on the right. Plan: distances to scale, bodies far too large. Clock: the blue hand is the minute given by the table.',
    draw(g, w, h) {
      const small = w < 620, n = N(), lines = [`${day(n.seen)} 1676`, `Table: ${clock(expect(), false)}`];
      if (small) {
        const r = Math.min(w * 0.4, 150); eyepiece(g, w / 2, r + 10, r);
        const y = 2 * r + 18, d = 50; plan(g, 6, y, w - 12, Math.min(125, h - y - 2 * d - 16)); dial(g, w / 2 - 60, h - d - 8, d);
        g.fillStyle = '#ededed'; g.textAlign = 'left'; g.fillText(lines[0], w / 2 + 10, h - d - 12); g.fillStyle = '#a3a3a3'; g.fillText(lines[1], w / 2 + 10, h - d + 8);
      } else {
        const r = Math.min(h * 0.47, w * 0.27), x = r + 14, left = 2 * r + 34, wide = w - left - 10; eyepiece(g, x, h / 2, r);
        const ph = Math.min(h * 0.5, wide * 0.42); plan(g, left, h * 0.04, wide, ph);
        const d = Math.min((h * 0.94 - ph) / 2 - 14, 88, wide * 0.24), y = h - d - 18; dial(g, left + d + 14, y, d);
        g.textAlign = 'left'; g.fillStyle = '#ededed'; g.font = '20px system-ui, sans-serif'; g.fillText(lines[0], left + 2 * d + 38, y - 6); g.font = '13px system-ui, sans-serif'; g.fillStyle = '#a3a3a3'; g.fillText(lines[1], left + 2 * d + 38, y + 18);
      }
    },
  });

  const graph = ui.plot({
    x: 'Distance to Jupiter, Earth to Sun = 1', y: 'Late, minutes', ratio: 3, minHeight: 210, xlim: [4, 6.2], ylim: () => [-2, Math.max(4, ...notes.map((q) => q.late / 60 + 2))],
    series: () => { const p = notes.map((q) => [nights[q.k].dist, q.late / 60]), r = [{ points: p, dots: true }]; if (fit) r.push({ points: [4, 6.2].map((x) => [x, fit.cut + fit.slope * x]), line: true, color: '#8a8a8a', dash: true }); return r; },
  });
  let fit = null;

  ui.heading('Night', 'All nights of the 1676 season on which the end of an eclipse could be seen from Paris: Jupiter up, sky dark. Clouds are left out.');
  const pick = ui.slider({ label: 'Eclipse of', min: 0, max: nights.length - 1, step: 1, value: 0, format: (v) => day(nights[Math.round(v)].seen), onInput: (v) => { k = Math.round(v); stop(); refresh(); } });
  const b = ui.buttons({
    Watch: () => { now = Math.min(expect() - (90 + 100 * rnd()) / 86400, N().seen - (60 + 60 * rnd()) / 86400); running = true; noted = false; end = N().seen + 420 / 86400; refresh(); },
    'Io appears: note the time': note,
  }, { main: 'Watch' });
  const cTime = ui.readout('Clock', `The clock runs ${FAST} times too fast so that you need not wait. It is mean time at Paris. Its error differs from night to night, about 20 s (assumed).`);
  const cDist = ui.readout('Distance to Jupiter', 'In units of the distance from the Earth to the Sun. The proportions of the orbits were known from Kepler\'s laws, long before the true size.');
  ui.heading('Notebook', 'The table assumes equal turns of Io and corrects for Jupiter\'s own uneven motion. Your first note sets it, so that eclipse is late by zero.');
  const book = ui.table(['Night', 'Distance', 'Seen', 'Late']);
  const u = ui.buttons({ 'Remove last': () => { notes.pop(); if (!notes.length) shift = null; stop(); write(); }, Clear: () => { notes.length = 0; shift = null; stop(); write(); } });
  const slope = ui.readout('Late per unit of distance', 'Slope of the straight line through your points. The full width of the orbit is two units, so your result is twice this.');

  function stop() { running = false; now = null; }
  function note() {
    const t = now + wrong[k]; noted = true; tail = 3;
    if (shift === null) shift = t - N().at;
    notes.push({ k, seen: t, late: (t - N().at - shift) * 86400 }); write();
  }
  function write() {
    book.clear(); for (const q of notes) book.add([day(nights[q.k].seen), nights[q.k].dist.toFixed(2), clock(q.seen), late(q.late)]);
    const p = notes.map((q) => [nights[q.k].dist, q.late / 60]), x = p.map((q) => q[0]); fit = null;
    if (Math.max(...x) - Math.min(...x) > 0.4) { fit = P.line(p); ui.answer(2 * fit.slope, fit.err ? 2 * fit.err : null); }
    slope(fit ? `${fit.slope.toFixed(1)} min` : 'needs two far apart'); refresh(); graph.redraw();
  }
  function refresh() {
    b['Io appears: note the time'].disabled = !running || noted; b.Watch.textContent = now === null ? 'Watch' : 'Watch again';
    u['Remove last'].disabled = u.Clear.disabled = !notes.length;
    if (now === null) cTime('-'); cDist(N().dist.toFixed(2)); view.redraw();
  }
  write();

  ui.loop((dt) => {
    if (!running) return;
    now += dt * FAST / 86400; const f = Math.min(1, dt * 14);
    if (!ui.calm) shake = shake.map((v) => v + (0.9 * rnd.normal() - v) * f);
    twinkle += (rnd.normal() - twinkle) * f; cTime(clock(now));
    if (noted ? (tail -= dt) < 0 : now > end) { running = false; refresh(); }
    view.redraw();
  });
}
