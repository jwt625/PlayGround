import * as P from './event-horizon-2019.physics.js';
import LAND from './event-horizon-2019.land.js';

const TAU = 2 * Math.PI, EAST = '#338ced', NORTH = '#d28e05', IDS = Object.keys(P.SITES), R0 = 6378137;
const land = LAND.map((q) => { // fill long steps so that coasts bend with the globe
  const o = []; for (let i = 0; i < q.length; i += 2) { const a = [q[i], q[i + 1]], j = (i + 2) % q.length, b = [q[j], q[j + 1]], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 6)); for (let k = 0; k < n; k++) o.push([a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n]); }
  return o.map(([lon, lat]) => { const c = Math.cos(lat * Math.PI / 180); return [c * Math.cos(lon * Math.PI / 180), c * Math.sin(lon * Math.PI / 180), Math.sin(lat * Math.PI / 180)]; });
});
const heat = (t) => { const k = Math.max(0, Math.min(1, t)); return [255 * Math.min(1, k * 1.9), 255 * Math.max(0, Math.min(1, k * 1.55 - 0.42)), 255 * Math.max(0, k * 2.6 - 1.65)]; };

export default function (ui) {
  let seed = Date.now() % 1e6, rnd = ui.random(seed), gains = P.night(rnd), data = new Map(), hour = 0, running = false, picture = null, wait = 0, notes = [], curve = [], noted = false, drag0 = null;
  const on = { chile: false, mexico: false, spain: false, arizona: true, hawaii: true, pole: false };
  const chosen = () => IDS.filter((s) => on[s]), points = () => [...data.values()];

  const main = ui.canvas({
    ratio: 2.3, minHeight: 450, label: 'The Earth as seen from M87 with the radio stations, and the map of pairs they fill',
    draw(g, w, h) {
      const tall = w < 620, half = tall ? [w, h / 2] : [w / 2, h], R = Math.min(half[0] * 0.44, half[1] * 0.5 - 24), cx = half[0] / 2, cy = half[1] / 2 + 8, px = (p) => [cx + p[0] * R, cy - p[1] * R];
      // globe
      const sea = g.createRadialGradient(cx, cy, 0, cx, cy, R); sea.addColorStop(0, '#16222e'); sea.addColorStop(0.75, '#101a24'); sea.addColorStop(1, '#070b10'); g.fillStyle = sea; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.fill();
      g.fillStyle = '#3a4038'; for (const q of land) {
        const s = q.map((p) => P.seen(p, hour)); if (s.every((p) => p[2] < 0)) continue;
        g.beginPath(); for (const p of s) { const k = p[2] < 0 ? 1 / (Math.hypot(p[0], p[1]) || 1) : 1, [x, y] = px([p[0] * k, p[1] * k]); g.lineTo(x, y); } g.closePath(); g.fill();
      }
      g.strokeStyle = 'rgba(200,210,220,.13)'; g.lineWidth = 1; const arc = (f) => { g.beginPath(); let up = true; for (let k = 0; k <= 90; k++) { const p = P.seen(f(k / 90), hour); if (p[2] < 0) { up = true; continue; } const [x, y] = px(p); up ? g.moveTo(x, y) : g.lineTo(x, y); up = false; } g.stroke(); };
      for (let m = 0; m < 12; m++) arc((t) => { const a = m * TAU / 12, b = (t - 0.5) * Math.PI; return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)]; });
      for (const l of [-60, -30, 0, 30, 60]) arc((t) => { const b = l * Math.PI / 180, a = t * TAU; return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)]; });
      g.strokeStyle = '#6a6a6a'; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke();
      const pos = Object.fromEntries(IDS.map((s) => [s, P.seen(P.SITES[s].at.map((v) => v / R0), hour)])), live = chosen().filter((s) => P.canSee(s, hour));
      const pairs = live.flatMap((a, i) => live.slice(i + 1).map((b) => [a, b])), hue = ([u, v]) => (Math.abs(u) > 1.7 * Math.abs(v) ? EAST : NORTH);
      g.lineWidth = 1.6; for (const [a, b] of pairs) { g.strokeStyle = hue(P.baseline(a, b, hour)); g.beginPath(); g.moveTo(...px(pos[a])); g.lineTo(...px(pos[b])); g.stroke(); }
      for (const s of IDS) { const p = pos[s]; if (p[2] < 0) continue; const [x, y] = px(p), up = live.includes(s); g.fillStyle = up ? '#fff' : on[s] ? '#8a8a8a' : '#0d0d0d'; g.strokeStyle = up ? '#fff' : '#a3a3a3'; g.lineWidth = 1.3; g.fillRect(x - 4, y - 4, 8, 8); g.strokeRect(x - 4, y - 4, 8, 8); const right = x < cx + R * 0.45; g.textAlign = right ? 'left' : 'right'; g.lineWidth = 3; g.strokeStyle = 'rgba(5,5,5,.8)'; const t = P.SITES[s].name, ty = y + (s === 'arizona' ? -7 : s === 'mexico' ? 14 : 4); g.strokeText(t, x + (right ? 9 : -9), ty); g.fillStyle = up ? '#ededed' : '#a3a3a3'; g.fillText(t, x + (right ? 9 : -9), ty); }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('The Earth, seen from M87', 10, 18);
      // map of pairs
      const ox = tall ? 0 : w / 2, oy = tall ? h / 2 : 0, ux = ox + half[0] / 2, uy = oy + half[1] / 2 + 8, k = R / 9; g.strokeStyle = '#2e2e2e'; g.lineWidth = 1;
      for (const q of [3, 6, 9]) { g.beginPath(); g.arc(ux, uy, q * k, 0, TAU); g.stroke(); } g.beginPath(); g.moveTo(ux - R, uy); g.lineTo(ux + R, uy); g.moveTo(ux, uy - R); g.lineTo(ux, uy + R); g.stroke();
      for (const p of data.values()) { g.fillStyle = p.flat ? EAST : NORTH; const x = p.u * k, y = p.v * k; g.fillRect(ux + x - 1.2, uy - y - 1.2, 2.4, 2.4); g.fillRect(ux - x - 1.2, uy + y - 1.2, 2.4, 2.4); }
      g.fillStyle = '#fff'; for (const [a, b] of pairs) { const [u, v] = P.baseline(a, b, hour); g.fillRect(ux + u * k - 3, uy - v * k - 3, 6, 6); g.fillRect(ux - u * k - 3, uy + v * k - 3, 6, 6); }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Pairs so far', ox + 10, oy + 18); g.textAlign = 'center'; for (const q of [3, 6, 9]) { g.lineWidth = 4; g.strokeStyle = '#050505'; const x = ux + q * k * 0.707, y = uy + q * k * 0.707 + 4; g.strokeText(q, x, y); g.fillText(q, x, y); }
      if (tall) { g.strokeStyle = '#2e2e2e'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke(); }
    },
    drag(p) { if (p.type === 'down') drag0 = [p.x, hour]; else if (p.type === 'move' && drag0 && !running) turn.set(Math.max(0, Math.min(P.HOURS, drag0[1] + (p.x - drag0[0]) / p.w * 16))); },
    caption: 'Two stations give one point on the map of pairs: the line between them as M87 sees it, in billions of wavelengths, and its mirror image. Drag to turn the Earth.',
  });

  const plot = ui.plot({ x: 'Distance, billions of wavelengths', y: 'Strength', ratio: 3, minHeight: 250, xlim: [0, 9], ylim: [0.004, 1.5], ylog: true,
    label: 'Strength of the common signal against distance between stations',
    series: () => { const all = points(), f = (flat) => all.filter((p) => p.flat === flat || p.q < 0.1 && flat).map((p) => [p.q, p.amp]); return [{ name: 'East to west', points: f(true), dots: true, line: false, color: EAST }, { name: 'Other pairs', points: f(false), dots: true, line: false, color: NORTH }, { name: 'Your ring', points: curve, color: '#ededed' }]; } });
  plot.figure.append(ui.el('figcaption', { textContent: '1 means that the pair receives everything in common. Distance is between the two stations as M87 sees them. Fit the blue points first: they fall deepest.' }));

  const small = document.createElement('canvas');
  const view = ui.canvas({
    ratio: 2.9, minHeight: 350, label: 'Image rebuilt from the pairs, and mass scale', caption: 'The image is in false colour and shows brightness at 1.3 mm wavelength; north is up, east is left. The dashed circle is your ring. The bars give the range of each weighing.',
    draw(g, w, h) {
      const tall = w < 620, S = tall ? Math.min(w - 20, h - 142) : h - 16, x0 = tall ? (w - S) / 2 : 8, y0 = 8; g.fillStyle = '#000'; g.fillRect(x0, y0, S, S);
      if (picture) {
        const N = picture.N, top = Math.max(...picture.I); small.width = small.height = N; const c = small.getContext('2d'), im = c.createImageData(N, N); for (let i = 0; i < N * N; i++) { const [r, q, b] = heat(picture.I[i] / top); im.data.set([r, q, b, 255], 4 * i); } c.putImageData(im, 0, 0); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(small, x0, y0, S, S);
        const k = S / (N * picture.pixel); g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.2; g.setLineDash([4, 4]); g.beginPath(); g.arc(x0 + S / 2, y0 + S / 2, size.value / 2 * k, 0, TAU); g.stroke(); g.setLineDash([]);
      } else { g.fillStyle = '#6f6f6f'; g.textAlign = 'center'; g.fillText('No image yet', x0 + S / 2, y0 + S / 2 + 4); }
      g.strokeStyle = '#2e2e2e'; g.lineWidth = 1; g.strokeRect(x0, y0, S, S);
      // weighings
      const L = tall ? 74 : x0 + S + 100, W = w - L - 24, T = tall ? S + 18 : h * 0.2, B = h - 40, X = (m) => L + m / 10 * W, n = tall ? 13 : 13; g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      for (let m = 0; m <= 10; m += 2) { g.strokeStyle = '#2e2e2e'; g.beginPath(); g.moveTo(X(m), T); g.lineTo(X(m), B); g.stroke(); g.fillText(m, X(m), B + 16); } g.fillText('Mass, billions of suns', L + W / 2, B + 33);
      const rows = [['From stars', 6.2, 1.1, 0.6], ['From gas', 3.5, 0.9, 0.3]], st = result(), mm = st && P.mass(st.d), ee = st && mm * Math.hypot(st.err / st.d, 0.4 / 11, 0.8 / 16.8); if (st) rows.push(['Your ring', mm, ee, ee]);
      rows.forEach(([t, m, a, b], i) => { const y = T + (i + 0.5) * (B - T) / 3; g.fillStyle = i === 2 ? '#ededed' : '#a3a3a3'; g.textAlign = 'right'; g.fillText(t, L - 8, y + 4); g.fillRect(X(m - b), y - n / 2, X(m + a) - X(m - b), n); g.fillStyle = '#050505'; g.fillRect(X(m) - 1, y - n / 2, 2, n); });
    },
  });

  ui.heading('Stations', 'Each one needs M87 at least 15 degrees above its horizon. Chile and Hawaii each have two stations close together, which see the whole signal in common.');
  const box = ui.el('div', { className: 'row' }); const tg = {};
  for (const s of IDS) { const c = ui.el('input', { type: 'checkbox', checked: on[s], onchange: () => { on[s] = c.checked; main.redraw(); } }); tg[s] = c; box.append(ui.el('label', { style: 'margin-right:8px' }, c, P.SITES[s].name)); }
  const head = [...document.querySelectorAll('#panel h2')].at(-1); head.after(box);
  const turn = ui.slider({ label: 'Hours', min: 0, max: P.HOURS, step: 0.05, value: 0, format: (v) => `${v.toFixed(1)} h`, tip: 'The Earth turns 15 degrees an hour. Pairs are recorded as it turns.', onInput: (v) => { take(hour, v); hour = v; paint(); } });
  const run = ui.buttons({ 'Record the night': () => { if (turn.value >= P.HOURS - 0.01) { hour = 0; turn.set(0, true); } if (ui.calm) { turn.set(P.HOURS); finish(); } else { running = true; run['Record the night'].disabled = true; } }, 'New night': () => { rnd = ui.random(++seed * 13); gains = P.night(rnd); data.clear(); picture = null; noted = false; running = false; run['Record the night'].disabled = false; hour = 0; turn.set(0, true); paint(); view.redraw(); } }, { main: 'Record the night' });
  const count = ui.readout('Points recorded', 'A ring can be noted from 80 points on. Add stations if you have fewer.');
  ui.heading('Your ring', 'The curve a ring would give. The width shapes the curve beyond the first minimum, the diameter mostly sets where the minimum lies.');
  const uas = (v) => `${v.toFixed(1)} \u00b5as`;
  const size = ui.slider({ label: 'Diameter', min: 12, max: 75, step: 0.2, value: 24, format: uas, tip: 'Across the brightest line of the ring. One microarcsecond (\u00b5as) is a millionth of a second of arc.', onInput: () => model() });
  const wide = ui.slider({ label: 'Width', min: 4, max: 32, step: 0.5, value: 8, format: uas, tip: 'Thickness of the bright band, at half its brightness.', onInput: () => model() });
  const act = ui.buttons({ 'Rebuild the image': () => { picture = P.imager(points()); if (ui.calm) for (let k = 0; k < 160; k++) picture.step(); view.redraw(); }, 'Note this ring': () => { notes.push(size.value); book.add([notes.length, size.value.toFixed(1), wide.value.toFixed(1), chosen().length]); noted = true; done(); }, Clear: () => { notes = []; book.clear(); noted = false; done(); } }, { main: 'Note this ring' });
  const book = ui.table(['Night', 'Diameter, \u00b5as', 'Width, \u00b5as', 'Sites']);
  const mOut = ui.readout('Mass', 'Diameter divided by 11.0 gives the size set by gravity, GM/Dc\u00b2; the factor was found by the collaboration on simulated black holes. The distance is taken as 16.8 million parsecs (55 million light years).');
  ui.heading('Which earlier weighing holds?'); let pick = null;
  const verdict = ui.choice({ options: { stars: 'The one from stars', gas: 'The one from gas' }, value: null, onChange: (k) => { pick = k; done(); } }), say = ui.text('');

  function result() { if (!notes.length) return null; const d = notes.reduce((a, b) => a + b) / notes.length, s = notes.length > 1 ? Math.sqrt(notes.reduce((a, b) => a + (b - d) ** 2, 0) / (notes.length - 1) / notes.length) : 0; return { d, err: Math.max(s, 2 / Math.sqrt(notes.length)) }; }
  function take(from, to) { if (to <= from) return; for (const p of P.scans(chosen(), from, to, gains, rnd)) if (!data.has(p.key)) { data.set(p.key, p); noted = false; } }
  function paint() { count(data.size ? String(data.size) : '-'); act['Rebuild the image'].disabled = data.size < 3; act['Note this ring'].disabled = noted || running || data.size < 80; main.redraw(); plot.redraw(); }
  function finish() { running = false; run['Record the night'].disabled = false; paint(); }
  function model() { curve = Array.from({ length: 121 }, (_, i) => [i * 0.075, Math.max(1e-3, Math.abs(P.ring(i * 0.075, size.value, wide.value)))]); plot.redraw(); view.redraw(); }
  function done() {
    const r = result(), m = r && P.mass(r.d); act.Clear.disabled = !notes.length; act['Note this ring'].disabled = noted || data.size < 80;
    mOut(r ? `${m.toFixed(1)} billion suns` : '-'); if (r) ui.answer(r.d, r.err);
    const [lo, hi] = pick === 'gas' ? [3.2, 4.4] : [5.6, 7.3], e = r && m * Math.hypot(r.err / r.d, 0.4 / 11, 0.8 / 16.8);
    say.textContent = !pick ? '' : !r ? 'Note a ring first.' : m + e >= lo && m - e <= hi ? 'Your ring agrees with it.' : `Your ring does not: ${m.toFixed(1)} against a range of ${lo} to ${hi}.`; view.redraw();
  }
  let last = 0, before = 0;
  ui.loop((_, now) => {
    const dt = Math.min(0.3, now - before); before = now;
    if (running) { turn.set(Math.min(P.HOURS, hour + dt * 1.8)); if (hour >= P.HOURS - 0.01) finish(); }
    if (picture && picture.steps < 160) { for (let k = 0; k < 2; k++) picture.step(); if (++last % 2 === 0 || picture.steps >= 160) view.redraw(); }
  });
  act.Clear.disabled = true; model(); paint();
}
