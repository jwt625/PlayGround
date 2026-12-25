import * as P from './bradley-1728.physics.js';

const TAU = 2 * Math.PI, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const date = (t) => { const d = new Date(Date.UTC(1727, 8, 7) + t * 864e5); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; };
const DRIFT = 9.3, FIELD = 32; // the star's motion across the view in arcsec per second (15 x cos 51.5 deg); half width of the view in arcsec

export default function (ui) {
  const base = Date.now() % 1e6, night = (t, k) => ui.random(base * 7 + t * 131 + k);
  const zero = (ui.random(base)() - 0.5) * 12, air = ui.random(base + 1);
  let day = 0, east = -FIELD - 4, tx = 0, ty = 0, glow = 1, taken = null, notes = [];
  const cloudy = (t) => t > 0 && night(t, 1)() < 0.35;
  // where the star stands on the scale that night; the nightly scatter is what the air does to a whole passage
  const place = (t) => zero + P.shift(t) + 0.8 * clamp(night(t, 2).normal(), -2.5, 2.5);

  const field = Array.from({ length: 70 }, (_, i) => { const r = ui.random(900 + i); return [r(), r(), r()]; });
  const view = ui.canvas({
    ratio: 1.95, minHeight: innerWidth < 640 ? 560 : 450, label: 'View through the zenith telescope, and the Earth on its orbit with the telescope leaning forward',
    caption: 'Round view: 64 arcseconds wide, star moving at its true pace. Drag up or down to turn the screw. Below or beside it: the Earth on its orbit; lean and wander are drawn thousands of times too large. Small circle: the star\u2019s place seen from below, north up.',
    draw(g, w, h) {
      const small = w < 600, r = small ? Math.min(w * 0.36, h * 0.24) : Math.min(h / 2 - 14, w * 0.24), cx = small ? w / 2 : r + 14, cy = small ? r + 8 : h / 2, k = r / FIELD;
      view.k = k;
      g.save(); g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.clip();
      const cl = cloudy(day); g.fillStyle = cl ? '#15161a' : '#07080c'; g.fillRect(cx - r, cy - r, 2 * r, 2 * r);
      if (cl) { for (const [a, b, c] of field.slice(0, 16)) { const x = cx - r + 2 * r * ((a + performance.now() / 9e4) % 1), y = cy - r + 2 * r * b, q = r * (0.3 + 0.5 * c), gr = g.createRadialGradient(x, y, 0, x, y, q); gr.addColorStop(0, 'rgba(90,94,104,.16)'); gr.addColorStop(1, 'rgba(90,94,104,0)'); g.fillStyle = gr; g.fillRect(x - q, y - q, 2 * q, 2 * q); } }
      else {
        const y = cy - (place(day) - screw.value + ty) * k, x = cx + (east + tx) * k, s = 16 + r * 0.05, gr = g.createRadialGradient(x, y, 0, x, y, s);
        gr.addColorStop(0, `rgba(255,248,232,${glow})`); gr.addColorStop(0.15, `rgba(255,240,214,${glow})`); gr.addColorStop(0.28, `rgba(255,220,176,${0.3 * glow})`); gr.addColorStop(1, 'rgba(255,200,140,0)');
        g.fillStyle = gr; g.fillRect(x - s, y - s, 2 * s, 2 * s);
      }
      for (const [t, v] of notes) { const y = cy - (v - screw.value) * k; g.fillStyle = t === day ? 'rgba(255,236,206,.34)' : 'rgba(255,236,206,.13)'; g.fillRect(cx - r, y - 1, 2 * r, 2); }
      // the wire
      g.strokeStyle = cl ? '#3c3c3c' : '#8a8a8a'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(cx - r, cy); g.lineTo(cx + r, cy); g.stroke();
      g.strokeStyle = '#3c3c3c'; g.lineWidth = 1; g.beginPath(); g.moveTo(cx, cy - r); g.lineTo(cx, cy + r); g.stroke();
      if (cl) { g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText('Cloud', cx, cy - 12); }
      // the screw's scale at the edge of the view
      g.fillStyle = '#8a8a8a'; g.strokeStyle = '#6a6a6a'; g.textAlign = 'left';
      for (let v = Math.ceil((screw.value - 26) / 2) * 2; v <= screw.value + 26; v += 2) { const y = cy - (v - screw.value) * k, e = Math.sqrt(Math.max(0, r * r - (y - cy) ** 2)), l = v % 10 ? 6 : 13; g.beginPath(); g.moveTo(cx - e, y); g.lineTo(cx - e + l, y); g.stroke(); if (v % 10 === 0 && Math.abs(y - cy) > 9) g.fillText(String(v), cx - e + 17, y + 4); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; if (!small) { g.fillText('North', cx + 7, cy - r + 20); g.fillText('South', cx + 7, cy + r - 12); }

      // orbit, seen from north of its plane; September at the right, the Earth going round against the clock
      const x0 = small ? 6 : cx + r + 14, W = w - x0 - 8, ox = x0 + W * (small ? 0.48 : 0.46), oy = small ? h - 66 : h * 0.76, a = Math.min(W * (small ? 0.34 : 0.38), 190), q = 0.34, f = P.phase(day);
      const at = (p) => [ox + a * Math.cos(p), oy - a * q * Math.sin(p)];
      const now = ui.calm ? 0.3 : performance.now() / 1000, high = small ? 2 * r + 24 : 8;
      for (const [u, v, z] of field) { const px = ox + (u * 2 - 1) * a * 1.12, floor = oy + (v * 2 - 1) * a * q, fall = floor - high, y = high + ((now * 0.09 + z) % 1) * fall; g.fillStyle = `rgba(255,232,186,${0.2 + 0.18 * (1 - v)})`; g.fillRect(px, y, 1, Math.min(12, floor - y)); }
      g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.beginPath(); g.ellipse(ox, oy, a, a * q, 0, 0, TAU); g.stroke();
      g.fillStyle = '#ffe6ae'; g.beginPath(); g.arc(ox, oy, 7, 0, TAU); g.fill();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Sun', ox, oy + 21);
      for (const [t, l] of [[0, 'Sep'], [91.3, 'Dec'], [182.6, 'Mar'], [273.9, 'Jun']]) { const [x, y] = at(P.phase(t)); g.fillStyle = '#6a6a6a'; g.fillRect(x - 1.5, y - 1.5, 3, 3); g.fillStyle = '#8a8a8a'; g.textAlign = l === 'Sep' ? 'left' : l === 'Mar' ? 'right' : 'center'; g.fillText(l, x + (l === 'Sep' ? 9 : l === 'Mar' ? -9 : 0), y + (l === 'Jun' ? 18 : l === 'Dec' ? -7 : 4)); }
      const L = small ? 74 : h * 0.33, tube = (p, colour, lw) => {
        const [bx, by] = at(p), ux = -Math.sin(p), uy = -q * Math.cos(p), hx = bx + ux * 0.36 * L, hy = by - L + uy * 0.36 * L, nl = Math.hypot(by - hy, hx - bx), wx = (by - hy) / nl * 7, wy = (hx - bx) / nl * 7;
        g.strokeStyle = colour; g.lineWidth = lw; g.beginPath(); g.moveTo(bx + wx, by + wy); g.lineTo(hx + wx, hy + wy); g.lineTo(hx - wx, hy - wy); g.lineTo(bx - wx, by - wy); g.stroke();
      };
      for (const [t] of notes) if (t !== day) tube(P.phase(t), '#4a4a4a', 1);
      const [ex, ey] = at(f), vx = -Math.sin(f), vy = -q * Math.cos(f);
      // light coming straight down
      g.fillStyle = '#ffe6ae'; for (let i = 0; i < 5; i++) { const u = ((now * 0.32 + i / 5) % 1), y = ey - L * 1.42 * (1 - u); g.globalAlpha = Math.min(1, 4 * u); g.fillRect(ex - 1.5, y - 5, 3, 10); } g.globalAlpha = 1;
      // the telescope leans the way the Earth moves
      tube(f, '#ededed', 1.5);
      g.fillStyle = '#5d86ad'; g.beginPath(); g.arc(ex, ey, 7, 0, TAU); g.fill();
      const mx = ex + vx * 44, my = ey + vy * 44, ang = Math.atan2(vy, vx); g.strokeStyle = g.fillStyle = ui.COLORS[0]; g.lineWidth = 2; g.beginPath(); g.moveTo(ex + vx * 10, ey + vy * 10); g.lineTo(mx, my); g.stroke(); g.beginPath(); g.moveTo(mx + 5 * Math.cos(ang), my + 5 * Math.sin(ang)); g.lineTo(mx - 6 * Math.cos(ang - 0.6), my - 6 * Math.sin(ang - 0.6)); g.lineTo(mx - 6 * Math.cos(ang + 0.6), my - 6 * Math.sin(ang + 0.6)); g.fill();

      // where the star stands in the sky, north up
      const s = small ? 30 : Math.min(50, h * 0.11), sx = small ? w - 60 : w - s - 34, sy = small ? 2 * r + 66 : s + 34;
      g.fillStyle = '#050505'; g.beginPath(); g.arc(sx, sy, s, 0, TAU); g.fill(); g.fillRect(sx - 52, sy + s + 4, 104, 18);
      g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.ellipse(sx, sy, s, s * P.SIN_LAT, 0, 0, TAU); g.moveTo(sx - 4, sy); g.lineTo(sx + 4, sy); g.moveTo(sx, sy - 4); g.lineTo(sx, sy + 4); g.stroke();
      g.fillStyle = '#fff3d6'; g.beginPath(); g.arc(sx - s * vx, sy - s * P.SIN_LAT * Math.cos(f), 4, 0, TAU); g.fill();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Place in the sky', sx - (small ? 4 : 0), sy + s + 18); g.fillStyle = '#cfcfcf'; g.textAlign = small ? 'left' : 'left'; g.fillText(date(day), x0 + 4, small ? 2 * r + 34 : 26);
    },
    grab: (p) => { const small = p.w < 600, r = small ? Math.min(p.w * 0.36, p.h * 0.24) : Math.min(p.h / 2 - 14, p.w * 0.24); return Math.hypot(p.x - (small ? p.w / 2 : r + 14), p.y - (small ? r + 8 : p.h / 2)) < r; },
    drag(p) { if (p.type === 'move') screw.set(clamp(screw.value + (p.y - view.py) / view.k, -34, 34)); view.py = p.y; },
  });

  const curve = ui.plot({ x: 'Days after 7 September 1727', y: 'Scale, arcsec, north up', ratio: 3, minHeight: 210, xlim: [-8, 374], ylim: () => [Math.floor(zero / 5) * 5 - 30, Math.floor(zero / 5) * 5 + 35],
    series: () => { const s = [{ points: notes, dots: true, line: false, color: ui.COLORS[0], name: notes.length ? 'Your readings' : '' }]; if (notes.length > 2) { const c = P.compare(notes, half.value, cause.value); s.push({ name: cause.value === 'motion' ? 'Motion of the Earth' : 'Parallax', color: ui.COLORS[1], points: Array.from({ length: 95 }, (_, i) => [i * 4 - 4, c.zero + half.value * P.shape(i * 4 - 4, cause.value)]) }); } return s; } });

  ui.heading('Night', 'The star passes nearly overhead once a day. Dates are those of the letter, in the calendar then used in England. The passage repeats until you go on.');
  const nights = ui.slider({ label: 'Date', min: 0, max: 366, step: 1, value: 0, format: date, onInput(v) { day = Math.round(v); restart(); } });
  ui.buttons({ 'Four weeks on, next clear night': () => { let t = day + 28; if (t > 366) t = 366; while (cloudy(t) && t < 366) t++; nights.set(t); }, 'Next night': () => nights.set(Math.min(366, day + 1)) });
  ui.heading('Telescope');
  const screw = ui.slider({ label: 'Screw', min: -34, max: 34, step: 0.1, value: clamp(Math.round(zero + 11), -34, 34), format: (v) => v.toFixed(1) + '\u2033', tip: 'Tips the telescope north or south. Set it so that the star runs along the wire. The zero of the scale is arbitrary: only the change through the year counts. Bradley trusted his settings to half an arcsecond.' });
  const nb = ui.buttons({ 'Star is on the wire: note it': () => { const i = notes.findIndex((n) => n[0] === day); if (i >= 0) notes.splice(i, 1); notes.push([day, screw.value]); notes.sort((p, q) => p[0] - q[0]); paint(); }, Clear: () => { notes = []; paint(); } }, { main: 'Star is on the wire: note it' });
  const count = ui.readout('Nights noted', 'Noting the same night again replaces the reading.'), span = ui.readout('Lowest to highest');

  ui.heading('Why does it move?', 'Parallax: the star is seen from different places on the orbit. It would stand farthest south in December and farthest north in June.\nMotion of the Earth: the telescope is carried along while the light comes down, so it must lean forward, and the direction of the lean turns through the year.');
  const cause = ui.choice({ options: { parallax: 'Parallax', motion: 'Motion of the Earth' }, value: 'parallax', onChange: () => paint() });
  const half = ui.slider({ label: 'Half range', min: 10, max: 30, step: 0.1, value: 12, format: (v) => v.toFixed(1) + '\u2033', tip: 'Size of the curve. Its height is placed for you. The best size leaves the smallest misfit.', onInput: () => paint() });
  const misfit = ui.readout('Misfit', 'Typical distance of a reading from the curve. The air alone gives about one arcsecond.');
  const ratio = ui.readout('Light / Earth', 'How many times faster light is than the Earth on its orbit. The half range is first divided by 0.966, because this star is not quite at the pole of the orbit.');
  const kms = ui.readout('Speed of light', 'With today\u2019s distance to the Sun, 149.6 million km. Bradley did not need it: he gave the ratio and the time.');
  const ab = ui.buttons({ 'Curve fits: take this size': () => { taken = half.value; const c = P.compare(notes, taken, 'motion'), r = P.result(taken); ui.answer(r.time, Math.max(P.halfError(notes, c.rms), 0.1) / taken * r.time); } }, { main: 'Curve fits: take this size' });

  function paint() {
    count(String(notes.length)); const y = notes.map((n) => n[1]); span(notes.length > 1 ? (Math.max(...y) - Math.min(...y)).toFixed(1) + '\u2033' : '-');
    const on = notes.length > 2, m = cause.value === 'motion', r = P.result(half.value); misfit(on ? P.compare(notes, half.value, cause.value).rms.toFixed(2) + '\u2033' : 'needs three nights');
    ratio(on && m ? ui.num(Math.round(r.ratio / 10) * 10, 5) : '-'); kms(on && m ? ui.num(P.AU_KM / r.time, 4) + ' km/s' : '-');
    ab['Curve fits: take this size'].disabled = notes.length < 6 || !m; nb.Clear.disabled = !notes.length; curve.redraw();
  }
  function restart() { east = -FIELD - 3; nb['Star is on the wire: note it'].disabled = cloudy(day); }
  restart(); paint();
  ui.loop((dt) => {
    east += DRIFT * dt; if (east > FIELD + 6) east = -FIELD - 3;
    const s = Math.sqrt(dt / 0.09), d = Math.max(0, 1 - dt / 0.09);
    tx = tx * d + 0.7 * s * air.normal(); ty = ty * d + 0.7 * s * air.normal(); glow = clamp(glow + (0.86 - glow) * dt * 8 + 0.9 * Math.sqrt(dt) * air.normal() * 0.6, 0.45, 1);
    view.redraw();
  });
}
