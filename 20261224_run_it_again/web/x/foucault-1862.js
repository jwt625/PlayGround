import * as P from './foucault-1862.physics.js';

const TAU = 2 * Math.PI, clamp = (v, a, b) => Math.max(a, Math.min(b, v)), N = 380;
const OUT = '255,226,160', BACK = '231,102,36';

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), friction = 1 + (rnd() - 0.5) * 0.016, first = -0.36 + (rnd() - 0.5) * 0.08; // mm, first line at rest
  let n = 0, wander = 0, tooth = 0, shake = 0, shakeAim = 0, wide = 0.66, u = 0, shown = 0;
  const pic = document.createElement('canvas'); pic.width = pic.height = N;
  const pg = pic.getContext('2d'), im = pg.createImageData(N, N), lum = new Float32Array(N), gap = new Float32Array(N), phase = new Float32Array(160);
  const r = () => dist.value + distFine.value / 1000;
  const line = () => first + P.shift(n, r()) * 1e3 + shake; // mm, where the first line stands now
  const mid = () => (wide > 0.3 ? 0 : wire.value);

  /** What the eye sees: the ruled image, cut at the lower edge by the toothed disc, lit once in every turn of the mirror. */
  function paint() {
    const x0 = line(), c = mid(), st = 2 * wide / N, bright = n < 1 ? 1 : 0.72;
    for (let i = 0; i < N; i++) {
      const x = c - wide + (i + 0.5) * st, k = Math.max(0, Math.round((x0 - x) / 0.1)), q = (x - (x0 - k * 0.1)) / 0.013;
      lum[i] = bright * (1 - 0.93 * Math.exp(-q * q / 2));
    }
    // each flash shows the teeth in one place; the eye adds up the flashes of about a twentieth of a second
    const flashes = n < 30 ? 0 : clamp(Math.round(n / 20), 2, 24), step = n > 1 ? P.toothStep(n) : 0, pitch = 0.22, top = 0.76, rim = 0.88;
    for (let j = 0; j < N; j++) {
      const f = j / N, inTeeth = f > top && f < rim, half = 0.17 + 0.13 * (f - top) / (rim - top);
      if (inTeeth) for (let b = 0; b < 160; b++) { let s = 0; if (!flashes) s = 1 - 2 * half; else for (let m = 0; m < flashes; m++) { let p = b / 160 - tooth + m * step; p -= Math.floor(p); s += clamp((Math.abs(p - 0.5) - half) * 16 + 0.5, 0, 1); } phase[b] = flashes ? s / flashes : s; }
      for (let i = 0; i < N; i++) {
        let v = lum[i]; if (f >= rim) v = 0; else if (inTeeth) { let p = (c - wide + (i + 0.5) * st) / pitch; p -= Math.floor(p); v *= phase[(p * 160) | 0]; }
        const o = 4 * (j * N + i); im.data[o] = 18 + 232 * v; im.data[o + 1] = 16 + 212 * v; im.data[o + 2] = 13 + 160 * v; im.data[o + 3] = 255;
      }
    }
    pg.putImageData(im, 0, 0);
  }

  const view = ui.canvas({
    ratio: 1.95, minHeight: innerWidth < 640 ? 600 : 450, label: 'View in the microscope, and a plan of the apparatus with the path of the light',
    caption: 'Round view: the ruled target seen in the microscope, with the toothed disc along the lower edge. Plan of the apparatus, not to scale; light is slowed down and the turn of the mirror enlarged. Drag the target.',
    draw(g, w, h) {
      const small = w < 600, R = small ? Math.min(w * 0.36, h * 0.225) : Math.min(h / 2 - 14, w * 0.24), cx = small ? w / 2 : R + 14, cy = small ? R + 8 : h / 2, X = (x) => cx + (x - mid()) / wide * R;
      view.lens = { cx, cy, R };
      paint(); g.save(); g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.clip(); g.imageSmoothingQuality = 'high'; g.drawImage(pic, cx - R, cy - R, 2 * R, 2 * R);
      const wx = X(wire.value); g.strokeStyle = ui.COLORS[0]; g.lineWidth = 1.5; g.beginPath(); g.moveTo(wx, cy - R); g.lineTo(wx, cy - R * 0.32); g.moveTo(wx, cy + R * 0.12); g.lineTo(wx, cy + R * 0.5); g.stroke();
      const fx = X(line()); if (wide > 0.3 && Math.abs(fx - cx) < R) { g.textAlign = fx > cx + R * 0.35 ? 'right' : 'left'; const t = 'First line', tw = g.measureText(t).width, lx = fx > cx + R * 0.35 ? fx - 8 : fx + 8; g.fillStyle = 'rgba(8,8,8,.86)'; g.fillRect(g.textAlign === 'right' ? lx - tw - 4 : lx - 4, cy - R * 0.62 - 13, tw + 8, 19); g.fillStyle = '#ededed'; g.fillText(t, lx, cy - R * 0.62 + 1); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke();

      // plan of the apparatus
      const x0 = small ? 8 : cx + R + 22, W = w - x0 - 10, y0 = small ? 2 * R + 26 : 10, H = h - y0 - 8, px = (f) => x0 + f * W, py = (f) => y0 + f * H;
      const M = [px(0.84), py(0.73)], S = W * 0.62, tx = M[0] - r() * S, plate = tx + W * 0.09, spin = n > 1;
      const C = [[0.9, 0.08], [0.68, 0.46], [0.54, 0.08], [0.36, 0.46], [0.2, 0.08]].map(([a, b]) => [px(a), py(b)]);
      view.bench = { m: M[0], S, tx, y: M[1] };
      // the ruler
      const yr = py(0.86); g.strokeStyle = '#6a6a6a'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.beginPath(); g.moveTo(M[0] - 1.25 * S, yr); g.lineTo(M[0], yr); for (let q = 0; q <= 25; q++) { const x = M[0] - q * 0.05 * S; g.moveTo(x, yr); g.lineTo(x, yr + (q % 5 ? 4 : 8)); } g.stroke();
      for (const q of [0, 0.5, 1]) g.fillText(q ? String(q) : '0', M[0] - q * S, yr + 22); g.fillText('Metres from the turning mirror', M[0] - 0.62 * S, yr + 38);
      // path of the light; the returned part leaves the turned mirror at a small angle
      const off = P.shift(n, r()) * 1e3 / 0.7 * 17, way = [[tx, M[1]], M, ...C], lens = M[0] - S * 0.16;
      const path = (pts, col, lw) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.stroke(); };
      path([[px(0) - 6, M[1]], [tx, M[1]]], `rgba(${OUT},.85)`, 3); path(way, `rgba(${OUT},${spin ? 0.3 : 0.7})`, 2);
      const at = (q) => M[1] + off * (M[0] - q) / (M[0] - tx), scope = [plate, M[1] - H * 0.12], k0 = off / (M[0] - tx), xp = (plate + k0 * M[0]) / (1 + k0), yp = at(xp);
      path([M, [xp, yp]], `rgba(${BACK},.85)`, 2); path([[xp, yp], [xp, scope[1]]], `rgba(${BACK},.85)`, 2);
      // pulses: out along the path, back again, then into the microscope
      if (spin) {
        const seg = [[[tx, M[1]], M, 1], ...C.map((p, i) => [i ? C[i - 1] : M, p, 4])], back = [...seg.slice(1)].reverse().map(([a, b, l]) => [b, a, l]); back.push([M, [xp, yp], 0.9], [[xp, yp], [xp, scope[1]], 0.4]);
        const all = [...seg, ...back], len = all.reduce((s, q) => s + q[2], 0);
        for (let k = 0; k < 7; k++) { let s = u * len - k * 0.13; if (s < 0) continue; let i = 0; while (i < all.length && s > all[i][2]) s -= all[i++][2]; if (i >= all.length) continue; const [a, b, l] = all[i], f = s / l, onBack = i >= seg.length + C.length; g.fillStyle = `rgba(${onBack ? '255,150,80' : '255,246,220'},${1 - k / 7})`; g.beginPath(); g.arc(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, 4.2 - k * 0.4, 0, TAU); g.fill(); }
      }
      // concave mirrors
      C.forEach((c, i) => { const prev = i ? C[i - 1] : M, next = C[i + 1] ?? prev, a = Math.atan2((prev[1] - c[1]) / Math.hypot(prev[0] - c[0], prev[1] - c[1]) + (next[1] - c[1]) / Math.hypot(next[0] - c[0], next[1] - c[1]), (prev[0] - c[0]) / Math.hypot(prev[0] - c[0], prev[1] - c[1]) + (next[0] - c[0]) / Math.hypot(next[0] - c[0], next[1] - c[1])); const q = 46; g.strokeStyle = '#cfcfcf'; g.lineWidth = 4; g.beginPath(); g.arc(c[0] + q * Math.cos(a), c[1] + q * Math.sin(a), q + 2, a + Math.PI - 0.34, a + Math.PI + 0.34); g.stroke(); });
      // turning mirror: faces the first concave mirror when a pulse arrives, a little further on when it comes back
      const d1 = Math.atan2(C[0][1] - M[1], C[0][0] - M[0]), face = (d1 - Math.PI) / 2, t1 = 1 / 43.3, t2 = 41.5 / 43.3;
      const a = face + (!spin ? 0 : u < t1 ? 0.1 * (t1 - u) / t1 : u < t2 ? -0.12 * (u - t1) / (t2 - t1) * n / 400 : -0.12 * n / 400), nx = Math.cos(a), ny = Math.sin(a);
      g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.arc(M[0], M[1], 20, 0, TAU); g.stroke(); g.strokeStyle = '#ededed'; g.lineWidth = 4; g.beginPath(); g.moveTo(M[0] - ny * 16, M[1] + nx * 16); g.lineTo(M[0] + ny * 16, M[1] - nx * 16); g.stroke();
      // lens, glass plate, target, microscope
      g.strokeStyle = '#9fb9c4'; g.lineWidth = 1.5; g.beginPath(); g.ellipse(lens, M[1], 4, 17, 0, 0, TAU); g.stroke(); g.beginPath(); g.moveTo(plate - 13, M[1] - 13); g.lineTo(plate + 17, M[1] + 17); g.stroke();
      g.fillStyle = '#cfcfcf'; g.fillRect(tx - 3, M[1] - 22, 6, 16); g.fillRect(tx - 3, M[1] + 6, 6, 16); g.fillStyle = '#ededed'; for (let q = -5; q <= 5; q += 2.5) g.fillRect(tx - 3, M[1] + q, 6, 1);
      g.strokeStyle = '#cfcfcf'; g.lineWidth = 1.3; g.strokeRect(scope[0] - 9, scope[1] - 26, 26, 26); g.strokeRect(scope[0] - 4, scope[1] - 38, 16, 12);
      g.beginPath(); g.moveTo(tx, M[1] + 24); g.lineTo(tx, yr); g.strokeStyle = '#8a8a8a'; g.stroke();
      g.fillStyle = '#a3a3a3'; const room = scope[0] - 92 > x0; g.textAlign = room ? 'right' : 'left'; g.fillText('Microscope', scope[0] + (room ? -15 : 24), scope[1] - 10); g.textAlign = 'center'; g.fillText('Target', Math.max(tx, x0 + 20), M[1] - 28); g.textAlign = 'left'; if (tx - px(0) > 62) g.fillText('Sunlight', px(0), M[1] + 18);
      g.textAlign = 'center'; g.fillText('Lens', lens, M[1] + (small ? -24 : 32)); g.textAlign = 'right'; g.fillText('Turning mirror', px(1) + 4, M[1] + 34); g.fillText('Five concave mirrors', px(0.84), py(0.03) + 2 - (small ? 4 : 0));
    },
    drag(p) {
      const L = view.lens, b = view.bench;
      if (p.type === 'down') view.mode = Math.hypot(p.x - L.cx, p.y - L.cy) < L.R ? 'wire' : Math.abs(p.x - b.tx) < 40 && Math.abs(p.y - b.y) < 70 ? 'target' : null;
      if (p.type === 'move' && view.mode === 'wire') wire.set(clamp(wire.value + (wide > 0.3 ? 1 : -1) * (p.x - view.px) / L.R * wide, -0.6, 0.1));
      if (p.type === 'move' && view.mode === 'target') { distFine.set(0, true); dist.set(clamp((b.m - p.x) / b.S, 0.8, 1.2)); }
      view.px = p.x;
    },
  });

  ui.heading('Microscope', 'The target is ruled with lines a tenth of a millimetre apart. The light that comes back forms an image of it here.');
  const wire = ui.slider({ label: 'Wire', min: -0.6, max: 0.1, step: 0.001, value: -0.2, format: (v) => (v + 0.6).toFixed(3) + ' mm', tip: 'Set it on the first line while the mirror is at rest, then leave it alone.' });
  ui.choice({ options: { 0.66: 'Wide view', 0.14: 'Close view' }, value: '0.66', onChange(v) { wide = +v; } });
  ui.heading('Turning mirror', 'A small air turbine drives the mirror. A clock turns a toothed disc so that 400 teeth pass each second. Each turn of the mirror lights the disc once, so at 400 turns a second every flash finds a tooth in the place of the one before, and the teeth seem to stand still.');
  const air = ui.slider({ label: 'Air pressure', min: 0, max: 36, step: 0.1, value: 0, format: (v) => v.toFixed(1) + ' cm', tip: 'Height of the water column that measures the pressure of the air. Foucault kept it at 30 cm.' });
  const airFine = ui.slider({ label: 'Fine', min: -0.8, max: 0.8, step: 0.002, value: 0, format: (v) => v.toFixed(3) + ' cm' });
  ui.buttons({ 'Shut the air': () => { air.set(0); airFine.set(0); } });
  const rough = ui.readout('Mirror, roughly', 'To the nearest ten turns a second. An addition, to help you find the right place. The teeth also stand still at 200 turns a second.'), teeth = ui.readout('Teeth');
  ui.heading('Target', 'The image shifts in proportion to this distance. Foucault did not trust his micrometer to measure the shift, so he fixed the shift at seven lines and measured the distance instead.');
  const dist = ui.slider({ label: 'Distance', min: 0.8, max: 1.2, step: 0.001, value: 0.86, format: (v) => v.toFixed(3) + ' m' });
  const distFine = ui.slider({ label: 'Fine', min: -15, max: 15, step: 0.5, value: 0, format: (v) => v.toFixed(1) + ' mm' });
  const vals = [], book = ui.table(['Distance, m', 'Speed, km/s']);
  const b = ui.buttons({ 'Seven lines, teeth still: note it': () => {
    const d = r(), v = P.speed(P.RATE, d, 7 * P.RULING) / 1e3; vals.push(v); book.add([d.toFixed(4), ui.num(Math.round(v), 6)]);
    const m = vals.reduce((p, q) => p + q, 0) / vals.length; const sd2 = vals.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, vals.length - 1);
    ui.answer(m, Math.hypot(Math.sqrt(sd2 / vals.length), m * 0.001 / 0.7)); // the wire is set once, to about a micrometre, and shared by all readings
    sun(ui.num(P.sunDistance(m * 1e3) / 1e9, 4) + ' million km'); b.Clear.disabled = false;
  }, Clear: () => { vals.length = 0; book.clear(); sun('-'); b.Clear.disabled = true; } }, { main: 'Seven lines, teeth still: note it' });
  const note = b['Seven lines, teeth still: note it']; b.Clear.disabled = true;
  const sun = ui.readout('Distance to the Sun', 'The yearly wander of the stars, 20.45 arcseconds in the value Foucault used, gives the speed of the Earth as a share of the speed of light. With the length of the year that gives the size of the orbit.');

  ui.loop((dt, t) => {
    wander += (-wander / 20 + 4e-5 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3))) * dt;
    const want = P.RATE * friction * Math.sqrt(Math.max(0, air.value + (air.value > 0 ? airFine.value : 0)) / 30) * (1 + wander);
    n += (want - n) * Math.min(1, dt * 1.6); if (want === 0 && n < 1) n = 0;
    if (n > 1) { tooth += P.drift(n) * dt; tooth -= Math.floor(tooth); }
    shakeAim += (0.0016 * rnd.normal() - shakeAim) * Math.min(1, dt * 5); shake += (shakeAim - shake) * Math.min(1, dt * 8);
    u = ui.calm ? 0.5 : (u + dt / 6) % 1;
    if (t - shown > 0.2) { shown = t; const d = Math.abs(P.drift(n)); rough(n < 1 ? 'at rest' : Math.round(n / 10) * 10 + ' turns/s'); teeth(n < 30 ? 'a blur' : d < 0.15 ? 'still' : d < 8 ? (P.drift(n) > 0 ? 'creep right' : 'creep left') : 'a blur'); note.disabled = n < 300; }
    view.redraw();
  });
}
