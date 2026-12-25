import * as P from './ashkin-tweezers-1986.physics.js';

const TAU = 2 * Math.PI, UM = 1e-6, GOAL = 10, COUNT = 12, SLICE = 0.45; // seconds to hold, free beads, half thickness of the slice in um

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), narrow = matchMedia('(max-width:700px)').matches, [BLUE, ORANGE] = ui.COLORS;
  const wide = narrow ? 5.2 : 9, tall = narrow ? 5.6 : 5;                            // field, um
  let t, away = false, beads = [], held = null, since = 0, focus = [0, 0], aim = [0, 0], track = [], cloud = [], best = {}, glow = null, glowKey = '', beat = 0;
  const seed = () => { beads = Array.from({ length: COUNT }, () => [(rnd() - 0.5) * wide, (rnd() - 0.5) * 2 * SLICE, (rnd() - 0.5) * tall]); for (const b of beads) if (Math.abs(b[0] - focus[0]) < 1.2) b[0] = focus[0] + (rnd() < 0.5 ? -1 : 1) * (1.4 + 0.5 * rnd()); };
  const lay = (w, h) => ({ k: w / wide, X: (x) => w / 2 + x * w / wide, Y: (z) => h * 0.56 + z * w / wide });

  // the beam, painted once for each aperture and size
  function beamPicture(w, h) {
    const key = `${w} ${h} ${na.value.toFixed(3)}`; if (key === glowKey) return glow; glowKey = key;
    const W = Math.round(w / 1.5), H = Math.round(h * 0.8), c = ui.el('canvas', { width: W, height: 2 * H }), g = c.getContext('2d'), im = g.createImageData(W, 2 * H), k = w / wide / UM, q = P.trap(50e-9, 1, na.value);
    for (let j = 0; j < 2 * H; j++) for (let i = 0; i < W; i++) { const r = ((i - W / 2 + 0.5) * 1.5) / k, z = (j - H) * 1.5 / k, v = P.intensity(q, r * r, z), s = v < 1e-6 ? 0 : Math.max(0, 1 + Math.log10(v) / 3.4) ** 1.7, o = 4 * (j * W + i); im.data[o] = 60 * s + 150 * v * v; im.data[o + 1] = 235 * s + 20 * v; im.data[o + 2] = 110 * s + 110 * v * v; im.data[o + 3] = 255; }
    g.putImageData(im, 0, 0); return (glow = c);
  }
  const view = ui.canvas({
    ratio: 1.8, minHeight: narrow ? 430 : 430, label: 'Glass beads in water and a laser beam focused from above',
    caption: 'Side view of a thin slice of water. Drag the focus to a bead, or wait for one. Beads are drawn larger than they are, and dim ones are shown although the eye would see only those in the beam.',
    draw(g, w, h) {
      const G = lay(w, h), fx = G.X(focus[0]), fy = G.Y(focus[1]), c = beamPicture(w, h), dim = 0.45 + 0.55 * Math.min(1, Math.max(0, Math.log10(power.value) / 3.2));
      g.fillStyle = '#000'; g.fillRect(0, 0, w, h); g.globalAlpha = dim; g.globalCompositeOperation = 'lighter'; g.drawImage(c, fx - w / 2, fy - c.height * 0.75, w, c.height * 1.5); g.globalAlpha = 1; g.globalCompositeOperation = 'source-over';
      // objective and cover glass
      const top = 34, half = Math.min(w * 0.42, 1.5 * t.w0 / UM * G.k * Math.sqrt(1 + ((fy - top) / G.k * UM / t.zR) ** 2)); g.fillStyle = 'rgba(140,160,175,.16)'; g.fillRect(0, top, w, 12); g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.strokeRect(-1, top + 0.5, w + 2, 12);
      g.fillStyle = '#2b2b2b'; g.strokeStyle = '#8a8a8a'; g.beginPath(); g.moveTo(fx - half * 1.25, -2); g.lineTo(fx - half, 20); g.quadraticCurveTo(fx, 34, fx + half, 20); g.lineTo(fx + half * 1.25, -2); g.fill(); g.stroke();
      g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText('Objective', fx, 14); g.textAlign = 'left'; g.fillStyle = '#a3a3a3'; g.fillText('Cover glass', 8, top + 27); g.fillText('Water', 8, h - 12);
      // beads
      const size = Math.max(2.2, bead.value * 1e-3 / 2 * G.k * 1.6);
      beads.forEach((b, i) => {
        const x = G.X(b[0]), y = G.Y(b[2]), rx = (b[0] - focus[0]) * UM, ry = b[1] * UM, rz = (b[2] - focus[1]) * UM, I = P.intensity(t, rx * rx + ry * ry, rz) * t.I0, s = Math.max(0, Math.min(1, (Math.log10(I * t.a ** 6 + 1e-60) + 39.6) / 4.6)), near = 1 - Math.abs(b[1]) / SLICE * 0.45;
        if (b.old && speed.value > 5) { g.strokeStyle = 'rgba(150,160,170,.35)'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(G.X(b.old), y); g.lineTo(x, y); g.stroke(); }
        if (s > 0.02) { const r = 5 + 22 * s, q = g.createRadialGradient(x, y, 0, x, y, r); q.addColorStop(0, `rgba(225,255,225,${0.35 + 0.65 * s})`); q.addColorStop(0.25, `rgba(140,255,170,${0.6 * s})`); q.addColorStop(1, 'rgba(90,240,130,0)'); g.fillStyle = q; g.fillRect(x - r, y - r, 2 * r, 2 * r); }
        g.fillStyle = `rgba(${s > 0.3 ? '245,255,245' : '165,172,180'},${near})`; g.beginPath(); g.arc(x, y, size, 0, TAU); g.fill();
        if (i === held && !away) { g.strokeStyle = ORANGE; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 17, -Math.PI / 2, -Math.PI / 2 + TAU * Math.min(1, since / GOAL)); g.stroke(); }
      });
      if (held !== null && since > 0.1 && !away) { g.fillStyle = ORANGE; g.font = '600 15px system-ui, sans-serif'; const right = fx < w * 0.7; g.textAlign = right ? 'left' : 'right'; g.fillText(`${since.toFixed(1)} s`, fx + (right ? 28 : -28), G.Y(beads[held][2]) + 5); g.font = '13px system-ui, sans-serif'; }
      g.fillStyle = '#cfcfcf'; g.fillRect(w - 14 - G.k, h - 22, G.k, 2); g.textAlign = 'right'; g.fillText('1 \u00b5m', w - 14, h - 28);
    },
    grab: (p) => { const G = lay(p.w, p.h); return Math.hypot(p.x - G.X(ax.value), p.y - G.Y(az.value)) < 44; },
    drag(p) { if (p.type === 'up') return; const G = lay(p.w, p.h), m = wide / 2 - 0.4; ax.set(Math.max(-m, Math.min(m, (p.x - p.w / 2) / G.k)), true); az.set(Math.max(-1.6, Math.min(1.6, (p.y - p.h * 0.56) / G.k)), true); steer(); },
  });

  // energy across the focus, and the record of the sideways position
  const well = ui.canvas({
    ratio: 3.6, minHeight: 220, label: 'Energy of the bead across the focus, and its sideways position with time',
    caption: 'Left: energy of the bead across the focus, in units of the heat energy kT. The marks are its latest positions. Right: its sideways position over the last 10 seconds.',
    draw(g, w, h) {
      const deep = t.depth / P.KT, m = w * 0.44, L = 46, B = h - 34, T = 14, top = Math.max(12, deep * 1.12), r = 2.4 * t.w0, X = (x) => L + (x / r + 1) / 2 * (m - L - 10), Y = (u) => T + (u + 1) / (top + 1) * (B - T);
      g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; g.textAlign = 'right';
      const st = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].find((s) => top / s < 5) ?? 5000; for (let u = 0; u <= top; u += st) { g.beginPath(); g.moveTo(L, Y(u)); g.lineTo(m - 10, Y(u)); g.stroke(); g.fillText(u ? `\u2212${u}` : '0', L - 6, Y(u) + 4); }
      g.textAlign = 'center'; const q = r > 0.9e-6 ? 1 : 0.5; for (const x of [-q, 0, q]) if (Math.abs(x) * UM < r) g.fillText(x ? `${x < 0 ? '\u2212' : ''}${q} \u00b5m` : '0', X(x * UM), B + 18);
      g.strokeStyle = BLUE; g.lineWidth = 2; g.beginPath(); for (let i = 0; i <= 120; i++) { const x = (i / 60 - 1) * r, y = Y(deep * P.intensity(t, x * x, 0)); i ? g.lineTo(X(x), y) : g.moveTo(X(x), y); } g.stroke();
      g.fillStyle = ORANGE; for (const [x, u] of cloud) if (Math.abs(x) < r) g.fillRect(X(x) - 1.5, Y(deep * u) - 1.5, 3, 3);
      const lim = Math.max(20, ...track.map((v) => Math.abs(v ?? 0) * 1e9)) * 1.15, l2 = m + 48, W = w - l2 - 10, y0 = (T + B) / 2, V = (v) => y0 - v * 1e9 / lim * (B - T) / 2; g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1; g.textAlign = 'right';
      const s2 = [10, 20, 50, 100, 200, 500].find((s) => lim / s < 2.6) ?? 500; for (const v of [-2, -1, 0, 1, 2].map((q) => q * s2)) if (Math.abs(v) < lim) { g.beginPath(); g.moveTo(l2, V(v * 1e-9)); g.lineTo(w - 10, V(v * 1e-9)); g.stroke(); g.fillText(String(v).replace('-', '\u2212'), l2 - 6, V(v * 1e-9) + 4); }
      g.textAlign = 'center'; g.fillText('Sideways, nm, last 10 s', l2 + W / 2, B + 18);
      g.strokeStyle = ORANGE; g.lineWidth = 1; g.beginPath(); let up = true; track.forEach((v, i) => { if (v === null) { up = true; return; } const x = l2 + i / 300 * W; up ? g.moveTo(x, V(v)) : g.lineTo(x, V(v)); up = false; }); g.stroke();
    },
  });

  ui.heading('Bead', 'Silica, in water. Changing the size brings fresh beads.');
  const again = () => { lost(); setup(); seed(); };
  const bead = ui.slider({ label: 'Diameter', min: 16, max: 100, step: 1, value: 90, format: (v) => `${v.toFixed(0)} nm`, onInput: () => again() });
  ui.heading('Laser');
  const power = ui.slider({ label: 'Power', min: 1, max: 1500, value: 300, log: true, format: (v) => `${ui.num(v, 2)} mW`, tip: 'At the focus. 1500 mW is the most this page allows. The limits of the 1986 instrument were not found in the sources that could be read.', onInput: () => { lost(); setup(); } });
  const na = ui.slider({ label: 'Aperture', min: 0.3, max: 1.25, step: 0.01, value: 1.25, digits: 3, format: (v) => v.toFixed(2), tip: 'How steeply the light comes together. A steep cone makes the pull towards the focus stronger than the push along the beam.', onInput: () => { lost(); setup(); } });
  const steer = () => { aim = [ax.value, az.value]; if (ui.calm) view.redraw(); };
  const um = (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(2)} \u00b5m`, ax = ui.slider({ label: 'Focus, across', min: 0.4 - wide / 2, max: wide / 2 - 0.4, step: 0.02, value: 0, format: um, onInput: steer }), az = ui.slider({ label: 'Focus, down', min: -1.6, max: 1.6, step: 0.02, value: 0, format: um, onInput: steer });
  const speed = ui.slider({ label: 'Water flow', min: 0, max: 150, step: 1, value: 0, format: (v) => `${v.toFixed(0)} \u00b5m/s`, tip: 'Moving the stage makes the water stream past the held bead. The drag is 6\u03c0 times viscosity, radius and speed.' });
  ui.heading('Trap');
  const deep = ui.readout('Depth of the well', 'Energy needed to pull the bead out, compared with the heat energy kT at 295 K. Collisions with water molecules now and then give the bead many kT at once.');
  const state = ui.readout('Bead'), jit = ui.readout('Jitter, sideways', 'Spread of the recorded positions, as a standard deviation. The well\u2019s stiffness is kT divided by its square.'), stiff = ui.readout('Stiffness from jitter'), pull = ui.readout('Drag of the water');
  ui.heading('Notebook', `A bead counts as held after ${GOAL} seconds. Times are written down by themselves; for one setting only a longer time makes a new line.`);
  const book = ui.table(['Diameter', 'Power', 'Aperture', 'Held for'], { empty: 'No bead held yet' }), small = ui.readout('Smallest bead held');
  ui.buttons({ Clear: () => { best = {}; book.clear(); small('-'); } });

  function setup() { t = P.trap(bead.value * 1e-9, power.value * 1e-3, na.value); cloud = []; away = P.restBeyond(t) === null; deep(`${ui.num(t.depth / P.KT, 3)} kT${away ? ', but pushed out' : ''}`); if (ui.calm) { view.redraw(); } well.redraw(); }
  function record(s) {
    const key = [bead.value, power.value.toPrecision(3), na.value].join(' '), old = best[key]; if (old && (old.s >= GOAL || s < 2 * old.s)) return;
    best[key] = { d: bead.value, P: power.value, na: na.value, s }; book.add([`${bead.value.toFixed(0)} nm`, `${ui.num(power.value, 2)} mW`, na.value.toFixed(2), s >= GOAL ? `${GOAL} s, held` : `${s.toFixed(1)} s`]);
    const all = Object.values(best), ok = all.filter((q) => q.s >= GOAL); if (!ok.length) return; const min = ok.reduce((a, b) => (b.d < a.d ? b : a)), no = all.filter((q) => q.s < GOAL && q.d < min.d && q.d >= 0.7 * min.d && q.P >= 0.95 * min.P);
    const e = no.length ? min.d - Math.max(...no.map((q) => q.d)) : null; small(`${min.d.toFixed(0)} nm${e ? '' : '; now a smaller one'}`); if (e) ui.answer(min.d, e);
  }
  const lost = () => { held = null; since = 0; }; // a changed setting starts a new hold and is not a loss

  ui.loop((dt) => {
    if (!dt) return; const D = Math.sqrt(2 * t.D * dt) / UM, v = speed.value * UM;
    for (const c of [0, 1]) { const d = aim[c] - focus[c], m = 5 * dt; focus[c] += Math.max(-m, Math.min(m, d)); }
    beads.forEach((b, i) => {
      const p = [(b[0] - focus[0]) * UM, b[1] * UM, (b[2] - focus[1]) * UM]; b.old = null;
      if ((held === null || held === i) && P.inside(t, p)) {
        let left = dt; if (held === null) { held = i; since = 0; }
        const past = P.move(rnd, t, p, left, v); left -= past; b[0] = focus[0] + p[0] / UM; b[1] = p[1] / UM; b[2] = focus[1] + p[2] / UM; since += past;
        if (!P.inside(t, p) || b[2] > tall * 0.44 + 0.2) { const s = since; if (s < GOAL && s >= 0.1 && !away) record(s); if (b[2] > tall * 0.42) b[2] = -tall * 0.4; held = null; since = 0; } else if (!away && since >= GOAL && since - past < GOAL) record(since);
      } else { b.old = b[0]; b[0] += D * rnd.normal() + speed.value * dt; b[1] += D * rnd.normal(); b[2] += D * rnd.normal(); }
      const X = wide / 2 + 0.2, Z = [-tall * 0.42, tall * 0.42]; if (b[0] > X) { b[0] = -X; b.old = null; } if (b[0] < -X) { b[0] = X; b.old = null; }
      if (i !== held) { if (Math.abs(b[1]) > SLICE) b[1] = Math.sign(b[1]) * (2 * SLICE - Math.abs(b[1])) * (Math.abs(b[1]) < 2 * SLICE ? 1 : 0); if (b[2] < Z[0]) b[2] = Math.min(Z[1], 2 * Z[0] - b[2]); if (b[2] > Z[1]) b[2] = Math.max(Z[0], 2 * Z[1] - b[2]); }
    });
    beat += dt; if (beat > 1 / 30) {
      beat = 0; const on = held !== null && since > 0.1, x = on ? (beads[held][0] - focus[0]) * UM : null; track.push(x); if (track.length > 300) track.shift();
      if (on) { const b = beads[held], y = b[1] * UM, z = (b[2] - focus[1]) * UM; cloud.push([x, P.intensity(t, x * x + y * y, z)]); if (cloud.length > 60) cloud.shift(); } else if (cloud.length) cloud.shift();
      const run = []; for (let i = track.length - 1; i >= 0 && track[i] !== null; i--) run.push(track[i]);
      state(on && away ? 'driven along the beam' : on ? `held for ${since.toFixed(1)} s` : 'none'); pull(`${ui.num(t.drag * v * 1e12, 2)} pN`);
      if (run.length > 45) { const m = run.reduce((a, q) => a + q, 0) / run.length, s2 = run.reduce((a, q) => a + (q - m) ** 2, 0) / (run.length - 1); jit(`${ui.num(Math.sqrt(s2) * 1e9, 3)} nm`); stiff(`${ui.num(P.KT / s2 * 1e6, 2)} pN/\u00b5m`); } else { jit('-'); stiff('-'); }
      well.redraw();
    }
    view.redraw();
  });
  setup(); seed();
}
