import * as P from './millikan-photoelectric-1916.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI;
const NAMES = { 5461: '5461 green', 4339.4: '4339 indigo', 4046.8: '4047 violet', 3650.2: '3650', 3125.5: '3126', 2534.7: '2535' };
const beamRGB = (l) => (l < 3800 ? [138, 122, 176] : wavelengthRGB(l / 10));

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), key = (l) => P.LINES.find((q) => String(q) === String(l));
  let line = 5461, age = 60, shave = 0, expose = 0, target = 0, held = null, spot = 0, wheel = 0, dirty = true, emit = 0;
  const data = Object.fromEntries(P.LINES.map((l) => [l, { points: [], foot: null, stop: null }]));
  const electrons = [], now = () => data[line], fresh = () => Math.exp(-age / P.TAU);
  const active = () => now().points.filter((p) => p[2] === light.value);

  const view = ui.canvas({
    ratio: 1.95, minHeight: 400, label: 'Vacuum tube with a sodium cylinder, a knife, a gauze collector and a scale with a spot of light',
    caption: 'Electrons leave the sodium towards the gauze; the voltage slows them. The spot on the scale shows the charge caught. Not to scale.',
    draw(g, w, h) { tube(g, w, h); },
  });

  function geometry(w, h) {
    const small = w < 640, my = h * (small ? 0.42 : 0.41), R = Math.min(h * 0.2, w * 0.13);
    return { small, my, R, wx: small ? w * 0.2 : w * 0.22, face: (small ? w * 0.2 : w * 0.22) + R * 1.42, gauze: small ? w * 0.56 : w * 0.55, end: small ? w * 0.73 : w * 0.72, prism: small ? w * 0.89 : w * 0.87, scale: h - 53 };
  }
  function tube(g, w, h) {
    const q = geometry(w, h), { small, my, R, wx, face, gauze, end, prism } = q, rgb = beamRGB(line), col = (a) => `rgba(${rgb},${a})`, half = R * 0.32;
    // glass: a wide body, a neck to the right with a quartz window
    const top = my - R * 1.75, bot = my + R * 1.75, left = Math.max(8, wx - R * 1.6), nk = R * 0.92, sh = gauze + (end - gauze) * 0.55;
    g.beginPath(); g.moveTo(left + R * 0.7, top); g.lineTo(sh - R * 0.5, top); g.bezierCurveTo(sh, top, sh, my - nk, sh + R * 0.35, my - nk); g.lineTo(end, my - nk); g.lineTo(end, my + nk); g.lineTo(sh + R * 0.35, my + nk); g.bezierCurveTo(sh, my + nk, sh, bot, sh - R * 0.5, bot); g.lineTo(left + R * 0.7, bot); g.bezierCurveTo(left - R * 0.2, bot, left - R * 0.2, top, left + R * 0.7, top); g.closePath();
    const gl = g.createLinearGradient(0, top, 0, bot); gl.addColorStop(0, 'rgba(150,180,190,.20)'); gl.addColorStop(0.12, 'rgba(150,180,190,.05)'); gl.addColorStop(0.85, 'rgba(150,180,190,.03)'); gl.addColorStop(1, 'rgba(150,180,190,.17)');
    g.fillStyle = gl; g.fill(); g.strokeStyle = '#7f9097'; g.lineWidth = 1.5; g.stroke();
    g.strokeStyle = 'rgba(220,235,240,.35)'; g.lineWidth = 2; g.beginPath(); g.moveTo(left + R * 0.75, top + 7); g.lineTo(sh - R * 0.7, top + 7); g.stroke();
    g.fillStyle = 'rgba(190,215,225,.5)'; g.fillRect(end - 2, my - nk - 4, 5, 2 * nk + 8);
    // side arm to the pumps
    g.strokeStyle = '#7f9097'; g.lineWidth = 1.5; const pu = (face + gauze) / 2, pp = left + R * 1.05; g.fillStyle = '#050505'; g.fillRect(pp - 7, bot - 3, 14, 6); g.beginPath(); g.moveTo(pp - 8, bot); g.lineTo(pp - 8, bot + 24); g.moveTo(pp + 8, bot); g.lineTo(pp + 8, bot + 24); g.stroke();

    // light, from the prism through the window and the open collector to the metal
    const b = 0.10 + 0.25 * light.value;
    { const lg = g.createLinearGradient(face, 0, prism, 0); lg.addColorStop(0, col(b + 0.25)); lg.addColorStop(1, col(b + 0.1)); g.fillStyle = lg; g.fillRect(face, my - half, prism - face, 2 * half); }
    // monochromator: prism, the mercury lines and the slit
    const pr = R * 0.6; g.lineWidth = 1; g.fillStyle = '#1a1d1f'; g.strokeStyle = '#8d9499'; g.beginPath(); g.moveTo(prism, my - pr); g.lineTo(prism + pr * 0.95, my + pr * 0.75); g.lineTo(prism - pr * 0.95, my + pr * 0.75); g.closePath(); g.fill(); g.stroke();
    const sx = end + (prism - end) * 0.42; g.fillStyle = '#6a6a6a'; g.fillRect(sx - 2, my - R * 1.1, 4, R * 1.1 - half); g.fillRect(sx - 2, my + half, 4, R * 1.1 - half);
    // the lines, spread out above the prism
    const bw = small ? 70 : Math.min(150, w - prism + pr * 0.6), bx = Math.min(w - bw - 10, prism - bw / 2), by = Math.max(24, my - R * 1.95);
    g.fillStyle = '#101010'; g.fillRect(bx, by, bw, 22); P.LINES.forEach((l) => { const x = bx + 8 + (bw - 16) * (1 - Math.sqrt((l - 2400) / 3200)); g.fillStyle = `rgb(${beamRGB(l)})`; g.globalAlpha = l === line ? 1 : 0.5; g.fillRect(x - 1, by + 3, l === line ? 3 : 2, 16); if (l === line) { g.fillStyle = '#fff'; g.beginPath(); g.moveTo(x + 0.5, by + 24); g.lineTo(x - 4, by + 31); g.lineTo(x + 5, by + 31); g.fill(); } g.globalAlpha = 1; });

    // wheel with the three metals; sodium faces the light
    g.save(); g.translate(wx, my); g.rotate(wheel);
    g.strokeStyle = '#8d9499'; g.lineWidth = 5; for (let i = 0; i < 3; i++) { g.rotate(TAU / 3); g.beginPath(); g.moveTo(0, 0); g.lineTo(R * 0.8, 0); g.stroke(); }
    g.beginPath(); g.arc(0, 0, R * 0.8, 0, TAU); g.lineWidth = 3; g.strokeStyle = '#5b6165'; g.stroke(); g.lineWidth = 1;
    ['Na', 'K', 'Li'].forEach((n, i) => {
      g.save(); g.rotate((i * TAU) / 3); const k = i === 0 ? fresh() : 0.25, v = 105 + 120 * k, m = g.createLinearGradient(0, -R * 0.4, 0, R * 0.4); m.addColorStop(0, `rgb(${v * 0.5},${v * 0.5},${v * 0.5})`); m.addColorStop(0.4, `rgb(${v},${v},${v * 0.98})`); m.addColorStop(1, `rgb(${v * 0.42},${v * 0.42},${v * 0.42})`);
      g.fillStyle = m; g.fillRect(R * 0.72, -R * 0.4, R * 0.7, R * 0.8); g.strokeStyle = '#c4c7c9'; g.strokeRect(R * 0.72, -R * 0.4, R * 0.7, R * 0.8);
      g.translate(R * 1.05, 0); g.rotate(-(wheel + (i * TAU) / 3)); g.fillStyle = '#111'; g.textAlign = 'center'; g.font = '600 13px system-ui, sans-serif'; g.fillText(n, 0, 5); g.restore();
    });
    g.fillStyle = '#b9bec1'; g.beginPath(); g.arc(0, 0, 6, 0, TAU); g.fill(); g.restore();
    // knife on its shaft, driven through the glass by a magnet
    const out = Math.sin(Math.min(1, shave) * Math.PI), ky = my + R * 1.12, kx = face + 6;
    const tipY = ky - out * R * 1.5; g.fillStyle = '#9aa0a4'; g.fillRect(kx - 3, tipY, 6, bot - tipY + 2); g.save(); g.translate(kx, tipY); g.scale(Math.cos(shave * 40) || 1, 1); g.fillStyle = '#e2e5e7'; g.beginPath(); g.moveTo(-R * 0.22, 6); g.lineTo(-R * 0.16, -3); g.lineTo(R * 0.16, -3); g.lineTo(R * 0.22, 6); g.closePath(); g.fill(); g.restore();
    g.fillStyle = '#7b2d28'; g.fillRect(kx - R * 0.3, bot + 5, R * 0.6, 9); g.fillStyle = '#a5a9ac'; g.fillRect(kx - R * 0.3, bot + 5, R * 0.15, 9); g.fillRect(kx + R * 0.15, bot + 5, R * 0.15, 9);
    if (shave > 0 && shave < 1) { g.fillStyle = '#d5d8da'; for (let i = 0; i < 12; i++) { const t = (shave * 3 + i / 12) % 1; g.fillRect(face + 2 + 14 * Math.sin(i * 7) * t, tipY + t * R * 1.2, 3, 1.5); } }

    // gauze collector: a cylinder open at both ends
    const gy = R * 0.62, gl2 = Math.min(R * 1.15, (end - gauze) * 0.72); g.strokeStyle = '#a9714a'; g.lineWidth = 1;
    for (let i = 0; i <= 11; i++) { const x = gauze + (gl2 * i) / 11; g.beginPath(); g.moveTo(x, my - gy); g.lineTo(x, my - half - 2); g.moveTo(x, my + half + 2); g.lineTo(x, my + gy); g.stroke(); }
    for (let i = 0; i <= 4; i++) for (const s of [-1, 1]) { const y = my + s * (half + 2 + ((gy - half - 2) * i) / 4); g.beginPath(); g.moveTo(gauze, y); g.lineTo(gauze + gl2, y); g.stroke(); }
    // electrons
    g.fillStyle = '#7ec3ff'; for (const e of electrons) { g.globalAlpha = e.a; g.fillRect(face + (gauze - face) * e.x - 1.5, my + e.y * half * 0.92 - 1.5, 3, 3); } g.globalAlpha = 1;

    // wires: battery between metal and collector, electrometer
    const wy = bot + (small ? 40 : 31); g.strokeStyle = '#6a6a6a'; g.beginPath(); g.moveTo(wx, my + 6); g.lineTo(wx, wy); g.lineTo(pu - 34, wy); g.moveTo(pu + 34, wy); g.lineTo(gauze + gl2 * 0.5, wy); g.lineTo(gauze + gl2 * 0.5, my + gy); g.stroke();
    g.strokeStyle = '#8d9499'; g.strokeRect(pu - 34, wy - 12, 68, 24); g.fillStyle = '#ededed'; g.textAlign = 'center'; g.fillText(volt.value.toFixed(2).replace('-', '\u2212') + ' V', pu, wy + 5);
    // scale with the spot of light
    const a = small ? 14 : w * 0.06, z = small ? w - 14 : w * 0.94, y = q.scale, at = (mm) => a + ((z - a) * mm) / 100;
    g.fillStyle = '#d9d2bd'; g.fillRect(a - 13, y, z - a + 26, 24); g.fillStyle = '#26231c'; for (let mm = 0; mm <= 100; mm++) if (!small || mm % 2 === 0) g.fillRect(at(mm), y, 1, mm % 10 === 0 ? 10 : mm % 5 === 0 ? 7 : 4);
    g.font = '12px system-ui, sans-serif'; for (let mm = 0; mm <= 100; mm += small ? 20 : 10) g.fillText(mm, at(mm), y + 21);
    const s = at(Math.min(103, spot)), lg = g.createRadialGradient(s, y + 6, 0, s, y + 6, 20); lg.addColorStop(0, 'rgba(255,236,150,.95)'); lg.addColorStop(0.35, 'rgba(255,220,110,.5)'); lg.addColorStop(1, 'rgba(255,210,90,0)'); g.fillStyle = lg; g.fillRect(s - 20, y - 14, 40, 40); g.fillStyle = '#111'; g.fillRect(s - 0.5, y - 5, 1, 21);
    g.font = '13px system-ui, sans-serif'; g.fillStyle = '#a3a3a3';
    g.fillText('Deflection in 30 s, mm', (a + z) / 2, y + 42);
    g.fillText('Collector', gauze + gl2 / 2, my - gy - 9); g.fillText(small ? 'Lamp' : 'Mercury lines', bx + bw / 2, by - 7); g.fillText('Knife', kx - R * 0.62, bot + 17); if (!small) { g.fillText('Slit', sx, my + R * 1.1 + 17); g.fillText('Prism', prism, my + pr * 0.75 + 17); }
    g.textAlign = 'left';
  }

  // plots side by side where there is room
  const range = () => { const v = active().map((p) => p[0]); if (!v.length) return [volt.value - 0.3, volt.value + 0.3]; const a = Math.min(...v), b = Math.max(...v); return [a - 0.05, Math.max(b + 0.25, a + 0.4)]; };
  const curve = () => { const p = active(), v0 = foot.value; if (p.length < 3) return []; const s = P.curveThrough(p, v0), [a, b] = range(); return Array.from({ length: 81 }, (_, i) => { const v = a + ((b - a) * i) / 80; return [v, s * Math.max(0, v0 - v) ** 2]; }); };
  const left = ui.plot({ x: 'Voltage, V', y: 'Deflection, mm', xlim: range, ylim: () => [0, Math.max(20, ...active().map((p) => p[1])) * 1.08], ratio: 1.35, minHeight: 270, label: 'Deflection against voltage for this line, with a movable curve',
    series: () => [{ name: 'Curve', color: '#cfcfcf', points: curve() }, { name: 'Readings', color: ui.COLORS[0], dots: true, line: false, points: active() }],
    click: (v, p) => { if (active().length >= 3) { p.event?.preventDefault?.(); foot.set(v); } } });
  const right = ui.plot({ x: 'Frequency, 10\u00b9\u00b3 Hz', y: 'Stopping voltage, V', xlim: [40, 125], ylim: [-2.7, 1], ratio: 1.35, minHeight: 270, label: 'Stopping voltage against frequency',
    series: () => { const p = stops(), f = p.length > 1 ? P.line(p) : null; return [...(f ? [{ name: 'Straight line', color: '#cfcfcf', points: [40, 125].map((x) => [x, f.at + f.slope * x * 1e13]) }] : []), { name: 'Noted', color: ui.COLORS[1], dots: true, line: false, points: p.map(([x, y]) => [x / 1e13, y]) }]; } });
  const grid = ui.el('div'); grid.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:0 12px'; left.figure.before(grid); grid.append(left.figure, right.figure);
  const stops = () => P.LINES.filter((l) => data[l].stop !== null).map((l) => [P.frequency(l), data[l].stop]);

  ui.heading('Metal and light');
  const act = ui.buttons({ 'Shave the sodium': () => { if (!shave) { shave = 0.001; if (ui.calm) shave = 1; act['Shave the sodium'].classList.remove('main'); b1['Collect for 30 s'].classList.add('main'); } } }, { main: 'Shave the sodium' });
  const surface = ui.readout('Age of the surface', 'The current from a fresh surface falls to a third or a quarter in half an hour. Shave again when it gets weak.');
  const pick = ui.choice({ options: Object.fromEntries(P.LINES.map((l) => [l, NAMES[l]])), value: line, onChange(k) { line = key(k); electrons.length = 0; refit(); update(); } });
  ui.text('Mercury lines, wavelength in angstrom. The last three are ultraviolet.');
  const light = ui.slider({ label: 'Light', min: 20, max: 100, step: 20, value: 100, format: (v) => v + ' %', tip: 'Brightness of the lamp. Readings at another brightness are kept apart. See whether the stopping voltage changes.', onInput: () => { refit(); update(); } });
  Object.defineProperty(light, 'value', { get: () => +light.input.value / 100 });

  ui.heading('Voltage', 'Voltage of the collector, in the sense that opposes the electrons. The two metals already differ by 2.5 V in that sense, so most lines need a negative voltage, which helps the electrons across.');
  const volt = ui.slider({ label: 'Applied', min: -2.6, max: 0.9, step: 0.05, value: -2.25, format: (v) => v.toFixed(2).replace('-', '\u2212') + ' V', onInput: () => { dirty = true; if (!active().length) refit(); } });
  const b1 = ui.buttons({ 'Collect for 30 s': open });
  const last = ui.readout('Deflection');

  ui.heading('Stopping voltage', 'Where the current would end. Near its foot stray light adds a little, so readings under 3 mm are left out of the curve, as Millikan did.');
  const foot = ui.slider({ label: 'Foot of curve', min: -2.6, max: 1, step: 0.005, value: -2, format: (v) => v.toFixed(3).replace('-', '\u2212') + ' V', onInput: (v) => { now().foot = v; left.redraw(); } });
  const b2 = ui.buttons({ 'Note stopping voltage': () => { now().stop = foot.value; update(true); }, 'Clear this line': () => { Object.assign(now(), { points: [], foot: null, stop: null }); refit(); update(true); } }, { main: 'Note stopping voltage' });
  const book = ui.table(['Line', '10\u00b9\u00b3 Hz', 'Stops at, V'], { empty: 'No stopping voltage noted yet' });
  const slope = ui.readout('Slope', 'Planck\u2019s constant over the charge of the electron. The error comes from the scatter about the line, or from 0.01 V on each point if that is larger. The page multiplies the slope by the present value of the charge.');
  const thr = ui.readout('Longest wavelength that works', 'Where the straight line, corrected for the 2.51 V between the metals, reaches zero energy.');

  function refit() {
    const v = active().map((p) => p[0]), [a, b] = range(); foot.input.min = a.toFixed(3); foot.input.max = b.toFixed(3);
    foot.set(now().foot ?? (v.length ? b : volt.value), true); dirty = true;
  }
  function open() { if (expose || shave) return; expose = 0.001; spot = 0; held = { at: now().points, v: +volt.value.toFixed(2), light: light.value }; target = P.reading(rnd, line, volt.value, light.value, age); b1['Collect for 30 s'].disabled = true; if (ui.calm) expose = 1; }
  function done() {
    expose = 0; age += 0.5; spot = target;
    if (target > 100) last('off the scale'); else { const p = held.at, v = held.v, i = p.findIndex((q) => q[0] === v && q[2] === held.light); if (i >= 0) p.splice(i, 1); p.push([v, target, held.light]); last(target.toFixed(1) + ' mm'); }
    refit(); update();
  }
  function update(result) {
    const n = active().length >= 3; foot.enable(n); b2['Note stopping voltage'].disabled = !n || age >= 60 && !now().points.length; b2['Clear this line'].disabled = !now().points.length; b1['Collect for 30 s'].disabled = !!expose || !!shave;
    surface(age >= 60 ? 'not shaved yet' : age.toFixed(1) + ' min'); dirty = true; left.redraw(); right.redraw();
    if (!result) return;
    book.clear(); for (const l of P.LINES) if (data[l].stop !== null) book.add([NAMES[l].split(' ')[0], (P.frequency(l) / 1e13).toFixed(2), data[l].stop.toFixed(3).replace('-', '\u2212')]);
    const p = stops(); if (p.length < 2) { slope('-'); thr('-'); return; }
    const f = P.line(p); slope(`${(f.slope * 1e15).toFixed(3)} \u00b1 ${(f.err * 1e15).toFixed(3)} x 10\u207b\u00b9\u2075 V s`); const f0 = -(f.at + P.CONTACT) / f.slope; thr(f0 > 0 ? Math.round(P.C / f0 * 1e9) + ' nm' : 'N/A');
    if (p.length > 2) ui.answer(f.slope * P.E * 1e34, f.err * P.E * 1e34);
  }
  refit(); update(true);

  // electrons: each has its share u of the greatest energy; those that beat the opposing voltage pass the gauze
  ui.loop((dt) => {
    const top = P.energy(P.frequency(line)), oppose = volt.value + P.CONTACT;
    if (shave) { shave += dt / 1.4; dirty = true; if (shave >= 1) { shave = 0; age = 0; electrons.length = 0; update(); } }
    if (expose) { expose += dt / 1.1; spot = target * Math.min(1, expose); if (expose >= 1) done(); dirty = true; }
    if (!shave) {
      emit += dt * 70 * light.value * fresh() * (P.STRENGTH[line] < 400 ? 0.6 : 1); if (ui.calm && electrons.length > 40) emit = 0;
      while (emit > 1) { emit--; if (electrons.length < 160) electrons.push({ x: 0, y: 2 * rnd() - 1, e: top * (1 - Math.sqrt(rnd())), v: 0, a: 1, up: true }); }
    }
    for (const e of electrons) {
      const left = e.e - oppose * Math.min(1, e.x); // energy that is left, in electronvolts
      if (e.up && left <= 0.0005) e.up = false;
      const v = 0.55 * Math.sqrt(Math.max(left, 0.004));
      e.x += (e.up ? 1 : -1) * v * dt * 1.3; if (e.x > 1) { e.a -= dt * 2; }
    }
    for (let i = electrons.length - 1; i >= 0; i--) if (electrons[i].x < 0 || electrons[i].a <= 0) electrons.splice(i, 1);
    if (!ui.calm || dirty) { dirty = false; view.redraw(); }
  });
}
