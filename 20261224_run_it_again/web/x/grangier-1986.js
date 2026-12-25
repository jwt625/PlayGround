import * as P from './grangier-1986.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const FIRST = wavelengthRGB(551.3), SECOND = [176, 120, 255]; // the violet line is drawn lighter than it is
const thin = (v) => String(Math.round(v)).replace(/\B(?=(\d{3})+$)/g, '\u2009');

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), WHITE = '#ededed', AMBER = ui.COLORS[3];
  const runs = new Map(); let job = null, sweep = null, swept = 0, fringe = null, wait = 0, show = null, lit = { a: 0, t: 0, r: 0 }, hist = [];
  const key = (s = source.value, r = +rate.value, w = gate.value) => `${s}|${r}|${w}`;
  const now = () => runs.get(key()) ?? P.empty(), closed = () => mode.value === 'mz', atoms = () => source.value === 'atoms' || closed();

  const bench = ui.canvas({
    ratio: 2.1, minHeight: 400, label: 'Light source, gate, beam splitter and two detectors, with the coincidences counted so far',
    caption: 'Not to scale. A few gates are shown, slowed down. In the experiment about one gate in 900 brought a click on either side.',
    draw(g, w, h) {
      const small = w < 600, H = h - 92, y = H * 0.72, x1 = w * (small ? 0.5 : 0.48), a = H * 0.36, x2 = x1 + w * 0.25, yt = y - a, sx = w * 0.27, D = small ? 22 : 28, L = small ? 34 : 50;
      const line = (pts, c, lw = 2) => { g.strokeStyle = c; g.lineWidth = lw; g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.stroke(); };
      const text = (t, x, yy, al = 'center', c = '#a3a3a3') => { g.textAlign = al; g.fillStyle = c; g.fillText(t, x, yy); };
      const tube = (x, yy, dx, dy, f, c) => { const px = -dy, py = dx; line([[x, yy], [x + dx * L, yy + dy * L]], '#6a6a6a', D + 2); line([[x + dx, yy + dy], [x + dx * (L - 1), yy + dy * (L - 1)]], '#262626', D); line([[x + px * D / 2, yy + py * D / 2], [x - px * D / 2, yy - py * D / 2]], f > 0.02 ? css(c, 0.4 + 0.6 * f) : '#8a8a8a', 4 + 3 * f); };
      const right = closed() ? yt : y, up = closed() ? x2 : x1, rx = closed() ? x2 + (small ? 26 : w * 0.09) : x1 + w * (small ? 0.34 : 0.36), ty = closed() ? yt - a * 0.3 : y - a * 1.1;
      // gate signal: from the first detector (or the pulse generator) to both detectors
      const open = lit.a > 0.02, wire = open ? '#d8d8d8' : '#4a4a4a', gy = H - 22, wx = Math.min(w - 5, rx + L + 9), tl = ty - L - 8; g.setLineDash([4, 4]);
      line([[atoms() ? w * 0.05 : sx, atoms() ? y : y + 14], [atoms() ? w * 0.05 : sx, gy], [wx, gy], [wx, right], [rx + L, right]], wire, 1); line([[wx, right], [wx, tl], [up, tl], [up, ty - L]], wire, 1); g.setLineDash([]);
      const bw = small ? 92 : 124; g.fillStyle = open ? '#343434' : '#171717'; g.fillRect(x1 - bw / 2, gy - 13, bw, 26); g.strokeStyle = wire; g.strokeRect(x1 - bw / 2 + 0.5, gy - 12.5, bw, 25); text(`Gate ${+gate.value.toFixed(1)} ns`, x1, gy + 5, 'center', WHITE);
      // light paths
      const V = css(SECOND, 0.33); if (atoms()) line([[w * 0.05 + L, y], [sx, y]], css(FIRST, 0.4));
      line([[sx, y], [x1, y]], V);
      if (closed()) { line([[x1, y], [x2, y], [x2, yt], [rx, yt]], V); line([[x1, y], [x1, yt], [x2, yt], [x2, ty]], V); } else { line([[x1, y], [rx, y]], V); line([[x1, y], [x1, ty]], V); }
      const plate = (x, yy, half) => { const s = small ? 12 : 16; line([[x - s, yy + s], [x + s, yy - s]], half ? '#b9cbd6' : '#8a8a8a', half ? 2 : 5); };
      plate(x1, y, true); if (closed()) { const j = sweep ? 4 * (sweep.k / P.STEPS - 0.5) : 0; plate(x1 + j, yt + j, false); plate(x2, y, false); plate(x2, yt, true); }
      if (atoms()) { tube(w * 0.05 + L, y, -1, 0, lit.a, FIRST); g.fillStyle = WHITE; g.beginPath(); g.arc(sx, y, 4, 0, TAU); g.fill(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.strokeRect(sx - 14.5, y - 14.5, 29, 29); text('Calcium atoms', sx, y - 24); text(small ? 'First' : 'First photon', w * 0.05 + L * 0.5, y - D / 2 - 9); }
      else { g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.strokeRect(sx - 14.5, y - 14.5, 29, 29); g.fillStyle = css(SECOND, 0.3 + 0.7 * lit.a); g.beginPath(); g.moveTo(sx - 6, y - 8); g.lineTo(sx + 8, y); g.lineTo(sx - 6, y + 8); g.fill(); text('Dimmed diode', sx, y - 24); text('Pulse', sx - 22, y + 5, 'right'); }
      tube(rx, right, 1, 0, lit.t, SECOND); tube(up, ty, 0, -1, lit.r, SECOND);
      text(closed() ? 'Output 1' : small ? 'Passed' : 'Detector, passed', rx + L, right + D / 2 + 17, 'right'); text(closed() ? 'Output 2' : small ? 'Reflected' : 'Detector, reflected', up - D / 2 - 9, ty - L / 2 + 4, 'right');
      if (!small || !closed()) text('Beam splitter', x1 + 6, y + 30); if (closed()) text('Moving mirror', x1 - 20, yt + 5, 'right');
      // one gate, slowed
      if (show) { const u = show.t; g.fillStyle = css(FIRST);
        if (atoms() && u < 1) { g.beginPath(); g.arc(sx + (w * 0.05 + L - sx) * u, y, 3.5, 0, TAU); g.fill(); }
        const dot = (x, yy, k = 1) => { g.fillStyle = css(SECOND, k); g.beginPath(); g.arc(x, yy, 3.5, 0, TAU); g.fill(); }, q = u - 0.9;
        if (q > 0 && q < 1) { if (atoms()) dot(sx + (x1 - sx) * q, y); else for (let i = -8; i <= 8; i++) { g.fillStyle = css(SECOND, 0.5 * Math.exp(-i * i / 20)); g.fillRect(sx + (x1 - sx) * q + i * 1.5, y - 5, 1.5, 10); } }
        if (q >= 1 && q < 2 && !closed()) { const p = q - 1; if (!atoms()) for (let i = -8; i <= 8; i++) { g.fillStyle = css(SECOND, 0.3 * Math.exp(-i * i / 20)); g.fillRect(x1 + (rx - x1) * p + i * 1.5, y - 5, 1.5, 10); g.fillRect(x1 - 5, y + (ty - y) * p + i * 1.5, 10, 1.5); } else if (show.pass) dot(x1 + (rx - x1) * p, y); else dot(x1, y + (ty - y) * p); }
        if (q >= 1 && q < 2 && closed()) { const p = (q - 1) * 5; g.lineWidth = 4; const c = css(SECOND, 0.75 * (1 - Math.abs(p - 2.5) / 2.5)); line([[x1, y], [x2, y], [x2, yt]], c, 4); line([[x1, y], [x1, yt], [x2, yt]], c, 4); }
      }
      // tally
      const n = now(), c = P.chance(n), y0 = H + 12; g.strokeStyle = '#2e2e2e'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, H + 0.5); g.lineTo(w, H + 0.5); g.stroke();
      if (closed()) { const k = fringe ? fringe.a.reduce((s, v) => s + v, 0) : 0, m = fringe ? fringe.b.reduce((s, v) => s + v, 0) : 0; text(`Output 1: ${thin(k)} photons`, 12, y0 + 22, 'left', '#cfcfcf'); text(`Output 2: ${thin(m)} photons`, 12, y0 + 46, 'left', AMBER); if (!small) text(`${swept} ${swept === 1 ? 'sweep' : 'sweeps'} of ${P.STEPS} seconds`, w - 12, y0 + 22, 'right'); return; }
      const lab = small ? 84 : 158, room = w - lab - 58, per = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].find((q) => Math.max(c, n.both) / q * 5 <= room) ?? 5000;
      const row = (v, yy, col, name) => { text(name, 12, yy + 14, 'left', '#cfcfcf'); g.fillStyle = col; const m = v / per; for (let i = 0; i < Math.floor(m); i++) g.fillRect(lab + i * 5, yy, 3, 19); if (m % 1 > 0.05) g.fillRect(lab + Math.floor(m) * 5, yy + 19 * (1 - m % 1), 3, 19 * (m % 1)); text(v < 100 && name !== 'Together' && name !== 'Both together' ? v.toFixed(1) : thin(v), w - 10, yy + 14, 'right', WHITE); };
      row(n.both, y0, WHITE, small ? 'Together' : 'Both together'); row(c, y0 + 27, '#7c7c7c', small ? 'By chance' : 'Expected by chance');
      text(per > 1 ? `One line stands for ${per} coincidences` : 'One line for each coincidence', lab, y0 + 67, 'left', '#8a8a8a'); text(n.T ? `${(n.T / 3600).toFixed(n.T % 3600 ? 1 : 0)} h` : '', w - 10, y0 + 67, 'right');
    },
  });

  const LO = -6, HI = 42, X0 = 14, HX = (t, w) => X0 + (t - LO) / (HI - LO) * (w - 2 * X0);
  const delays = ui.canvas({
    ratio: 3.4, minHeight: 200, label: 'Arrival times of photons at the two detectors, with the gate',
    caption: 'When the light arrives, in nanoseconds after the start signal, both detectors together. Drag the end of the gate.',
    draw(g, w, h) {
      const base = h - 24, top = Math.max(...hist, 1) * 1.08, e = HX(gate.value, w), z = HX(0, w); g.fillStyle = '#242424'; g.fillRect(z, 8, e - z, base - 8);
      hist.forEach((v, i) => { const a = HX(LO + i, w), k = (base - 10) * v / top; g.fillStyle = LO + i >= 0 && LO + i < gate.value ? css(SECOND) : '#6a6a6a'; g.fillRect(a, base - k, HX(LO + i + 1, w) - a - 1, k); });
      g.strokeStyle = WHITE; g.lineWidth = 2; g.beginPath(); g.moveTo(z, 8); g.lineTo(z, base); g.moveTo(e, 8); g.lineTo(e, base); g.stroke(); g.fillStyle = WHITE; g.fillRect(e - 5, 8, 10, 18);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; for (let t = 0; t <= 40; t += 10) g.fillText(t ? String(t) : '0', HX(t, w), h - 7);
    },
    drag(p) { if (p.type !== 'up' && !job) gate.set(Math.max(2, Math.min(40, Math.round((LO + (p.x - X0) / (p.w - 2 * X0) * (HI - LO)) * 2) / 2))); },
  });
  const series = (s) => RATES.map((r) => [r, runs.get(key(s, r))]).filter(([, n]) => n).map(([r, n]) => { const q = P.ratio(n); return [r / 1000, q.a, q.err]; });
  const plot = ui.plot({ x: 'Gates a second, thousands', y: 'Together / chance', xlim: [0, 75], ylim: [0, 1.6], ratio: 3, minHeight: 210, series: () => [{ points: [[0, 1], [75, 1]], color: '#8a8a8a', dash: true, name: 'Chance' }, { points: series('atoms'), dots: true, line: false, color: WHITE, name: 'Calcium atoms' }, { points: series('diode'), dots: true, line: false, color: AMBER, name: 'Dimmed diode' }] });
  const waves = ui.plot({ x: 'Path difference, wavelengths', y: 'Photons per step', xlim: [-2.6, 2.6], ylim: () => [0, fringe ? Math.max(8, ...fringe.a, ...fringe.b) * 1.05 : 30], ratio: 2.4, minHeight: 280, series: () => (fringe ? [['a', WHITE, 'Output 1'], ['b', AMBER, 'Output 2']].map(([k, color, name]) => ({ points: Array.from(fringe[k], (v, i) => [P.path(i), v]).slice(0, swept ? P.STEPS : sweep?.k ?? P.STEPS), dots: true, line: false, color, name })) : []) });

  ui.heading('Bench'); const mode = ui.choice({ options: { bs: 'Beam splitter', mz: 'Interferometer' }, value: 'bs', onChange(v) { if (v === 'mz') source.set('atoms', true); reset(); } });
  ui.heading('Source', 'Each calcium atom sends out two photons, one shortly after the other. The first starts the gate. The diode is an ordinary lamp fired by an electrical pulse that also starts the gate, dimmed until each detector counts as often as with the atoms. It is used with the beam splitter only.');
  const source = ui.choice({ options: { atoms: 'Calcium atoms', diode: 'Dimmed diode' }, value: 'atoms', onChange(v) { if (v === 'diode') mode.set('bs', true); reset(); } });
  const RATES = [5000, 8800, 20000, 40000, 70000];
  ui.heading('Gates a second', 'Set by the power of the lasers that excite the atoms. About 300 a second are false starts of the first detector.');
  const rate = ui.choice({ options: RATES.map((r) => [r, r < 1e4 ? thin(r) : r / 1000 + 'k']), value: 8800, onChange: () => reset() });
  const gate = ui.slider({ label: 'Gate', min: 2, max: 40, step: 0.5, value: 30, format: (v) => v.toFixed(1) + ' ns', tip: 'How long both detectors listen after the start signal. Long gates let in light of other atoms, short ones lose photons and need more hours. Only ratios taken with 6 to 14 ns go into the result.', onInput: () => { fringe = null; swept = 0; paint(); } });
  const b = ui.buttons({ 'Count 5 hours': () => start(5), '1 hour': () => start(1), 'Note the ratio': note }, { main: 'Count 5 hours' });
  const one = ui.readout('Passed'), two = ui.readout('Reflected'), both = ui.readout('Both in one gate'), luck = ui.readout('Expected by chance', 'If clicks on the two sides had nothing to do with each other: passed x reflected / number of gates.');
  const s = ui.buttons({ 'Sweep the mirror': () => begin(1), '15 sweeps': () => begin(15) }, { main: 'Sweep the mirror' });
  const vis = ui.readout('Fringe visibility', '(most \u2212 least) / (most + least), from a wave fitted to the counts of output 1.');
  ui.heading('Notebook'); const book = ui.table(['Light', 'Gates/s', 'Both', 'Chance', 'Ratio']);
  ui.buttons({ Clear: () => { runs.clear(); book.clear(); fringe = null; swept = 0; job = sweep = null; paint(); } });

  function paint() {
    const n = now(), busy = !!(job || sweep), m = closed(); delays.figure.hidden = plot.figure.hidden = m; waves.figure.hidden = !m;
    for (const k in b) b[k].hidden = m; let e = b['1 hour'].parentNode; for (let i = 0; i < 4; i++) { e = e.nextElementSibling; e.hidden = m; e.style.display = m ? 'none' : ''; } s['15 sweeps'].parentNode.nextElementSibling.style.display = m ? '' : 'none'; for (const k in s) { s[k].hidden = !m; s[k].disabled = busy; }
    b['Count 5 hours'].disabled = b['1 hour'].disabled = busy; b['Note the ratio'].disabled = busy || !P.chance(n); gate.enable(!busy);
    one(n.T ? thin(n.t) : '-'); two(n.T ? thin(n.r) : '-'); both(n.T ? thin(n.both) : '-'); luck(n.T ? P.chance(n).toFixed(1) : '-');
    if (fringe && swept && !sweep) { const q = P.visibility(Array.from({ length: P.STEPS }, (_, k) => P.path(k)), fringe.a); vis(`${(q.v * 100).toFixed(1)} \u00b1 ${(q.err * 100).toFixed(1)} %`); } else vis('-');
    bench.redraw(); delays.redraw(); plot.redraw(); waves.redraw();
  }
  function reset() { job = sweep = show = null; fringe = null; swept = 0; wait = 0; lit = { a: 0, t: 0, r: 0 }; hist = Array.from({ length: HI - LO }, (_, i) => rnd.poisson(P.delay(source.value, +rate.value, LO + i, 600))); paint(); }
  function start(h) { if (job) return; job = { key: key(), left: h * 3600, step: h * 3600 / 150, hold: 0 }; paint(); }
  function begin(n) { if (sweep) return; fringe ??= { a: new Array(P.STEPS).fill(0), b: new Array(P.STEPS).fill(0) }; sweep = { k: 0, n, hold: 0, fast: n > 1 }; paint(); }
  function note() {
    const n = now(), q = P.ratio(n); book.add([source.value === 'atoms' ? 'Atoms' : 'Diode', rate.value / 1000 + 'k', String(n.both), P.chance(n).toFixed(P.chance(n) < 100 ? 1 : 0), `${q.a.toFixed(2)}\u00a0\u00b1\u00a0${q.err.toFixed(2)}`]);
    if (source.value === 'atoms' && +rate.value === 8800 && gate.value >= 6 && gate.value <= 14) ui.answer(q.a, q.err);
  }
  ui.loop((dt) => {
    if (job) { job.hold += dt; while (job && job.hold > 1 / 45) { job.hold -= 1 / 45; const t = Math.min(job.step, job.left); runs.set(job.key, P.count(now(), source.value, +rate.value, gate.value, t, rnd)); job.left -= t; if (job.left < 1e-6) job = null; } paint(); }
    if (sweep) {
      sweep.hold += dt * (sweep.fast ? 1500 : 60);
      while (sweep && sweep.hold >= 1) { sweep.hold -= 1; const [p, q] = P.outputs(+rate.value, gate.value, P.path(sweep.k)); fringe.a[sweep.k] += rnd.poisson(p); fringe.b[sweep.k] += rnd.poisson(q); if (++sweep.k === P.STEPS) { swept++; sweep.k = 0; if (!--sweep.n) sweep = null; } }
      paint();
    }
    if (ui.calm) return;
    if (!show) { wait -= dt; if (wait > 0) return; show = { t: 0, pass: rnd() < 0.5, out: rnd() < P.outputs(8800, 9, sweep ? P.path(sweep.k) : 0)[0] / 17 }; if (!atoms()) lit.a = 1; }
    const was = show.t; show.t += dt * 1.1; if (atoms() && was < 1 && show.t >= 1) lit.a = 1;
    if (was < 2.9 && show.t >= 2.9 && atoms()) lit[(closed() ? show.out : show.pass) ? 't' : 'r'] = 1;
    lit.a = Math.max(show.t < 2.9 ? Math.min(lit.a, 1) : 0, lit.a - dt * 4); lit.t = Math.max(0, lit.t - dt * 2.5); lit.r = Math.max(0, lit.r - dt * 2.5);
    if (show.t > 3.5) { show = null; wait = 0.4; }
    if (!job && !sweep) bench.redraw();
  });
  reset();
}
