import * as P from './aspect-1982.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, RAD = Math.PI / 180, PAIRS = [[0, 0], [0, 1], [1, 0], [1, 1]];
const NAMES = [['a', 'a\u2032'], ['b', 'b\u2032']], PORTS = ['+ +', '+ \u2212', '\u2212 +', '\u2212 \u2212'];
const css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const GREEN = wavelengthRGB(551.3), VIOLET = [176, 120, 255]; // the violet line is drawn lighter than it is, to be visible

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), [BLUE, ORANGE] = ui.COLORS;
  const angle = [[0, 0], [0, 0]];                          // [polarimeter][first or second position]
  const fresh = () => [0, 1, 2, 3].map(() => ({ n: [0, 0, 0, 0], T: 0 }));
  const data = { atoms: fresh(), carried: fresh() }, curve = { atoms: new Map(), carried: new Map() };
  let now = 0, run = null, queue = [], live = [0, 0, 0, 0], liveT = 0, photons = [], flash = [0, 0, 0, 0], due = 0;
  const at = (k) => PAIRS[k].map((p, i) => angle[i][p]), theta = (k) => P.between(...at(k));
  const law = () => (source.value === 'atoms' ? P.quantum : P.carried);
  const value = (d) => P.correlation(d.n, d.T, sub.value);

  // geometry of the apparatus: x along the beam, y up, z away from us
  const geo = (w, h) => {
    const small = w < 600, base = h - 112, R = Math.min((base - 50) / 2, w * (small ? 0.19 : 0.155)), cy = 24 + R + (base - 50 - 2 * R) / 2;
    const cx = [w * (small ? 0.25 : 0.27), w * (small ? 0.75 : 0.73)];
    return { small, base, R, cy, cx, at: (i, x, y, z) => [cx[i] + x + 0.44 * z, cy - y + 0.13 * z] };
  };
  const tube = (g, [x, y], [dx, dy], d, lit, c) => {        // photomultiplier from (x, y) along (dx, dy), diameter d
    const ex = x + dx, ey = y + dy;
    g.lineCap = 'butt'; g.strokeStyle = '#6a6a6a'; g.lineWidth = d + 2; g.beginPath(); g.moveTo(x, y); g.lineTo(ex, ey); g.stroke();
    g.strokeStyle = '#2b2b2b'; g.lineWidth = d; g.stroke();
    const l = Math.hypot(dx, dy) || 1, nx = -dy / l, ny = dx / l;
    g.strokeStyle = '#464646'; g.lineWidth = d * 0.28; g.beginPath(); g.moveTo(x + nx * d * 0.2, y + ny * d * 0.2); g.lineTo(ex + nx * d * 0.2, ey + ny * d * 0.2); g.stroke();
    g.strokeStyle = lit > 0.02 ? css(c, 0.35 + 0.65 * lit) : '#8a8a8a'; g.lineWidth = 4; g.beginPath(); g.moveTo(x + nx * d / 2, y + ny * d / 2); g.lineTo(x - nx * d / 2, y - ny * d / 2); g.stroke();
  };

  const view = ui.canvas({
    ratio: 1.95, minHeight: 400, label: 'Source of photon pairs between two polarimeters that turn about the beam, and the coincidence counts',
    caption: 'Drag a ring to turn its polarimeter. Straight on is the + detector, on the arm the \u2212 detector. Not to scale; only a few of the pairs are drawn, and slowed down.',
    draw(g, w, h) {
      const G = geo(w, h), { R, cx, cy, small } = G, mid = w / 2, col = [GREEN, VIOLET], tint = [BLUE, ORANGE], out = [-1, 1], s = R * 0.21, D = Math.max(13, R * 0.27);
      // atoms and lasers
      g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.setLineDash([2, 5]); for (const o of [-4, 0, 4]) { g.beginPath(); g.moveTo(mid + o, cy + R * 0.72); g.lineTo(mid + o * 1.8, cy - R * 0.72); g.stroke(); } g.setLineDash([]);
      g.fillStyle = '#2b2b2b'; g.strokeStyle = '#6a6a6a'; g.fillRect(mid - 13, cy + R * 0.72, 26, 17); g.strokeRect(mid - 13.5, cy + R * 0.72 + 0.5, 27, 17);
      g.strokeStyle = '#8a8a8a'; g.lineWidth = 2; const q = R * 0.55; g.beginPath(); g.moveTo(mid - q, cy + q * 0.62); g.lineTo(mid + q, cy - q * 0.62); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText('Calcium oven', mid, cy + R * 0.72 + 33); g.fillText(small ? 'Lasers' : 'Two laser beams', mid + (small ? 0 : q), cy - q * 0.62 - (small ? 22 : 8));
      for (const i of [0, 1]) {
        const a = angle[i][PAIRS[now][i]] * RAD, Z = (r, t) => G.at(i, 0, r * Math.cos(t), r * Math.sin(t)), c = col[i], end = out[i] * (small ? w * 0.125 : w * 0.135);
        // ring, back half first, with a scale of degrees
        const ring = (from, to) => { g.beginPath(); for (let t = from; t <= to + 1e-6; t += Math.PI / 48) { const p = Z(R, t); t === from ? g.moveTo(...p) : g.lineTo(...p); } g.stroke(); };
        const marks = (lo, hi) => { for (let d = lo; d < hi; d += 15) { const big = d % 45 === 0, p = Z(R, d * RAD), o = Z(R * (big ? 1.09 : 1.04), d * RAD); g.beginPath(); g.moveTo(...p); g.lineTo(...o); g.stroke(); } };
        g.lineWidth = 2; g.strokeStyle = '#4a4a4a'; ring(0, Math.PI); g.lineWidth = 1; marks(0, 180);
        const arm = Z(R * 0.62, a), dir = Z(R * 0.98, a), behind = Math.sin(a) > 0, box = () => {
          const f = (x, y, z) => G.at(i, x, y * Math.cos(a) - z * Math.sin(a), y * Math.sin(a) + z * Math.cos(a));
          const V = [-1, 1].map((x) => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([y, z]) => f(x * s, y * s, z * s)));
          g.fillStyle = 'rgba(150,170,190,.10)'; g.strokeStyle = '#a3a3a3'; g.lineWidth = 1;
          for (const face of [V[0], V[1], ...[0, 1, 2, 3].map((k) => [V[0][k], V[0][(k + 1) % 4], V[1][(k + 1) % 4], V[1][k]])]) { g.beginPath(); face.forEach((p, k) => (k ? g.lineTo(...p) : g.moveTo(...p))); g.closePath(); g.fill(); g.stroke(); }
          // the film inside, sending one polarisation up the arm
          g.fillStyle = 'rgba(220,230,240,.28)'; g.beginPath(); [f(-out[i] * s, -s, -s), f(-out[i] * s, -s, s), f(out[i] * s, s, s), f(out[i] * s, s, -s)].forEach((p, k) => (k ? g.lineTo(...p) : g.moveTo(...p))); g.closePath(); g.fill();
        };
        const branch = () => { g.strokeStyle = css(c, 0.5); g.lineWidth = 2; g.beginPath(); g.moveTo(cx[i], cy); g.lineTo(...arm); g.stroke(); tube(g, arm, [dir[0] - arm[0], dir[1] - arm[1]], D, flash[2 * i + 1], c); g.fillStyle = '#ededed'; g.textAlign = 'center'; const m = Z(R * 0.83, a); g.fillText('\u2212', m[0], m[1] + 5); };
        if (behind) branch();
        g.strokeStyle = css(c, 0.5); g.lineWidth = 2; g.beginPath(); g.moveTo(mid + out[i] * 5, cy); g.lineTo(cx[i] + end, cy); g.stroke();
        box(); if (!behind) branch();
        tube(g, [cx[i] + end * 0.62, cy], [end * 0.98, 0], D, flash[2 * i], c); g.fillStyle = '#ededed'; g.textAlign = 'center'; g.fillText('+', cx[i] + end * 1.12, cy + 5);
        g.lineWidth = 2; g.strokeStyle = '#6a6a6a'; ring(Math.PI, TAU); g.lineWidth = 1; marks(180, 360);
        // axis of the passed polarisation
        const A = Z(R * 1.13, a), B = Z(R, a), A2 = Z(R * 1.13, a + Math.PI), B2 = Z(R, a + Math.PI); g.strokeStyle = tint[i]; g.lineWidth = 4; g.beginPath(); g.moveTo(...B); g.lineTo(...A); g.moveTo(...B2); g.lineTo(...A2); g.stroke();
        // labels
        g.textAlign = 'center'; g.fillStyle = '#a3a3a3'; g.fillText(small ? ['Polarimeter I', 'Polarimeter II'][i] : ['Polarimeter I, 551.3 nm', 'Polarimeter II, 422.7 nm'][i], cx[i], G.base - 2);
        g.fillStyle = tint[i]; g.font = '600 17px system-ui, sans-serif'; g.fillText(`${NAMES[i][PAIRS[now][i]]} = ${angle[i][PAIRS[now][i]]}\u00b0`, cx[i], G.base + 18); g.font = '13px system-ui, sans-serif';
      }
      // photons on their way
      for (const p of photons) for (const i of [0, 1]) {
        const far = Math.abs(cx[i] - mid), minus = p.port[i], a = angle[i][PAIRS[now][i]] * RAD, u = p.t; let x, y;
        if (u < 1) { x = mid + out[i] * far * u; y = cy; } else { const v = Math.min(1, (u - 1) * 2.4); if (minus) [x, y] = G.at(i, 0, R * 0.62 * v * Math.cos(a), R * 0.62 * v * Math.sin(a)); else { x = cx[i] + v * out[i] * w * 0.08; y = cy; } }
        g.fillStyle = css(col[i]); g.beginPath(); g.arc(x, y, 3.5, 0, TAU); g.fill();
      }
      g.fillStyle = '#ededed'; g.beginPath(); g.arc(mid, cy, 4, 0, TAU); g.fill();
      // counters
      const n = run ? live : data[source.value][now].n, T = run ? liveT : data[source.value][now].T, wide = Math.min(small ? w - 24 : w * 0.3, 380), x0 = mid - wide / 2, y0 = small ? G.base + 28 : G.base - 4;
      const top = Math.max(1, (P.RATE / 2 + P.ACCIDENTAL) * Math.max(100, T));
      if (!small) { g.textAlign = 'center'; g.fillStyle = '#a3a3a3'; g.fillText(T ? `Coincidences in ${T.toFixed(0)} s` : 'Coincidences', mid, y0 + 8); }
      for (let k = 0; k < 4; k++) {
        const y = y0 + (small ? 2 : 18) + k * (small ? 20 : 22), L = x0 + 34, W = wide - 34 - 58;
        g.textAlign = 'left'; g.fillStyle = '#cfcfcf'; g.fillText(PORTS[k], x0, y + 12); g.fillStyle = '#1d1d1d'; g.fillRect(L, y, W, 14);
        g.fillStyle = k === 0 || k === 3 ? '#d8d8d8' : '#8a8a8a'; g.fillRect(L, y, W * Math.min(1, n[k] / top), 14);
        if (T) { g.fillStyle = '#050505'; g.fillRect(L + W * P.ACCIDENTAL * T / top, y, 1.5, 14); }
        g.textAlign = 'right'; g.fillStyle = '#cfcfcf'; g.fillText(String(Math.round(n[k])).replace(/\B(?=(\d{3})+$)/g, '\u2009'), x0 + wide, y + 12);
      }
    },
    grab: (p) => { const G = geo(p.w, p.h); return !run && G.cx.some((x) => Math.hypot(p.x - x, p.y - G.cy) < G.R * 1.35); },
    drag(p) {
      if (run || p.type === 'up') return; const G = geo(p.w, p.h), i = p.x < p.w / 2 ? 0 : 1, z = (p.x - G.cx[i]) / 0.44, y = G.cy - p.y + 0.13 * z;
      if (p.type === 'down') p.event.target.held = Math.hypot(p.x - G.cx[i], p.y - G.cy) < G.R * 1.35 ? i : -1;
      if (p.event.target.held !== i) return;
      const d = (Math.round(Math.atan2(z, y) / RAD / 2.5) * 2.5 + 360) % 180; knobs[i][PAIRS[now][i]].set(d);
    },
  });

  // the four settings and the sum
  const board = ui.canvas({
    ratio: 4.2, minHeight: 236, label: 'The four settings, their correlations and the sum S',
    draw(g, w, h) {
      const small = w < 600, cw = w / 4, r = small ? 25 : 32, cy = small ? 38 : 42;
      for (let k = 0; k < 4; k++) {
        const x = cw * (k + 0.5), d = data[source.value][k], [p, q] = PAIRS[k];
        if (k === now) { g.fillStyle = '#1c1c1c'; g.fillRect(cw * k + 3, 3, cw - 6, small ? 124 : 122); }
        g.strokeStyle = '#4a4a4a'; g.lineWidth = 1; g.beginPath(); g.arc(x, cy, r, 0, TAU); g.stroke();
        at(k).forEach((a, i) => { const s = Math.sin(a * RAD) * r, c = Math.cos(a * RAD) * r; g.strokeStyle = [BLUE, ORANGE][i]; g.lineWidth = i ? 2 : 5; g.beginPath(); g.moveTo(x - s, cy + c); g.lineTo(x + s, cy - c); g.stroke(); });
        g.textAlign = 'center'; g.fillStyle = '#a3a3a3'; g.fillText(`E(${NAMES[0][p]}, ${NAMES[1][q]})`, x, cy + r + 19);
        const v = value(d); g.fillStyle = d.T ? '#ededed' : '#6a6a6a'; g.font = '600 16px system-ui, sans-serif'; g.fillText(d.T ? signed(v.E, 3) : 'not yet', x, cy + r + 39);
        g.font = '20px system-ui, sans-serif'; g.fillStyle = '#cfcfcf'; if (k) g.fillText(P.SIGN[k] < 0 ? '\u2212' : '+', cw * k, cy + r + 40); g.font = '13px system-ui, sans-serif';
      }
      const y = h - 48, X = (v) => w / 2 + v / 3.2 * (w / 2 - 16);
      g.fillStyle = '#242424'; g.fillRect(X(-2), y - 13, X(2) - X(-2), 26);
      g.strokeStyle = '#8a8a8a'; g.lineWidth = 1; g.beginPath(); g.moveTo(X(-3.2), y); g.lineTo(X(3.2), y); g.stroke();
      g.textAlign = 'center'; for (const v of [-2, -1, 0, 1, 2]) { g.beginPath(); g.moveTo(X(v), y - 5); g.lineTo(X(v), y + 5); g.stroke(); g.fillStyle = '#a3a3a3'; g.fillText(String(v).replace('-', '\u2212'), X(v), y + 30); }
      g.beginPath(); for (const v of [-2 * Math.SQRT2, 2 * Math.SQRT2]) { g.moveTo(X(v), y - 13); g.lineTo(X(v), y + 13); } g.stroke(); g.fillText('2\u221a2', X(2 * Math.SQRT2), y + 30);
      g.fillStyle = '#8a8a8a'; g.fillText(small ? 'Reach of carried properties' : 'Reach of photons that carry their properties from the source', w / 2, y - 21);
      for (const m of ['carried', 'atoms']) { const t = total(m); if (!t) continue; const c = m === 'atoms' ? '#ffffff' : ui.COLORS[3], e = Math.max(1.5, (X(t.err) - X(0))); g.fillStyle = c; g.fillRect(X(t.S) - e, y - 9, 2 * e, 18); g.textAlign = t.S > 1.5 ? 'right' : 'center'; g.font = '600 15px system-ui, sans-serif'; if (m === source.value) { const s = `S = ${signed(t.S, 3).replace('+', '')}`, right = t.S > 1.5, q = g.measureText(s).width, x = X(t.S) - (right ? e + 8 : e + 8 + q); g.textAlign = 'left'; const l = right ? x - q : x; g.fillStyle = '#242424'; g.fillRect(l - 4, y - 9, q + 8, 18); g.fillStyle = c; g.fillText(s, l, y + 5); } g.font = '13px system-ui, sans-serif'; }
    },
    drag(p) { if (p.type === 'down' && p.y < 126 && !run) which.set(String(Math.min(3, Math.floor(p.x / p.w * 4)))); },
  });
  const signed = (v, d) => (v < 0 ? '\u2212' : '+') + Math.abs(v).toFixed(d);
  const total = (m) => (data[m].every((d) => d.T) ? P.combine(data[m].map(value)) : null);

  const line = (f) => Array.from({ length: 91 }, (_, t) => [t, f(t)]);
  const plot = ui.plot({ x: 'Angle between the polarimeters, degrees', y: 'Correlation E', xlim: [-2, 92], ylim: [-1.1, 1.1], ratio: 2.9, minHeight: 210, series: () => {
    const pts = (m) => [...curve[m]].map(([t, d]) => { const v = value(d); return [t, v.E, v.err]; });
    return [{ points: pts('atoms'), dots: true, line: false, color: '#ffffff', name: 'Calcium pairs' }, { points: pts('carried'), dots: true, line: false, color: ui.COLORS[3], name: 'Carried direction' }, ...(theory.value ? [{ points: line(P.quantum), color: '#8a8a8a' }, { points: line(P.carried), color: ui.COLORS[3], dash: true }] : [{ points: [[0, 0], [90, 0]], color: '#3a3a3a' }])];
  } });

  ui.heading('Polarimeters', 'Each polarimeter has two positions to choose from. The angle is that of the polarisation it lets straight through to the + detector.');
  const change = (i, p) => (v) => { angle[i][p] = v; PAIRS.forEach((q, k) => { if (q[i] === p) for (const m in data) data[m][k] = { n: [0, 0, 0, 0], T: 0 }; }); which.set(String(PAIRS.findIndex((q) => q[i] === p && q[1 - i] === PAIRS[now][1 - i])), true); now = +which.value; show(); };
  const deg = (v) => `${+v.toFixed(1)}\u00b0`;
  const knobs = [0, 1].map((i) => [0, 1].map((p) => ui.slider({ label: `${['I', 'II'][i]}, ${['first', 'second'][p]} ${NAMES[i][p]}`, min: 0, max: 177.5, step: 2.5, value: 0, format: deg, onInput: change(i, p) })));
  ui.heading('Setting to count');
  const which = ui.choice({ options: Object.fromEntries(PAIRS.map(([p, q], k) => [k, `${NAMES[0][p]}, ${NAMES[1][q]}`])), value: 0, onChange(v) { if (run) { which.set(String(now), true); return; } now = +v; show(); } });
  const b = ui.buttons({
    'Count for 100 s': () => begin([now]),
    'Count all four': () => begin([0, 1, 2, 3]),
    Clear: () => { for (const m in data) { data[m] = fresh(); curve[m].clear(); } book.clear(); show(); },
  }, { main: 'Count for 100 s' });
  const Eout = ui.readout('Correlation E', '(same \u2212 different) / all. Same: both + or both \u2212. +1 means always the same, \u22121 always different, 0 no relation.');
  const Sout = ui.readout('S', 'E(a, b) \u2212 E(a, b\u2032) + E(a\u2032, b) + E(a\u2032, b\u2032).\nFor each pair that carries its answers with it, this sum is +2 or \u22122. An average can then not pass 2.');
  const sub = ui.toggle({ label: 'Subtract accidental coincidences', value: true, tip: 'Two unrelated photons can fall into the same 20 ns. Their number follows from the single counts: about 10 per second in each channel. The dark line in each bar marks it.', onChange: () => show() });
  ui.heading('Source', 'The second choice is a computer model, not an experiment: both photons leave with the same hidden direction, and each goes to + if its polarimeter lies within 45\u00b0 of it.');
  const source = ui.choice({ options: { atoms: 'Calcium atoms', carried: 'Carried direction' }, value: 'atoms', onChange(v) { if (run) { source.set(run.m, true); return; } show(); } });
  const theory = ui.toggle({ label: 'Show what each theory expects', onChange: () => plot.redraw() });
  ui.heading('Notebook');
  const book = ui.table(['I', 'II', '++', '+\u2212', '\u2212+', '\u2212\u2212', 'E']);

  function begin(list) { if (run) return; queue = list.slice(1); launch(list[0]); }
  function launch(k) {
    now = k; which.set(String(k), true); const E = law()(theta(k)); run = { m: source.value, k, E, n: P.count(rnd, E, 100), t: 0 }; live = [0, 0, 0, 0]; liveT = 0; lock(true);
  }
  const lock = (on) => { for (const k in b) b[k].disabled = on; knobs.flat().forEach((s) => s.enable(!on)); };
  function finish() {
    const { m, k, n } = run, t = theta(k), add = (d) => { n.forEach((v, i) => { d.n[i] += v; }); d.T += 100; };
    add(data[m][k]); if (!curve[m].has(t)) curve[m].set(t, { n: [0, 0, 0, 0], T: 0 }); add(curve[m].get(t));
    book.add([...at(k).map(deg), ...n.map(String), signed(P.correlation(n, 100, sub.value).E, 2)]); run = null;
    if (queue.length) launch(queue.shift()); else lock(false);
    show(true);
  }
  function show(fromCount) {
    const d = data[source.value][now], v = value(d), t = total(source.value);
    Eout(d.T ? `${signed(v.E, 3)} \u00b1 ${v.err.toFixed(3)}` : '-'); Sout(t ? `${t.S.toFixed(3)} \u00b1 ${t.err.toFixed(3)}` : '-');
    if (fromCount && source.value === 'atoms' && t) ui.answer(t.S, t.err);
    view.redraw(); board.redraw(); plot.redraw();
  }
  ui.loop((dt) => {
    if (!run && !photons.length && !flash.some((f) => f > 0.02)) return;
    if (run) {
      run.t += dt / 2.6; const f = Math.min(1, run.t); live = run.n.map((v) => v * f); liveT = 100 * f;
      due -= dt; if (due < 0 && f < 0.85 && !ui.calm) { due = 0.09; let u = rnd(), k = 0; const p = P.chances(run.E); while (k < 3 && u > p[k]) u -= p[k++]; photons.push({ t: 0, port: [k >> 1, k & 1] }); }
      if (run.t >= 1) finish();
    }
    flash = flash.map((f) => f * Math.exp(-dt * 9));
    for (const p of photons) { p.t += dt * 2.6; if (p.t > 1.42) { flash[p.port[0]] = 1; flash[2 + p.port[1]] = 1; } }
    photons = photons.filter((p) => p.t <= 1.42); view.redraw();
  });
  show();
}
