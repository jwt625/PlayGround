import * as P from './ligo-2015.physics.js';

export default async function (ui) {
  const get = async (n) => { const r = await fetch(`x/ligo-2015-data/${n}.bin`); if (!r.ok) throw new Error(n); return P.spectrum(new Float32Array(await r.arrayBuffer())); };
  const [H, L] = await Promise.all([get('H1'), get('L1')]);
  const N = H.re.length, [BLUE, ORANGE, GREEN] = ui.COLORS;
  let h, l, sum, marks = [], fit = null, span = 16, delay = null;
  const start = () => (span > 4 ? 0 : P.EVENT + (span < 0.5 ? 0.035 : 0.15) - span);

  const trace = ui.canvas({
    ratio: 2.3, minHeight: 280, label: 'Strain recorded at Hanford and Livingston against time',
    draw(g, w, hh) {
      const a = start(), b = a + span, L0 = 62, B = 40, T = 26, X = (t) => L0 + (t - a) / span * (w - L0 - 12);
      const lines = both.value ? [[sum, GREEN, 'Both added', 0, 1]] : [[l, ORANGE, 'Livingston', shift.value / 1e3, flip.value ? -1 : 1], [h, BLUE, 'Hanford', 0, 1]];
      let top = 0; for (const [x] of lines) for (let i = Math.max(1100, Math.floor(a * P.RATE)); i < Math.min(N - 1100, b * P.RATE); i++) top = Math.max(top, Math.abs(x[i]));
      top *= 1.1; const mid = (T + hh - B) / 2, Y = (v) => mid - v / top * (hh - T - B) / 2;
      g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      const st = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5].find((s) => s / span * (w - L0) > 62);
      for (let k = Math.ceil(a / st); k * st <= b; k++) { g.beginPath(); g.moveTo(X(k * st), T); g.lineTo(X(k * st), hh - B); g.stroke(); g.fillText(String(+(k * st).toFixed(2)), X(k * st), hh - B + 17); }
      g.fillText('Seconds after 09:50:37 UTC', (L0 + w) / 2, hh - 6);
      const tick = 10 ** Math.floor(Math.log10(top)) * (top / 10 ** Math.floor(Math.log10(top)) > 5 ? 5 : top / 10 ** Math.floor(Math.log10(top)) > 2 ? 2 : 1);
      g.textAlign = 'right'; for (const v of [-tick, 0, tick]) { g.beginPath(); g.moveTo(L0, Y(v)); g.lineTo(w - 12, Y(v)); g.stroke(); g.fillText(ui.num(v, 2), L0 - 7, Y(v) + 4); }
      g.save(); g.translate(13, mid); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText('Strain, 10⁻²¹', 0, 0); g.restore();
      g.textAlign = 'left'; let lx = L0;
      for (const [x, c, name, s, sign] of lines) {
        g.fillStyle = c; g.fillRect(lx, 11, 12, 4); g.fillStyle = '#cfcfcf'; g.fillText(name, lx + 17, 17); lx += g.measureText(name).width + 36;
        g.strokeStyle = c; g.lineWidth = span < 0.5 ? 2 : 1; g.beginPath();
        const i0 = Math.max(0, Math.floor((a - s) * P.RATE)), i1 = Math.min(N - 1, Math.ceil((b - s) * P.RATE)), per = (i1 - i0) / w;
        if (per > 3) for (let p = 0; p < w; p++) { let lo = 1e9, hi = -1e9; for (let i = Math.floor(i0 + p * per); i < i0 + (p + 1) * per; i++) { const v = sign * (x[i] ?? 0); lo = Math.min(lo, v); hi = Math.max(hi, v); } const q = X(i0 / P.RATE + s + p * per / P.RATE); if (q < L0 || q > w - 12) continue; g.moveTo(q, Y(lo)); g.lineTo(q, Y(hi) - 0.5); }
        else for (let i = i0, up = true; i <= i1; i++) { const q = X(i / P.RATE + s); if (q < L0 || q > w - 12) continue; up ? g.moveTo(q, Y(sign * x[i])) : g.lineTo(q, Y(sign * x[i])); up = false; }
        g.stroke();
      }
      g.lineWidth = 1.5; g.strokeStyle = '#ededed';
      for (const t of marks) if (t > a && t < b) { g.beginPath(); g.arc(X(t), Y(0), 5, 0, 7); g.stroke(); }
      trace.time = (px) => a + (px - L0) / (w - L0 - 12) * span;
    },
    drag(p) {
      if (p.type !== 'down') return;
      const z = P.crossings(both.value ? sum : h, start() + 0.001, Math.min(start() + span, 15.9)), t = trace.time(p.x);
      const near = z.reduce((q, v) => (Math.abs(v - t) < Math.abs(q - t) ? v : q), Infinity);
      if (Math.abs(near - t) > span * 0.03 || span > 1) return;
      const i = marks.indexOf(near); i < 0 ? marks.push(near) : marks.splice(i, 1);
      marks.sort((x, y) => x - y); mass();
    },
  });
  const spec = ui.plot({ x: 'Frequency, Hz', y: 'Noise, 10⁻²¹ per root Hz', xlog: true, ylog: true, xlim: [10, 1000], ratio: 3.2, minHeight: 190,
    series: () => [{ points: dh, color: BLUE, name: 'Hanford' }, { points: dl, color: ORANGE, name: 'Livingston' }, { points: [[lo.value, 1e-6], [lo.value, 1e6]], color: '#8a8a8a' }, { points: [[hi.value, 1e-6], [hi.value, 1e6]], color: '#8a8a8a' }], ylim: [0.002, 3000] });
  const line = ui.plot({ x: 'Time, s', y: 'f to the power −8/3, 10⁻⁵', ratio: 3.2, minHeight: 190, series: () => {
    const tf = P.frequencies(marks), s = [{ points: tf.map(([t, f]) => [t, f ** (-8 / 3) * 1e5]), dots: true, line: false, color: GREEN, name: tf.length ? 'Your crossings' : '' }];
    if (fit?.mass > 0) { const [mt, my] = fit.mean, q = (t) => [t, (my + fit.slope * (t - mt)) * 1e5]; s.push({ points: [q(tf[0][0] - 0.005), q(Math.min(fit.merger, tf.at(-1)[0] + 0.01))], color: '#cfcfcf', name: 'Straight line' }); }
    return s;
  }, xlim: () => (marks.length > 1 ? null : [8.33, 8.43]), ylim: () => (marks.length > 1 ? null : [0, 7]) });

  ui.heading('View');
  const zoom = ui.choice({ options: { all: '16 s', one: '1 s', near: '0.2 s' }, value: 'all', onChange(v) { span = { all: 16, one: 1, near: 0.2 }[v]; trace.redraw(); } });
  ui.heading('Filter', 'Below about 30 Hz the ground shakes the mirrors. At high frequency single photons make noise. The sharp peaks are the mains at 60 Hz, calibration signals and vibrating suspension wires.');
  const lo = ui.slider({ label: 'Lower cut-off', min: 1, max: 80, step: 1, value: 1, unit: 'Hz', format: (v) => `${v.toFixed(0)} Hz`, onInput: () => work() });
  const hi = ui.slider({ label: 'Upper cut-off', min: 100, max: 1000, step: 10, value: 1000, format: (v) => `${v.toFixed(0)} Hz`, onInput: () => work() });
  const notch = ui.toggle({ label: 'Remove instrument lines', onChange: () => work() });
  ui.heading('Compare the two sites');
  const flip = ui.toggle({ label: 'Turn Livingston upside down', onChange: () => work() });
  const shift = ui.slider({ label: 'Livingston later by', min: -12, max: 12, step: 0.1, value: 0, format: (v) => `${v.toFixed(1)} ms`, tip: 'Light needs 10 ms between the sites. A wave cannot be later than that.', onInput: () => work() });
  const agree = ui.readout('Agreement', 'Correlation of the two records between 8.32 s and 8.45 s. 1 is identical, 0 unrelated.');
  const noted = ui.readout('Delay noted');
  ui.buttons({ 'Note this delay': () => { delay = shift.value; noted(delay.toFixed(1) + ' ms'); } });
  const both = ui.toggle({ label: 'Show both added', tip: 'The average of Hanford and Livingston, as turned and shifted above. The wave stays, part of the noise cancels.', onChange: () => { marks = []; mass(); } });
  ui.heading('Zero crossings', 'Click or tap a crossing of the zero line in the 0.2 s view to mark it; again to remove it. Or step through them with the button.');
  const mark = () => { if (span > 0.5) { zoom.set('near'); } const z = P.crossings(both.value ? sum : h, marks.length ? marks.at(-1) + 1 / P.RATE : 8.345, 8.43).filter((t) => !marks.length || t > marks.at(-1) + 5e-4); if (z.length) { marks.push(z[0]); mass(); } };
  const b = ui.buttons({ 'Mark the next one': mark, 'Clear marks': () => { marks = []; mass(); } });
  const count = ui.readout('Marked'), f1 = ui.readout('Frequency, first to last'), mc = ui.readout('Chirp mass', 'The product of the two masses to the power 3/5, divided by their sum to the power 1/5. It sets how fast the pitch rises.');

  function mass() {
    const tf = P.frequencies(marks); fit = tf.length > 2 ? P.chirpMass(tf) : null;
    count(String(marks.length)); f1(tf.length ? `${tf[0][1].toFixed(0)} to ${tf.at(-1)[1].toFixed(0)} Hz` : '-');
    const ok = fit?.mass > 0;
    mc(ok ? `${fit.mass.toFixed(1)} \u00b1 ${fit.err.toFixed(1)} solar masses` : tf.length > 2 ? 'the pitch does not rise' : '-');
    if (ok && tf.length > 4) ui.answer(fit.mass, fit.err);
    trace.redraw(); line.redraw();
  }
  function work() {
    h = P.filter(H, lo.value <= 1 ? 0 : lo.value, hi.value >= 1000 ? 1e9 : hi.value, notch.value); l = P.filter(L, lo.value <= 1 ? 0 : lo.value, hi.value >= 1000 ? 1e9 : hi.value, notch.value);
    const s = shift.value / 1e3 * P.RATE, k = flip.value ? -1 : 1;
    sum = h.map((v, i) => { const p = i - s, j = Math.floor(p); return j < 0 || j > N - 2 ? 0 : (v + k * (l[j] + (l[j + 1] - l[j]) * (p - j))) / 2; });
    agree((k * P.match(h, l, shift.value / 1e3, 8.32, 8.45)).toFixed(2)); marks = []; mass(); spec.redraw();
  }
  const dh = P.density(H), dl = P.density(L);
  work();
}
