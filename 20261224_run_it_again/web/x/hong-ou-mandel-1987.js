import * as P from './hong-ou-mandel-1987.physics.js';

const LO = 240, HI = 380;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), centre = 288 + Math.round(rnd() * 340) / 10;
  let pts = [], old = [], pairs = [], job = null, queue = 0, clock = 0, flash = [0, 0, 0], shown = [0, 0, '-'];
  const opt = () => ({ band: P.BAND * +filter.value, deg: pol.value });

  // main view: crystal, two mirrors, sliding splitter, two detectors
  const RED = '#ff5a3c';
  const view = ui.canvas({
    ratio: 2, minHeight: 330, label: 'Crystal, two mirrors, a sliding beam splitter and two detectors',
    caption: 'Seen from above, not to scale. The travel of the splitter is drawn far larger than it is.',
    draw(g, w, h) {
      const s = w < 560, y0 = h * 0.45, X = { c: w * (s ? 0.13 : 0.14), m: w * 0.4, b: w * 0.66, d: w * (s ? 0.88 : 0.87) }, up = h * 0.33;
      const by = y0 - (pos.value - (LO + HI) / 2) / (HI - LO) * h * 0.13, k = up / (X.b - X.m), dy = k * (X.d - X.b);
      const line = (a, b, c, d) => { g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); };
      const text = (t, x, y, al = 'center', c = '#a3a3a3') => { g.fillStyle = c; g.textAlign = al; g.fillText(t, x, y); };
      // beams
      g.lineWidth = 3; g.strokeStyle = 'rgba(150,92,255,.75)'; line(0, y0, X.c, y0);
      g.lineWidth = 1; g.strokeStyle = 'rgba(150,92,255,.25)'; line(X.c, y0, X.c + w * 0.09, y0); g.fillStyle = '#3a3a3a'; g.fillRect(X.c + w * 0.09, y0 - 9, 6, 18);
      g.lineWidth = 7; g.lineCap = 'round'; g.strokeStyle = 'rgba(255,70,40,.13)';
      for (const q of [-1, 1]) { g.beginPath(); g.moveTo(X.c, y0); g.lineTo(X.m, y0 + q * up); g.lineTo(X.b, y0); g.lineTo(X.d, y0 - q * dy); g.stroke(); }
      g.lineCap = 'butt';
      // micrometer screw that carries the splitter
      const my = h - (s ? 60 : 56), turn = (pos.value * 0.6) % 8;
      g.fillStyle = '#77716a'; g.fillRect(X.b - 3, by + 4, 6, my - by - 4);
      g.fillStyle = '#4a4a48'; g.fillRect(X.b - 13, my, 26, 13); g.fillStyle = '#8b8b88'; g.fillRect(X.b - 19, my + 13, 38, 30);
      g.strokeStyle = '#3a3a3a'; g.lineWidth = 1.5; g.save(); g.beginPath(); g.rect(X.b - 19, my + 13, 38, 30); g.clip();
      for (let i = -16 + turn; i < 40; i += 8) line(X.b - 19 + i, my + 13, X.b - 19 + i, my + 43); g.restore();
      text(pos.value.toFixed(1) + ' \u00b5m', X.b + 27, my + 34, 'left', '#ededed');
      // splitter: a plate lying along the axis
      const L = w * 0.075; g.fillStyle = 'rgba(170,205,225,.32)'; g.strokeStyle = '#c4dbe6'; g.lineWidth = 1; g.fillRect(X.b - L, by - 1, 2 * L, 8); g.strokeRect(X.b - L, by - 1, 2 * L, 8);
      g.strokeStyle = '#fff'; g.lineWidth = 1.5; line(X.b - L, by - 1, X.b + L, by - 1);
      // mirrors, crystal, filters, detectors
      for (const q of [-1, 1]) {
        const yy = y0 + q * up; g.fillStyle = '#d5d5d5'; g.fillRect(X.m - w * 0.055, q < 0 ? yy - 4 : yy, w * 0.11, 4); g.fillStyle = '#555'; g.fillRect(X.m - w * 0.055, q < 0 ? yy - 10 : yy + 4, w * 0.11, 6);
        const a = Math.atan2(q * dy, X.d - X.b), f = flash[q < 0 ? 0 : 1];
        g.save(); g.translate(X.d, y0 + q * dy); g.rotate(a);
        g.fillStyle = 'rgba(214,60,40,.65)'; g.fillRect(-26, -12, 5, 24);
        g.fillStyle = '#5c5c5a'; g.fillRect(-12, -14, s ? 34 : 50, 28); g.fillStyle = f > 0 ? `rgba(255,${120 + 100 * f},${90 + 120 * f},${0.3 + 0.7 * f})` : '#222'; g.fillRect(-14, -10, 6, 20); g.restore();
      }
      g.fillStyle = 'rgba(190,215,235,.25)'; g.strokeStyle = '#9fb4c2'; g.lineWidth = 1; const cw = w * 0.032; g.fillRect(X.c - cw, y0 - 13, 2 * cw, 26); g.strokeRect(X.c - cw, y0 - 13, 2 * cw, 26);

      // photons on their way
      const wave = (x, y, a, amp) => { g.save(); g.translate(x, y); g.rotate(a); g.strokeStyle = RED; g.lineWidth = 1.7; g.beginPath(); for (let i = -13; i <= 13; i++) { const e = Math.exp(-i * i / 55) * amp; g.lineTo(i, e * Math.sin(i * 1.25)); } g.stroke(); g.restore(); };
      const th = Math.atan2(up, X.b - X.m), th0 = Math.atan2(up, X.m - X.c);
      for (const p of pairs) for (const q of [-1, 1]) {
        const t = p.t; // 0 to 1 mirror, 1 to 2 splitter, 2 to 3 detector
        if (t < 1) wave(X.c + (X.m - X.c) * t, y0 + q * up * t, q * th0, 7);
        else if (t < 2) wave(X.m + (X.b - X.m) * (t - 1), y0 + q * up * (2 - t), -q * th, 7);
        else { const e = p.out[q < 0 ? 0 : 1], z = t - 2, both = p.out[0] === p.out[1], o = both ? q * 5 : 0; wave(X.b + (X.d - X.b - 16) * z + o * Math.sin(th), y0 + e * dy * z * 0.93 + o * Math.cos(th) * -e, e * th, 7); }
      }

      // the two packets at the splitter, enlarged
      if (packets.value) {
        const bx = X.c + (X.m - X.c) * 0.72, bw = (X.b - L - 8) - bx, bh = Math.min(up * 1.0, 92), top = y0 - bh / 2, px = bw / 130, d = 2 * (pos.value - centre), sg = Math.SQRT2 / opt().band * P.C * px;
        g.fillStyle = '#0b0b0b'; g.strokeStyle = '#4a4a4a'; g.fillRect(bx, top, bw, bh); g.strokeRect(bx, top, bw, bh); g.save(); g.beginPath(); g.rect(bx, top, bw, bh); g.clip();
        for (const q of [-1, 1]) { const mid = bx + bw / 2 + q * d / 2 * px, yy = y0 + q * bh * 0.2 - 5; g.strokeStyle = RED; g.lineWidth = 1.3; g.beginPath(); for (let x = 0; x <= bw; x += 0.7) { const u = bx + x - mid; g.lineTo(bx + x, yy + bh * 0.16 * Math.exp(-u * u / (2 * sg * sg)) * Math.cos(u * 0.9)); } g.stroke(); }
        g.restore(); g.fillStyle = '#cfcfcf'; g.fillRect(bx + 8, top + bh - 7, 20 * px, 2); text('20 \u00b5m', bx + 13 + 20 * px, top + bh - 3, 'left');
      }

      text(s ? 'UV laser' : 'UV laser, 351.1 nm', 6, y0 - 22, 'left'); text('Crystal', X.c, y0 + 32); text('Mirror', X.m, y0 - up - 16 < 12 ? y0 - up + 18 : y0 - up - 16); text('Mirror', X.m, y0 + up + 25);
      text(s ? 'Splitter' : 'Beam splitter', X.b + L + 7, by + 7, 'left'); text('Detector 1', w - 8, 17, 'right'); text('Detector 2', w - 8, y0 + dy + (s ? 40 : 44), 'right');
      // the counter
      const u = h - 14; text('Counted together', 10, u - 24, 'left'); g.font = '600 24px system-ui, sans-serif'; text(String(shown[2]), 10, u + 3, 'left', flash[2] > 0.3 ? '#fff' : '#ededed'); g.font = '13px system-ui, sans-serif';
    },
    grab: (p) => Math.abs(p.x - p.w * 0.66) < 30 && p.y > p.h * 0.3,
    drag(p) { if (job || queue) return; pos.set(Math.max(LO, Math.min(HI, (LO + HI) / 2 + (p.h * 0.45 - p.y) / (p.h * 0.13) * (HI - LO)))); },
  });

  const plot = ui.plot({
    x: 'Position of the splitter, \u00b5m', y: 'Coincidences in 10 min', xlim: [LO, HI], ylim: [0, 1050], ratio: 2.4, minHeight: 240,
    series: () => {
      const l = P.levels(pts), r = [{ points: old, dots: true, color: '#4d4d4d' }, { points: pts, dots: true, color: ui.COLORS[0] }];
      if (l) r.push({ points: [[LO, l.half], [HI, l.half]], color: '#8a8a8a', dash: true }, { points: [[left.value, 0], [left.value, l.wings]], color: ui.COLORS[1] }, { points: [[right.value, 0], [right.value, l.wings]], color: ui.COLORS[1] });
      else if (!job) r.push({ points: [[pos.value, 0], [pos.value, 60]], color: '#cfcfcf' });
      return r;
    },
    click(x) { if (P.levels(pts)) { const m = Math.abs(x - left.value) < Math.abs(x - right.value) ? left : right; m.set(Math.round(x * 5) / 5); } else if (!job) pos.set(Math.round(x)); },
  });
  const paint = () => { view.redraw(); plot.redraw(); };

  ui.heading('Beam splitter', 'A micrometer moves the splitter. It brings it closer to one mirror and further from the other, so one photon gains what the other loses.');
  const pos = ui.slider({ label: 'Position', min: LO, max: HI, step: 0.5, value: 250, format: (v) => v.toFixed(1) + ' \u00b5m', onInput: () => { shown[2] = '-'; paint(); } });
  const step = ui.choice({ options: { 10: '10 \u00b5m steps', 5: '5 \u00b5m', 2: '2 \u00b5m', 1: '1 \u00b5m' }, value: 10 });
  const b = ui.buttons({ 'Count here': () => start(1), 'Count a row': () => (queue ? stop() : start(12)) }, { main: 'Count a row' });

  ui.heading('Counters', 'One run lasts 10 minutes and passes here in under a second. Pairs within 7.5 ns count as together. Chance pairs, estimated from pulses 35 to 80 ns apart, are subtracted.');
  const s1 = ui.readout('Detector 1', 'All pulses of one detector in 10 minutes, whether or not the other fired. The rate is assumed; the paper does not give it.'), s2 = ui.readout('Detector 2'), s3 = ui.readout('Together, less chance pairs');

  ui.heading('Width of the dip', 'The dashed line is halfway between the average of your high readings and the average of your two lowest. Click the plot or use these sliders to place the marks.');
  const left = ui.slider({ label: 'Left mark', min: LO, max: HI, step: 0.2, value: 250, format: (v) => v.toFixed(1) + ' \u00b5m', onInput: paint });
  const right = ui.slider({ label: 'Right mark', min: LO, max: HI, step: 0.2, value: 370, format: (v) => v.toFixed(1) + ' \u00b5m', onInput: paint });
  const b2 = ui.buttons({ 'Read the width': read, Clear: () => { stop(); pts = []; old = []; book.clear(); paint(); able(); } }, { main: 'Read the width' });
  const book = ui.table(['Dip, \u00b5m', 'Divided by c', 'Doubled, fs']);

  ui.heading('Change the photons');
  const fresh = () => { if (pts.length) { old = pts; pts = []; } stop(); paint(); able(); };
  const filter = ui.choice({ options: { 1: 'Filters of 1987', 0.5: 'Half the band' }, value: 1, onChange: fresh });
  const pol = ui.slider({ label: 'Turn one photon', min: 0, max: 90, step: 5, value: 0, format: (v) => v + '\u00b0', tip: 'Turns the polarisation of one photon. At 90 degrees the two can be told apart, whatever the timing. This was not part of the 1987 experiment.', onInput: fresh });
  const packets = ui.toggle({ label: 'Show the two packets at the splitter', tip: 'No instrument could show this. It is calculated from the filters and the position of the splitter, and gives away where the dip is.', onChange: paint });

  function able() { const l = P.levels(pts); b2['Read the width'].disabled = !l || !!job; b2.Clear.disabled = !pts.length && !old.length; b['Count a row'].textContent = queue ? 'Stop' : 'Count a row'; b['Count here'].disabled = !!job; pos.enable(!job); left.enable(!!l); right.enable(!!l); }
  function stop() { queue = 0; job = null; able(); }
  function start(n) { queue = n; next(); }
  function next() {
    const r = P.run(pos.value - centre, opt(), rnd);
    job = { x: pos.value, t: 0, r, a: rnd.poisson(P.SINGLES * P.RUN), b: rnd.poisson(P.SINGLES * P.RUN) }; able();
  }
  function finish() {
    const { x, r, a, b: bb } = job; job = null; pts.push([x, r.net, r.err]); shown = [a, bb, Math.round(r.net)];
    s1(ui.num(a, 4)); s2(ui.num(bb, 4)); s3(`${Math.round(r.net)} \u00b1 ${Math.round(r.err)}`);
    if (--queue > 0 && x + +step.value <= HI) { pos.set(x + +step.value, true); next(); } else { queue = 0; if (x + +step.value <= HI) pos.set(x + +step.value, true); able(); }
    plot.redraw();
  }
  function read() {
    const w = right.value - left.value; if (!(w > 0)) return;
    const t = P.packetTime(w), e = P.packetTime(P.widthError(pts, left.value, right.value));
    book.add([w.toFixed(1), (t / 2).toFixed(0), t.toFixed(0)]);
    if (+filter.value === 1) ui.answer(t, Number.isFinite(e) ? e : null);
  }
  able();

  ui.loop((dt) => {
    if (job) { job.t += dt / 0.55; shown[2] = Math.round(job.r.net * Math.min(1, job.t)); if (job.t >= 1) finish(); }
    clock += dt;
    if (!ui.calm || job) {
      if (clock > (job ? 0.09 : 0.42)) {
        clock = 0; const c = rnd() < P.splitShare(pos.value - centre, opt()), e = rnd() < 0.5 ? -1 : 1;
        pairs.push({ t: 0, out: c ? [e, -e] : [e, e] });
      }
      for (const p of pairs) { p.t += dt * 1.35; if (p.t >= 3) { for (const e of p.out) flash[e < 0 ? 0 : 1] = 1; if (p.out[0] !== p.out[1]) flash[2] = 1; } }
      pairs = pairs.filter((p) => p.t < 3); flash = flash.map((f) => Math.max(0, f - dt * 5)); view.redraw();
    }
  });
}
