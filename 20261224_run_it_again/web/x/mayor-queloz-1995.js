import * as P from './mayor-queloz-1995.physics.js';

const day = (n) => new Date(Date.UTC(1995, 6, n)).toISOString().slice(0, 10), wrap = (x) => ((x % 1) + 1) % 1, REF = -33.25;

export default function (ui) {
  const r = ui.random(Date.now() % 1e9), obs = [], used = new Set(), queue = [], lost = [];
  let show = null, sweep = 1, speed = 1, ref = P.START;
  // a stretch of spectrum: places in km/s from its middle, depths. Drawn lines, not the real list of the star.
  const pic = ui.random(51), lines = []; for (let x = -640; x < 640; x += 24 + 46 * pic()) lines.push([x, 0.2 + 0.7 * pic()]);

  const main = ui.canvas({
    ratio: 2.1, minHeight: 330, label: 'Spectrum of the star, the line mask, and the light through the mask against its shift',
    caption: 'Top: a short stretch of the spectrum, and the mask that slides along it. Below: light through all mask openings at each shift.',
    draw(g, w, h) {
      const k = w < 600 ? 1.1 : 0.62, H = h * 0.17, y0 = 26, star = show ? show.fit.middle : null, v = star !== null && sweep >= 1 ? star : P.CENTRE - P.HALF + 2 * P.HALF * sweep;
      g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h); g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Starlight, short waves on the left', 10, 17);
      if (star === null) { g.fillStyle = '#191919'; g.fillRect(0, y0, w, H); g.fillStyle = '#8a8a8a'; g.textAlign = 'center'; g.fillText('Observe a night', w / 2, y0 + H / 2 + 4); } else for (let x = 0; x < w; x++) {
        const at = (x - w / 2) * k; let f = 1; for (const [p, d] of lines) { const u = at - p - star; if (Math.abs(u) < 20) f *= P.line(u, d); }
        g.fillStyle = `rgb(${Math.round(70 * f)},${Math.round(214 * f)},${Math.round(110 * f)})`; g.fillRect(x, y0, 1.2, H);
      }
      const my = y0 + H + 4, mh = h * 0.07; g.fillStyle = '#4a4a4a'; g.fillRect(0, my, w, mh);
      for (const [p] of lines) { const x = w / 2 + (p + v) / k; g.fillStyle = '#f2f2f2'; g.fillRect(x - 1.5, my, 3, mh); if (star !== null) { g.fillStyle = 'rgba(255,255,255,.25)'; g.fillRect(x - 0.5, y0, 1, H); } }
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText(`Mask, shifted by ${v.toFixed(0).replace('-', '\u2212')} km/s`, 10, my + mh + 17);
      const L = 52, R = 14, T = my + mh + 32, B = h - 40, sx = (q) => L + (q - P.CENTRE + P.HALF) / (2 * P.HALF) * (w - L - R), sy = (q) => T + (1.02 - q) / 0.32 * (B - T);
      g.lineWidth = 1; g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      for (let q = -60; q <= -10; q += 10) { g.beginPath(); g.moveTo(sx(q), T); g.lineTo(sx(q), B); g.stroke(); g.fillText(String(q).replace('-', '\u2212'), sx(q), B + 16); }
      g.textAlign = 'right'; for (const q of [0.8, 0.9, 1]) { g.beginPath(); g.moveTo(L, sy(q)); g.lineTo(w - R, sy(q)); g.stroke(); g.fillText(q.toFixed(1), L - 7, sy(q) + 4); }
      g.textAlign = 'center'; g.fillText('Shift of the mask, km/s', (L + w - R) / 2, h - 6); g.save(); g.translate(13, (T + B) / 2); g.rotate(-Math.PI / 2); g.fillText('Light', 0, 0); g.restore();
      if (!show) return;
      g.fillStyle = ui.COLORS[0]; for (const [q, y] of show.points) if (sweep >= 1 || q <= v + 1e-6) g.fillRect(sx(q) - 2.5, sy(y) - 2.5, 5, 5);
      if (sweep < 1) return;
      const f = show.fit; g.strokeStyle = ui.COLORS[1]; g.lineWidth = 1.5; g.beginPath(); for (let q = -63; q <= -3; q += 0.5) { const y = sy(f.level - f.depth * Math.exp(-(((q - f.middle) / f.width) ** 2) / 2)); q > -63 ? g.lineTo(sx(q), y) : g.moveTo(sx(q), y); } g.stroke();
      g.beginPath(); g.moveTo(sx(f.middle), T); g.lineTo(sx(f.middle), B); g.stroke(); g.fillStyle = '#cfcfcf'; g.textAlign = 'left'; g.fillText(`${f.middle.toFixed(3).replace('-', '\u2212')} km/s`, sx(f.middle + 2.2 * f.width) + 4, sy(0.76));
    },
  });

  const rel = (o) => o.v - REF * 1000;
  const time = ui.plot({ x: 'Night, from 1995-07-01', y: 'Velocity + 33 250, m/s', ratio: 4, minHeight: 190, xlim: [0, 61], ylim: [-130, 130],
    series: () => [{ points: obs.map((o) => [o.jd - P.START + 1, rel(o), P.SCATTER]), dots: true }, { points: [[night.value, -130], [night.value, 130]], color: '#8a8a8a', dash: true }],
    click: (x) => night.set(Math.max(1, Math.min(P.NIGHTS, Math.round(x)))) });
  const top = () => ref + phase.value * period.value;
  const fold = ui.plot({ x: 'Part of the trial period', y: 'Velocity + 33 250, m/s', ratio: 3, minHeight: 230, xlim: [0, 1.25], ylim: [-130, 130],
    series: () => {
      const m = obs.length ? P.judge(obs, period.value, swing.value, top()).mean - REF * 1000 : 0, pts = [], c = [];
      for (const o of obs) { const x = wrap((o.jd - ref) / period.value); pts.push([x, rel(o), P.SCATTER]); if (x < 0.25) pts.push([x + 1, rel(o), P.SCATTER]); }
      for (let x = 0; x <= 1.2501; x += 0.0125) c.push([x, m + swing.value * Math.cos(2 * Math.PI * (x - phase.value))]);
      return [{ name: 'Your nights, folded', points: pts, dots: true }, { name: 'Your curve', points: c, color: ui.COLORS[1] }];
    } });

  ui.heading('Telescope');
  const night = ui.slider({ label: 'Night', min: 1, max: P.NIGHTS, step: 1, value: 1, format: (v) => day(v), tip: 'You can also click in the middle picture. The hour is somewhere between 0 and 3 h universal time. One night in five is clouded out, which is an assumption.', onInput: () => { time.redraw(); lock(); } });
  function ask(n) {
    const a = night.value; let b = a; for (; b < a + n && b <= P.NIGHTS; b++) { if (used.has(b)) continue; used.add(b); queue.push(b); }
    speed = n > 1 ? 3.5 : 0.8; night.set(Math.min(P.NIGHTS, b)); lock(); if (sweep >= 1) next();
  }
  const go = ui.buttons({ 'Observe this night': () => ask(1), 'Observe eight in a row': () => ask(8) }, { main: 'Observe this night' });
  const last = ui.readout('Velocity this night', 'The middle of the smooth curve through the dip, with the motion of the Earth already taken out. Negative: the star approaches. The error of one night is about 13 m/s.'), count = ui.readout('Nights observed, clouded out');
  function next() {
    const n = queue.shift(); if (n === undefined) { lock(); return; }
    if (r() < 0.2) { lost.push(n); last(`${day(n)}: cloud`); count(`${obs.length}, ${lost.length}`); next(); return; }
    show = P.observe(P.START + n - 1 + r() / 8, r); sweep = ui.calm ? 1 : 0; if (ui.calm) landed(); else main.redraw();
  }
  function landed() {
    const t = top(); obs.push(show); ref = obs.reduce((s, o) => s + o.jd, 0) / obs.length; phase.set(wrap((t - ref) / period.value), true);
    last(`${show.fit.middle.toFixed(3).replace('-', '\u2212')} km/s`); count(`${obs.length}, ${lost.length}`); main.redraw(); time.redraw(); curve(); next();
  }
  ui.heading('Orbit', 'Every night is placed at its part of the trial period. With a wrong period the points scatter; with the right one they fall on one curve.');
  const period = ui.slider({ label: 'Trial period', min: 2, max: 10, step: 0.005, value: 7, format: (v) => `${v.toFixed(3)} days`, tip: 'Arrow keys or the small buttons move it in fine steps. Looking about once a night cannot well tell a period from a shorter one near a day, so periods under 2 days are left out here.', onInput: () => curve() });
  const step = (d) => () => period.set(Math.max(2, Math.min(10, period.value + d)));
  ui.buttons({ '\u2212 0.05': step(-0.05), '\u2212 0.005': step(-0.005), '+ 0.005': step(0.005), '+ 0.05': step(0.05) });
  const phase = ui.slider({ label: 'Top at', min: 0, max: 1, step: 0.005, value: 0.5, format: (v) => v.toFixed(3), tip: 'The part of the period, from 0 to 1, where the curve is highest. In this picture the mean approach of 33 250 m/s is taken out, so up means moving away faster than the mean.', onInput: () => curve() });
  const swing = ui.slider({ label: 'Swing', min: 0, max: 120, step: 1, value: 20, format: (v) => `${v.toFixed(0)} m/s`, tip: 'From the middle to the top of the curve. The height of the middle is set for you at the best place.', onInput: () => curve() });
  const scatter = ui.readout('Scatter about your curve', 'Make it as small as you can. The error of one night is about 13 m/s, so with many nights it ends up near that.');
  const use = ui.buttons({ 'Use this curve': () => {
    const j = P.judge(obs, period.value, swing.value, top()), m = P.leastMass(period.value, swing.value); book.add([period.value.toFixed(3), swing.value.toFixed(0), j.scatter.toFixed(0), `${m.toFixed(3)} \u00b1 ${j.dm.toFixed(3)}`]);
    far(`${P.distance(period.value).toFixed(3)} times Earth to Sun`); ui.answer(m, j.dm);
  } }, { main: 'Use this curve' });
  const book = ui.table(['Period, days', 'Swing, m/s', 'Scatter, m/s', 'Least mass, Jupiter = 1'], { empty: 'At least ten nights are needed.' });
  const far = ui.readout('Distance from the star', 'From the period alone, for a star as heavy as the Sun.');
  function lock() { const busy = queue.length > 0 || sweep < 1; go['Observe this night'].disabled = busy || used.has(night.value); go['Observe eight in a row'].disabled = busy; }
  function curve() { const ok = obs.length > 4; scatter(ok ? `${P.judge(obs, period.value, swing.value, top()).scatter.toFixed(1)} m/s` : '-'); use['Use this curve'].disabled = obs.length < 10 || swing.value < 1; fold.redraw(); }
  ui.loop((dt) => { if (sweep < 1) { sweep = Math.min(1, sweep + dt * speed); if (sweep >= 1) landed(); else main.redraw(); } });
  lock(); curve();
}
