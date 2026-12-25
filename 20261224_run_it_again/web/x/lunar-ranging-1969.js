import * as P from './lunar-ranging-1969.physics.js';

const RED = '#ff3b30', TAU = 2 * Math.PI;
// name, longitude, latitude, diameter in km
const CRATERS = [['Sabine', 20.1, 1.4, 30], ['Ritter', 19.2, 2.0, 29.5], ['Moltke', 24.2, -0.6, 6.5]];

export default function (ui) {
  const r = ui.random(Date.now() % 1e9), land = ui.random(69), small = [];
  for (let k = 0; k < 520; k++) small.push([19 + land() * 9, -1.6 + land() * 4.4, 0.35 * (0.08 + land()) ** -0.9]);
  const sea = Array.from({ length: 70 }, () => [19 + land() * 9, -1.6 + land() * 4.4, 0.15 + land() * 0.6, land()]);
  let counts = new Array(12).fill(0), shots = 0, queue = 0, clock = 0, trip = 0, live = false, notes = [], ch = null;

  const at = (w, h) => { const s = h / 2.6; return { s, x: (lon) => w / 2 + (lon - 23.3) * s, y: (lat) => h / 2 - (lat - 0.6) * s, lon: (x) => 23.3 + (x - w / 2) / s, lat: (y) => 0.6 - (y - h / 2) / s }; };
  const map = ui.canvas({
    ratio: 2.5, minHeight: 240, label: 'Map of the Moon around the landing site with the laser spot',
    caption: 'Part of the Sea of Tranquility, north up. The circle is the laser spot, to scale. Drag it. Named craters are in their places; the small ones are invented.',
    draw(g, w, h) {
      const m = at(w, h), km = m.s / P.KM_PER_DEG;
      g.fillStyle = '#4b4a47'; g.fillRect(0, 0, w, h);
      for (const [a, b, q, v] of sea) { const x = m.x(a), y = m.y(b), R = q * m.s, f = g.createRadialGradient(x, y, 0, x, y, R), c = v < 0.5 ? '30,30,30' : '125,122,115'; f.addColorStop(0, `rgba(${c},.13)`); f.addColorStop(1, `rgba(${c},0)`); g.fillStyle = f; g.fillRect(x - R, y - R, 2 * R, 2 * R); }
      const pit = (x, y, R) => { if (x < -R || x > w + R || y < -R || y > h + R) return; const f = g.createLinearGradient(x - R, y, x + R, y); f.addColorStop(0, '#8f8c84'); f.addColorStop(0.45, '#4a4946'); f.addColorStop(1, '#1c1c1c'); g.fillStyle = f; g.beginPath(); g.arc(x, y, R, 0, TAU); g.fill(); if (R > 5) { g.strokeStyle = 'rgba(190,186,176,.55)'; g.lineWidth = Math.min(3, R * 0.08); g.stroke(); g.fillStyle = '#4c4b48'; g.beginPath(); g.arc(x, y, R * 0.6, 0, TAU); g.fill(); } };
      for (const [a, b, d] of small) pit(m.x(a), m.y(b), d / 2 * km);
      g.textAlign = 'center';
      for (const [n, a, b, d] of CRATERS) { const x = m.x(a), y = m.y(b); pit(x, y, d / 2 * km); if (x > 34 && y > 34) { g.fillStyle = '#e6e6e6'; g.fillText(n, x, y - d / 2 * km - 7); } }
      g.strokeStyle = 'rgba(230,230,230,.16)'; g.fillStyle = '#d0d0d0'; g.lineWidth = 1;
      for (let a = 19; a <= 28; a += 0.5) { const x = m.x(a); if (x < 40 || x > w - 10) continue; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); if (a % 1 === 0) g.fillText(`${a}\u00b0 E`, Math.min(w - 22, x), 16); }
      g.textAlign = 'left'; for (let b = -0.5; b <= 2; b += 0.5) { const y = m.y(b); if (y < 8 || y > h - 26) continue; g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); g.fillText(b < 0 ? `${-b}\u00b0 S` : b ? `${b}\u00b0 N` : '0\u00b0', 5, y - 4); }
      const x = m.x(lon.value), y = m.y(lat.value), R = P.SPOT / 2 * km; g.fillStyle = 'rgba(255,59,48,.45)'; g.beginPath(); g.arc(x, y, R, 0, TAU); g.fill();
      g.strokeStyle = RED; g.lineWidth = 1.5; g.stroke(); g.beginPath(); for (const [i, j] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { g.moveTo(x + i * (R + 4), y + j * (R + 4)); g.lineTo(x + i * (R + 20), y + j * (R + 20)); } g.stroke();
    },
    grab: (p) => { const m = at(p.w, p.h); return Math.hypot(p.x - m.x(lon.value), p.y - m.y(lat.value)) < 40; },
    drag(p) { const m = at(p.w, p.h); lon.set(m.lon(p.x)); lat.set(m.lat(p.y)); },
  });

  const L = 46, colAt = (x, w) => Math.max(1, Math.min(12, 1 + Math.floor((x - L) / (w - L - 10) * 12)));
  const hist = ui.canvas({
    ratio: 2.3, minHeight: 320, label: 'Pulse on its way to the Moon and back, and counts in twelve time channels',
    caption: 'Above, Earth, Moon and the path between them to scale. Below, the counts of all shots of this run. Click a channel to choose it.',
    draw(g, w, h) {
      const D = P.RANGE + 6378 + 1737, s = (w - 60) / D, e = 20, mo = e + D * s, y = 24;
      g.fillStyle = '#6d8fae'; g.beginPath(); g.arc(e, y, 6378 * s, 0, TAU); g.fill(); g.fillStyle = '#b5b2aa'; g.beginPath(); g.arc(mo, y, 1737 * s, 0, TAU); g.fill();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'left'; g.fillText('Earth', 6, 52); g.textAlign = 'right'; g.fillText('Moon', w - 6, 52);
      g.textAlign = 'center'; g.fillText(trip ? `${Math.min(trip, P.PREDICTED / 1e6).toFixed(2)} s after the shot` : `${shots} shot${shots === 1 ? '' : 's'}`, w / 2, 52);
      if (trip) { const f = trip / (P.PREDICTED / 1e6) * 2, a = e + 6378 * s, b = mo - 1737 * s, x = f < 1 ? a + (b - a) * f : b - (b - a) * (f - 1); g.fillStyle = RED; g.globalAlpha = f < 1 ? 1 : 0.55; g.fillRect(x - 5, y - 1.5, 10, 3); g.globalAlpha = 1; }
      const T = 74, B = h - 58, cw = (w - L - 10) / 12, top = Math.max(8, ...counts) * 1.12, Y = (v) => B - v / top * (B - T);
      g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.textAlign = 'right'; const st = [1, 2, 5, 10, 20, 50, 100, 200, 500].find((q) => top / q <= 6) ?? 1000;
      for (let v = 0; v <= top; v += st) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - 10, Y(v)); g.stroke(); g.fillText(v, L - 7, Y(v) + 4); }
      const c = channel.value; g.fillStyle = 'rgba(255,255,255,.09)'; g.fillRect(L + (c - 1) * cw, T, cw, B - T);
      counts.forEach((v, i) => { g.fillStyle = i + 1 === c ? ui.COLORS[1] : ui.COLORS[0]; g.fillRect(L + i * cw + 1.5, Y(v), cw - 3, B - Y(v)); });
      g.textAlign = 'center'; const every = w < 520 ? 3 : 1;
      for (let i = 0; i < 12; i++) { g.fillStyle = i + 1 === c ? '#ffffff' : '#a3a3a3'; g.fillText(i + 1, L + (i + 0.5) * cw, B + 16); }
      g.fillStyle = '#a3a3a3'; for (let i = 0; i <= 12; i += every) { const x = L + i * cw; g.strokeStyle = '#6a6a6a'; g.beginPath(); g.moveTo(x, B); g.lineTo(x, B + 5); g.stroke(); g.fillText(+(start.value + i * width.value).toFixed(2), Math.min(w - 16, x), B + 34); }
      g.fillText('Channel, and its limits in \u00b5s from the predicted time', w / 2, h - 5);
      g.save(); g.translate(13, (T + B) / 2); g.rotate(-Math.PI / 2); g.fillText('Counts', 0, 0); g.restore();
    },
    drag(p) { if (p.type !== 'up' && p.y > 66) channel.set(colAt(p.x, p.w)); },
  });

  const night = ui.plot({ x: 'Universal time on 1 August 1969, hours', y: 'Later than predicted, \u00b5s', ratio: 2.6, minHeight: 230, xlim: [11, 12.95], ylim: [-0.3, 3.2],
    series: () => [{ name: 'Printed runs', dots: true, line: false, points: P.LOG.filter((q) => q.hit.length && q.run > 12).map((q) => { const k = q.hit[0], [a, b] = P.span(k, q.start, q.width, q.hit.length > 1); return [10 + q.min / 60, (a + b) / 2, (b - a) / 2]; }) },
      { name: 'Telescope 524 m further east', color: '#a3a3a3', points: P.SKY.map(([m, a, e]) => [10 + m / 60, P.DELAY - P.eastAt(123) + P.eastError(a, e)]) },
      { name: 'Your value, beside run 18', color: ui.COLORS[1], dots: true, line: false, points: result?.t !== undefined ? [[10.05 + 123 / 60, result.t, result.err]] : [] }] });
  let result = null; night.figure.hidden = true;

  let run = 0, seen = false; const fresh = () => { run++; counts.fill(0); shots = 0; queue = 0; trip = 0; live = false; paint(); };
  const paint = () => { hist.redraw(); if (act) { act['In this channel'].disabled = !shots; act['Split with the next'].disabled = !shots || channel.value > 11; } if (fire) for (const k of ['Fire one', 'Fire ten']) fire[k].disabled = live || queue > 0; };
  let act, fire, channel = { value: 1 };
  ui.heading('Telescope', 'The beam is about 2 seconds of arc wide and lights a spot about 3.2 km across.');
  const deg = (p, n) => (v) => `${Math.abs(v).toFixed(2)}\u00b0 ${v < 0 ? n : p}`;
  const lon = ui.slider({ label: 'Longitude', min: 21.8, max: 24.8, step: 0.01, value: 22.6, format: deg('E', 'W'), onInput: () => { map.redraw(); fresh(); } });
  const lat = ui.slider({ label: 'Latitude', min: -0.6, max: 1.8, step: 0.01, value: 1.2, format: deg('N', 'S'), onInput: () => { map.redraw(); fresh(); } });
  ui.heading('Range gate', 'Twelve counters open one after another about 2.4 seconds after the shot. Changing the gate or the aim starts a new run.');
  const start = ui.slider({ label: 'Gate opens', min: -25, max: 5, step: 0.05, value: -20, format: (v) => `${v.toFixed(2)} \u00b5s`, tip: 'When channel 1 opens, before (minus) or after the time predicted from the orbit of the Moon.', onInput: () => fresh() });
  const width = { value: 2 };
  ui.choice({ options: [[2, '2 \u00b5s'], [1, '1 \u00b5s'], [0.5, '0.5 \u00b5s'], [0.25, '0.25 \u00b5s']], value: 2, onChange: (v) => { width.value = +v; fresh(); } });
  fire = ui.buttons({ 'Fire one': () => { queue = 1; clock = 0; live = true; paint(); }, 'Fire ten': () => { queue = 10; clock = 0; live = false; paint(); }, 'New run': fresh }, { main: 'Fire ten' });
  ui.heading('Notebook', 'A pulse in the last 0.1 \u00b5s of a channel is counted in the next channel as well. If two neighbours fill together, choose the first and note it as split.');
  channel = ui.slider({ label: 'Channel', min: 1, max: 12, step: 1, value: 1, format: (v) => String(v), onInput: () => paint() });
  // a channel no fuller than chance allows gets a hint; the note is still taken
  const weigh = (split) => { const k = channel.value - 1, own = counts[k] + (split ? counts[k + 1] : 0), size = split ? 2 : 1, rest = (counts.reduce((a, b) => a + b, 0) - own) / (12 - size);
    hint.textContent = own - size * rest < 3 * Math.sqrt(size * Math.max(rest, 1)) ? `${own} counts here, ${(size * rest).toFixed(1)} expected from the other channels: this may be chance. Fire more shots, or clear and choose another channel.` : ''; hint.hidden = !hint.textContent; return hint.hidden; };
  const note = (split) => { const clear = weigh(split), s = P.span(channel.value, start.value, width.value, split); s.run = clear ? run : null; notes.push(s); book.add([shots, split ? `${channel.value} and ${channel.value + 1}` : channel.value, s[0].toFixed(2), s[1].toFixed(2)]); done(); };
  act = ui.buttons({ 'In this channel': () => note(false), 'Split with the next': () => note(true), Clear: () => { hint.hidden = true; notes = []; book.clear(); night.figure.hidden = true; more.textContent = 'Show the printed runs'; done(); } }, { main: 'In this channel' });
  const hint = ui.text(''); hint.hidden = true; hint.setAttribute('role', 'status');
  const book = ui.table(['Shots', 'Channel', 'From, \u00b5s', 'To, \u00b5s']);
  const late = ui.readout('Later than predicted', 'The span shared by all your notes: its middle and half its width.');
  const extra = ui.readout('Extra distance', 'Half of the extra time, multiplied by the speed of light.');
  const dist = ui.readout('Distance', 'From the telescope to the reflector. Predicted time plus your delay, halved and multiplied by the speed of light. The predicted time was not printed; it is worked back from a present-day orbit, so only the delay is measured here.');
  const more = ui.buttons({ 'Show the printed runs': () => { night.figure.hidden = !night.figure.hidden; more.textContent = night.figure.hidden ? 'Show the printed runs' : 'Hide the printed runs'; night.redraw(); } })['Show the printed runs'];
  const rule = ui.text('Opens when notes from two runs agree.');
  // the published value is open: the line that stands in its place is gone
  const opened = () => !document.querySelector('#cmp .by');
  function done() {
    result = P.combine(notes); const ok = result?.t !== undefined, agree = ok && new Set(notes.map((n) => n.run).filter((n) => n !== null)).size > 1;
    if (agree) ui.answer(result.t, result.err); seen = opened(); const may = agree || seen;
    late(ok ? `${result.t.toFixed(2)} \u00b1 ${result.err.toFixed(2)} \u00b5s` : result ? 'Notes disagree' : '-');
    extra(ok ? `${(result.t * P.C / 2).toFixed(0)} \u00b1 ${(result.err * P.C / 2).toFixed(0)} m` : '-'); dist(ok ? `${P.distance(result.t).toFixed(2).replace(/(\d)(?=\d{3}\.)/, '$1\u2009')} \u00b1 ${Math.max(0.01, result.err * P.C / 2000).toFixed(2)} km` : '-');
    more.disabled = !may; rule.hidden = may; if (!may) { night.figure.hidden = true; more.textContent = 'Show the printed runs'; }
    act.Clear.disabled = !notes.length; night.redraw();
  }
  const one = () => { P.shot(r, { lon: lon.value, lat: lat.value, start: start.value, width: width.value }).forEach((v, i) => { counts[i] += v; }); shots++; queue--; };
  // a single shot takes its real 2.4 seconds; ten follow each other quickly
  ui.loop((dt) => {
    if (!seen && opened()) done();
    if (!queue) return;
    clock += dt; const T = live ? P.PREDICTED / 1e6 : 0.2; trip = Math.min(1, clock / T) * P.PREDICTED / 1e6;
    if (clock >= T) { one(); clock = 0; if (!queue) { trip = 0; live = false; } paint(); } else hist.redraw();
  });
  paint(); done();
}
