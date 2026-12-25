import * as P from './kao-hockham-1966.physics.js';

const INK = '#a3a3a3', RED = '255,70,50', NAMES = { glass: 'Best glass', plastic: 'Plastic', quartz: 'Fused quartz' };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), COL = { glass: ui.COLORS[0], plastic: ui.COLORS[3], quartz: '#cfcfcf' };
  let last = null; const data = { glass: [], plastic: [], quartz: [] }, order = [];

  const bench = ui.canvas({ ratio: 2.6, minHeight: 260, label: 'Lamp beam split in two, one half through the rod, both onto detectors', caption: 'Bench, not to scale. The lower beam goes past the rod and is the comparison. Kao and Hockham collected such loss figures; this kind of bench came later.',
    draw(g, w, h) {
      const y = h * 0.36, y2 = h * 0.76, a = w * 0.13, s = w * 0.22, d = w * 0.87, x1 = w * 0.32, room = w * 0.48, x2 = x1 + room * len.value / 40, r = h * 0.09, D = h * 0.075;
      const line = (p, c, lw) => { g.strokeStyle = c; g.lineWidth = lw; g.beginPath(); p.forEach((q, i) => (i ? g.lineTo(...q) : g.moveTo(...q))); g.stroke(); }, text = (t, x, yy, al = 'center') => { g.fillStyle = INK; g.textAlign = al; g.fillText(t, x, yy); };
      line([[a, y], [d, y]], `rgba(${RED},.85)`, 3); line([[s, y], [s, y2], [d, y2]], `rgba(${RED},.6)`, 3);
      line([[s - 11, y - 11], [s + 11, y + 11]], '#b9cbd6', 2); line([[s - 11, y2 - 11], [s + 11, y2 + 11]], '#8a8a8a', 5);
      g.fillStyle = '#17181a'; g.strokeStyle = '#8f979c'; g.lineWidth = 1; for (const [x, yy, ww] of [[w * 0.02, y, a - w * 0.02], [d, y, w * 0.08], [d, y2, w * 0.08]]) { g.fillRect(x, yy - D, ww, 2 * D); g.strokeRect(x, yy - D, ww, 2 * D); }
      g.fillStyle = 'rgba(170,205,225,.2)'; g.fillRect(x1, y - r, x2 - x1, 2 * r); g.strokeStyle = '#b9cbd6'; g.strokeRect(x1, y - r, x2 - x1, 2 * r);
      if (last?.dust) { const x = last.dust > 0 ? x2 : x1; g.fillStyle = '#ededed'; g.beginPath(); g.ellipse(x, y - 3, 3, 5, 0.4, 0, 7); g.fill(); line([[x, y - 10], [x, y - r - 12]], '#ededed', 1); text('Dust', x, y - r - 17); }
      text('Laser', w * 0.075, y - D - 8); text(`${NAMES[kind.value]}, ${len.value} cm`, x1, y + r + 18, 'left'); text('Detector', w * 0.91, y - D - 8); text('Detector', w * 0.91, y2 - D - 8);
    } });

  const fibre = ui.canvas({ ratio: 3, minHeight: 240, label: 'Light left along one kilometre', caption: 'Light left along 1 km, drawn as brightness from 100 percent down to 0.01 percent. The tick marks 1 percent.',
    draw(g, w, h) {
      const L = 14, W = w - 28, rows = order.map((k) => [NAMES[k], P.slope(data[k]), COL[k]]).filter((r) => r[1]).map(([n, f, c]) => [n, f.loss < 2 * f.err ? null : f.loss, c]); rows.push(['Trial loss', trial.value, '#e76624']);
      const gap = (h - 34) / 4; rows.forEach(([n, loss], i) => {
        const y = 10 + i * gap; if (loss === null) { g.textAlign = 'left'; g.fillStyle = '#cfcfcf'; g.fillText(n, L, y + 11); g.textAlign = 'right'; g.fillText('loss too small to tell', L + W, y + 11); g.strokeStyle = '#3a3a3a'; g.lineWidth = 1; g.strokeRect(L + 0.5, y + 18.5, W - 1, 11); return; }
        const gr = g.createLinearGradient(L, 0, L + W, 0); for (let k = 0; k <= 60; k++) gr.addColorStop(k / 60, `rgba(${RED},${Math.max(0, 1 - loss * k / 60 / 40).toFixed(3)})`);
        g.textAlign = 'left'; g.fillStyle = '#cfcfcf'; g.fillText(n, L, y + 11); const q = P.left(loss, 1) * 100; g.textAlign = 'right'; g.fillText(q < 0.001 ? 'under 0.001 % at 1 km' : `${ui.num(q, 2)} % at 1 km`, L + W, y + 11);
        g.fillStyle = '#161616'; g.fillRect(L, y + 18, W, 12); g.fillStyle = gr; g.fillRect(L, y + 18, W, 12); const x = P.reach(Math.max(loss, 1e-6)); if (x <= 1) { g.fillStyle = '#ededed'; g.fillRect(L + x * W - 1, y + 14, 2, 20); }
      });
      g.fillStyle = INK; for (const [k, al] of [[0, 'left'], [0.5, 'center'], [1, 'right']]) { g.textAlign = al; g.fillText(k === 1 ? '1 km' : `${k * 1000} m`, L + k * W, h - 6); }
    } });

  const graph = ui.plot({ x: 'Length of the rod, cm', y: 'Light lost, dB', xlim: [0, 45], ratio: 2.4, minHeight: 240,
    series: () => order.flatMap((k) => { const f = P.slope(data[k]); return [{ name: NAMES[k], points: data[k], dots: true, line: false, color: COL[k] }, ...(f ? [{ points: [[0, f.a], [45, f.a + 45 * f.b]], color: COL[k] }] : [])]; }) });

  ui.heading('Rod');
  const kind = ui.choice({ options: NAMES, value: 'glass', onChange: () => { last = null; paint(); } });
  const len = ui.slider({ label: 'Length', min: 5, max: 40, step: 5, value: 5, format: (v) => `${v} cm`, onInput: () => { last = null; bench.redraw(); } });
  const tab = ui.table(['Rod', 'cm', 'Light passed', 'Lost, dB']);
  const act = ui.buttons({
    'Mount and read': () => {
      const k = kind.value, dust = rnd() < 0.2 ? (rnd() < 0.5 ? 1 : -1) : 0, dB = P.rod(k, len.value) + P.FACE * rnd.normal() + (dust ? P.DUST * (1 + rnd()) : 0);
      last = { k, dust }; if (!order.includes(k)) order.push(k); data[k].push([len.value, dB]); tab.add([NAMES[k], String(len.value), (100 * 10 ** (-dB / 10)).toFixed(2) + ' %', dB.toFixed(3)]); hist.push(k); paint();
    },
    'Remove last': () => { const k = hist.pop(); data[k].pop(); if (!data[k].length) order.splice(order.indexOf(k), 1); const keep = tab.rows.slice(0, -1); tab.clear(); keep.forEach((r) => tab.add(r)); last = null; paint(); },
  }, { main: 'Mount and read' }), hist = [];
  const loss = ui.readout('Loss from the slope', 'Needs three readings and two lengths. In decibels per kilometre: 10 dB leaves a tenth of the light, 20 dB a hundredth.'), far = ui.readout('1 percent left after');
  ui.heading('Fibre');
  const trial = ui.slider({ label: 'Trial loss', min: 1, max: 1000, value: 300, log: true, format: (v) => `${ui.num(v, 2)} dB/km`, tip: 'A signal needs some light at the far end. One percent after a kilometre is taken as the measure here.', onInput: () => { fibre.redraw(); rest(); } });
  const end = ui.readout('Trial: left after 1 km'), rest = () => { const q = P.left(trial.value, 1) * 100; end(q < 0.001 ? 'under 0.001 %' : `${ui.num(q, 2)} %`); };
  function paint() {
    const f = P.slope(data[kind.value]); loss(f ? `${f.loss.toFixed(0)} \u00b1 ${f.err.toFixed(0)} dB/km` : '-');
    far(!f ? '-' : f.loss < 2 * f.err ? 'too small to tell' : P.reach(f.loss) < 1 ? `${ui.num(P.reach(f.loss) * 1000, 2)} m` : `${ui.num(P.reach(f.loss), 2)} km`);
    act['Remove last'].disabled = !hist.length; if (kind.value === 'glass' && f) ui.answer(f.loss, f.err);
    bench.redraw(); fibre.redraw(); graph.redraw();
  }
  rest(); paint();
}
