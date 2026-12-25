import * as P from './fizeau-1849.physics.js';

const TAU = 2 * Math.PI;

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9);
  let turn = 0, speed = 0, wander = 0, star = 1, noise = 0;
  const light = () => P.returned(P.lag(speed), 0.05);

  // main view: eyepiece on the left, the wheel's rim and the path of the light on the right
  const view = ui.canvas({
    ratio: 2.1, minHeight: 300, label: 'Eyepiece with a star of light, and the toothed wheel',
    caption: 'Left: what the eye sees. Right: the wheel seen at a slant, its teeth drawn far larger than they were, and the light passing between its teeth at the top to the far mirror and back, not to scale.',
    draw(g, w, h) {
      const r = Math.min(h * 0.4, w * 0.21), x = r + w * 0.03, y = h / 2;
      // eyepiece: a faint field, blurred teeth, and the returning point
      g.save(); g.beginPath(); g.arc(x, y, r, 0, TAU); g.clip();
      g.fillStyle = '#0b0b0a'; g.fillRect(x - r, y - r, 2 * r, 2 * r);
      const slow = Math.max(0, 1 - speed / 0.4), pitch = r * 0.3, off = (turn * P.TEETH * pitch) % pitch;
      g.fillStyle = `rgba(60,56,46,${0.25 + 0.75 * slow})`;
      if (slow > 0.02) for (let q = -r - pitch; q < r + pitch; q += pitch) g.fillRect(x + q + off, y - r * 0.55, pitch / 2, r * 1.1);
      else g.fillRect(x - r, y - r * 0.55, 2 * r, r * 1.1);
      const b = Math.max(0, star), s = r * 0.5, gr = g.createRadialGradient(x, y, 0, x, y, s);
      gr.addColorStop(0, `rgba(255,246,220,${Math.min(1, 1.25 * b)})`); gr.addColorStop(0.1, `rgba(255,232,180,${0.85 * b})`);
      gr.addColorStop(0.3, `rgba(255,214,140,${0.16 * b})`); gr.addColorStop(1, 'rgba(255,210,130,0)');
      g.fillStyle = gr; g.fillRect(x - s, y - s, 2 * s, 2 * s);
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(x, y, r, 0, TAU); g.stroke();

      // wheel at a slant, its axle along the light; 36 large teeth stand for the real number
      const n = 36, small = w < 560, R = h * 0.37, slant = 0.32, cx = x + r + w * 0.07 + R * slant, cy = h * 0.57, step = TAU / n;
      g.fillStyle = '#4a4336'; g.strokeStyle = '#8d8067'; g.beginPath();
      for (let k = 0; k < n; k++) { const a = Math.PI + k * step + (turn * P.TEETH % 1) * step; g.ellipse(cx, cy, R * slant, R, 0, a - step / 4, a + step / 4); g.ellipse(cx, cy, R * 0.91 * slant, R * 0.91, 0, a + step / 4, a + step * 0.75); }
      g.closePath(); g.fill(); g.stroke(); g.fillStyle = '#8d8067'; g.beginPath(); g.ellipse(cx, cy, 4 * slant + 1, 4, 0, 0, TAU); g.fill();
      // light path: through the teeth at the top of the wheel, to the mirror and back
      const py = cy - R * 0.955, mx = w - 24, from = cx - R * slant - w * 0.05, rim = cx;
      g.lineWidth = 2; g.strokeStyle = 'rgba(255,222,150,.9)'; g.beginPath(); g.moveTo(from, py - 3); g.lineTo(mx, py - 3); g.stroke();
      g.strokeStyle = 'rgba(255,222,150,.9)'; g.beginPath(); g.moveTo(mx, py + 3); g.lineTo(rim, py + 3); g.stroke();
      g.strokeStyle = `rgba(255,222,150,${0.12 + 0.8 * Math.min(1, star)})`; g.beginPath(); g.moveTo(rim, py + 3); g.lineTo(from, py + 3); g.stroke();
      g.fillStyle = '#cfcfcf'; g.fillRect(mx, py - 12, 4, 24);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'right'; g.fillText('Mirror', mx + 4, py - (small ? 34 : 20)); g.textAlign = 'center';
      g.fillText('8633 m', (cx + R * slant + mx) / 2, py - 12); g.textAlign = 'left';
    },
  });

  ui.heading('Wheel', 'A clockwork driven by weights turned the wheel. Its speed creeps a little, as it did then.');
  const drive = ui.slider({ label: 'Speed', min: 0, max: 65, step: 0.05, value: 2, unit: 'turns/s' });
  const fine = ui.slider({ label: 'Fine', min: -0.5, max: 0.5, step: 0.005, value: 0, unit: 'turns/s' });
  const counter = ui.readout('Counter', 'The counter averages the wheel speed over the last second.');
  const seen = ui.readout('Star');

  ui.heading('Which darkness is it?', 'Turning up the speed from rest, the star fades and returns again and again. At the first darkness a gap has been replaced by the next tooth.');
  const order = ui.choice({ options: { 1: 'First', 2: 'Second', 3: 'Third' }, value: 1 });
  const book = ui.table(['Darkness', 'Turns/s', 'Speed, km/s']);
  const vals = [];
  const b = ui.buttons({
    'Star is darkest: note it': () => {
      const f = mean, k = +order.value, v = P.speedFrom(f, k) / 1000;
      vals.push(v); book.add([['first', 'second', 'third'][k - 1], f.toFixed(2), ui.num(Math.round(v), 6)]);
      const m = vals.reduce((p, q) => p + q, 0) / vals.length, sd = Math.sqrt(vals.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, vals.length - 1));
      ui.answer(m, vals.length > 1 ? sd / Math.sqrt(vals.length) : null); b['Clear'].disabled = false;
    },
    Clear: () => { vals.length = 0; book.clear(); b['Clear'].disabled = true; },
  }, { main: 'Star is darkest: note it' });
  b['Clear'].disabled = true;

  let mean = 0, shown = 0;
  ui.loop((dt, t) => {
    wander += (-wander / 3 + 0.05 * rnd.normal() / Math.sqrt(Math.max(dt, 1e-3))) * dt; // slow drift of the clockwork
    const want = Math.max(0, drive.value + fine.value);
    speed += (want * (1 + 0.25 * wander) - speed) * Math.min(1, dt * 4);
    mean += (speed - mean) * Math.min(1, dt * 1.5);
    turn = (turn + (ui.calm ? 0 : Math.min(speed, 0.35 + speed * 0.004) * dt / 8)) % 1; // the drawn wheel turns slower than the real one
    noise += (0.04 * rnd.normal() - noise) * Math.min(1, dt * 12);                    // air over the long path
    star = Math.max(0, light() * (1 + 3 * noise) + 0.012);
    if (t - shown > 0.15) { shown = t; counter(mean.toFixed(2) + ' turns/s'); seen(star > 0.6 ? 'bright' : star > 0.25 ? 'dimmed' : star > 0.08 ? 'faint' : 'dark'); }
    view.redraw();
  });
}
