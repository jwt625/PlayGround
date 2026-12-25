import * as P from './brewster-1815.physics.js';

const TINT = { Water: '#3e525c', 'Fluor spar': '#4d4660', 'Rock crystal': '#4c5357', 'Orange glass': '#7a4a1e', Zircon: '#5e4a3a', Diamond: '#566068' };
const FORMS = { angle: ['Angle, degrees', (a) => a, [50, 72]], sine: ['Sine of the angle', (a) => Math.sin(a * P.RAD), [0.7, 1]], tangent: ['Tangent of the angle', (a) => Math.tan(a * P.RAD), [1, 2.8]] };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e6); let body = P.TABLE[0], slip = 0, rows = [], flick = 1, form = 'angle', his = false;
  const lay = () => { slip = 0.25 * rnd.normal(); }; lay();
  const now = () => P.reflect(arm.value + slip, body.n);

  const eye = ui.canvas({
    ratio: 2.7, minHeight: 210, label: 'What the eye sees: two images of a flame reflected in the polished surface', caption: 'Through the eyepiece: the flame reflected in the surface, doubled by a crystal.',
    draw(g, w, h) {
      g.fillStyle = '#050505'; g.fillRect(0, 0, w, h);
      const r = h * 0.46, cx = w / 2, cy = h / 2, q = g.createRadialGradient(cx, cy, 0, cx, cy, r); q.addColorStop(0, '#0f1011'); q.addColorStop(1, '#0a0b0b');
      g.fillStyle = q; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.fill(); g.strokeStyle = '#3a3a3a'; g.lineWidth = 1; g.stroke();
      const flame = (x, v) => {
        if (v <= 0) return; g.save(); g.translate(x, cy + h * 0.17); g.globalAlpha = Math.min(1, v); const H = h * 0.4, W = h * 0.075, c = g.createLinearGradient(0, 0, 0, -H);
        c.addColorStop(0, '#5f6f96'); c.addColorStop(0.16, '#e6a94c'); c.addColorStop(0.5, '#fff1c4'); c.addColorStop(1, '#ffb347'); g.fillStyle = c;
        g.beginPath(); g.moveTo(0, 0); g.bezierCurveTo(-W * 1.5, -H * 0.12, -W * 1.1, -H * 0.55, 0, -H); g.bezierCurveTo(W * 1.1, -H * 0.55, W * 1.5, -H * 0.12, 0, 0); g.fill(); g.restore();
      };
      const { s, p } = now(); flame(cx - h * 0.17, P.seen(s * flick)); flame(cx + h * 0.17, P.seen(p * flick));
    },
  });

  const disc = ui.canvas({
    ratio: 1.9, minHeight: 300, label: 'Divided circle with lamp arm, eyepiece arm and polished body', caption: 'Divided circle, seen from the side. Both arms move together; angles count from the upright. Drag an arm.',
    draw(g, w, h) {
      const cx = w / 2, cy = h * 0.56, R = Math.min(h * 0.46, w * 0.4), i = arm.value * P.RAD, t = P.refracted(arm.value, body.n) * P.RAD, dir = (a, r) => [cx + r * Math.sin(a), cy - r * Math.cos(a)];
      g.fillStyle = '#0d0d0d'; g.fillRect(0, 0, w, h);
      g.save(); g.beginPath(); g.rect(cx - R * 0.62, cy, R * 1.24, R * 0.72); g.fillStyle = TINT[body.name]; g.globalAlpha = 0.55; g.fill(); g.globalAlpha = 1; g.strokeStyle = '#9fb4c0'; g.lineWidth = 1; g.stroke(); g.restore();
      g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, Math.PI, 0); g.stroke();
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center';
      for (let d = -90; d <= 90; d += 2) { const a = d * P.RAD, big = d % 10 === 0; g.beginPath(); g.moveTo(...dir(a, R)); g.lineTo(...dir(a, R - (big ? 10 : 5))); g.stroke(); if (d % 30 === 0 && Math.abs(d) < 90) { const [x, y] = dir(a, R - 21); g.fillText(Math.abs(d), x, y + 4); } }
      g.setLineDash([4, 4]); g.beginPath(); g.moveTo(cx, cy + R * 0.72); g.lineTo(cx, cy - R * 0.76); g.stroke(); g.setLineDash([]);
      const ray = (a, b, k, wd) => { g.strokeStyle = `rgba(255,226,160,${k})`; g.lineWidth = wd; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); }, c = [cx, cy], deep = Math.min(R * 0.72 / Math.cos(t), R * 0.62 / Math.sin(t));
      ray(dir(-i, R * 0.98), c, 0.95, 3); ray(c, dir(i, R * 0.98), 0.75, 2); ray(c, [cx + deep * Math.sin(t), cy + deep * Math.cos(t)], 0.7, 2.4);
      const part = (a, fill, len) => { const [x, y] = dir(a, R + 2); g.save(); g.translate(x, y); g.rotate(a); g.fillStyle = fill; g.strokeStyle = '#cfcfcf'; g.lineWidth = 1; g.fillRect(-8, -len / 2, 16, len); g.strokeRect(-8, -len / 2, 16, len); g.restore(); };
      part(-i, '#6b4a1a', 24); part(i, '#26292b', 34);
      const [lx, ly] = dir(-i, R + 6), [ex, ey] = dir(i, R + 6); g.fillStyle = '#cfcfcf'; g.textAlign = 'center'; g.fillText('Lamp', Math.max(22, lx - 14), ly - 24); g.fillText('Eyepiece', Math.min(ex + 14, w - 32), ey - 28);
      g.textAlign = 'center'; g.fillText(body.name, cx - R * 0.3, cy + R * 0.72 - 9);
    },
    grab: (p) => { const x = Math.abs(p.x - p.w / 2), y = p.h * 0.56 - p.y, R = Math.min(p.h * 0.46, p.w * 0.4), r = Math.hypot(x, y); return r > R * 0.4 && r < R * 1.3 && Math.abs(Math.atan2(x, y) / P.RAD - arm.value) < 14; },
    drag(p) { const x = Math.abs(p.x - p.w / 2), y = p.h * 0.56 - p.y; arm.set(Math.max(40, Math.min(75, Math.atan2(x, y) / P.RAD))); },
  });

  const graph = ui.plot({ x: 'Index of refraction', y: 'Darkest setting', ratio: 2.4, minHeight: 230, xlim: [1.2, 2.6], ylim: () => FORMS[form][2],
    series: () => { const f = FORMS[form][1]; return [
      ...(form === 'tangent' && rows.length > 2 ? [{ name: 'Equal to the index', points: [[1.2, 1.2], [2.6, 2.6]], color: '#8a8a8a', dash: true }] : []),
      { name: `Yours: ${FORMS[form][0].toLowerCase()}`, points: rows.map((r) => [r.n, f(r.a)]), dots: true, line: false, color: ui.COLORS[0] },
      ...(his ? [{ name: 'Brewster', points: P.TABLE.map((t) => [t.n, f(t.seen)]), dots: true, line: false, color: ui.COLORS[1] }] : [])]; } });

  const paint = () => { eye.redraw(); disc.redraw(); };
  ui.heading('Polished body', 'Each time a body is laid down it sits slightly out of level, by about a quarter of a degree. Lay it again to try another setting.');
  const pick = ui.choice({ options: P.TABLE.map((t, k) => [k, t.name]), value: 0, onChange: (k) => { body = P.TABLE[k]; lay(); index(body.n.toFixed(3)); paint(); } });
  const index = ui.readout('Index of refraction', 'Worked back from the calculated column of his printed table.'); index(body.n.toFixed(3));
  const arm = ui.slider({ label: 'Both arms', min: 40, max: 75, step: 0.1, value: 45, format: (v) => `${v.toFixed(1)}\u00b0`, onInput: paint });
  ui.heading('Notebook');
  const book = ui.table(['Body', 'Index', 'Darkest at', 'Between the rays']);
  const act = ui.buttons({
    'Note darkest setting': () => { if (P.seen(now().p) > 0.3) { hint.textContent = 'Not noted: the right flame is still bright. Move both arms until it is faintest.'; hint.hidden = false; return; } hint.hidden = true; const a = arm.value; rows.push({ n: body.n, a, v: P.between(a, body.n), name: body.name }); book.add([body.name, body.n.toFixed(3), `${a.toFixed(1)}\u00b0`, `${rows.at(-1).v.toFixed(1)}\u00b0`]); lay(); done(); paint(); },
    Clear: () => { hint.hidden = true; rows = []; book.clear(); done(); },
  }, { main: 'Note darkest setting' });
  const hint = ui.text(''); hint.hidden = true; hint.setAttribute('role', 'status');
  const kinds = ui.readout('Bodies measured'), res = ui.readout('Mean angle between the rays', 'Between the reflected ray and the ray that goes on inside the body. The inner ray is calculated from the index with the law of refraction.');
  ui.heading('Plot');
  ui.choice({ options: { angle: 'Angle', sine: 'Sine', tangent: 'Tangent' }, value: form, onChange: (v) => { form = v; graph.redraw(); } });
  const more = ui.buttons({ 'Show Brewster\'s readings': () => { his = !his; more['Show Brewster\'s readings'].textContent = his ? 'Hide Brewster\'s readings' : 'Show Brewster\'s readings'; graph.redraw(); } });
  function done() {
    const k = new Set(rows.map((r) => r.name)).size, f = rows.length ? P.mean(rows.map((r) => r.v)) : null, ok = k >= 4;
    kinds(`${k} of ${P.TABLE.length}`); res(ok ? `${f.m.toFixed(2)} \u00b1 ${f.err.toFixed(2)}\u00b0` : '-'); act.Clear.disabled = !rows.length; more['Show Brewster\'s readings'].disabled = !ok; if (!ok) { his = false; more['Show Brewster\'s readings'].textContent = 'Show Brewster\'s readings'; }
    graph.redraw(); if (ok) ui.answer(f.m, f.err);
  }
  let wait = 0; if (!ui.calm) ui.loop((dt) => { wait += dt; if (wait > 0.09) { wait = 0; flick += 0.35 * (1 - flick) + 0.03 * rnd.normal(); eye.redraw(); } });
  done();
}
