import * as P from './descartes-rainbow-1637.physics.js';
import { wavelengthRGB } from '../js/ui.js';

const TAU = 2 * Math.PI, G = P.DEG, DIST = 100, RAD = 12, FIELD = 6.6; // cm, cm, half the field of the eye in degrees
const NM = [400, 430, 460, 490, 520, 550, 580, 610, 640, 670, 700], COL = NM.map((q) => wavelengthRGB(q)), WHITE = [0, 1, 2].map((c) => COL.reduce((s, q) => s + q[c], 0));
const SPREAD = 0.0045, LUT = 1200; // spread of the Sun's disc, rad
// for each colour and each number of reflections: turn of the ray against its distance from the middle of the flask
const table = (field, px0) => [1, 2].map((k) => NM.map((nm) => { const n = P.nWater(nm), t = new Float32Array(LUT * 4), px = 2 * field / px0 * G * DIST * 1.35 / RAD;
  for (let i = 0; i < LUT; i++) { const p = (i + 0.5) / LUT, d = P.turn(p, n, k), e = Math.min(0.9999, p + 1e-4), s = Math.abs(P.turn(e, n, k) - P.turn(e - 2e-4, n, k)) / 2e-4 * px * 0.7, w2 = SPREAD ** 2 + s * s; t.set([Math.cos(d), Math.sin(d), 1 / w2, P.share(p, n, k) * SPREAD / Math.sqrt(w2)], 4 * i); } return t; }));
const NEAR = 1.6, WHOLE = table(FIELD, 300), CLOSE = table(NEAR, 220); // half height of the enlarged part, degrees
const dm = (a) => { const m = Math.round(a * 60); return `${Math.floor(m / 60)}\u00b0 ${String(m % 60).padStart(2, '0')}\u2032`; };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9); let slip = 0.17 * rnd.normal(), moved = null, last = 0;
  const pic = (px) => { const c = document.createElement('canvas'); c.width = c.height = px; const g = c.getContext('2d'); return { c, g, px, img: g.createImageData(px, px) }; }, whole = pic(300), close = pic(220);
  const centre = () => Math.atan2(height.value, DIST) / G;
  function trace({ g: og, px: PX, img }, mid, field, TAB) { // what the eye receives from every direction, traced back through the flask to the Sun
    const a0 = mid * G, c = [Math.cos(a0), Math.sin(a0)], v = [-c[1], c[0]], H = height.value, q = Math.tan(field * G) / (PX / 2), d = img.data;
    for (let j = 0; j < PX; j++) for (let i = 0; i < PX; i++) {
      const a = (PX / 2 - j - 0.5) * q, b = (i + 0.5 - PX / 2) * q, l = Math.sqrt(1 + a * a + b * b), o = 4 * (j * PX + i);
      let r = 0, g = 0, bl = 0; const ux = (c[0] + a * v[0]) / l, uy = (c[1] + a * v[1]) / l, t = DIST * ux + H * uy, mx = DIST - t * ux, my = H - t * uy, mz = -t * b / l, m = Math.sqrt(mx * mx + my * my + mz * mz), p = m / RAD;
      if (p < 1) { const e = 4 * Math.floor(p * LUT); for (let k = 0; k < 2; k++) for (let s = 0; s < NM.length; s++) { const T = TAB[k][s], miss = (1 + ux * T[e] + (m ? mx / m : 0) * T[e + 1]) * T[e + 2]; if (miss < 7) { const y = Math.exp(-miss) * T[e + 3]; r += y * COL[s][0]; g += y * COL[s][1]; bl += y * COL[s][2]; } } }
      const F = 150, sky = p < 1 ? 13 + 10 * p ** 6 : 7;
      d[o] = sky + (255 - sky) * (1 - Math.exp(-F * r / WHITE[0])); d[o + 1] = sky + 2 + (253 - sky) * (1 - Math.exp(-F * g / WHITE[1])); d[o + 2] = sky + 5 + (250 - sky) * (1 - Math.exp(-F * bl / WHITE[2])); d[o + 3] = 255;
    }
    og.putImageData(img, 0, 0);
  }
  const aim = () => sight.value - slip, look = () => trace(whole, centre(), FIELD, WHOLE);
  // where things are drawn; the eye's view sits beside the scene, or below it on a narrow screen
  const lay = (w, h) => { const tall = w < 560, sw = tall ? w : w * 0.6, sh = tall ? h - w * 0.48 - 44 : h, k = Math.min(sw / 146, sh / 182), r = tall ? w * 0.24 : Math.min(w * 0.165, h * 0.235), z = tall ? w * 0.225 : Math.min(w * 0.18, h * 0.2); return { z, zx: tall ? w - z - 8 : w * 0.8, zy: tall ? h - r - 12 : h - z - 12, tall, k, ex: (sw - 146 * k) / 2 + 27 * k, ey: sh - 14 * k, sw, sh, r, cx: tall ? r + 8 : w * 0.8, cy: tall ? h - r - 12 : r + 28 }; };

  const view = ui.canvas({
    ratio: 1.85, minHeight: 480, label: 'Eye, quadrant and water flask in sunlight, and the flask as the eye sees it',
    caption: 'The scene from the side, and the flask as the eye sees it. Drag the flask up and down, or the sight line in the eye\u2019s view.',
    draw(g, w, h) {
      const L = lay(w, h), { k, ex, ey } = L, X = (x) => ex + x * k, Y = (y) => ey - y * k, H = height.value, arm = sight.value;
      g.save(); g.beginPath(); g.rect(0, 0, L.sw, L.sh); g.clip();
      g.strokeStyle = 'rgba(255,240,205,.16)'; g.lineWidth = 1; for (let y = -8; y < 175; y += 6) { if (Math.abs(y - H) < RAD) continue; g.beginPath(); g.moveTo(0, Y(y)); g.lineTo(L.sw, Y(y)); g.stroke(); }
      // light through the flask, both ways round, colour by colour
      g.globalCompositeOperation = 'lighter';
      for (let q = 1; q < 30; q++) for (const s of [1, -1]) { g.strokeStyle = 'rgba(255,240,205,.2)'; const b = s * q / 30; g.beginPath(); g.moveTo(0, Y(H + b * RAD)); g.lineTo(X(DIST - RAD * Math.sqrt(1 - b * b)), Y(H + b * RAD)); g.stroke(); }
      for (const m of [1, 2]) NM.forEach((nm, i) => { if (i % 2) return; const n = P.nWater(nm), [cr, cg, cb] = COL[i]; for (let q = 1; q < 40; q++) { const { pts, dir } = P.path((m === 1 ? 1 : -1) * q / 40, n, m), e = P.share(q / 40, n, m); g.strokeStyle = `rgba(${cr},${cg},${cb},${Math.min(0.5, e * 3.2)})`; g.beginPath(); pts.forEach(([x, y], z) => (z ? g.lineTo(X(DIST + x * RAD), Y(H + y * RAD)) : g.moveTo(X(DIST + x * RAD), Y(H + y * RAD)))); const z = pts.at(-1); g.lineTo(X(DIST + z[0] * RAD + dir[0] * 260), Y(H + z[1] * RAD + dir[1] * 260)); g.stroke(); } });
      g.globalCompositeOperation = 'source-over';
      // post, flask and its neck
      g.fillStyle = '#3a3632'; g.fillRect(X(DIST + 17), Y(172), 3, Y(-12) - Y(172)); g.fillRect(X(DIST + RAD), Y(H) - 2, 5.5 * k, 4); g.fillStyle = '#25221f'; g.fillRect(0, Y(-9), L.sw, 14 * k);
      g.strokeStyle = '#b9cdd6'; g.lineWidth = 1.5; g.beginPath(); g.arc(X(DIST), Y(H), RAD * k, 0, TAU); g.stroke(); g.beginPath(); g.moveTo(X(DIST - 2.4), Y(H + RAD * 0.98)); g.lineTo(X(DIST - 2.4), Y(H + RAD + 5)); g.moveTo(X(DIST + 2.4), Y(H + RAD * 0.98)); g.lineTo(X(DIST + 2.4), Y(H + RAD + 5)); g.stroke();
      // line from the Sun through the eye, quadrant, sight line
      g.strokeStyle = '#8a8a8a'; g.setLineDash([6, 5]); g.beginPath(); g.moveTo(0, ey); g.lineTo(L.sw, ey); g.stroke(); g.setLineDash([]);
      const qr = 44 * k; g.strokeStyle = '#c0a878'; g.lineWidth = 1.5; g.beginPath(); g.arc(ex, ey, qr, -Math.PI / 2, 0); g.stroke(); g.lineWidth = 1;
      g.font = '12px system-ui, sans-serif'; g.textAlign = 'center'; for (let a = 0; a <= 90; a += 5) { const c = Math.cos(a * G), s = Math.sin(a * G), t = a % 10 ? 4 : 8; g.beginPath(); g.moveTo(ex + qr * c, ey - qr * s); g.lineTo(ex + (qr - t) * c, ey - (qr - t) * s); g.stroke(); if (a % 30 === 0 && a) { g.fillStyle = '#c0a878'; g.fillText(a, ex + (qr - 18) * c, ey - (qr - 18) * s + 4); } }
      g.strokeStyle = '#ededed'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(ex, ey); g.lineTo(X(180 * Math.cos((arm - slip) * G)), Y(180 * Math.sin((arm - slip) * G))); g.stroke();
      g.fillStyle = '#ededed'; g.beginPath(); g.ellipse(ex, ey, 9, 5.5, 0, 0, TAU); g.fill(); g.fillStyle = '#111'; g.beginPath(); g.arc(ex + 3, ey, 3, 0, TAU); g.fill();
      g.font = '13px system-ui, sans-serif'; const tag = (t, x, y, al = 'left') => { g.textAlign = al; const m = g.measureText(t).width; g.fillStyle = 'rgba(5,5,5,.75)'; g.fillRect(al === 'left' ? x - 3 : x - m - 3, y - 12, m + 6, 16); g.fillStyle = '#b8b8b8'; g.fillText(t, x, y); };
      tag('Sunlight', 8, 20); tag('Eye', Math.max(8, ex - 40), ey - 12); if (!L.tall) tag('Line from the Sun', L.sw - 8, ey - 8, 'right');
      g.restore();
      // the eye's view
      const { cx, cy, r } = L, d = r / FIELD; g.save(); g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.clip(); g.imageSmoothingQuality = 'high'; g.drawImage(whole.c, cx - r, cy - r, 2 * r, 2 * r);
      const R = Math.asin(RAD / Math.hypot(DIST, H)) / G * d; g.strokeStyle = 'rgba(185,205,214,.55)'; g.lineWidth = 1.5; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke();
      const y = cy - (arm - slip - centre()) * d; g.strokeStyle = '#ededed'; g.lineWidth = 1; g.beginPath(); g.moveTo(cx - r, y); g.lineTo(cx - 26, y); g.moveTo(cx + 26, y); g.lineTo(cx + r, y); g.stroke(); g.restore();
      g.strokeStyle = '#6a6a6a'; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke();
      trace(close, aim(), NEAR, CLOSE); const { z, zx, zy } = L; g.drawImage(close.c, zx - z, zy - z, 2 * z, 2 * z); g.strokeRect(zx - z, zy - z, 2 * z, 2 * z); g.strokeStyle = '#ededed'; g.beginPath(); g.moveTo(zx - z, zy); g.lineTo(zx - z * 0.4, zy); g.moveTo(zx + z * 0.4, zy); g.lineTo(zx + z, zy); g.stroke();
      const u = r / FIELD * NEAR; g.strokeStyle = '#8a8a8a'; g.strokeRect(cx - u, y - u, 2 * u, 2 * u);
      g.fillStyle = '#a3a3a3'; g.textAlign = 'center'; g.fillText(L.tall ? 'Seen by the eye' : 'What the eye sees', cx, cy - r - 9); g.fillText('Enlarged', zx, zy - z - 9);
    },
    grab: (p) => { const L = lay(p.w, p.h); return Math.hypot(p.x - L.cx, p.y - L.cy) < L.r || (Math.abs(p.x - L.zx) < L.z && Math.abs(p.y - L.zy) < L.z) || Math.hypot(p.x - L.ex - DIST * L.k, p.y - L.ey + height.value * L.k) < Math.max(28, RAD * L.k * 1.3); },
    drag(p) {
      const L = lay(p.w, p.h); if (p.type === 'down') { moved = Math.hypot(p.x - L.cx, p.y - L.cy) < L.r * 1.05 ? 'sight' : Math.abs(p.x - L.zx) < L.z && Math.abs(p.y - L.zy) < L.z ? 'close' : p.y < L.sh && p.x < L.sw ? 'flask' : null; last = p.y; }
      if (p.type === 'up') moved = null; else if (moved === 'close') { sight.set(sight.value + (p.y - last) / L.z * NEAR); last = p.y; } else if (moved === 'sight') sight.set(Math.max(28, Math.min(62, centre() + slip - (p.y - L.cy) / L.r * FIELD))); else if (moved === 'flask') height.set(Math.max(62, Math.min(150, (L.ey - p.y) / L.k)));
    },
  });

  ui.heading('Flask and sight', 'Raising the flask carries the sight line with it; then set the sight on the spot.');
  let was = Math.atan2(74, DIST) / G;
  const height = ui.slider({ label: 'Flask height', min: 62, max: 150, step: 0.25, value: 74, format: (v) => `${v.toFixed(1)} cm`, tip: 'Above the eye. The flask stands 1 m away.', onInput() { const c = centre(), d = c - was; was = c; look(); sight.set(sight.value + d); } });
  const sight = ui.slider({ label: 'Sight line', min: 28, max: 62, step: 0.05, value: 36.5, format: (v) => `${v.toFixed(1)}\u00b0`, tip: 'Angle on the quadrant, up from the line that runs from the Sun through the eye.', onInput: () => view.redraw() });
  const got = { 1: [], 2: [] }, book = ui.table(['Bow', 'Angle, degrees']);
  const note = (k) => { got[k].push(sight.value); book.add([k === 1 ? 'first' : 'second', sight.value.toFixed(1)]); slip = 0.17 * rnd.normal(); view.redraw(); b.Clear.disabled = false; sum(); };
  const b = ui.buttons({ 'Note first bow': () => note(1), 'Note second bow': () => note(2), Clear: () => { got[1].length = got[2].length = 0; book.clear(); b.Clear.disabled = true; sum(); } }, { main: 'Note first bow' }); b.Clear.disabled = true;
  const m1 = ui.readout('First bow, mean', 'Your eye never sits exactly at the centre of the quadrant, so repeated settings differ a little.'), m2 = ui.readout('Second bow, mean');
  function sum() { const f = (a) => (a.length ? P.mean(a).toFixed(1) + '\u00b0' : '-'); m1(f(got[1])); m2(f(got[2])); if (got[1].length) ui.answer(P.mean(got[1]), P.spread(got[1])); }

  // second part: rays on paper
  let rays = [];
  const N = P.N_PAPER, paper = ui.canvas({
    ratio: 2.1, minHeight: 300, label: 'Rays traced through a circle', caption: 'A drop on paper, radius 10 000 parts. Above the middle: one reflection. Below: two.',
    draw(g, w, h) {
      g.lineJoin = 'round'; const r = Math.min(h * 0.4, w * 0.25), cx = w - r - Math.max(14, w * 0.1), cy = h * 0.46;
      const ray = (b, k, a, wd) => { const { pts, dir } = P.path(k === 1 ? b : -b, N, k), p = pts.map(([x, y]) => [cx + x * r, cy - y * r]), z = p.at(-1); g.strokeStyle = k === 1 ? `rgba(255,226,160,${a})` : `rgba(140,190,240,${a})`; g.lineWidth = wd; g.beginPath(); g.moveTo(0, p[0][1]); p.forEach(([x, y]) => g.lineTo(x, y)); g.lineTo(z[0] + dir[0] * w * 2, z[1] - dir[1] * w * 2); g.stroke(); };
      g.fillStyle = '#0c1216'; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.fill();
      for (const q of rays) { ray(q / 1e4, 1, 0.38, 1); ray(q / 1e4, 2, 0.3, 1); }
      const b = hf.value / 1e4; ray(b, 1, 1, 2); ray(b, 2, 0.9, 2);
      g.strokeStyle = '#b9cdd6'; g.lineWidth = 1.5; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke(); g.setLineDash([5, 5]); g.strokeStyle = '#6a6a6a'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, cy); g.lineTo(w, cy); g.stroke(); g.setLineDash([]);
      g.strokeStyle = '#cfcfcf'; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx, cy - b * r); g.stroke(); g.fillStyle = '#cfcfcf'; g.textAlign = 'left'; g.fillText('Offset', cx + 5, cy - b * r / 2 + 4); g.fillStyle = '#a3a3a3'; g.fillText('Sunlight', 8, 18);
    },
  });
  const graph = ui.plot({ x: 'Offset, parts of 10 000', y: 'Angle, degrees', ratio: 2.6, minHeight: 240, xlim: [0, 10600], ylim: [0, 120], series: () => [{ name: 'One reflection', points: rays.map((q) => [q, P.bow(q / 1e4, N, 1)]), dots: true, line: false, color: ui.COLORS[3] }, { name: 'Two reflections', points: rays.map((q) => [q, P.bow(q / 1e4, N, 2)]), dots: true, line: false, color: ui.COLORS[0] }] });
  ui.heading('Rays on paper', 'Descartes worked each ray out by hand, first at every thousand parts, then at every hundred from 8000 to 9800.');
  const hf = ui.slider({ label: 'Offset', min: 0, max: 9900, step: 50, value: 3000, format: (v) => `${ui.num(v, 4)} parts`, onInput: () => { one(); paper.redraw(); } });
  const a1 = ui.readout('One reflection'), a2 = ui.readout('Two reflections'), one = () => { a1(dm(P.bow(hf.value / 1e4, N, 1))); a2(dm(P.bow(hf.value / 1e4, N, 2))); };
  const send = (l) => { rays = [...new Set([...rays, ...l])].sort((p, q) => p - q); e1(dm(Math.max(...rays.map((q) => P.bow(q / 1e4, N, 1))))); e2(dm(Math.min(...rays.map((q) => P.bow(q / 1e4, N, 2))))); c['Clear rays'].disabled = false; paper.redraw(); graph.redraw(); };
  const c = ui.buttons({ 'Send this ray': () => send([hf.value]), 'Every 1000': () => send([1, 2, 3, 4, 5, 6, 7, 8, 9].map((q) => q * 1000)), 'Every 100 from 8000': () => send(Array.from({ length: 19 }, (_, q) => 8000 + 100 * q)), 'Clear rays': () => { rays = []; e1('-'); e2('-'); c['Clear rays'].disabled = true; paper.redraw(); graph.redraw(); } }); c['Clear rays'].disabled = true;
  const e1 = ui.readout('Largest, one reflection'), e2 = ui.readout('Smallest, two reflections');
  one(); look();
}
