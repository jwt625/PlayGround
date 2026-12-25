import * as P from './eddington-eclipse-1919.physics.js';

const TAU = 2 * Math.PI, EXAGGERATE = 1100, FIELD = 4.6; // arrows on the plate; radius of the microscope's field in arcseconds
const PLATE = { x: -0.09, y: 0.107, w: 120.7 / P.UNIT, h: 150.9 / P.UNIT }; // 8 x 10 inches behind the 19-foot lens
const NAMES = { small: '4-inch lens', astro: 'Astrographic lens' };

export default function (ui) {
  const rnd = ui.random(Date.now() % 1e9), [BLUE, ORANGE] = ui.COLORS, narrow = matchMedia('(max-width:700px)').matches;
  const grains = Array.from({ length: 2200 }, () => [rnd.normal(), rnd.normal(), 0.8 + rnd()]);
  const fresh = (kind) => { const set = P.setup(rnd, kind); return { set, first: P.plate(rnd, set), hand: P.STARS.map(() => null), all: null }; };
  const data = { small: fresh('small'), astro: fresh('astro') };
  let star = 0, held = null;
  const D = () => data[kind.value], done = () => D().hand.every(Boolean), moved = () => D().all ?? D().hand;
  const now = () => (done() ? P.fit(P.STARS, moved(), { scale: scale.value, limb: limb.value }) : null);

  // the glass negative of the eclipse, painted once for each size
  let glass = null, glassKey = '';
  function negative(w, h, soft) {
    const key = `${w} ${h} ${soft}`; if (key === glassKey) return glass; glassKey = key;
    const c = ui.el('canvas', { width: w, height: h }), g = c.getContext('2d'), im = g.createImageData(w, h), k = w / PLATE.w, r = ui.random(1919);
    const sx = (P.SUN.x - PLATE.x + PLATE.w / 2) * k, sy = (PLATE.y + PLATE.h / 2 - P.SUN.y) * k, R = P.SUN_RADIUS / P.UNIT * k;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const dx = x - sx, dy = sy - y, q = Math.hypot(dx, dy) / R, a = Math.atan2(dy, dx);
      const rays = 1 + 0.34 * Math.cos(2 * a + 0.5) + 0.16 * Math.cos(5 * a + 1) + 0.09 * Math.cos(11 * a) + 0.05 * Math.cos(23 * a + 2);
      const edge = soft ? 0.05 : 0.02, lit = Math.min(1, Math.max(0, (q - 1) / edge + 0.5));
      const dark = lit * Math.min(1, 1.25 * Math.exp(-Math.max(0, q - 1) * 1.75 / rays) + 0.05 / (0.5 + q)), rim = Math.min(x, y, w - x, h - y) / w, v = (178 - 9 * (1 - lit)) * (1 - 0.86 * dark) * (0.86 + 0.14 * Math.min(1, rim * 7)) + 7 * (r() + r() - 1);
      const i = 4 * (y * w + x); im.data[i] = v; im.data[i + 1] = v * 0.985; im.data[i + 2] = v * 0.93; im.data[i + 3] = 255;
    }
    g.putImageData(im, 0, 0); return (glass = c);
  }
  const lay = (w, h) => {
    const ph = narrow ? Math.min(h * 0.53, (w - 24) * 1.25) : h - 24, pw = ph * 0.8, px = narrow ? (w - pw) / 2 : 40, py = 12, k = pw / PLATE.w;
    const R = narrow ? Math.min((h - ph - 62) / 2, w / 2 - 16) : Math.min(h / 2 - 34, (w - pw - 84) / 2), cx = narrow ? w / 2 : pw + 40 + (w - pw - 40) / 2, cy = narrow ? ph + 24 + R : h / 2 - 8;
    return { px, py, pw, ph, k, R, cx, cy, z: R / FIELD, at: (s) => [px + (s.x - PLATE.x + PLATE.w / 2) * k, py + (PLATE.y + PLATE.h / 2 - s.y) * k] };
  };
  const arrow = (g, x, y, dx, dy, c, wid, dash) => {
    const l = Math.hypot(dx, dy); g.strokeStyle = g.fillStyle = c; g.lineWidth = wid; if (l < 2) return; if (dash) g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + dx, y + dy); g.stroke(); g.setLineDash([]); const u = dx / l, v = dy / l, a = Math.min(8, l * 0.5);
    g.beginPath(); g.moveTo(x + dx + u * 2, y + dy + v * 2); g.lineTo(x + dx - a * u - a * 0.5 * v, y + dy - a * v + a * 0.5 * u); g.lineTo(x + dx - a * u + a * 0.5 * v, y + dy - a * v - a * 0.5 * u); g.fill();
  };

  const view = ui.canvas({
    ratio: 1.75, minHeight: narrow ? 690 : 440, label: 'Eclipse plate with seven stars, and one star under the microscope',
    caption: `The negative: Sun's corona and stars are dark. East is to the right. Arrows show how far each star moved, ${EXAGGERATE} times too long; star images are drawn too large.`,
    draw(g, w, h) {
      const G = lay(w, h), { px, py, pw, ph, R, cx, cy, z } = G, soft = kind.value === 'astro', f = now(), len = G.k * EXAGGERATE / (P.UNIT * 60);
      g.drawImage(negative(Math.round(pw), Math.round(ph), soft), px, py, pw, ph); g.strokeStyle = '#d8d6cc'; g.lineWidth = 1; g.strokeRect(px, py, pw, ph);
      // lines from the star to the microscope
      const s0 = G.at(P.STARS[star]); g.strokeStyle = '#6a6a6a'; g.save(); g.beginPath(); g.rect(0, 0, w, h); g.rect(px, py, pw, ph); g.clip('evenodd');
      g.beginPath(); if (narrow) { g.moveTo(s0[0] - 9, s0[1]); g.lineTo(cx - R, cy); g.moveTo(s0[0] + 9, s0[1]); g.lineTo(cx + R, cy); } else { g.moveTo(s0[0], s0[1] - 9); g.lineTo(cx, cy - R); g.moveTo(s0[0], s0[1] + 9); g.lineTo(cx, cy + R); } g.stroke(); g.restore();
      P.STARS.forEach((s, i) => {
        const [x, y] = G.at(s), m = moved()[i], r = (7.4 - s.mag) * (soft ? 1.5 : 1.15);
        const q = g.createRadialGradient(x, y, 0, x, y, r * (soft ? 1.9 : 1.4)); q.addColorStop(0, 'rgba(14,14,12,.95)'); q.addColorStop(soft ? 0.3 : 0.6, 'rgba(14,14,12,.85)'); q.addColorStop(1, 'rgba(14,14,12,0)'); g.fillStyle = q; g.fillRect(x - 8, y - 8, 16, 16);
        if (i === star) { g.strokeStyle = '#111'; g.lineWidth = 1.5; g.strokeRect(x - 10, y - 10, 20, 20); }
        if (m) {
          let d = m; if (f) { const n = P.displace(s, { sx: f.sx, sy: f.sy, turn: f.turn }), t = P.displace(s, { scale: f.scale, limb: f.limb }); d = [m[0] - n[0], m[1] - n[1]]; arrow(g, x, y, t[0] * len, -t[1] * len, '#c2410c', 2.5); }
          arrow(g, x, y, d[0] * len, -d[1] * len, '#0b3f8a', 2.5, !!f);
        }
        g.fillStyle = '#111'; g.textAlign = 'center'; g.font = '600 13px system-ui, sans-serif'; const left = s.x < P.SUN.x - 0.05 ? 1 : -1; g.fillText(String(s.n), x + (s.n === 3 || s.n === 4 ? 17 : left * 19), y + (s.n === 4 ? -2 : s.n === 3 ? 9 : 16)); g.font = '13px system-ui, sans-serif';
      });
      // microscope
      g.save(); g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.clip(); g.fillStyle = '#b4b2a8'; g.fillRect(cx - R, cy - R, 2 * R, 2 * R);
      const v = g.createRadialGradient(cx, cy, R * 0.6, cx, cy, R); v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(0,0,0,.35)');
      const s = P.STARS[star], o = D().first[star], ix = cx + (o[0] - screwX.value) * z, iy = cy - (o[1] - screwY.value) * z, sig = (soft ? 0.72 : 0.42) * (1 + (6 - s.mag) * 0.12) * z, dot = Math.max(1.1, z * 0.036);
      g.fillStyle = 'rgba(20,19,16,.42)'; for (const [a, b, q] of grains) { const e = soft ? 1 + 0.35 * Math.sign(a) * (a * a > 0.3 ? 1 : 0) * 0.3 : 1; g.fillRect(ix + a * sig * e, iy + b * sig, dot * q, dot * q); }
      g.fillStyle = v; g.fillRect(cx - R, cy - R, 2 * R, 2 * R);
      g.strokeStyle = '#8c1d1d'; g.lineWidth = 1; g.beginPath(); g.moveTo(cx - R, cy + 0.5); g.lineTo(cx + R, cy + 0.5); g.moveTo(cx + 0.5, cy - R); g.lineTo(cx + 0.5, cy + R); g.stroke(); g.lineWidth = 1.5; for (const q of [1, 2]) { g.beginPath(); g.arc(cx, cy, q * z, 0, TAU); g.stroke(); }
      g.restore(); g.strokeStyle = '#6a6a6a'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.stroke();
      g.textAlign = 'center'; g.fillStyle = '#cfcfcf'; g.fillText(`Star ${s.n}${D().hand[star] ? ', noted' : ''}. Cross: its place on the night plate`, cx, cy + R + 20);
    },
    // a finger on the microscope moves the star; anywhere else it scrolls the page
    grab: (p) => { const G = lay(p.w, p.h); return Math.hypot(p.x - G.cx, p.y - G.cy) < G.R; },
    drag(p) {
      const G = lay(p.w, p.h);
      if (p.type === 'down') {
        held = null;
        if (Math.hypot(p.x - G.cx, p.y - G.cy) < G.R) held = { x: p.x, y: p.y, a: screwX.value, b: screwY.value };
        else { let best = 26, n = -1; P.STARS.forEach((s, i) => { const [x, y] = G.at(s), d = Math.hypot(x - p.x, y - p.y); if (d < best) { best = d; n = i; } }); if (n >= 0) pick(n); }
      } else if (p.type === 'move' && held) { screwX.set(held.a - (p.x - held.x) / G.z, true); screwY.set(held.b + (p.y - held.y) / G.z, true); micro(); }
    },
  });

  const plot = ui.plot({ x: "Sun's radius / distance from its centre", y: 'Shift outwards, arcsec', xlim: [0, 1.03], ylim: [-0.6, 2.6], ratio: 2.7, minHeight: 230, series: () => {
    const f = now(), pts = f ? P.STARS.map((s, i) => { const n = P.displace(s, { sx: f.sx, sy: f.sy, turn: f.turn, scale: f.scale }), [ex, ey] = P.pull(s), r = Math.hypot(ex, ey); return [r, ((moved()[i][0] - n[0]) * ex + (moved()[i][1] - n[1]) * ey) / r]; }) : [];
    return [{ points: [[0, 0], [1, P.EINSTEIN]], color: '#8a8a8a', name: 'Einstein' }, { points: [[0, 0], [1, P.NEWTON]], color: '#8a8a8a', dash: true, name: 'Newton, dashed' }, ...(f ? [{ points: [[0, 0], [1, limb.value]], color: ORANGE, name: 'Yours' }, { points: pts, dots: true, line: false, color: BLUE, name: 'Stars' }] : [])];
  } });

  ui.heading('Telescope', 'Both stood at Sobral in Brazil. The 4-inch lens had a focal length of 19 feet, the astrographic lens 3.43 m. On the astrographic plates the stars were out of focus.');
  const kind = ui.choice({ options: NAMES, value: 'small', onChange: () => { pick(Math.max(0, D().hand.findIndex((m) => !m))); reset(); } });
  ui.heading('Microscope', 'The plate of the eclipse lies on a plate of the same stars taken at night, months later. The screws move it until this star covers its night image.');
  const arc = (v) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(2)}\u2033`;
  const screwX = ui.slider({ label: 'Screw, east', min: -5, max: 5, step: 0.02, value: 0, format: arc, onInput: () => micro() });
  const screwY = ui.slider({ label: 'Screw, north', min: -5, max: 5, step: 0.02, value: 0, format: arc, onInput: () => micro() });
  const glassMove = ui.readout('On the glass', 'The same shift as a length on the plate: angle times focal length.');
  const b = ui.buttons({
    'Star is centred: note it': () => { D().hand[star] = [screwX.value, screwY.value]; D().all = null; const n = D().hand.findIndex((m) => !m); pick(n < 0 ? star : n); if (n < 0) reset(); refresh(); },
    'New plates': () => { data[kind.value] = fresh(kind.value); reset(); pick(0); },
  }, { main: 'Star is centred: note it' });
  const progress = ui.readout('Stars noted');
  const c = ui.buttons({ 'Let assistants measure the other plates': () => {
    const d = D(), n = P.PLATES[kind.value], list = [d.hand]; for (let k = 1; k < n; k++) list.push(P.plate(rnd, d.set).map((m) => m.map((v) => v + 0.05 * rnd.normal())));
    d.all = P.STARS.map((_, i) => [0, 1].map((q) => list.reduce((p, m) => p + m[i][q], 0) / n)); refresh();
  } });
  ui.heading('Explain the arrows', 'Dashed blue: measured. Orange: what the two sliders give. A plain shift and a small turn of the plate are taken out by themselves.');
  const scale = ui.slider({ label: 'Change of scale', min: -2, max: 2, step: 0.01, value: 0, format: arc, tip: 'A telescope a little longer or shorter than at night. The shift grows outwards from the middle of the plate. Given for a star 50 arcminutes from the middle.', onInput: () => refresh() });
  const limb = ui.slider({ label: 'Bending at the Sun\u2019s edge', min: -1, max: 6, step: 0.01, value: 0, format: arc, tip: 'The shift points away from the Sun and shrinks with distance from it. No star stood at the edge: the value there follows from the others.', onInput: () => refresh() });
  const miss = ui.readout('Mismatch', 'Typical distance left between measured and calculated star positions, east and north separately.');
  const d = ui.buttons({
    'Best for both': () => { const f = P.fit(P.STARS, moved()); scale.set(f.scale, true); limb.set(f.limb, true); refresh(); },
    'Best bending, scale kept': () => { limb.set(P.fit(P.STARS, moved(), { scale: scale.value }).limb, true); refresh(); },
    'Note this result': () => { const f = P.fit(P.STARS, moved()); book.add([kind.value === 'small' ? '4-inch' : 'Astrogr.', String(D().all ? P.PLATES[kind.value] : 1), arc(scale.value), arc(limb.value), f.err.toFixed(2)]); if (kind.value === 'small') ui.answer(limb.value, f.err); },
  }, { main: 'Note this result' });
  ui.heading('Notebook');
  const book = ui.table(['Lens', 'Plates', 'Scale', 'Edge', '\u00b1']);

  function micro() { glassMove(`${(Math.hypot(screwX.value, screwY.value) * P.ARCSEC * P.FOCUS[kind.value] * 1e6).toFixed(0)} \u00b5m`); view.redraw(); }
  function pick(i) { star = i; const m = D().hand[i] ?? [0, 0]; screwX.set(m[0], true); screwY.set(m[1], true); refresh(); }
  function reset() { scale.set(0, true); limb.set(0, true); refresh(); }
  function refresh() {
    const n = D().hand.filter(Boolean).length, f = now(); progress(D().all ? `7 of 7, on ${P.PLATES[kind.value]} plates` : `${n} of 7`);
    c['Let assistants measure the other plates'].disabled = !done() || !!D().all; for (const k in d) d[k].disabled = !f; scale.enable(!!f); limb.enable(!!f);
    miss(f ? `${f.rms.toFixed(3)}\u2033` : '-'); micro(); plot.redraw();
  }
  refresh();
}
