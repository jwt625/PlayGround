// Studio: a short film, drawn or imported, becomes two phase plates. Everything runs on this device.
// Film: frames are grey display values (0..255) on a master raster 256 lines high; undo keeps references, frames are never
// changed in place. Before designing they are turned into linear light (gamma 2.2) and averaged down to two samples per
// wall unit. Design: solver.js. Pictures and scores: engine.js, from the 8-bit plates as they are saved.
// Own file formats: greyscale PNG, store-only zip, animated GIF in and out. No library, no network.

import { Engine, laserColor } from './engine.js';
import { Solver } from './solver.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const root = $('#studio'), LINES = 256, MAX = 24, GAMMA = 2.2, MARGIN = 24;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), pct = (v) => (Number.isFinite(v) ? `${(v * 100).toFixed(1)} %` : 'N/A');
const make = (tag, props = {}) => Object.assign(document.createElement(tag), props);
const surface = (w, h) => make('canvas', { width: w, height: h });
const ctx2 = (c) => c.getContext('2d', { willReadFrequently: true });
const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };

function say(text, bad = false) { $('#say').textContent = text; $('#say').classList.toggle('bad', bad); if (bad && text) $('#say').scrollIntoView({ block: 'nearest' }); }

// ---------- grey pictures ----------
function toCanvas(g, w, h, tint = [1, 1, 1], c = surface(w, h)) {
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const x = ctx2(c), im = x.createImageData(w, h), d = im.data;
  for (let i = 0; i < g.length; i++) { d[4 * i] = g[i] * tint[0]; d[4 * i + 1] = g[i] * tint[1]; d[4 * i + 2] = g[i] * tint[2]; d[4 * i + 3] = 255; }
  x.putImageData(im, 0, 0);
  return c;
}
function redOf(c) {
  const d = ctx2(c).getImageData(0, 0, c.width, c.height).data, g = new Uint8Array(c.width * c.height);
  for (let i = 0; i < g.length; i++) g[i] = d[4 * i];
  return g;
}
const LIGHT = Float32Array.from({ length: 256 }, (_, i) => (i / 255) ** GAMMA);
// Linear light averaged over the area of each target sample.
export function linear(g, w, h, tw, th) {
  const spans = (n, m) => Array.from({ length: m }, (_, i) => {
    const a = (i * n) / m, b = ((i + 1) * n) / m, out = [];
    for (let k = Math.floor(a); k < b - 1e-9; k++) out.push([k, ((Math.min(b, k + 1) - Math.max(a, k)) * m) / n]);
    return out;
  });
  const sx = spans(w, tw), sy = spans(h, th), mid = new Float32Array(tw * h), out = new Float32Array(tw * th);
  for (let y = 0; y < h; y++) for (let x = 0; x < tw; x++) { let s = 0; for (const [k, a] of sx[x]) s += a * LIGHT[g[y * w + k]]; mid[y * tw + x] = s; }
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) { let s = 0; for (const [k, a] of sy[y]) s += a * mid[k * tw + x]; out[y * tw + x] = s; }
  return out;
}

// ---------- starters ----------
const STARTERS = {
  ball: [12, (g, w, h, t) => {
    const near = Math.min(t, 1 - t), sq = Math.exp(-((near / 0.07) ** 2)), v = Math.abs(1 - 2 * t) * (1 - sq);
    const r = 34, ry = r * (1 - 0.38 * sq + 0.14 * v), rx = (r * r) / ry, floor = h - 34, y = floor - ry - 4 * t * (1 - t) * (h - 44 - 2 * r - 14);
    g.fillStyle = '#5a5a5a'; g.fillRect(w / 2 - 110, floor + 3, 220, 5);
    g.fillStyle = '#fff'; g.beginPath(); g.ellipse(w / 2, y, rx, ry, 0, 0, 7); g.fill();
    g.fillStyle = '#777'; g.beginPath(); g.ellipse(w / 2, y, rx * 0.98, ry * 0.2, t * Math.PI * 2, 0, 7); g.fill();
  }],
  walker: [12, (g, w, h, t) => {
    const p = 2 * Math.PI * t, floor = h - 24, L = 46, to = ([x, y], a, l) => [x + Math.sin(a) * l, y + Math.cos(a) * l];
    const leg = (q) => { const a = 0.5 * Math.sin(q), knee = to([0, 0], a, L), foot = to(knee, a - 0.12 - 0.95 * Math.max(0, Math.cos(q)) ** 1.5, L); return [[0, 0], knee, foot, [foot[0] + 13, foot[1]]]; };
    const legs = [leg(p + Math.PI), leg(p)], hip = [w / 2, floor - Math.max(...legs.map((l) => l[2][1]))], neck = [hip[0] + 5, hip[1] - 66];
    const arm = (q) => { const a = -0.55 * Math.sin(q), e = to([0, 0], a, 30); return [[0, 0], e, to(e, a + 0.55, 28)]; };
    const line = (pts, o, c, lw) => { g.strokeStyle = c; g.lineWidth = lw; g.beginPath(); pts.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](x + o[0], y + o[1])); g.stroke(); };
    g.lineCap = g.lineJoin = 'round';
    g.fillStyle = '#5a5a5a';
    for (let i = -1; i < 8; i++) g.fillRect(w / 2 - 150 + i * 44 - t * 88 + 44, floor + 8, 24, 5);
    g.clearRect(0, 0, w / 2 - 130, h); g.clearRect(w / 2 + 130, 0, w, h);
    const shoulder = [neck[0], neck[1] + 10];
    line(arm(p + Math.PI), shoulder, '#8c8c8c', 9); line(legs[0], hip, '#8c8c8c', 11);
    line([hip, neck], [0, 0], '#fff', 14); line(legs[1], hip, '#fff', 11); line(arm(p), shoulder, '#fff', 9);
    g.fillStyle = '#fff'; g.beginPath(); g.arc(neck[0] + 4, neck[1] - 23, 18, 0, 7); g.fill();
  }],
  eye: [12, (g, w, h, t, i) => {
    const o = [1, 1, 1, 1, 0.72, 0.28, 0, 0.3, 0.75, 1, 1, 1][i], look = [0, -14, -26, -26, -14, 0, 0, 0, 14, 26, 26, 14][i];
    const a = w / 2 - 112, b = w / 2 + 112, y = h / 2 + 14, top = y + 44 - o * 172, low = y + 88 + (1 - o) * 6;
    const lid = () => { g.beginPath(); g.moveTo(a, y); g.quadraticCurveTo(w / 2, top, b, y); g.quadraticCurveTo(w / 2, low, a, y); g.closePath(); };
    g.save(); lid(); g.clip(); g.fillStyle = '#cfcfcf'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#4a4a4a'; g.beginPath(); g.arc(w / 2 + look, y - 14, 40, 0, 7); g.fill();
    g.fillStyle = '#000'; g.beginPath(); g.arc(w / 2 + look, y - 14, 19, 0, 7); g.fill();
    g.fillStyle = '#fff'; g.beginPath(); g.arc(w / 2 + look + 14, y - 28, 8, 0, 7); g.fill(); g.restore();
    g.strokeStyle = '#fff'; g.lineCap = 'round'; g.lineWidth = 7; g.beginPath(); g.moveTo(a, y); g.quadraticCurveTo(w / 2, top, b, y); g.stroke();
    g.lineWidth = 3; g.beginPath(); g.moveTo(a, y); g.quadraticCurveTo(w / 2, low, b, y); g.stroke();
    g.lineWidth = 5;
    for (let k = 1; k < 8; k++) { const s = k / 8, x = a + (b - a) * s, yy = y + (top - y) * 2 * s * (1 - s), d = o > 0.4 ? -1 : 1; g.beginPath(); g.moveTo(x, yy); g.lineTo(x + (s - 0.5) * 34, yy + d * 24); g.stroke(); }
    g.lineWidth = 11; g.beginPath(); g.moveTo(a + 8, 44 - o * 6); g.quadraticCurveTo(w / 2, 10 - o * 8 + 6, b - 8, 44 - o * 6); g.stroke();
  }],
  blank: [8, () => {}],
};

// ---------- film ----------
const F = { shape: 1.5, frames: [], cur: 0, past: [], future: [], tool: 'brush', ink: 255, timer: 0 };
const size = () => [Math.round(LINES * F.shape), LINES];
const blank = () => new Uint8Array(LINES * Math.round(LINES * F.shape));
const snapshot = () => ({ shape: F.shape, frames: [...F.frames], cur: F.cur });
function remember() { F.past.push(snapshot()); if (F.past.length > 80) F.past.shift(); F.future = []; }
function travel(from, to) {
  if (!from.length) return;
  to.push(snapshot());
  Object.assign(F, from.pop());
  closeImport();
  filmChanged();
}
function reshape(shape) {
  const [ow, h] = size(), old = F.frames;
  F.shape = shape;
  const [w] = size(), off = Math.round((ow - w) / 2);
  F.frames = old.map((g) => {
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = Math.max(0, -off); x < Math.min(w, ow - off); x++) out[y * w + x] = g[y * ow + x + off];
    return out;
  });
}
function starter(name) {
  const [k, paint] = STARTERS[name], [w, h] = size();
  if (F.frames.length) remember();
  closeImport();
  F.frames = Array.from({ length: k }, (_, i) => {
    const c = surface(w, h), g = ctx2(c), flat = surface(w, h), f = ctx2(flat);
    paint(g, w, h, i / k, i);
    f.fillRect(0, 0, w, h); f.drawImage(c, 0, 0);
    return redOf(flat);
  });
  F.cur = 0;
  filmChanged();
}

const pad = $('#draw'), work = surface(1, 1);
let stroke = null, pen = null;
function drawPad() {
  const [w, h] = size(), now = stroke ? redOf(work) : F.frames[F.cur], k = F.frames.length;
  const old = $('#onion').checked && !F.timer ? F.frames[(F.cur + k - 1) % k] : null;
  if (pad.width !== w || pad.height !== h) { pad.width = w; pad.height = h; }
  const x = ctx2(pad), im = x.createImageData(w, h), d = im.data;
  for (let i = 0; i < now.length; i++) {
    const a = now[i], b = old ? old[i] * (1 - a / 255) : 0;
    d[4 * i] = a + 0.12 * b; d[4 * i + 1] = a + 0.3 * b; d[4 * i + 2] = a + 0.62 * b; d[4 * i + 3] = 255;
  }
  x.putImageData(im, 0, 0);
  if (pen) {
    x.strokeStyle = pen.down ? '#ffd28a' : '#84b9f3'; x.lineWidth = 1.5; x.beginPath(); x.arc(pen.x, pen.y, Math.max(3, $('#size').value / 2), 0, 7);
    x.moveTo(pen.x - 9, pen.y); x.lineTo(pen.x + 9, pen.y); x.moveTo(pen.x, pen.y - 9); x.lineTo(pen.x, pen.y + 9); x.stroke();
  }
}
let padDue = false;
const drawSoon = () => { if (!padDue) { padDue = true; requestAnimationFrame(() => { padDue = false; drawPad(); }); } };
function startStroke(x, y) {
  toCanvas(F.frames[F.cur], ...size(), undefined, work);
  stroke = { x, y, frame: F.cur };
  moveStroke(x, y);
}
function moveStroke(x, y) {
  const g = ctx2(work);
  g.lineCap = g.lineJoin = 'round'; g.lineWidth = +$('#size').value; g.strokeStyle = F.tool === 'erase' ? '#000' : `rgb(${F.ink} ${F.ink} ${F.ink})`;
  g.beginPath(); g.moveTo(stroke.x, stroke.y); g.lineTo(x + 0.01, y); g.stroke();
  stroke.x = x; stroke.y = y;
  drawSoon();
}
function endStroke() {
  if (!stroke) return;
  const g = redOf(work), f = stroke.frame;
  stroke = null;
  remember();
  F.frames[f] = g;
  filmChanged(f);
}
const spot = (e) => { const r = pad.getBoundingClientRect(); return [((e.clientX - r.left) * pad.width) / r.width, ((e.clientY - r.top) * pad.height) / r.height]; };
pad.addEventListener('pointerdown', (e) => {
  if (e.button || stroke) return;
  stopFilm(); pen = null;
  pad.setPointerCapture(e.pointerId);
  startStroke(...spot(e));
  e.preventDefault();
});
pad.addEventListener('pointermove', (e) => { if (stroke && !pen) for (const q of e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]) moveStroke(...spot(q)); });
for (const t of ['pointerup', 'pointercancel']) pad.addEventListener(t, () => { if (!pen) endStroke(); });
pad.addEventListener('keydown', (e) => {
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], [w, h] = size();
  if (!d && e.key !== ' ' && e.key !== 'Enter') return;
  e.preventDefault();
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  stopFilm();
  if (!pen) { pen = { x: w / 2, y: h / 2, down: false }; if (d) { drawSoon(); return; } }
  if (d) { const s = e.shiftKey ? 2 : 8; pen.x = clamp(pen.x + d[0] * s, 0, w); pen.y = clamp(pen.y + d[1] * s, 0, h); if (pen.down) moveStroke(pen.x, pen.y); } else if (!e.repeat) {
    pen.down = !pen.down;
    if (pen.down) startStroke(pen.x, pen.y); else endStroke();
  }
  drawSoon();
});
pad.addEventListener('blur', () => { if (pen) { if (pen.down) endStroke(); pen = null; drawSoon(); } });

function liftPen() { if (stroke) endStroke(); if (pen) pen.down = false; }
function goFrame(i) { liftPen(); const k = F.frames.length; F.cur = ((i % k) + k) % k; showFrame(); }
function stopFilm() { if (F.timer) { clearInterval(F.timer); F.timer = 0; $('#run').textContent = 'Play'; drawSoon(); } }
function showFrame() {
  $('#where').textContent = `${F.cur + 1} of ${F.frames.length}`;
  $$('#strip button').forEach((b, i) => { b.classList.toggle('on', i === F.cur); b.setAttribute('aria-pressed', i === F.cur); });
  drawSoon();
}
// only: index of the one frame that changed
function filmChanged(only = null) {
  const k = F.frames.length, [w, h] = size(), strip = $('#strip');
  root.style.setProperty('--pad', F.shape);
  if (!made) root.style.setProperty('--shape', F.shape);
  $('#shape').value = String(F.shape);
  while (strip.children.length > k) strip.lastChild.remove();
  while (strip.children.length < k) {
    const i = strip.children.length, b = make('button');
    b.append(surface(1, 1), make('span', { textContent: i + 1 }));
    b.setAttribute('aria-label', `Frame ${i + 1}`);
    b.onclick = () => { stopFilm(); goFrame(i); };
    strip.append(b);
  }
  F.frames.forEach((g, i) => {
    if (only != null && i !== only) return;
    const c = strip.children[i].firstChild, x = c.getContext('2d');
    c.height = 88; c.width = 88 * F.shape;
    x.imageSmoothingQuality = 'high'; x.drawImage(toCanvas(g, w, h), 0, 0, c.width, c.height);
  });
  $('#add').disabled = $('#copy').disabled = k >= MAX;
  $('#del').disabled = k <= 2;
  $('#undo').disabled = !F.past.length; $('#redo').disabled = !F.future.length;
  showFrame();
  showLoad();
}
const edit = (fn) => () => { liftPen(); stopFilm(); remember(); fn(); filmChanged(); };
$('#add').onclick = edit(() => F.frames.splice(++F.cur, 0, blank()));
$('#copy').onclick = edit(() => { F.frames.splice(F.cur + 1, 0, F.frames[F.cur]); F.cur++; });
$('#del').onclick = edit(() => { F.frames.splice(F.cur, 1); F.cur = Math.min(F.cur, F.frames.length - 1); });
$('#clear').onclick = edit(() => { F.frames[F.cur] = blank(); });
const shiftFrame = (d) => edit(() => { const k = F.frames.length, [g] = F.frames.splice(F.cur, 1); F.cur = (F.cur + d + k) % k; F.frames.splice(F.cur, 0, g); });
$('#left').onclick = shiftFrame(-1); $('#right').onclick = shiftFrame(1);
$('#undo').onclick = () => { liftPen(); travel(F.past, F.future); }; $('#redo').onclick = () => { liftPen(); travel(F.future, F.past); };
$('#prev').onclick = () => { stopFilm(); goFrame(F.cur - 1); }; $('#next').onclick = () => { stopFilm(); goFrame(F.cur + 1); };
$('#run').onclick = () => {
  if (F.timer) { stopFilm(); return; }
  liftPen();
  F.timer = setInterval(() => goFrame(F.cur + 1), 1000 / $('#fps').value);
  $('#run').textContent = 'Stop';
};
$('#onion').onchange = drawSoon;
function choose(attr, value) { $$(`[data-${attr}]`).forEach((b) => { const on = b.dataset[attr] === String(value); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); }
function setTool(t) { F.tool = t; choose('tool', t); }
$$('[data-tool]').forEach((b) => { b.onclick = () => setTool(b.dataset.tool); });
$$('[data-ink]').forEach((b) => { b.onclick = () => { F.ink = +b.dataset.ink; choose('ink', F.ink); setTool('brush'); }; });
$$('[data-start]').forEach((b) => { b.onclick = () => { stopFilm(); starter(b.dataset.start); }; });

// ---------- animated GIF reader ----------
export function readGif(bytes) {
  const u16 = (p) => bytes[p] | (bytes[p + 1] << 8), W = u16(6), H = u16(8);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'GIF8' || !W || !H || W * H > 4e7) throw new Error('This is not a readable GIF.');
  let p = 13, trans = -1, disposal = 0;
  const table = (flags) => { const n = 3 * (2 << (flags & 7)), t = bytes.subarray(p, p + n); p += n; return t; };
  const common = bytes[10] & 0x80 ? table(bytes[10]) : null, screen = new Uint8ClampedArray(W * H * 4), frames = [];
  const skip = () => { while (p < bytes.length && bytes[p]) p += bytes[p] + 1; p++; };
  while (p < bytes.length) {
    const kind = bytes[p++];
    if (kind === 0x3b) break;
    if (kind === 0x21) {
      if (bytes[p++] === 0xf9) { disposal = (bytes[p + 1] >> 2) & 7; trans = bytes[p + 1] & 1 ? bytes[p + 4] : -1; }
      skip();
      continue;
    }
    if (kind !== 0x2c) break;
    const x0 = u16(p), y0 = u16(p + 2), w = u16(p + 4), h = u16(p + 6), flags = bytes[p + 8];
    p += 9;
    const pal = flags & 0x80 ? table(flags) : common, min = bytes[p++];
    if (w * h > 4e7 || W * H > 4e7 || min < 2 || min > 8) throw new Error('This GIF is damaged or too large.');
    const index = new Uint8Array(w * h);
    // LZW: codes grow from min+1 to 12 bits, least significant bit first, across the sub-blocks
    const clear = 1 << min, prefix = new Uint16Array(4096), suffix = new Uint8Array(4096), stack = new Uint8Array(4097);
    for (let i = 0; i < clear; i++) suffix[i] = i;
    let bits = 0, have = 0, width = min + 1, next = clear + 2, prev = -1, first = 0, out = 0, left = 0, ended = false;
    while (p < bytes.length) {
      if (!left) { left = bytes[p++]; if (!left) break; }
      bits |= bytes[p++] << have; have += 8; left--;
      while (have >= width && !ended) {
        let code = bits & ((1 << width) - 1), n = 0;
        bits >>>= width; have -= width;
        if (code === clear) { width = min + 1; next = clear + 2; prev = -1; continue; }
        if (code === clear + 1 || code > next || (prev < 0 && code >= clear)) { ended = true; break; }
        const now = code;
        if (code === next) { stack[n++] = first; code = prev; }
        while (code >= clear) { stack[n++] = suffix[code]; code = prefix[code]; }
        first = suffix[code]; stack[n++] = first;
        while (n && out < index.length) index[out++] = stack[--n];
        if (prev >= 0 && next < 4096) { prefix[next] = prev; suffix[next++] = first; if (next === 1 << width && width < 12) width++; }
        prev = now;
      }
      if (ended) { bits = have = 0; }
    }
    const before = disposal === 3 ? screen.slice() : null, rows = [];
    if (flags & 0x40) for (const [a, s] of [[0, 8], [4, 8], [2, 4], [1, 2]]) for (let y = a; y < h; y += s) rows.push(y);
    if (pal) for (let r = 0; r < h; r++) {
      const y = y0 + (rows.length ? rows[r] : r);
      for (let x = 0; x < w && y < H; x++) {
        const c = index[r * w + x], q = 4 * (y * W + x0 + x);
        if (c === trans || x0 + x >= W || r * w + x >= out) continue;
        screen[q] = pal[3 * c]; screen[q + 1] = pal[3 * c + 1]; screen[q + 2] = pal[3 * c + 2]; screen[q + 3] = 255;
      }
    }
    frames.push(grey(screen, W, H));
    if (before) screen.set(before);
    else if (disposal === 2) for (let y = y0; y < Math.min(H, y0 + h); y++) screen.fill(0, 4 * (y * W + x0), 4 * (y * W + Math.min(W, x0 + w)));
    disposal = 0; trans = -1;
    if (frames.length >= 400 || frames.length * W * H > 4e8) break;
  }
  if (!frames.length) throw new Error('This GIF holds no pictures.');
  return frames;
}

// Grey display values. Transparent parts become the opposite of the drawing: light behind dark ink, dark behind light.
function grey(d, w, h) {
  const v = new Uint8Array(w * h);
  let a = 0, s = 0;
  for (let i = 0; i < v.length; i++) { const q = d[4 * i + 3]; a += q; s += q * (0.2126 * d[4 * i] + 0.7152 * d[4 * i + 1] + 0.0722 * d[4 * i + 2]); }
  const back = a < 254 * v.length && s < 100 * a ? 255 : 0;
  for (let i = 0; i < v.length; i++) { const q = d[4 * i + 3] / 255; v[i] = Math.round(q * (0.2126 * d[4 * i] + 0.7152 * d[4 * i + 1] + 0.0722 * d[4 * i + 2]) + (1 - q) * back); }
  return { w, h, v };
}
function grab(im, w, h) {
  const s = Math.min(1, 640 / Math.max(w, h)), c = surface(Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))), g = ctx2(c);
  g.imageSmoothingQuality = 'high'; g.drawImage(im, 0, 0, c.width, c.height);
  return grey(g.getImageData(0, 0, c.width, c.height).data, c.width, c.height);
}

// ---------- import ----------
// A source gives n pictures, evenly spread between two fractions of its length.
const even = (n, a, b, total) => Array.from({ length: n }, (_, i) => Math.min(total - 1, Math.floor(total * (a + ((i + 0.5) * (b - a)) / n) + 1e-6)));
const listSource = (list, name) => ({ name, total: list.length, info: `${list.length} pictures, ${list[0].w} x ${list[0].h}`, get: async (n, a, b) => even(n, a, b, list.length).map((i) => list[i]) });

async function gifSource(file) {
  const data = await file.arrayBuffer();
  if ('ImageDecoder' in window && !studio.ownGif) {
    let dec;
    try {
      dec = new ImageDecoder({ data, type: 'image/gif' });
      await dec.tracks.ready; await dec.completed;
      const n = dec.tracks.selectedTrack.frameCount, every = Math.max(1, Math.ceil(n / 240)), list = [];
      for (let i = 0; i < n; i += every) { const { image } = await dec.decode({ frameIndex: i }); list.push(grab(image, image.displayWidth, image.displayHeight)); image.close(); }
      return listSource(list, file.name);
    } catch (e) { console.info('Built-in GIF decoder failed, using our own.', e.message); } finally { dec?.close(); }
  }
  return listSource(readGif(new Uint8Array(data)), file.name);
}
async function videoSource(file) {
  const v = make('video', { muted: true, playsInline: true, preload: 'auto' }), url = URL.createObjectURL(file);
  const wait = (ok, ms = 15000) => new Promise((resolve, reject) => {
    const end = (f, x) => { clearTimeout(t); v.removeEventListener(ok, yes); v.removeEventListener('error', no); f(x); };
    const yes = () => end(resolve), no = () => end(reject, new Error('This browser cannot play this video. Try MP4 (H.264), WebM or a GIF.'));
    const t = setTimeout(() => end(reject, new Error('The video did not respond.')), ms);
    v.addEventListener(ok, yes); v.addEventListener('error', no);
  });
  const seek = async (t) => { const done = wait('seeked'); v.currentTime = t; await done; };
  try {
    const ready = wait('loadeddata');
    v.src = url;
    await ready;
    if (!Number.isFinite(v.duration)) await seek(1e7);  // recordings without a length in the header
    if (!v.videoWidth) throw new Error('This file holds no pictures.');
    const length = Number.isFinite(v.duration) ? v.duration : v.currentTime;
    let queue = Promise.resolve();
    const get = (n, a, b) => (queue = queue.catch(() => {}).then(async () => {
      const out = [];
      for (let i = 0; i < n; i++) { await seek(length * (a + ((i + 0.5) * (b - a)) / n)); out.push(grab(v, v.videoWidth, v.videoHeight)); }
      return out;
    }));
    return { name: file.name, total: 1000, slow: true, info: `${length.toFixed(1)} s, ${v.videoWidth} x ${v.videoHeight}`, get, close: () => { v.removeAttribute('src'); URL.revokeObjectURL(url); } };
  } catch (e) { URL.revokeObjectURL(url); throw e; }
}
async function pictureSource(files) {
  const list = [];
  for (const f of [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })).slice(0, 240)) {
    const im = await createImageBitmap(f).catch(() => { throw new Error(`${f.name} is not a picture this browser can read.`); });
    list.push(grab(im, im.width, im.height)); im.close();
  }
  return listSource(list, `${list.length} pictures`);
}

let imp = null;
const CTL = { iN: 'n', iFrom: 'from', iTo: 'to', iZoom: 'zoom', iX: 'x', iY: 'y', iBlack: 'black', iWhite: 'white', iMid: 'mid', iCut: 'cut' };
function closeImport() { if (imp) { imp.source.close?.(); imp = null; $('#importer').hidden = true; $('#film').classList.remove('importing'); } }

async function openFiles(files) {
  files = [...files];
  if (!files.length) return;
  const f = files[0], is = (re, type) => re.test(f.name) || f.type.startsWith(type);
  try {
    if (files.length === 1 && is(/\.zip$/i, 'application/zip')) { await openZip(f); return; }
    say(`Reading ${files.length > 1 ? `${files.length} files` : f.name}`);
    const source = files.length === 1 && is(/\.gif$/i, 'image/gif') ? await gifSource(f)
      : files.length === 1 && is(/\.(mp4|m4v|webm|mov|ogv)$/i, 'video/') ? await videoSource(f) : await pictureSource(files);
    if (source.total < 2) throw new Error('This is a single picture. A film needs two or more pictures, an animated GIF or a video.');
    closeImport(); stopFilm(); liftPen(); remember();
    F.cur = 0;
    imp = { source, n: Math.min(source.total, source.slow ? 12 : MAX), from: 0, to: 100, zoom: 100, x: 0, y: 0, black: 0, white: 255, mid: 100, cut: 128, invert: false, back: false, tone: 'grey', film: null, token: 0 };
    $('#iN').max = Math.min(MAX, source.total);
    $('#srcName').textContent = source.name; $('#srcInfo').textContent = source.info;
    $('#importer').hidden = false; $('#film').classList.add('importing');
    await fetchFrames(true);
    if (imp) say(imp.invert ? 'Inverted, because the background is bright and light is the scarce part here.' : '');
  } catch (e) { say(e.message, true); }
}
async function fetchFrames(fresh = false) {
  const me = imp, token = ++me.token;
  showImport();
  const raw = await me.source.get(me.n, me.from / 100, me.to / 100);
  if (imp !== me || me.token !== token) return;
  me.raw = raw;
  if (fresh) {
    const { w, h, v } = raw[0];
    let s = 0, c = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (x < 3 || y < 3 || x >= w - 3 || y >= h - 3) { s += v[y * w + x]; c++; }
    me.invert = s / c > 128;
  }
  cropFrames();
  if (fresh) autoTone();
  toneFrames();
}
function cropFrames() {
  const [w, h] = size(), c = surface(w, h), g = ctx2(c);
  g.imageSmoothingQuality = 'high';
  imp.cut0 = imp.raw.map((r) => {
    const s = Math.max(w / r.w, h / r.h) * (imp.zoom / 100), rw = r.w * s, rh = r.h * s, room = (a, b) => Math.abs(a - b) / 2 + 0.15 * b;
    // outside the picture: its own border tone, so that inverting does not light up the margins
    let edge = 0; for (let x = 0; x < r.w; x++) edge += r.v[x] + r.v[(r.h - 1) * r.w + x];
    edge = Math.round(edge / (2 * r.w));
    g.fillStyle = `rgb(${edge} ${edge} ${edge})`; g.fillRect(0, 0, w, h);
    g.drawImage(toCanvas(r.v, r.w, r.h), (w - rw) / 2 + (imp.x / 100) * room(rw, w), (h - rh) / 2 - (imp.y / 100) * room(rh, h), rw, rh);
    return redOf(c);
  });
  imp.median = null;
}
// Light values before the tone curve: inverted if asked, still background removed.
function plainFrames() {
  const { cut0, invert, back } = imp, n = cut0.length, px = cut0[0].length;
  if (back && !imp.median) {
    const m = (imp.median = new Uint8Array(px)), a = new Uint8Array(n);
    for (let i = 0; i < px; i++) { for (let f = 0; f < n; f++) a[f] = cut0[f][i]; a.sort(); m[i] = n % 2 ? a[n >> 1] : (a[n / 2 - 1] + a[n / 2]) >> 1; }
  }
  return cut0.map((g) => {
    const out = new Uint8Array(px);
    for (let i = 0; i < px; i++) out[i] = back ? Math.max(0, invert ? imp.median[i] - g[i] : g[i] - imp.median[i]) : invert ? 255 - g[i] : g[i];
    return out;
  });
}
function autoTone() {
  const count = new Float64Array(256);
  let total = 0;
  for (const g of plainFrames()) for (let i = 0; i < g.length; i += 3) { count[g[i]]++; total++; }
  const at = (q) => { let s = 0; for (let i = 0; i < 256; i++) { s += count[i]; if (s >= q * total) return i; } return 255; };
  const mid = at(0.5), hi = at(0.995), spread = at(0.75) - at(0.25);
  // when most of the picture is one dark tone, that tone is the background and becomes black
  imp.black = clamp(Math.round(mid < 0.6 * hi ? mid + Math.min(spread, 0.15 * (hi - mid)) : at(0.02)), 0, 250);
  imp.white = clamp(hi, imp.black + 5, 255);
  imp.cut = clamp(Math.round((imp.black + imp.white) / 2), 1, 254);
  imp.mid = 100;
}
function toneFrames() {
  const { black, white, mid, cut, tone } = imp, curve = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    curve[i] = Math.round(255 * (tone === 'cut' ? clamp((i - cut) / 16 + 0.5, 0, 1) : clamp((i - black) / Math.max(1, white - black), 0, 1) ** (100 / mid)));
  }
  if (imp.film && (imp.film.length !== F.frames.length || imp.film.some((g, i) => g !== F.frames[i]))) remember();  // drawn on since
  F.frames = plainFrames().map((g) => g.map((v) => curve[v]));
  imp.film = [...F.frames];
  F.cur = Math.min(F.cur, F.frames.length - 1);
  showImport();
  filmChanged();
}
function showImport() {
  for (const [id, key] of Object.entries(CTL)) { const el = $(`#${id}`); el.value = imp[key]; el.parentElement.querySelector('output').textContent = imp[key] + (el.dataset.unit ? ` ${el.dataset.unit}` : ''); }
  $('#iInvert').checked = imp.invert; $('#iBack').checked = imp.back;
  choose('tone', imp.tone);
  for (const s of ['#lBlack', '#lWhite', '#lMid']) $(s).hidden = imp.tone !== 'grey';
  $('#lCut').hidden = imp.tone !== 'cut';
}
let impDue = 0;
for (const [id, key] of Object.entries(CTL)) $(`#${id}`).oninput = (e) => {
  if (!imp) return;
  imp[key] = +e.target.value;
  if (key === 'from') imp.to = Math.max(imp.to, imp.from + 5);
  if (key === 'to') imp.from = Math.min(imp.from, imp.to - 5);
  showImport();
  const what = ['n', 'from', 'to'].includes(key) ? 2 : ['zoom', 'x', 'y'].includes(key) ? 1 : 0;
  imp.what = Math.max(imp.what ?? 0, what);
  clearTimeout(impDue);
  impDue = setTimeout(() => {
    if (!imp?.cut0) return;
    const w = imp.what; imp.what = 0;
    if (w === 2) fetchFrames().catch((err) => say(err.message, true)); else { if (w) cropFrames(); toneFrames(); }
  }, imp.source.slow && what === 2 ? 250 : 30);
};
const ready = (fn) => (e) => { if (imp?.cut0) { fn(e); toneFrames(); } };
$('#iInvert').onchange = ready((e) => { imp.invert = e.target.checked; autoTone(); });
$('#iBack').onchange = ready((e) => { imp.back = e.target.checked; plainFrames(); autoTone(); });
$('#iAuto').onclick = ready(autoTone);
$$('[data-tone]').forEach((b) => { b.onclick = ready(() => { imp.tone = b.dataset.tone; }); });
$('#srcClose').onclick = closeImport;
$('#open').onclick = $('#load').onclick = () => $('#file').click();
$('#file').onchange = async (e) => { const f = [...e.target.files]; e.target.value = ''; await openFiles(f); };
let depth = 0;
addEventListener('dragenter', (e) => { if (e.dataTransfer?.types.includes('Files')) { depth++; $('#drop').hidden = false; } });
addEventListener('dragleave', () => { if (depth && !--depth) $('#drop').hidden = true; });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); depth = 0; $('#drop').hidden = true; openFiles(e.dataTransfer.files); });

// ---------- plates ----------
let engine = null, made = null, job = null;
const W = { t: 0, playing: false, flow: false, last: 0, present: [true, true], due: false };

function windowOf() { const h = +$('#lines').value; return { w: h * F.shape, h, cy: h / 2 + MARGIN }; }
const loadOf = (k, w, h, plates, p) => (k * w * h) / ((plates * p * p * Math.PI) / 4);
function showLoad() {
  const p = +$('#pixels').value;
  for (const o of $('#lines').options) o.disabled = +o.value + MARGIN > p / 2 || o.value * F.shape > 0.75 * p;
  if ($('#lines').selectedOptions[0].disabled) $('#lines').value = [...$('#lines').options].filter((o) => !o.disabled).at(-1).value;
  const { w, h } = windowOf(), k = F.frames.length, load = loadOf(k, w, h, 2, p);
  $('#load2').textContent = `${k} frames of ${w} x ${h} samples: ${load.toFixed(2)} per plate pixel`;
  const dark = F.frames.map((g, i) => (g.some((v) => v > 8) ? 0 : i + 1)).filter(Boolean);
  const say2 = load > 2 ? 'Far more than two plates can hold. Expect grain and ghosts of other frames.'
    : load > 1 ? 'More than two plates can hold cleanly. Expect grain.' : load > 0.5 ? 'Close to the limit. Expect some grain.' : '';
  $('#warn').textContent = [say2, dark.length && dark.length < k ? dark.length > 1 ? `Frames ${dark.join(', ')} are empty.` : `Frame ${dark[0]} is empty.` : ''].filter(Boolean).join(' ');
  if (!made?.film || job) return;
  const old = 'The film has changed since these plates were computed.', same = made.film.length === k && made.film.every((g, i) => g === F.frames[i]);
  if (!same) say(old); else if ($('#say').textContent === old) say('');
}
for (const s of ['#pixels', '#lines']) $(s).onchange = showLoad;
$('#shape').onchange = (e) => { liftPen(); remember(); if (imp?.cut0) { F.shape = +e.target.value; cropFrames(); toneFrames(); } else { reshape(+e.target.value); filmChanged(); } };

function getEngine() {
  engine ??= new Engine({ maxGrid: 2048, onlost: () => say('The graphics chip was reset.', true), onrestored: () => { say(''); soon(); } });
  return engine;
}
function likeness(a, b) {
  let x = 0, y = 0, xx = 0, yy = 0, xy = 0; const n = a.length;
  for (let i = 0; i < n; i++) { x += a[i]; y += b[i]; xx += a[i] * a[i]; yy += b[i] * b[i]; xy += a[i] * b[i]; }
  return (xy - (x * y) / n) / Math.sqrt((xx - (x * x) / n) * (yy - (y * y) / n));
}
// Light in the picture window on the points where the film is defined.
function wallLight(angles) {
  const o = made.reel.optics;
  engine.set({ angles, present: W.present });
  engine.render({ u0: -o.win_w / 2, u1: o.win_w / 2, v0: o.win_cy - o.win_h / 2, v1: o.win_cy + o.win_h / 2, width: 2 * o.win_w, height: 2 * o.win_h, exposure: 1 });
  return engine.readIntensity();
}
// Score every frame from the plates as saved; sets the brightness of white to the best fit over the film.
async function scoreAll() {
  const { targets, reel } = made, k = targets.length, n = targets[0].length;
  const mean = new Float32Array(n); for (const t of targets) for (let i = 0; i < n; i++) mean[i] += t[i] / k;
  const all = []; let ii = 0, it = 0, sum = 0;
  for (let f = 0; f < k; f++) {
    const a = wallLight(reel.angles[f]), t = targets[f];
    for (let i = 0; i < n; i++) { ii += a[i] * a[i]; it += a[i] * t[i]; sum += a[i]; }
    all.push(a); made.scores[f] = likeness(a, t);
    if (f % 4 === 3) await new Promise((r) => setTimeout(r));
  }
  const white = ii / it, special = [], psnr = []; let top = 0;
  for (const t of targets) for (let i = 0; i < n; i++) top = Math.max(top, t[i]);
  all.forEach((a, f) => {
    let e = 0;
    for (let i = 0; i < n; i++) { e += (a[i] / white - targets[f][i]) ** 2; a[i] = a[i] / white - mean[i]; }
    psnr.push(10 * Math.log10((top * top) / (e / n))); special.push(likeness(a, targets[f].map((v, i) => v - mean[i])));
  });
  const good = made.scores.filter(Number.isFinite), avg = (a) => a.reduce((s, v) => s + v, 0) / a.length, r4 = (v) => +v.toFixed(4);
  reel.white = white;
  made.special = avg(special.filter(Number.isFinite));
  reel.metrics = { psnr_db: r4(avg(psnr)), corr: r4(avg(good)), corr_min: r4(Math.min(...good)), corr_specific: Number.isFinite(made.special) ? r4(made.special) : null, efficiency: r4(sum / 4 / k), relief_levels: 256, frames_scored: good.length };
}
function useReel(reel, plates) {
  const state = { angles: [...reel.angles[0]], present: W.present };
  made.reel = reel; made.plates = plates;
  getEngine().load(reel, plates).catch((e) => say(e.message, true));  // resolves at once: raw levels need no decoding
  engine.set(state);
}

async function compute() {
  if (job) { job.stop = true; $('#go').textContent = 'Stopping'; return; }
  const pixels = +$('#pixels').value, iters = +$('#steps').value, win = windowOf(), film = [...F.frames], k = film.length, [mw, mh] = size();
  if (!film.some((g) => g.some((v) => v > 8))) { say('Every frame is empty. Draw something first.', true); return; }
  const me = (job = { stop: false }); $('#say').setAttribute('aria-live', 'off');  // no running commentary for screen readers
  let solver;
  const pause = () => new Promise((r) => setTimeout(r));
  try {
    getEngine();
    say('Preparing'); $('#go').textContent = 'Stop here'; $('#bar').hidden = false; $('#bar i').style.width = 0;
    await pause();
    const targets = film.map((g) => linear(g, mw, mh, 2 * win.w, 2 * win.h));
    solver = new Solver({ pixels, targets, win, iters });
    solver.white = solver.gainPerPower ** 2;  // brightness aimed at; replaced by the measured one at the end
    halt(); W.present = [true, true]; W.t = 0;
    made = { film, shape: F.shape, targets, scores: Array(k).fill(NaN), special: NaN };
    const update = () => useReel(solver.getReel({ title: 'Studio film', credit: 'Computed in a web browser', fps: +$('#fps').value }), solver.getPlates());
    update(); buildPlayer();
    const t0 = performance.now(), clock = [];
    let shown = performance.now(), cost = 0;
    while (solver.iteration < iters && !me.stop) {
      const a = performance.now();
      solver.step(); await solver.fence();
      clock.push(performance.now() - a);
      const i = solver.iteration, half = Math.ceil(solver.coarse * iters), recent = clock.slice(-6).sort((x, y) => x - y)[Math.min(2, clock.length - 1)];
      const left = i < half ? (half - i) * recent + (iters - half) * recent * 4.2 : (iters - i) * recent;
      $('#bar i').style.width = `${(100 * i) / iters}%`;
      if (performance.now() - shown > Math.max(300, 4 * cost) && i < iters) {
        const b = performance.now();
        update();
        W.t = (W.t + 1) % k;
        made.scores[W.t] = likeness(wallLight(made.reel.angles[W.t]), targets[W.t]);
        paintWall(); paintPlates(); showScores();
        shown = performance.now(); cost = shown - b;
        const known = made.scores.filter(Number.isFinite);
        say(`Step ${i} of ${iters}, match ${pct(known.reduce((s, v) => s + v, 0) / known.length)}, about ${Math.max(1, Math.round((left * (1 + cost / Math.max(300, 4 * cost))) / 1000))} s left`);
      }
      await pause();
    }
    if (solver.lost) throw new Error('The graphics chip was reset while the plates were being designed. Try fewer pixels.');
    update();
    const steps = solver.iteration, seconds = (performance.now() - t0) / 1000;
    solver.dispose(); solver = null;
    say('Scoring the finished plates');
    await scoreAll();
    made.reel.studio = { steps, lines: LINES, gamma: GAMMA };
    say(`${me.stop ? `Stopped after ${steps} steps` : `Done in ${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)} s`}. Plates of ${pixels} x ${pixels} pixels, ${(made.reel.metrics.efficiency * 100).toFixed(1)} % of the light is in the picture.`);
  } catch (e) { console.error(e); say(e.message, true); } finally {
    solver?.dispose();
    job = null; $('#say').setAttribute('aria-live', 'polite');
    $('#go').textContent = 'Compute plates'; $('#bar').hidden = true;
    if (made?.plates) { buildPlayer(); if (!matchMedia('(prefers-reduced-motion: reduce)').matches) run(); }
  }
}
$('#go').onclick = compute;

// ---------- wall and playback ----------
const wall = $('#wall'), wanted = $('#target');
function anglesAt(t) {
  const A = made.reel.angles, k = A.length, i = Math.floor(t) % k, f = t - Math.floor(t), b = A[(i + 1) % k];
  return A[i].map((a, q) => { let d = (b[q] - a) % (2 * Math.PI); if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; return a + f * d; });
}
function region() {
  const o = made.reel.optics, a = o.win_w / o.win_h;
  if (!$('#wide').checked) return { u0: -o.win_w / 2, u1: o.win_w / 2, v0: o.win_cy - o.win_h / 2, v1: o.win_cy + o.win_h / 2 };
  const v0 = -16, v1 = o.win_cy + o.win_h / 2 + 24, half = ((v1 - v0) * a) / 2;
  return { u0: -half, u1: half, v0, v1 };
}
function paintWall() {
  if (!made?.plates) return;
  const o = made.reel.optics, k = made.reel.angles.length, f = Math.round(W.t) % k, still = Math.abs(W.t - Math.round(W.t)) < 1e-6;
  const w = Math.min(960, Math.max(480, 2 * Math.round((wall.clientWidth * Math.min(2, devicePixelRatio)) / 2))), h = Math.round((w * o.win_h) / o.win_w);
  engine.set({ angles: anglesAt(W.t), present: W.present });
  if (engine.render({ ...region(), width: w, height: h, exposure: 1, gamma: GAMMA }) === false) return;
  if (wall.width !== w || wall.height !== h) { wall.width = w; wall.height = h; }
  wall.getContext('2d').drawImage(engine.canvas, 0, 0);
  const whole = W.present.every(Boolean);
  let note = made.reel.labels?.[f] && !made.film ? made.reel.labels[f] : `frame ${f + 1}`;
  if (!still) note = `between frames ${Math.floor(W.t) + 1} and ${(Math.floor(W.t) + 1) % k + 1}`;
  else if (made.targets) {
    if (whole) note += `, match ${pct(made.scores[f])}`;
    else { const key = `${f}|${W.present}`; made.alone ??= {}; made.alone[key] ??= likeness(wallLight(anglesAt(f)), made.targets[f]); note += `, match ${pct(made.alone[key])}`; }
  }
  $('#wallCap').textContent = note;
  if (made.film) {
    const tint = laserColor(o.wavelength_um);
    if (made.drawn !== f) { toCanvas(made.film[f], Math.round(LINES * made.shape), LINES, tint, wanted); made.drawn = f; }
    $('#targetCap').textContent = `frame ${f + 1}`;
  }
  $('#angle').value = W.t;
  $('#angleOut').textContent = `${((((anglesAt(W.t).at(-1) * 180) / Math.PI) % 360 + 360) % 360).toFixed(1)}°`;
  $$('#scores button').forEach((b, i) => b.classList.toggle('on', i === f));
  // row 0 of a plate is its lowest row
  $$('#plates canvas').forEach((c, q) => { c.style.transform = `rotate(${-anglesAt(W.t)[q]}rad) scaleY(-1)`; });
}
function soon() {
  if (W.due) return;
  W.due = true;
  requestAnimationFrame((now) => {
    W.due = false;
    if (W.playing && made?.plates && !job) {
      const k = made.reel.angles.length, step = 1000 / $('#fps').value, gone = now - W.last;
      if (W.flow) { if (gone >= 30) { W.t = (W.t + Math.min(gone, 200) / step) % k; W.last = now; paintWall(); } } else if (gone >= step - 4) { W.t = (Math.round(W.t) + 1) % k; W.last = now; paintWall(); }
      soon();
    } else paintWall();
  });
}
function run() { if (!made?.plates) return; W.playing = true; W.last = performance.now(); $('#play').textContent = 'Pause'; soon(); }
function halt() { W.playing = false; $('#play').textContent = 'Play'; }
function jump(t) { if (!made?.plates || job) return; halt(); const k = made.reel.angles.length; W.t = ((t % k) + k) % k; soon(); }
$('#play').onclick = () => { if (W.playing) { halt(); if (!W.flow) W.t = Math.round(W.t) % made.reel.angles.length; soon(); } else run(); };
$('#wPrev').onclick = () => jump(Math.ceil(W.t) - 1); $('#wNext').onclick = () => jump(Math.floor(W.t) + 1);
$('#angle').oninput = (e) => { let t = +e.target.value; if (!W.flow) t = Math.round(t); jump(t); };
$$('[data-turn]').forEach((b) => { b.onclick = () => { W.flow = b.dataset.turn === 'flow'; choose('turn', b.dataset.turn); if (!W.flow) W.t = made ? Math.round(W.t) % made.reel.angles.length : 0; soon(); }; });
$('#wide').onchange = () => soon();
const showFps = () => { $('#fpsOut').textContent = `${$('#fps').value} per s`; };
$('#fps').oninput = () => { showFps(); if (F.timer) { stopFilm(); $('#run').click(); } };

function paintPlates() { const p = made.reel.optics.pixels; $$('#plates canvas').forEach((c, i) => toCanvas(made.plates[i], p, p, undefined, c)); }
function buildPlayer() {
  const box = $('#plates'), n = made.plates.length, k = made.reel.angles.length;
  $('#player').inert = !!job; $('#none').hidden = true;
  root.style.setProperty('--shape', made.shape); $('#views').classList.toggle('single', !made.film);
  $('#angle').max = k - 0.01;
  $('#save').disabled = $('#gif').disabled = !!job;
  box.replaceChildren(...made.plates.map((_, i) => {
    const d = make('div'), t = make('span'), b = make('button', { textContent: W.present[i] ? 'Take out' : 'Put back' });
    t.append(make('b', { textContent: i ? `Plate ${i + 1}, turns` : 'Plate 1, fixed' }), b);
    b.setAttribute('aria-label', `Take out plate ${i + 1}`); b.setAttribute('aria-pressed', !W.present[i]);
    b.onclick = () => { W.present = W.present.map((v, q) => (q === i ? !v : v)); b.textContent = W.present[i] ? 'Take out' : 'Put back'; b.classList.toggle('on', !W.present[i]); b.setAttribute('aria-pressed', !W.present[i]); soon(); };
    d.append(surface(1, 1), t);
    return d;
  }));
  W.present = Array.from({ length: n }, (_, i) => W.present[i] ?? true);
  paintPlates();
  $('#scores').replaceChildren(...(made.targets ?? []).map((_, i) => {
    const b = make('button'), bar = make('i');
    bar.append(make('i')); b.append(bar, make('span')); b.onclick = () => jump(i);
    return b;
  }));
  made.drawn = -1;
  showScores(); soon();
}
function showScores() {
  if (!made.targets) { $('#score').textContent = 'No film pictures in this file, so nothing to compare with.'; return; }
  $$('#scores button').forEach((b, i) => {
    const v = made.scores[i], ok = Number.isFinite(v);
    b.firstChild.firstChild.style.height = `${ok ? clamp(v, 0, 1) * 100 : 0}%`;
    b.lastChild.textContent = ok ? (v * 100).toFixed(0) : '-';
    b.setAttribute('aria-label', `Frame ${i + 1}, match ${pct(v)}`);
  });
  const good = made.scores.filter(Number.isFinite), m = made.reel.metrics;
  if (job || !good.length) { $('#score').textContent = ''; return; }
  $('#score').textContent = `${pct(m.corr)} mean, ${pct(m.corr_min)} worst. What differs between frames: ${pct(made.special)}`;
}

// ---------- files ----------
const TEXT = new TextEncoder(), CRC = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1; return n >>> 0; });
function crc32(b) { let c = ~0; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return ~c >>> 0; }
async function through(bytes, stream, limit = Infinity) {
  const reader = new Blob([bytes]).stream().pipeThrough(stream).getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return join(parts);
    if ((n += value.length) > limit) { reader.cancel(); throw new Error('This zip file is damaged.'); }
    parts.push(value);
  }
}
function join(parts) { const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0)); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out; }

// zlib stream: compressed by the browser, or stored as is where it has no compressor
async function zlib(raw) {
  if ('CompressionStream' in window) return through(raw, new CompressionStream('deflate'));
  const parts = [Uint8Array.of(0x78, 1)];
  let a = 1, b = 0;
  for (const v of raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
  for (let i = 0; i < raw.length; i += 65535) { const n = Math.min(65535, raw.length - i); parts.push(Uint8Array.of(i + n >= raw.length ? 1 : 0, n & 255, n >> 8, ~n & 255, (~n >> 8) & 255), raw.subarray(i, i + n)); }
  return join([...parts, Uint8Array.of(b >> 8, b & 255, a >> 8, a & 255)]);
}
export async function greyPng(v, w, h) {
  const raw = new Uint8Array((w + 1) * h), head = new Uint8Array(13), hv = new DataView(head.buffer);
  for (let y = 0; y < h; y++) raw.set(v.subarray(y * w, (y + 1) * w), y * (w + 1) + 1);
  hv.setUint32(0, w); hv.setUint32(4, h); head[8] = 8;
  const chunk = (name, data) => { const body = join([TEXT.encode(name), data]), out = new Uint8Array(body.length + 8), d = new DataView(out.buffer); d.setUint32(0, data.length); out.set(body, 4); d.setUint32(body.length + 4, crc32(body)); return out; };
  return join([Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', head), chunk('IDAT', await zlib(raw)), chunk('IEND', new Uint8Array(0))]);
}
export function writeZip(files) { // [[name, bytes]], stored without compression
  const parts = [], central = [], t = new Date(), time = (t.getHours() << 11) | (t.getMinutes() << 5) | (t.getSeconds() >> 1), date = ((t.getFullYear() - 1980) << 9) | ((t.getMonth() + 1) << 5) | t.getDate();
  let at = 0;
  const record = (sig, fields) => { const b = new Uint8Array(fields.reduce((s, [n]) => s + n, 4)), d = new DataView(b.buffer); d.setUint32(0, sig, true); let o = 4; for (const [n, v] of fields) { if (n === 2) d.setUint16(o, v, true); else d.setUint32(o, v, true); o += n; } return b; };
  for (const [name, data] of files) {
    const id = TEXT.encode(name), same = [[2, 20], [2, 0x800], [2, 0], [2, time], [2, date], [4, crc32(data)], [4, data.length], [4, data.length], [2, id.length], [2, 0]];
    parts.push(record(0x04034b50, same), id, data);
    central.push(record(0x02014b50, [[2, 20], ...same, [2, 0], [2, 0], [2, 0], [4, 0], [4, at]]), id);
    at += 30 + id.length + data.length;
  }
  const dir = join(central);
  return join([...parts, dir, record(0x06054b50, [[2, 0], [2, 0], [2, files.length], [2, files.length], [4, dir.length], [4, at], [2, 0]])]);
}
export async function readZip(b) {
  const d = new DataView(b.buffer, b.byteOffset, b.byteLength), out = new Map();
  let e = b.length - 22, total = 0;
  while (e >= 0 && d.getUint32(e, true) !== 0x06054b50) e--;
  if (e < 0) throw new Error('This is not a readable zip file.');
  let p = d.getUint32(e + 16, true);
  for (let n = d.getUint16(e + 10, true); n > 0; n--) {
    if (d.getUint32(p, true) !== 0x02014b50) throw new Error('This zip file is damaged.');
    const how = d.getUint16(p + 10, true), crc = d.getUint32(p + 16, true), len = d.getUint32(p + 20, true), full = d.getUint32(p + 24, true), id = d.getUint16(p + 28, true), at = d.getUint32(p + 42, true);
    const name = new TextDecoder().decode(b.subarray(p + 46, p + 46 + id)), from = at + 30 + d.getUint16(at + 26, true) + d.getUint16(at + 28, true);
    p += 46 + id + d.getUint16(p + 30, true) + d.getUint16(p + 32, true);
    if (name.endsWith('/') || !/\.(png|json)$/i.test(name) || /(^|\/)(__MACOSX\/|\._)/.test(name)) continue;
    if ((total += full) > 2 ** 27) throw new Error('This zip file is too large.');
    if (how !== 0 && !(how === 8 && 'DecompressionStream' in window)) throw new Error('This zip file uses a compression this browser cannot read.');
    const raw = b.subarray(from, from + len), data = how ? await through(raw, new DecompressionStream('deflate-raw'), full) : raw;
    if (data.length !== full || crc32(data) !== crc) throw new Error(`${name} is damaged.`);
    out.set(name, data);
  }
  return out;
}

function download(bytes, type, name) {
  const a = make('a', { href: URL.createObjectURL(new Blob([bytes], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
// Same fingerprint as the published films: plates and angles as written, rounded half to even.
const sixth = (a) => { const v = a * 1e6, r = Math.round(v); return (Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r) / 1e6; };
async function fingerprint(plates, angles) {
  if (!crypto.subtle) return undefined;
  const h = await crypto.subtle.digest('SHA-256', join([...plates, new Uint8Array(Float64Array.from(angles.flat(), sixth).buffer)]));
  return [...new Uint8Array(h)].map((v) => v.toString(16).padStart(2, '0')).join('').slice(0, 16);
}
async function saveZip() {
  const { reel, plates, film, shape } = made, p = reel.optics.pixels, angles = reel.angles.map((a) => a.map((v) => +v.toFixed(7)));
  const files = [['reel.json', TEXT.encode(JSON.stringify({ version: await fingerprint(plates, angles), ...reel, angles, fps: +$('#fps').value }))]];
  for (const [i, v] of plates.entries()) files.push([`plate${i}.png`, await greyPng(v, p, p)]);
  for (const [i, g] of (film ?? []).entries()) files.push([`pictures/frame${String(i + 1).padStart(2, '0')}.png`, await greyPng(g, Math.round(LINES * shape), LINES)]);
  return writeZip(files);
}
$('#save').onclick = async () => { try { download(await saveZip(), 'application/zip', 'two-plate-film.zip'); say('Saved two-plate-film.zip'); } catch (e) { say(e.message, true); } };

async function levels(png) {
  const size = new DataView(png.buffer, png.byteOffset, png.byteLength);
  if (png.length < 24 || size.getUint32(16) > 2048 || size.getUint32(20) > 2048) throw new Error('A plate picture is damaged or too large.');
  const im = await createImageBitmap(new Blob([png], { type: 'image/png' }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = surface(im.width, im.height);
  ctx2(c).drawImage(im, 0, 0); im.close();
  return { w: c.width, h: c.height, v: redOf(c) };
}
function checkReel(r) {
  const o = r?.optics, num = (...v) => v.every((x) => typeof x === 'number' && Number.isFinite(x) && x > 0), n = o?.gaps?.length + 1;
  if (!o || !num(o.wavelength_um, o.pitch_um, o.pixels, o.waves, o.win_w, o.win_h, o.win_cy, r.white) || o.pixels > 2048 || Math.log2(o.pixels) % 1 || !(n >= 2 && n <= 4)
    || !o.gaps.every((g) => g.length <= 3 && g.every(([d, m]) => num(d) && ['air', 'silica'].includes(m)))
    || !(r.angles?.length >= 1 && r.angles.length <= 5000) || !r.angles.every((a) => a.length === n && a.every(Number.isFinite))) throw new Error('reel.json does not describe plates this page can show.');
  return n;
}
async function openZip(file) {
  if (job) throw new Error('Plates are being computed. Stop that first.');
  say(`Reading ${file.name}`);
  const files = await readZip(new Uint8Array(await file.arrayBuffer())), key = [...files.keys()].filter((k) => /(^|\/)reel\.json$/.test(k)).sort((a, b) => a.length - b.length)[0];
  if (key == null) throw new Error('There is no reel.json in this zip file.');
  const dir = key.slice(0, -9), reel = JSON.parse(new TextDecoder().decode(files.get(key))), n = checkReel(reel), o = reel.optics, plates = [];
  for (let i = 0; i < n; i++) {
    const data = files.get(`${dir}plate${i}.png`), im = data && await levels(data);
    if (!im || im.w !== o.pixels || im.h !== o.pixels) throw new Error(`plate${i}.png is missing or has the wrong size.`);
    plates.push(im.v);
  }
  const names = [...files.keys()].filter((k) => k.startsWith(`${dir}pictures/`)).sort(), shape = o.win_w / o.win_h;
  let film = null;
  if (names.length === reel.angles.length && names.length <= MAX && [1, 1.5, 2].includes(shape) && !o.colors_um?.length) {
    film = [];
    for (const k of names) { const im = await levels(files.get(k)); if (im.w !== LINES * shape || im.h !== LINES) { film = null; break; } film.push(im.v); }
  }
  getEngine(); halt(); stopFilm(); closeImport();
  W.present = plates.map(() => true); W.t = 0;
  made = { film, shape, targets: film?.map((g) => linear(g, LINES * shape, LINES, 2 * o.win_w, 2 * o.win_h)), scores: (film ?? []).map(() => NaN), special: NaN };
  if (film) {
    liftPen(); remember();
    Object.assign(F, { shape, frames: [...film], cur: 0 });
    if ([...$('#pixels').options].some((q) => +q.value === o.pixels)) $('#pixels').value = o.pixels;
    if ([...$('#lines').options].some((q) => +q.value === o.win_h)) $('#lines').value = o.win_h;
  }
  $('#fps').value = clamp(reel.fps || 8, 1, 24); showFps();
  useReel(reel, plates);
  if (film) { await scoreAll(); filmChanged(); }
  buildPlayer(); run();
  say(`Opened ${file.name}: ${n} plates of ${o.pixels} x ${o.pixels} pixels, ${reel.angles.length} pictures.`);
}

// ---------- animated GIF writer ----------
export function writeGif(frames, w, h, palette, delay) { // frames: palette indices; delay in hundredths of a second
  const out = [], word = (v) => out.push(v & 255, v >> 8);
  out.push(...TEXT.encode('GIF89a')); word(w); word(h); out.push(0xf7, 0, 0, ...palette);
  out.push(0x21, 0xff, 11, ...TEXT.encode('NETSCAPE2.0'), 3, 1, 0, 0, 0);
  const heads = [Uint8Array.from(out)];
  for (const px of frames) {
    const data = [0x21, 0xf9, 4, 0, delay & 255, delay >> 8, 0, 0, 0x2c, 0, 0, 0, 0, w & 255, w >> 8, h & 255, h >> 8, 0, 8];
    let block = [], bits = 0, have = 0, width = 9, next = 258, dict = new Map(), cur = px[0];
    const put = (code) => { bits |= code << have; have += width; while (have >= 8) { block.push(bits & 255); bits >>>= 8; have -= 8; if (block.length === 255) { data.push(255, ...block); block = []; } } };
    put(256);
    for (let i = 1; i < px.length; i++) {
      const key = (cur << 8) | px[i], hit = dict.get(key);
      if (hit !== undefined) { cur = hit; continue; }
      put(cur);
      if (next < 4096) { dict.set(key, next); if (next++ === 1 << width) width++; } else { put(256); dict = new Map(); next = 258; width = 9; }
      cur = px[i];
    }
    put(cur); put(257);
    if (have) block.push(bits & 255);
    if (block.length) data.push(block.length, ...block);
    data.push(0);
    heads.push(Uint8Array.from(data));
  }
  return join([...heads, Uint8Array.of(0x3b)]);
}
async function wallGif() {
  const { reel } = made, o = reel.optics, k = reel.angles.length, w = 480, h = Math.round((w * o.win_h) / o.win_w), colour = o.colors_um?.length === 3;
  const fps = +$('#fps').value, sub = W.flow ? clamp(Math.round(20 / fps), 1, 6) : 1, count = Math.min(k, 60) * sub, pal = [], frames = [];
  const tint = laserColor(o.wavelength_um);
  for (let i = 0; i < 256; i++) {
    if (colour) pal.push(Math.floor(i / 42) * 51 % 256, (Math.floor(i / 6) % 7) * 42.5 | 0, (i % 6) * 51);
    else { const v = Math.min(1, i / 223), over = Math.max(0, i - 223) / 32 * 0.6; pal.push(...tint.map((c) => Math.round(255 * (c + (1 - c) * over) * v))); }
  }
  for (let q = 0; q < count; q++) {
    engine.set({ angles: anglesAt(q / sub), present: W.present });
    engine.render({ ...region(), width: w, height: h, exposure: 1, gamma: GAMMA });
    const a = engine.readIntensity(), px = new Uint8Array(w * h);
    for (let i = 0; i < px.length; i++) {
      if (colour) { const [r, g, b] = [0, 1, 2].map((c) => Math.min(1, a[3 * i + c] / reel.white) ** (1 / GAMMA)); px[i] = Math.round(r * 5) * 42 + Math.round(g * 6) * 6 + Math.round(b * 5); } else {
        const v = a[i] / reel.white;
        px[i] = v <= 1 ? Math.round(223 * v ** (1 / GAMMA)) : 223 + Math.round(32 * (1 - Math.exp(-(v - 1) * 0.25)));
      }
    }
    frames.push(px);
    say(`GIF ${q + 1} of ${count}`);
    await new Promise((r) => setTimeout(r));
  }
  return writeGif(frames, w, h, pal, Math.max(2, Math.round(100 / (fps * sub))));
}
$('#gif').onclick = async () => {
  const was = W.playing;
  halt(); $('#gif').disabled = true;
  try { const g = await wallGif(); download(g, 'image/gif', 'two-plate-film.gif'); say(`Saved two-plate-film.gif, ${(g.length / 1e6).toFixed(1)} MB${made.reel.angles.length > 60 ? ', first 60 pictures' : ''}`); } catch (e) { say(e.message, true); } finally { $('#gif').disabled = false; if (was) run(); else soon(); }
};

// ---------- panel width, tips, keys ----------
function filmWidth(v) { const p = clamp(v, 25, 70); root.style.setProperty('--film', `${p}%`); $('#split').setAttribute('aria-valuenow', Math.round(p)); store.set('studio.film', p.toFixed(1)); soon(); }
const hidden = (on) => { root.classList.toggle('solo', on); $('#show').hidden = !on; store.set('studio.hidden', on ? '1' : ''); soon(); };
$('#split').onpointerdown = (e) => { $('#split').setPointerCapture(e.pointerId); $('#split').onpointermove = (m) => filmWidth((100 * m.clientX) / innerWidth); };
$('#split').onpointerup = $('#split').onpointercancel = () => { $('#split').onpointermove = null; };
$('#split').onkeydown = (e) => { const d = { ArrowLeft: -2, ArrowRight: 2 }[e.key]; if (d) { e.preventDefault(); filmWidth(+$('#split').getAttribute('aria-valuenow') + d); } };
$('#hide').onclick = () => { hidden(true); $('#show').focus(); }; $('#show').onclick = () => { hidden(false); $('#hide').focus(); };

const tip = $('#tip');
let tipFor = null, pinned = false;
function closeTip() { tipFor?.setAttribute('aria-expanded', 'false'); tipFor?.removeAttribute('aria-describedby'); tipFor = null; pinned = false; tip.hidden = true; }
function openTip(b) {
  if (tipFor !== b) closeTip();
  tipFor = b; tip.textContent = b.dataset.tip; tip.hidden = false;
  b.setAttribute('aria-expanded', 'true'); b.setAttribute('aria-describedby', 'tip');
  const r = b.getBoundingClientRect(), t = tip.getBoundingClientRect(), room = document.documentElement.clientWidth;
  tip.style.left = `${clamp(r.left - 16, 12, Math.max(12, room - t.width - 12))}px`;
  tip.style.top = `${r.bottom + 8 + t.height > innerHeight ? Math.max(6, r.top - t.height - 8) : r.bottom + 8}px`;
}
$$('.i').forEach((b) => {
  b.setAttribute('aria-expanded', 'false');
  b.onpointerenter = (e) => { if (e.pointerType === 'mouse' && !pinned) openTip(b); };
  b.onpointerleave = (e) => { if (e.pointerType === 'mouse' && !pinned) closeTip(); };
  b.onclick = () => { if (pinned && tipFor === b) closeTip(); else { openTip(b); pinned = true; } };
  b.onblur = closeTip;
  b.onfocus = () => { if (b.matches(':focus-visible')) openTip(b); };
});
addEventListener('pointerdown', (e) => { if (!e.target.closest?.('.i, #tip')) closeTip(); });
addEventListener('scroll', () => { if (!pinned) closeTip(); }, { passive: true });
addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { closeTip(); return; }
  if (e.target.closest?.('input:not([type=checkbox]):not([type=range]), select, textarea')) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); $(e.shiftKey ? '#redo' : '#undo').click(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const act = { b: () => setTool('brush'), e: () => setTool('erase'), ',': () => $('#prev').click(), '.': () => $('#next').click() }[e.key];
  if (act) { e.preventDefault(); act(); }
});
addEventListener('resize', () => soon());

// ---------- start ----------
const studio = (window.glassStudio = { F, W, ownGif: false, openFiles, compute, saveZip, wallGif, readGif, readZip, get made() { return made; }, get engine() { return engine; }, get imp() { return imp; }, get job() { return job; } });
choose('tool', 'brush'); choose('ink', 255); choose('turn', 'step'); showFps();
filmWidth(+store.get('studio.film') || 46);
hidden(store.get('studio.hidden') === '1');
$('#player').inert = true; $('#save').disabled = $('#gif').disabled = true;
starter('ball');
