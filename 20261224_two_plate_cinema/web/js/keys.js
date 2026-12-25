// Two keys: splits a short message over two phase plates.
//
// Key A is drawn from the browser's cryptographic random source and never touched again. Key B is a one-time pad on
// phase levels: every pixel x of B is set to (hologram level - level of one pixel of A) mod 256, and no pixel of A is
// used twice. The hologram level and the choice of pixels never look at A. A is uniform, so B is uniform too, whatever
// the message: each plate alone is independent of it. The solver of the main page reuses every pixel of the first plate
// at every angle, which gives sharper pictures but leaves traces in each plate (measured in outputs/keys/).
//
// Light at position f of the turn: the pixels of B assigned to f undo the random phase of A in front of them and add
// the hologram of picture f; all other pixels send their light into an even speckle background.

import { Engine } from './engine.js';

export const SPEC = { pixels: 1024, pitch: 4, gap: 30, wavelength: 0.532, win: { w: 96, h: 48, cy: 40 }, over: 2 };
export const MAX_FRAMES = 8;

// ---------- hologram design, no graphics chip needed ----------

function fftPlan(n) {
  const rev = new Uint32Array(n), cos = new Float64Array(n / 2), sin = new Float64Array(n / 2), bits = Math.log2(n);
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[i] = r; }
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = Math.sin((2 * Math.PI * i) / n); }
  const tr = new Float64Array(n), ti = new Float64Array(n);
  const line = (re, im, off, step, sign) => {
    for (let i = 0; i < n; i++) { const j = off + rev[i] * step; tr[i] = re[j]; ti[i] = im[j]; }
    for (let s = 2; s <= n; s *= 2) {
      const half = s / 2, q = n / s;
      for (let b = 0; b < n; b += s) for (let k = 0; k < half; k++) {
        const c = cos[k * q], d = sign * sin[k * q], i = b + k, j = i + half;
        const x = tr[j] * c - ti[j] * d, y = tr[j] * d + ti[j] * c;
        tr[j] = tr[i] - x; ti[j] = ti[i] - y; tr[i] += x; ti[i] += y;
      }
    }
    for (let i = 0; i < n; i++) { re[off + i * step] = tr[i]; im[off + i * step] = ti[i]; }
  };
  return (re, im, sign) => {
    for (let y = 0; y < n; y++) line(re, im, y * n, 1, sign);
    for (let x = 0; x < n; x++) line(re, im, x, n, sign);
  };
}

// Phase hologram of one picture on a coarse grid of half x half points, by alternating projection from a smooth start.
// The far field is sampled twice per unit so that the light between grid points is controlled too.
function hologram(target, fft, half, { win, over }, iters) {
  const n = 2 * half, re = new Float64Array(n * n), im = new Float64Array(n * n), W = win.w * over, H = win.h * over;
  const amp = target.map((v) => Math.sqrt(Math.max(0, v)));
  // sample (i, j) of the picture sits at wall position u, v (units of wavelength / plate width), row 0 on top
  const bins = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const u = (i + 0.5) / over - win.w / 2, v = win.cy + win.h / 2 - (j + 0.5) / over;
    // the half-sample offset is added by a tilt on the plate, so that samples fall on the grid
    bins.push([((Math.round(v * 2 - 0.5) + n) % n) * n + ((Math.round(u * 2 - 0.5) + n) % n),
      Math.PI * 0.7 * ((u * u) / win.w + ((v - win.cy) ** 2) / win.h)]);
  }
  const r2 = (half / 2) ** 2, c = (i) => i + 0.5 - half / 2;
  const ph = new Float64Array(half * half);
  let gain = 0;
  for (let it = 0; it < iters; it++) {
    if (it === 0) {
      bins.forEach(([b, q], i) => { re[b] = amp[i] * Math.cos(q); im[b] = amp[i] * Math.sin(q); });
    } else {
      let num = 0, den = 0;
      const got = bins.map(([b]) => Math.hypot(re[b], im[b]));
      got.forEach((g, i) => { num += g * amp[i]; den += amp[i] * amp[i]; });
      gain = num / den;
      // light outside the picture window is suppressed as well: it would only add to the background
      const nr = bins.map(([b], i) => [b, (re[b] / (got[i] + 1e-9)) * amp[i] * gain, (im[b] / (got[i] + 1e-9)) * amp[i] * gain]);
      re.fill(0); im.fill(0);
      for (const [b, x, y] of nr) { re[b] = x; im[b] = y; }
    }
    fft(re, im, 1);
    // plate sample p sits at grid index p; its centre offset only tilts the wall phase, which does not show
    const keepR = new Float64Array(half * half), keepI = new Float64Array(half * half);
    for (let y = 0; y < half; y++) for (let x = 0; x < half; x++) {
      const k = wrap(y - half / 2, n) * n + wrap(x - half / 2, n);
      keepR[y * half + x] = re[k]; keepI[y * half + x] = im[k];
    }
    re.fill(0); im.fill(0);
    for (let y = 0; y < half; y++) for (let x = 0; x < half; x++) {
      const i = y * half + x;
      ph[i] = Math.atan2(keepI[i], keepR[i]);
      if (c(x) ** 2 + c(y) ** 2 > r2) continue;
      const k = wrap(y - half / 2, n) * n + wrap(x - half / 2, n);
      re[k] = Math.cos(ph[i]); im[k] = Math.sin(ph[i]);
    }
    if (it < iters - 1) fft(re, im, -1);
  }
  return ph;
}
const wrap = (i, n) => (i < 0 ? i + n : i);

// Which pixel of B serves which position, and which pixel of A it cancels. Depends on the number of positions only.
// Returns use (position per pixel of B, 255 = none) and pair (pixel of A). No pixel of A appears twice.
export function assign(P, angles, rnd = Math.random) {
  const k = angles.length, r2 = (P / 2) ** 2, inside = [];
  for (let i = 0; i < P * P; i++) {
    const x = (i % P) + 0.5 - P / 2, y = Math.floor(i / P) + 0.5 - P / 2;
    if (x * x + y * y <= r2) inside.push(i);
  }
  for (let i = inside.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [inside[i], inside[j]] = [inside[j], inside[i]]; }
  const use = new Uint8Array(P * P).fill(255), pair = new Int32Array(P * P).fill(-1), taken = new Uint8Array(P * P);
  const cs = angles.map((a) => [Math.cos(a), Math.sin(a)]);
  // Overlap of the two pixels sets how much light position f gains; weak positions are owed more pixels.
  const gain = new Float64Array(k).fill(1);
  for (const x of inside) {
    const qx = (x % P) + 0.5 - P / 2, qy = Math.floor(x / P) + 0.5 - P / 2;
    let best = -1, score = -Infinity, at = -1, won = 0;
    for (let f = 0; f < k; f++) {
      const [c, s] = cs[f], lx = c * qx - s * qy + P / 2, ly = s * qx + c * qy + P / 2, ix = Math.floor(lx), iy = Math.floor(ly);
      if (ix < 0 || iy < 0 || ix >= P || iy >= P) continue;
      const a = iy * P + ix, ex = ix + 0.5 - P / 2, ey = iy + 0.5 - P / 2;
      if (taken[a] || ex * ex + ey * ey > r2) continue;
      const overlap = (1 - Math.abs(lx - ix - 0.5)) * (1 - Math.abs(ly - iy - 0.5));
      const sc = overlap / gain[f] ** 2;
      if (sc > score) { score = sc; best = f; at = a; won = overlap; }
    }
    if (best < 0) continue;
    use[x] = best; pair[x] = at; taken[at] = 1; gain[best] += won;
  }
  return { use, pair };
}

// Levels of the message side: the hologram of picture f, seen at the pixels of B that serve f.
export async function messageLevels(targets, angles, use, spec = SPEC, { iters = 24, onProgress = null } = {}) {
  const P = spec.pixels, half = 256, coarse = P / half, fft = fftPlan(2 * half), out = new Float64Array(P * P);
  for (let f = 0; f < targets.length; f++) {
    const ph = hologram(targets[f], fft, half, spec, iters), c = Math.cos(angles[f]), s = Math.sin(angles[f]);
    const tilt = (2 * Math.PI * 0.25 * 2) / P; // half a sample of the twice finer wall grid, in both directions
    for (let i = 0; i < P * P; i++) {
      if (use[i] !== f) continue;
      const qx = (i % P) + 0.5 - P / 2, qy = Math.floor(i / P) + 0.5 - P / 2;
      const lx = c * qx - s * qy, ly = s * qx + c * qy, gx = lx / coarse + half / 2 - 0.5, gy = ly / coarse + half / 2 - 0.5;
      const ix = Math.min(half - 2, Math.max(0, Math.floor(gx))), iy = Math.min(half - 2, Math.max(0, Math.floor(gy)));
      const tx = gx - ix, ty = gy - iy;
      let a = 0, b = 0;
      for (const [dx, dy, w] of [[0, 0, (1 - tx) * (1 - ty)], [1, 0, tx * (1 - ty)], [0, 1, (1 - tx) * ty], [1, 1, tx * ty]]) {
        const v = ph[(iy + dy) * half + ix + dx];
        a += w * Math.cos(v); b += w * Math.sin(v);
      }
      out[i] = ((Math.atan2(b, a) + tilt * (lx + ly)) / (2 * Math.PI)) * 256;
    }
    onProgress?.((f + 1) / targets.length);
  }
  return Uint8Array.from(out, (v) => Math.round(v) & 255);
}

export function randomLevels(n) {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i += 65536) crypto.getRandomValues(out.subarray(i, Math.min(n, i + 65536)));
  return out;
}

// The pad. m: message levels. Pixels of B without a partner are plain random.
export function pad(m, use, pair, a = randomLevels(m.length)) {
  const b = randomLevels(m.length);
  for (let i = 0; i < b.length; i++) if (use[i] !== 255) b[i] = (m[i] - a[pair[i]]) & 255;
  return [a, b];
}

export const anglesFor = (k) => Array.from({ length: k }, (_, i) => (2 * Math.PI * i) / k);

export async function makeKeys(targets, spec = SPEC, onProgress = null) {
  const angles = anglesFor(targets.length), { use, pair } = assign(spec.pixels, angles);
  const m = await messageLevels(targets, angles, use, spec, { onProgress });
  return pad(m, use, pair);
}

// ---------- key files ----------

const CRC = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
export function crc32(...parts) {
  let c = 0xffffffff;
  for (const b of parts) for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10], KEYWORD = 'Two keys', MARGIN = 32, STRIP = 132, MAX_BYTES = 16e6;
const latin = (s) => Uint8Array.from(s, (c) => c.charCodeAt(0));
const hex = (v) => v.toString(16).toUpperCase().padStart(8, '0');

function chunk(type, data) {
  const out = new Uint8Array(12 + data.length), v = new DataView(out.buffer), t = latin(type);
  v.setUint32(0, data.length);
  out.set(t, 4);
  out.set(data, 8);
  v.setUint32(8 + data.length, crc32(t, data));
  return out;
}

async function through(stream, data, limit = Infinity) {
  const reader = new Blob([data]).stream().pipeThrough(stream).getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    n += value.length;
    if (n > limit) { reader.cancel(); throw new Error('too long'); }
    parts.push(value);
  }
  const out = new Uint8Array(n);
  n = 0;
  for (const p of parts) { out.set(p, n); n += p.length; }
  return out;
}

// grey: w x h bytes. text: [[keyword, value], ...]. 8-bit greyscale, no filter.
export async function writePNG(w, h, grey, text) {
  const raw = new Uint8Array((w + 1) * h), head = new Uint8Array(13), v = new DataView(head.buffer);
  for (let y = 0; y < h; y++) raw.set(grey.subarray(y * w, (y + 1) * w), y * (w + 1) + 1);
  v.setUint32(0, w); v.setUint32(4, h);
  head[8] = 8; // bit depth; colour type, compression, filter and interlace are all 0
  return new Blob([new Uint8Array(SIGNATURE), chunk('IHDR', head), ...text.map(([k, s]) => chunk('tEXt', latin(`${k}\0${s}`))),
    chunk('IDAT', await through(new CompressionStream('deflate'), raw)), chunk('IEND', new Uint8Array(0))], { type: 'image/png' });
}

export class KeyError extends Error {
  constructor(title, detail = '') { super(title); this.detail = detail; }
}
const RESEND = 'Ask for the original file again, sent as a file or document, by email or in a zip archive, not as a photo.';
const damaged = (why) => new KeyError('This file is damaged', `${why} ${RESEND}`);

// Reads greyscale PNG files of 8 bits. Returns { w, h, text: Map, grey } and explains everything else.
export async function readPNG(bytes) {
  const is = (at, s) => latin(s).every((c, i) => bytes[at + i] === c);
  if (!SIGNATURE.every((c, i) => bytes[i] === c)) {
    const kind = bytes[0] === 0xff && bytes[1] === 0xd8 ? 'JPEG' : is(0, 'RIFF') && is(8, 'WEBP') ? 'WebP' : is(0, 'GIF8') ? 'GIF'
      : is(4, 'ftypavif') ? 'AVIF' : is(4, 'ftyphei') || is(4, 'ftypmif1') ? 'HEIC' : null;
    if (kind) throw new KeyError(`This is a ${kind} image, not the original key`, `Keys are PNG files. A chat or photo app has probably converted it, and that wipes out the fine pattern for good. ${RESEND}`);
    throw new KeyError('This is not a key file', 'Keys are PNG images made on this page.');
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.length), text = new Map(), idat = [];
  let at = 8, head = null, end = false;
  while (at + 12 <= bytes.length && !end) {
    const len = v.getUint32(at), type = String.fromCharCode(...bytes.subarray(at + 4, at + 8));
    if (at + 12 + len > bytes.length) throw damaged('The end is missing.');
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (crc32(bytes.subarray(at + 4, at + 8 + len)) !== v.getUint32(at + 8 + len)) throw damaged('A checksum inside the file does not match.');
    if (type === 'IHDR') head = { w: v.getUint32(at + 8), h: v.getUint32(at + 12), depth: data[8], color: data[9], interlace: data[12] };
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'tEXt') { const s = Array.from(data.subarray(0, 4096), (c) => String.fromCharCode(c)).join(''), z = s.indexOf('\0'); text.set(s.slice(0, z), s.slice(z + 1)); }
    else if (type === 'IEND') end = true;
    at += 12 + len;
  }
  if (!head || !idat.length || !end) throw damaged('Parts are missing.');
  const { w, h } = head;
  if (!text.has(KEYWORD) || head.depth !== 8 || head.color !== 0 || head.interlace) return { w, h, text, grey: null };
  if (w * h > 3e7) throw new KeyError('This image is too large to be a key');
  let raw;
  try { raw = await through(new DecompressionStream('deflate'), await new Blob(idat).arrayBuffer(), (w + 1) * h); } catch { throw damaged('The picture data cannot be unpacked.'); }
  if (raw.length !== (w + 1) * h) throw damaged('Picture data is missing.');
  const grey = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (w + 1)], src = y * (w + 1) + 1, o = y * w;
    if (f > 4) throw damaged('The picture data is not valid.');
    for (let x = 0; x < w; x++) {
      const a = x ? grey[o + x - 1] : 0, b = y ? grey[o + x - w] : 0, c = x && y ? grey[o + x - w - 1] : 0;
      const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
      grey[o + x] = raw[src + x] + [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][f];
    }
  }
  return { w, h, text, grey };
}

const showId = (id) => `${id.slice(0, 4)}-${id.slice(4)}`;
const inDisc = (i, P) => ((i % P) + 0.5 - P / 2) ** 2 + (Math.floor(i / P) + 0.5 - P / 2) ** 2 <= (P / 2) ** 2;

export async function packKey(letter, id, positions, plate, spec = SPEC) {
  const P = spec.pixels, w = P + 2 * MARGIN, h = P + 2 * MARGIN + STRIP, { win } = spec;
  const level = Uint8Array.from(plate, (v, i) => (inDisc(i, P) ? v : 0));
  const c = Object.assign(document.createElement('canvas'), { width: w, height: h }), g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#fff';
  g.fillRect(w / 2 - 2, 4, 4, MARGIN - 10); // mark at the top of the plate
  const y = P + 2 * MARGIN;
  g.font = '700 84px Helvetica, Arial, sans-serif';
  g.fillText(`KEY ${letter}`, MARGIN, y + 74);
  g.font = '400 25px Helvetica, Arial, sans-serif';
  [`Pair ${showId(id)}. ${letter === 'A' ? 'This plate stands still.' : 'This plate turns.'} ${positions} ${positions > 1 ? 'pictures' : 'picture'}.`,
    `${P} x ${P} pixels of ${spec.pitch} \u00b5m, plates ${spec.gap} \u00b5m apart, ${Math.round(spec.wavelength * 1000)} nm light.`,
    'Glass Cinema, Two keys. Send as a file, not as a photo.'].forEach((s, i) => g.fillText(s, 330, y + 18 + i * 34));
  const d = g.getImageData(0, 0, w, h).data, grey = new Uint8Array(w * h);
  for (let i = 0; i < grey.length; i++) grey[i] = d[4 * i];
  for (let r = 0; r < P; r++) grey.set(level.subarray(r * P, (r + 1) * P), (r + MARGIN) * w + MARGIN);
  return writePNG(w, h, grey, [[KEYWORD, `version=1; key=${letter}; pair=${id}; positions=${positions}; pixels=${P}; pitch_um=${spec.pitch}; gap_um=${spec.gap}; `
    + `wavelength_um=${spec.wavelength}; window=${win.w},${win.h},${win.cy}; origin=${MARGIN},${MARGIN}; size=${w},${h}; levels_per_wave=256; crc=${hex(crc32(level))}`]]);
}

export async function unpackKey(bytes) {
  if (bytes.length > MAX_BYTES) throw new KeyError('This file is too large to be a key');
  const { w, h, text, grey } = await readPNG(bytes);
  if (!text.has(KEYWORD)) {
    const P = SPEC.pixels, W = P + 2 * MARGIN, H = W + STRIP;
    if (w === W && h === H) throw new KeyError('This key was saved again by another program', `Its size is right, but the hidden data of the key is gone, so it cannot be checked. ${RESEND}`);
    if (Math.abs(w / h - W / H) < 0.01) throw new KeyError(`This key was resized to ${w} x ${h}`, `The original is ${W} x ${H} pixels, and resizing blurs the fine pattern for good. ${RESEND}`);
    throw new KeyError('This is a PNG, but not a key', 'Keys are PNG images made on this page.');
  }
  const f = Object.fromEntries(text.get(KEYWORD).split(';').map((s) => s.trim().split('=')));
  const nums = (k) => (f[k] ?? '').split(',').map(Number), [size, origin, win] = ['size', 'origin', 'window'].map(nums);
  if (f.version !== '1') throw new KeyError('This key comes from a newer version of the page');
  if (size[0] !== w || size[1] !== h) throw new KeyError(`This key was resized to ${w} x ${h}`, `The original is ${size.join(' x ')} pixels. ${RESEND}`);
  if (!grey) throw new KeyError('This key was saved again in another format', `The pixels are no longer the original grey levels. ${RESEND}`);
  const [P, k, pitch, gap, wl] = ['pixels', 'positions', 'pitch_um', 'gap_um', 'wavelength_um'].map((s) => Number(f[s]));
  const ok = [256, 512, 1024].includes(P) && Number.isInteger(k) && k >= 1 && k <= MAX_FRAMES && pitch > 0 && pitch < 100 && gap >= 0 && gap <= 1000
    && wl > 0.38 && wl < 0.78 && win.length === 3 && win.every((v) => v > 0 && v <= P) && win[0] <= P && win[2] + win[1] / 2 <= P / 2
    && /^[AB]$/.test(f.key) && /^[0-9A-F]{8}$/.test(f.pair) && origin.every(Number.isInteger) && origin[0] >= 0 && origin[1] >= 0 && origin[0] + P <= w && origin[1] + P <= h;
  if (!ok) throw new KeyError('The data inside this key makes no sense', RESEND);
  const plate = new Uint8Array(P * P);
  for (let r = 0; r < P; r++) { const at = (r + origin[1]) * w + origin[0]; plate.set(grey.subarray(at, at + P), r * P); }
  if (hex(crc32(plate)) !== f.crc) throw new KeyError('The pattern of this key was changed', `The file opens, but the pixels are not the ones that were saved. ${RESEND}`);
  return { letter: f.key, id: f.pair, positions: k, plate, spec: { pixels: P, pitch, gap, wavelength: wl, win: { w: win[0], h: win[1], cy: win[2] } } };
}

// ---------- reading the wall ----------

// Contrast of coarse blocks relative to their mean. Speckle averages out over a block, a picture does not.
// Needs no knowledge of the picture. I: one sample per wall unit, w x h.
export function blockContrast(I, w, h, q = 4) {
  const bw = Math.floor(w / q), bh = Math.floor(h / q), m = [];
  for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) {
    let s = 0;
    for (let y = 0; y < q; y++) for (let x = 0; x < q; x++) s += I[(j * q + y) * w + i * q + x];
    m.push(s / (q * q));
  }
  const mean = m.reduce((a, b) => a + b, 0) / m.length, sd = Math.sqrt(m.reduce((a, b) => a + (b - mean) ** 2, 0) / m.length);
  return { contrast: sd / mean, mean, bright: m.sort((a, b) => a - b)[Math.floor(m.length * 0.95)] };
}

export const reelOf = (spec, k) => ({ white: 1, angles: anglesFor(k).map((a) => [0, a]), optics: { wavelength_um: spec.wavelength, pitch_um: spec.pitch,
  pixels: spec.pixels, gaps: [[[spec.gap, 'air']]], colors_um: [], waves: 1, win_w: spec.win.w, win_h: spec.win.h, win_cy: spec.win.cy } });

// ---------- worker: designs the keys without freezing the page ----------

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.onmessage = async ({ data }) => {
    try {
      const plates = await makeKeys(data.targets, data.spec, (f) => self.postMessage({ progress: f }));
      self.postMessage({ plates }, plates.map((p) => p.buffer));
    } catch (e) { self.postMessage({ error: e.message }); }
  };
} else if (typeof document !== 'undefined' && document.getElementById('keys')) startPage();

// ---------- page ----------

function startPage() {
  const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), mod = (v, m) => ((v % m) + m) % m;
  tips();

  // --- tabs ---
  const tab = (t) => {
    for (const [name, b] of [['make', '#tabMake'], ['open', '#tabOpen']]) {
      $('#' + name).hidden = name !== t;
      $(b).classList.toggle('on', name === t);
      $(b).setAttribute('aria-selected', name === t);
    }
    if (t !== 'open') stopAuto(); else paintWall();
  };
  const go = (t) => { history.replaceState(null, '', '#' + t); tab(t); };
  $('#tabMake').onclick = () => go('make');
  $('#tabOpen').onclick = () => go('open');
  addEventListener('hashchange', () => tab(location.hash === '#open' ? 'open' : 'make'));

  // --- make: pictures ---
  const { win, over } = SPEC, W = win.w * over, H = win.h * over;
  const small = () => Object.assign(document.createElement('canvas'), { width: W, height: H });
  let kind = 'words', drawings = [small()], current = 0, tool = 'pen', worker = null, urls = [];
  const wordList = () => $('#words').value.trim().split(/\s+/).filter(Boolean);
  const wordPicture = (t) => {
    const c = small(), g = c.getContext('2d', { willReadFrequently: true }), font = (s) => `700 ${s}px Helvetica, Arial, sans-serif`;
    g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
    g.font = font(100);
    const m = g.measureText(t), tall = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent;
    const s = 100 * Math.min((W * 0.94) / Math.max(1, m.width), (H * 0.8) / Math.max(1, tall), H / 100);
    g.font = font(s); g.textAlign = 'center'; g.fillStyle = '#fff';
    g.fillText(t, W / 2, H / 2 + ((m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) * s) / 200);
    return c;
  };
  const pictures = () => (kind === 'words' ? wordList().slice(0, MAX_FRAMES).map((t) => wordPicture([...t].slice(0, 12).join(''))) : drawings);
  const targetOf = (c) => {
    const d = c.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H).data;
    return Float32Array.from({ length: W * H }, (_, i) => (d[4 * i] / 255) ** 2.2);
  };
  const strip = () => {
    const list = pictures(), n = wordList().length, long = wordList().some((t) => [...t].length > 12);
    $('#strip').replaceChildren(...list.map((c, i) => {
      if (kind === 'draw') { c.className = i === current ? 'on' : ''; c.onclick = () => { current = i; showPad(); strip(); }; }
      return c;
    }));
    $('#strip').classList.toggle('pickable', kind === 'draw');
    const notes = [`${list.length} of ${MAX_FRAMES}`];
    if (kind === 'words' && n > MAX_FRAMES) notes.push(`only the first ${MAX_FRAMES} words are used`);
    if (kind === 'words' && long) notes.push('words are cut after 12 characters');
    $('#count').textContent = notes.join(', ');
    if (!worker && $('#made').hidden) $('#state').textContent = '';
    $('#add').disabled = drawings.length >= MAX_FRAMES;
    $('#drop1').disabled = drawings.length < 2;
  };
  const pad2 = $('#pad'), pg = pad2.getContext('2d');
  const showPad = () => { pg.imageSmoothingEnabled = false; pg.fillStyle = '#000'; pg.fillRect(0, 0, pad2.width, pad2.height); pg.drawImage(drawings[current], 0, 0, pad2.width, pad2.height); };
  const blank = (c) => { const g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#000'; g.fillRect(0, 0, W, H); return c; };
  blank(drawings[0]);
  const setKind = (k) => { kind = k; $('#words').hidden = k !== 'words'; $('#draw').hidden = k !== 'draw'; $$('#kind button').forEach((b) => b.classList.toggle('on', b.dataset.k === k)); if (k === 'draw') showPad(); strip(); };
  const setTool = (t) => { tool = t; $$('#tool button').forEach((b) => b.classList.toggle('on', b.dataset.t === t)); };
  // a pair made from older pictures must not stay downloadable
  const stale = () => { if (!worker) { $('#made').hidden = true; $('#state').textContent = ''; } };
  $$('#kind button').forEach((b) => (b.onclick = () => { stale(); setKind(b.dataset.k); }));
  $$('#tool button').forEach((b) => (b.onclick = () => setTool(b.dataset.t)));
  $('#words').oninput = () => { stale(); strip(); };
  $('#wipe').onclick = () => { stale(); blank(drawings[current]); showPad(); };
  $('#add').onclick = () => { stale(); drawings.push(blank(small())); current = drawings.length - 1; showPad(); strip(); };
  $('#drop1').onclick = () => { stale(); drawings.splice(current, 1); current = Math.min(current, drawings.length - 1); showPad(); strip(); };
  let pen = null;
  const stroke = (e) => {
    stale();
    const r = pad2.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * W, y = ((e.clientY - r.top) / r.height) * H, g = drawings[current].getContext('2d');
    g.strokeStyle = tool === 'pen' ? '#fff' : '#000'; g.lineWidth = tool === 'pen' ? 8 : 18; g.lineCap = g.lineJoin = 'round';
    g.beginPath(); g.moveTo(...(pen ?? [x, y])); g.lineTo(x, y + (pen ? 0 : 0.01)); g.stroke();
    pen = [x, y];
    showPad();
  };
  pad2.onpointerdown = (e) => { pad2.setPointerCapture(e.pointerId); pen = null; stroke(e); };
  pad2.onpointermove = (e) => { if (pen) stroke(e); };
  pad2.onpointerup = pad2.onpointercancel = () => { pen = null; strip(); };

  // --- make: compute and pack ---
  const say = (t) => { $('#state').textContent = t; };
  const finish = () => { worker?.terminate(); worker = null; $('#go').textContent = 'Make two keys'; $('#bar').hidden = true; };
  $('#go').onclick = () => {
    if (worker) { finish(); say('Stopped'); return; }
    const targets = pictures().map(targetOf);
    if (!targets.length) { say('Type at least one word'); return; }
    if (targets.some((t) => t.reduce((a, b) => a + b, 0) < 20)) { say(kind === 'draw' ? 'One picture is empty' : 'One word has nothing to draw'); return; }
    $('#made').hidden = true;
    $('#bar').hidden = false;
    $('#bar i').style.width = '0';
    $('#go').textContent = 'Stop';
    say('Computing');
    worker = new Worker(new URL(import.meta.url), { type: 'module' });
    worker.onerror = () => { finish(); say('The computation could not start in this browser'); };
    worker.onmessage = async ({ data }) => {
      if (data.progress) { $('#bar i').style.width = `${data.progress * 100}%`; return; }
      finish();
      if (data.error) { say(data.error); return; }
      try { await publish(data.plates, targets.length); } catch (e) { say(`The files could not be written: ${e.message}`); }
    };
    worker.postMessage({ targets, spec: SPEC });
  };
  let made = null;
  async function publish(plates, positions) {
    const id = hex(crypto.getRandomValues(new Uint32Array(1))[0]);
    made = await Promise.all(['A', 'B'].map((l, i) => packKey(l, id, positions, plates[i])));
    urls.forEach((u) => URL.revokeObjectURL(u));
    urls = made.map((b) => URL.createObjectURL(b));
    ['A', 'B'].forEach((l, i) => {
      $(`#save${l}`).href = urls[i];
      $(`#save${l}`).download = `key-${l.toLowerCase()}-${showId(id).toLowerCase()}.png`;
      $(`#save${l}`).textContent = `Download (${(made[i].size / 1e6).toFixed(1)} MB)`;
      disc($(`#img${l}`), plates[i], SPEC.pixels);
    });
    say(`Pair ${showId(id)}`);
    $('#made').hidden = false;
  }
  $('#try').onclick = async () => { slots.A = slots.B = null; go('open'); await take(made.map((b, i) => new File([b], `key-${'ab'[i]}.png`))); $('#next').click(); };

  // --- open: files ---
  const slots = { A: null, B: null };
  let engine = null, angle = 0, coarse = 0, loaded = '', timer = null, queued = false, problems = [];
  const both = () => !!(slots.A && slots.B), pair = () => both() && slots.A.id === slots.B.id && slots.A.positions === slots.B.positions;
  const marks = () => (slots.B ?? slots.A)?.positions ?? 0;

  function disc(canvas, plate, P) {
    const n = canvas.width, g = canvas.getContext('2d'), im = g.createImageData(n, n), q = P / n; // nearest pixel: a mean would be flat grey
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = Math.floor((y + 0.5) * q) * P + Math.floor((x + 0.5) * q), o = 4 * (y * n + x), r = Math.hypot(x + 0.5 - n / 2, y + 0.5 - n / 2);
      im.data[o] = im.data[o + 1] = im.data[o + 2] = plate[i];
      im.data[o + 3] = r < n / 2 ? 255 : 0;
    }
    g.putImageData(im, 0, 0);
  }

  async function take(files) {
    problems = [];
    for (const f of files) {
      try {
        const k = await unpackKey(new Uint8Array(await f.arrayBuffer()));
        if (files.length > 1 && slots[k.letter] && slots[k.letter].batch === files) problems.push([`Both files are Key ${k.letter}`, `The other person should have Key ${k.letter === 'A' ? 'B' : 'A'}.`]);
        slots[k.letter] = { ...k, batch: files };
        problems.last = k.letter;
      } catch (e) { problems.push([`${f.name}: ${e.message}`, e instanceof KeyError ? e.detail : '']); }
    }
    await refresh(true);
  }

  async function refresh(fresh = false) {
    const { A, B } = slots, list = [...problems];
    for (const l of ['A', 'B']) {
      const box = $(`#slot${l}`), k = slots[l], c = box.querySelector('canvas');
      if (k) disc(c, k.plate, k.spec.pixels); else c.getContext('2d').clearRect(0, 0, c.width, c.height);
      box.querySelector('.dim').textContent = k ? `pair ${showId(k.id)}` : l === 'A' ? 'stands still' : 'turns';
      box.querySelector('.out').hidden = !k;
      box.querySelector('.pick').textContent = k ? 'Replace' : 'Choose file';
    }
    let calm = !list.length;
    if (both() && !pair()) { calm = false; list.push([`These keys belong to different pairs: ${showId(A.id)} and ${showId(B.id)}`, 'No picture will appear at any angle. Both files must carry the same pair number.']); }
    else if (!both() && (A || B)) list.push([`Key ${A ? 'B' : 'A'} is missing`, `This is all that Key ${A ? 'A' : 'B'} alone can do: speckle at every angle.`]);
    $('#note').hidden = !list.length;
    $('#note').classList.toggle('calm', calm);
    $('#note').replaceChildren(...list.flatMap(([t, d]) => [Object.assign(document.createElement('b'), { textContent: t }), ...(d ? [Object.assign(document.createElement('p'), { textContent: d })] : [])]));
    const n = marks();
    $('#slotB svg').innerHTML = Array.from({ length: n }, (_, i) => `<line x1="0" y1="-59" x2="0" y2="-53" transform="rotate(${(360 * i) / n})"/>`).join('') + '<g id="notch"><path d="M0-52l-3 5h6z"/></g>';
    $('#hint').hidden = !!(A || B);
    for (const id of ['prev', 'next', 'auto', 'coarse', 'fine']) $('#' + id).disabled = !(A || B);
    $('#tune').disabled = !both();
    if (!both()) stopAuto();
    if (fresh && (A || B)) setAngle(n > 1 ? -180 / n : -20); // start between two marks, just before the first picture
    loaded = '';
    paintWall();
  }

  // --- open: wall ---
  const REGION = { u0: -56, u1: 56, v0: 12, v1: 68 };
  async function ready() {
    const any = slots.A ?? slots.B, key = [slots.A, slots.B].map((k) => (k ? k.letter + k.id : '-')).join();
    if (!any) return false;
    if (!engine) engine = new Engine({ lite: matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 820, onrestored: () => paintWall() });
    if (loaded === key) return true;
    const P = any.spec.pixels, glass = new Uint8Array(P * P), plates = ['A', 'B'].map((l) => (slots[l]?.spec.pixels === P ? slots[l].plate : glass));
    await engine.load(reelOf(any.spec, any.positions), plates);
    engine.set({ present: [!!slots.A, !!slots.B] });
    loaded = key;
    return true;
  }
  function measure(deg) {
    engine.set({ angles: [0, (deg * Math.PI) / 180] });
    engine.render({ ...REGION, width: 112, height: 56, supersample: 1, exposure: 1 });
    return blockContrast(engine.readIntensity(), 112, 56);
  }
  function paintWall() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(async () => {
      queued = false;
      const c = $('#wall'), g = c.getContext('2d');
      const b = $('#slotB canvas'), notch = $('#notch');
      b.style.transform = `rotate(${angle}deg)`;
      notch?.setAttribute('transform', `rotate(${angle})`);
      $('#deg').textContent = `${angle.toFixed(2)}\u00b0`;
      if ($('#open').hidden) return;
      try {
        if (!(await ready())) { g.clearRect(0, 0, c.width, c.height); $('#meter i').style.width = '0'; return; }
        const m = measure(angle), dpr = Math.min(2, devicePixelRatio || 1), w = clamp(Math.round(c.clientWidth * dpr), 320, 1600);
        if (c.width !== w) { c.width = w; c.height = Math.round(w / 2); }
        engine.render({ ...REGION, width: c.width, height: c.height, supersample: 0, exposure: 0.9 / Math.max(m.bright, 2.2 * m.mean, 1e-12) });
        g.drawImage(engine.canvas, 0, 0);
        page.contrast = m.contrast;
        $('#meter i').style.width = `${clamp((m.contrast - 0.3) / 0.8, 0, 1) * 100}%`;
      } catch (e) { $('#hint').hidden = false; $('#hint').textContent = e.message; }
    });
  }

  // --- open: turning ---
  function setAngle(a, from = null) {
    angle = mod(a, 360);
    if (from !== 'fine') { coarse = angle; $('#fine').value = 0; }
    if (from !== 'coarse') $('#coarse').value = coarse;
    paintWall();
  }
  // by hand: slower near a mark, like a mount with click stops
  function nudge(d, fine) {
    stopAuto();
    const n = marks();
    if (!n) return;
    const s = 360 / n, off = Math.abs(angle - Math.round(angle / s) * s);
    setAngle(angle + d * (fine ? 0.04 : off < 1.5 ? 0.06 + (0.94 * off * off) / 2.25 : 1));
  }
  const step = (d) => { const s = 360 / marks(), at = angle / s, k = Math.round(at); setAngle((Math.abs(at - k) * s < 1 ? k + d : d > 0 ? Math.ceil(at) : Math.floor(at)) * s); };
  function stopAuto() { clearInterval(timer); timer = null; $('#auto').textContent = 'Auto-step'; $('#auto').classList.remove('on'); }
  $('#prev').onclick = () => { stopAuto(); step(-1); };
  $('#next').onclick = () => { stopAuto(); step(1); };
  $('#auto').onclick = () => { if (timer) { stopAuto(); return; } step(1); timer = setInterval(() => step(1), 1100); $('#auto').textContent = 'Stop'; $('#auto').classList.add('on'); };
  $('#coarse').oninput = (e) => { stopAuto(); setAngle(+e.target.value, 'coarse'); };
  $('#fine').oninput = (e) => { stopAuto(); setAngle(coarse + +e.target.value, 'fine'); };
  $('#tune').onclick = async () => {
    stopAuto();
    if (!(await ready())) return;
    let best = [-1, angle];
    for (const [span, d] of [[0.5, 0.05], [0.05, 0.01]]) { const mid = best[1]; for (let x = -span; x <= span + 1e-9; x += d) { const q = measure(mid + x), s = q.contrast * q.mean; if (s > best[0]) best = [s, mid + x]; } }
    setAngle(best[1]);
  };
  let x0 = null;
  const wall = $('#wall');
  wall.onpointerdown = (e) => { x0 = e.clientX; wall.setPointerCapture(e.pointerId); };
  wall.onpointermove = (e) => { if (x0 === null) return; nudge((e.clientX - x0) * 0.2, e.shiftKey); x0 = e.clientX; };
  wall.onpointerup = wall.onpointercancel = () => { x0 = null; };
  wall.onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d && marks()) { e.preventDefault(); stopAuto(); setAngle(angle + d * (e.shiftKey ? 0.01 : 0.05)); } };
  const dial = $('#slotB .disc');
  let a0 = null;
  const polar = (e) => { const r = dial.getBoundingClientRect(); return (Math.atan2(e.clientY - r.top - r.height / 2, e.clientX - r.left - r.width / 2) * 180) / Math.PI; };
  dial.onpointerdown = (e) => { a0 = polar(e); dial.setPointerCapture(e.pointerId); };
  dial.onpointermove = (e) => { if (a0 === null) return; const a = polar(e); nudge(mod(a - a0 + 180, 360) - 180, e.shiftKey); a0 = a; };
  dial.onpointerup = dial.onpointercancel = () => { a0 = null; };

  // --- open: choosing and dropping files ---
  $$('.pick').forEach((b) => (b.onclick = () => $('#file').click()));
  $('#file').onchange = (e) => { const f = [...e.target.files]; e.target.value = ''; if (f.length) take(f); };
  for (const l of ['A', 'B']) $(`#slot${l} .out`).onclick = () => { slots[l] = null; problems = []; refresh(); };
  addEventListener('dragover', (e) => { e.preventDefault(); $('#wallBox').classList.add('over'); });
  addEventListener('dragleave', (e) => { if (!e.relatedTarget) $('#wallBox').classList.remove('over'); });
  addEventListener('drop', (e) => { e.preventDefault(); $('#wallBox').classList.remove('over'); const f = [...e.dataTransfer.files]; if (f.length) { go('open'); take(f); } });
  addEventListener('resize', paintWall);

  function tips() {
    const tip = $('#tip'), find = (e) => e.target.closest?.('.i');
    const show = (b) => {
      tip.textContent = b.dataset.tip; tip.hidden = false;
      const r = b.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      tip.style.left = `${clamp(r.left + r.width / 2 - w / 2, 6, Math.max(6, innerWidth - w - 6))}px`;
      tip.style.top = `${r.bottom + h + 10 < innerHeight ? r.bottom + 6 : Math.max(6, r.top - h - 6)}px`;
    };
    document.addEventListener('pointerover', (e) => { const b = find(e); if (b) show(b); });
    document.addEventListener('pointerout', (e) => { if (find(e)) tip.hidden = true; });
    document.addEventListener('focusin', (e) => { const b = find(e); if (b) show(b); });
    document.addEventListener('focusout', () => { tip.hidden = true; });
    document.addEventListener('click', (e) => { const b = find(e); if (b) show(b); else tip.hidden = true; });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') tip.hidden = true; });
    addEventListener('scroll', () => { tip.hidden = true; }, { passive: true });
  }

  const page = { slots, get angle() { return angle; }, setAngle, contrast: 0, get busy() { return !!worker; }, wall: () => { measure(angle); return engine.readIntensity(); } };
  window.twoKeys = page;
  setTool('pen');
  setKind('words');
  refresh();
  tab(location.hash === '#open' ? 'open' : 'make');
}
