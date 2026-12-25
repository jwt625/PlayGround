// Designs a stack of phase plates in the browser, on the GPU. The first plate stands still.
//
// Each step takes every frame once: propagate to the wall, replace the amplitude inside the picture window by the
// wanted one (light outside is left alone), propagate the difference back, and ask every plate, through that frame's
// rotation, in which direction its relief should move. The answers of all frames add up coherently:
//   A = sum over frames of (desired - present field) * conj(field arriving at the plate).
// A plain alternating projection would jump to the argument of A plus the present field; here the plate moves along
// the same direction, Im(conj(plate) * A), with an adaptive step per pixel (Adam), which settles in fewer steps.
// For the first part of the run the wall phase is held at a smooth quadratic, which avoids speckle.
// The wall sampling points move by half a unit between steps, so the picture is controlled between them too.
// The plate sampling points move by a random part of a sample as well, and the result is scored on a finer grid.

import { GPU, gapUniforms, aperturePower } from './engine.js';

const ROTATE = `
uniform int uP, uN;
uniform vec4 uRot;  // cos, sin for each of the two packed frames
uniform vec2 uOff;  // offset of the sampling grid from the plate centres, in samples
`;
const PLATE = `${ROTATE}
uniform sampler2D uPhase;
vec2 plate(vec2 c, vec2 r) {
  c += uOff;
  vec2 q = vec2(r.x * c.x + r.y * c.y, -r.y * c.x + r.x * c.y) * float(uP) / float(uN) + float(uP) / 2.;
  return cis(texelFetch(uPhase, clamp(ivec2(floor(q)), 0, uP - 1), 0).r);
}
bool open(ivec2 p, out vec2 c) {
  c = vec2(p) + .5 - float(uN) / 2.;
  return dot(c, c) <= float(uN) * float(uN) / 4.;
}`;

// Pass both frames through a plate, then tilt so that the wall grid moves by a fraction of a unit.
const forwardSource = (first) => `${PLATE}
uniform sampler2D uIn;
uniform vec2 uTilt;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 c;
  if (!open(p, c)) { o = vec4(0.); return; }
  vec4 e = ${first ? 'vec4(1., 0., 1., 0.)' : 'texelFetch(uIn, p, 0)'};
  vec2 s = cis(dot(vec2(p), uTilt));
  o = vec4(cmul(cmul(plate(c, uRot.xy), e.xy), s), cmul(cmul(plate(c, uRot.zw), e.zw), s));
}`;

// Undo the plate on the way back. fold: add both frames to a running sum (the plane before is the same for all).
const backwardSource = (fold) => `${PLATE}
uniform sampler2D uIn, uSum;
uniform float uSecond;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 c;
  if (!open(p, c)) { o = vec4(0.); return; }
  vec4 e = texelFetch(uIn, p, 0);
  vec2 a = cmul(e.xy, plate(c, uRot.xy) * vec2(1., -1.)), b = cmul(e.zw, plate(c, uRot.zw) * vec2(1., -1.));
  o = ${fold ? 'vec4(texelFetch(uSum, p, 0).xy + a + uSecond * b, 0., 0.)' : 'vec4(a, b)'};
}`;

const tiltSource = () => `
uniform sampler2D uIn;
uniform vec2 uTilt;
out vec4 o;
void main() { ivec2 p = ivec2(gl_FragCoord.xy); o = cmul2(texelFetch(uIn, p, 0), cis(dot(vec2(p), uTilt))); }`;

const WALL = `
uniform sampler2D uIn, uTarget;
uniform int uN, uAcross;   // uAcross: target frames per row of the atlas
uniform vec2 uHalf;        // shift of the wall grid
uniform vec4 uWin;         // width, height, centre height, target samples per unit
uniform ivec2 uFrame, uTile;
bool inside(vec2 w) { return abs(w.x) < uWin.x / 2. && abs(w.y - uWin.z) < uWin.y / 2.; }
float target(vec2 w, int f) {
  vec2 t = vec2(w.x + uWin.x / 2., uWin.z + uWin.y / 2. - w.y) * uWin.w - .5;
  ivec2 b = ivec2(floor(t)), org = ivec2(f % uAcross, f / uAcross) * uTile;
  vec2 g = t - vec2(b);
  float s = 0.;
  for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++)
    s += (i == 0 ? 1. - g.x : g.x) * (j == 0 ? 1. - g.y : g.y)
      * texelFetch(uTarget, org + clamp(b + ivec2(i, j), ivec2(0), uTile - 1), 0).r;
  return s;
}`;

// Desired minus present field on the wall; zero outside the window.
const imposeSource = () => `${WALL}
uniform float uGain;       // amplitude of a white pixel
uniform bool uSmooth;
out vec4 o;
vec2 change(vec2 e, vec2 w, vec2 smoothPhase, int f) {
  float a = sqrt(max(target(w, f), 0.)) * uGain;
  if (uSmooth) return a * smoothPhase - e;
  return e * (a / sqrt(dot(e, e) + 1e-4 * uGain * uGain) - 1.);
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 w = vec2(p.x < uN / 2 ? p.x : p.x - uN, p.y < uN / 2 ? p.y : p.y - uN) + uHalf;
  if (!inside(w)) { o = vec4(0.); return; }
  // spreads each frame's light over the aperture; the last term is the offset of the grid origin
  float t = .35 * (w.x * w.x / uWin.x + (w.y - uWin.z) * (w.y - uWin.z) / uWin.y)
    - (w.x + w.y) * float(uN - 1) / float(2 * uN);
  vec4 e = texelFetch(uIn, p, 0);
  vec2 q = cis(t);
  o = vec4(change(e.xy, w, q, uFrame.x), change(e.zw, w, q, uFrame.y));
}`;

// Intensity and target of both frames inside the window, for the correlation read-out.
const compareSource = () => `${WALL}
uniform float uUnit;
out vec4 o;
void main() {
  ivec2 k = ivec2(gl_FragCoord.xy) + ivec2(-int(uWin.x) / 2, int(uWin.z - uWin.y / 2.));
  vec4 e = texelFetch(uIn, k & (uN - 1), 0) ;
  vec2 w = vec2(k) + uHalf;
  o = vec4(dot(e.xy, e.xy) * uUnit, target(w, uFrame.x), dot(e.zw, e.zw) * uUnit, target(w, uFrame.y));
}`;

// Collect, for every plate pixel, the light that passed it in both frames.
const gatherSource = (first) => `${ROTATE}
uniform sampler2D uIn, uField, uSum;
uniform float uSecond;
out vec4 o;
vec4 at(vec2 r, vec2 rot, out vec4 f) {
  ivec2 p = ivec2(floor(vec2(rot.x * r.x - rot.y * r.y, rot.y * r.x + rot.x * r.y) - uOff + float(uN) / 2.));
  f = vec4(0.);
  if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, ivec2(uN)))) return vec4(0.);
  f = ${first ? 'vec4(1., 0., 1., 0.)' : 'texelFetch(uField, p, 0)'};
  return texelFetch(uIn, p, 0);
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int sub = uN / uP;
  vec2 s = vec2(0.);
  for (int j = 0; j < sub; j++) for (int i = 0; i < sub; i++) {
    vec2 r = vec2(p * sub + ivec2(i, j)) + .5 - float(uN) / 2.;
    vec4 f, e = at(r, uRot.xy, f);
    s += cmul(e.xy, f.xy * vec2(1., -1.));
    e = at(r, uRot.zw, f);
    s += uSecond * cmul(e.zw, f.zw * vec2(1., -1.));
  }
  o = vec4(texelFetch(uSum, p, 0).xy + s / float(sub * sub), 0., 0.);
}`;

// State per pixel: phase in turns, mean slope, mean squared slope.
const updateSource = () => `
uniform sampler2D uState, uSum;
uniform float uRate, uStep;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 s = texelFetch(uState, p, 0);
  float g = cmul(texelFetch(uSum, p, 0).xy, cis(-s.r)).y;
  s.g = mix(g, s.g, .9);
  s.b = mix(g * g, s.b, .99);
  float m = s.g / (1. - pow(.9, uStep)), v = s.b / (1. - pow(.99, uStep));
  s.r = fract(s.r + uRate * m / (sqrt(v) + 1e-12));
  o = s;
}`;

function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Solver {
  // pixels: plate pixels across (power of two). angles: per frame [rad per plate], or [rad] for two plates.
  // targets: per frame Float32Array of intensities 0..1, row 0 at the top, k*w x k*h samples for a window of w x h.
  // win: {w, h, cy} in wall units (even numbers). iters: planned steps. light: share of the light aimed at the picture.
  // sub: samples per plate pixel; the first share `coarse` of the steps runs on one sample per pixel, four times faster.
  // offset: move the sampling grid by a random part of a sample each step, so that pixel-edge staircases are not learned.
  // gaps: layers per gap as in reel.json; default is gapUm of air between two plates.
  constructor({ pixels = 256, frames, gapUm = 50, gaps = null, angles = null, targets, win, pitchUm = 4, wavelengthUm = 0.532,
    iters = 120, light = 0.05, rate = 0.05, smooth = 0.4, sub = 2, coarse = 0.5, offset = true, seed = 1, canvas = null }) {
    const k = frames ?? targets.length;
    if (targets.length !== k) throw new Error(`Expected ${k} target pictures, got ${targets.length}.`);
    this.angles = (angles ?? targets.map((_, i) => (2 * Math.PI * i) / k)).map((a) => (a.length ? [...a] : [0, a]));
    this.gaps = gaps ?? [[[gapUm, 'air']]];
    this.plateCount = this.gaps.length + 1;
    if (this.angles.length !== k || this.angles.some((a) => a.length !== this.plateCount)) {
      throw new Error('Give one angle per plate for every frame.');
    }
    if (this.angles.some((a) => a[0] !== this.angles[0][0])) throw new Error('The first plate must stand still.');
    this.win = win ?? { w: 3 * pixels / 8, h: pixels / 8, cy: 5 * pixels / 32 };
    const over = Math.sqrt(targets[0].length / (this.win.w * this.win.h));
    if (!Number.isInteger(over)) throw new Error('Target pictures do not match the picture window.');
    Object.assign(this, { pixels, frames: k, pitchUm, wavelengthUm, iters, light, rate, smooth, over, sub, coarse, offset });
    if (this.win.cy + this.win.h / 2 > pixels / 2 || this.win.w > pixels) throw new Error('The picture window is wider than these plates can reach.');
    this.canvas = canvas || (typeof document === 'undefined' ? new OffscreenCanvas(4, 4) : document.createElement('canvas'));
    const g = (this.gpu = new GPU(this.canvas, { preserve: false })), gl = g.gl;
    if (g.precision !== 'float') throw new Error('This device lacks 32-bit float textures, which designing plates needs.');
    this.lost = false;
    this.canvas.addEventListener('webglcontextlost', () => { this.lost = true; this.stopped = true; });

    this.gridAt(pixels * sub);
    this.rnd = random(seed + 1);
    const tw = this.win.w * over, th = this.win.h * over, across = Math.min(k, Math.floor(g.maxTexture / tw));
    const atlas = new Float32Array(tw * across * th * Math.ceil(k / across));
    let sum = 0;
    targets.forEach((t, f) => {
      const ox = (f % across) * tw, oy = Math.floor(f / across) * th;
      for (let y = 0; y < th; y++) atlas.set(t.subarray(y * tw, (y + 1) * tw), (oy + y) * tw * across + ox);
      sum += t.reduce((a, b) => a + b, 0);
    });
    if (!(sum > 0)) throw new Error('The target pictures are all black.');
    this.across = across;
    this.target = g.texture(tw * across, th * Math.ceil(k / across), gl.R32F, atlas);
    this.gainPerPower = Math.sqrt(light / (sum / k / over ** 2));
    const rnd = random(seed);
    this.state = this.gaps.concat([0]).map(() => {
      const v = new Float32Array(pixels * pixels * 4);
      for (let i = 0; i < v.length; i += 4) v[i] = rnd();
      return [g.texture(pixels, pixels, gl.RGBA32F, v), g.texture(pixels, pixels, gl.RGBA32F)];
    });
    this.iteration = 0;
    this.corr = null;
  }

  gridAt(n) {
    this.n = n;
    this.off = [0, 0];
    this.power = aperturePower(n);
    this.dx = (this.pitchUm * this.pixels) / n;
  }

  get progress() {
    return { iteration: this.iteration, total: this.iters, fraction: Math.min(1, this.iteration / this.iters),
      done: this.iteration >= this.iters, corr: this.corr };
  }

  gap(q, back = false) {
    const u = gapUniforms(this.gaps[q], 0, this.wavelengthUm, this.n, this.dx);
    if (q === 0) { u.uGapPix = this.dx; u.uGapRot = [Math.cos(this.angles[0][0]), Math.sin(this.angles[0][0])]; }
    if (back) for (let i = 0; i < 8; i += 2) u.uLayer[i] *= -1;
    return u;
  }

  rot(q, a, b) {
    const x = this.angles[a][q], y = this.angles[b][q];
    return { uP: this.pixels, uN: this.n, uOff: this.off, uRot: [Math.cos(x), Math.sin(x), Math.cos(y), Math.sin(y)] };
  }

  // Field of the standing plate at the second plate; the same for every frame.
  first() {
    const g = this.gpu, n = this.n, work = g.get(`fft2:${n}x${n}a`, n, n, g.RGBA), into = g.get('in1', n, n, g.RGBA);
    g.run(g.program('forward1', () => forwardSource(true)), work, { uPhase: this.state[0][0], ...this.rot(0, 0, 0), uTilt: [0, 0] });
    g.fft(g.fft(work, { two: true, gap: this.gap(0) }), { two: true, sign: 1, dst: into });
  }

  // Wall field of frames a and b on the FFT grid shifted by half (0.25 or 0.75 per axis: the centres of twice finer target samples).
  toWall(a, b, half) {
    const g = this.gpu, n = this.n, work = g.get(`fft2:${n}x${n}a`, n, n, g.RGBA), last = this.plateCount - 1;
    for (let q = 1; q <= last; q++) {
      const tilt = q === last ? half.map((h) => -h / n) : [0, 0];
      g.run(g.program('forward', () => forwardSource(false)), work,
        { uIn: g.pool.get(`in${q}`), uPhase: this.state[q][0], ...this.rot(q, a, b), uTilt: tilt });
      if (q < last) g.fft(g.fft(work, { two: true, gap: this.gap(q) }), { two: true, sign: 1, dst: g.get(`in${q + 1}`, n, n, g.RGBA) });
    }
    return g.fft(work, { two: true });
  }

  wall(a, b, half) {
    const { w, h, cy } = this.win;
    return { uTarget: this.target, uN: this.n, uAcross: this.across, uHalf: half, uWin: [w, h, cy, this.over],
      uFrame: [a, b], uTile: [w * this.over, h * this.over] };
  }

  pairs() {
    const out = [];
    for (let f = 0; f < this.frames; f += 2) out.push([f, Math.min(f + 1, this.frames - 1), f + 1 < this.frames ? 1 : 0]);
    return out;
  }

  // One iteration over all frames. Returns at once; the GPU works on. Use run() for a loop that yields.
  step() {
    if (this.lost) throw new Error('The graphics context was lost.');
    this.gridAt(this.pixels * (this.iteration < this.coarse * this.iters ? 1 : this.sub));
    if (this.offset) this.off = [this.rnd() - 0.5, this.rnd() - 0.5];
    const g = this.gpu, gl = g.gl, n = this.n, P = this.pixels, it = this.iteration, last = this.plateCount - 1;
    const half = [0.25 + (it & 1) / 2, 0.25 + ((it >> 1) & 1) / 2], F = g.RGBA;
    const sums = this.state.map((_, q) => [g.get(`sum${q}a`, P, P, gl.RG32F), g.get(`sum${q}b`, P, P, gl.RG32F)]);
    const fold = [g.get('folda', n, n, F), g.get('foldb', n, n, F)];
    [...sums.map((s) => s[0]), fold[0]].forEach((t) => g.clear(t));
    const work = g.get('work', n, n, F), rest = g.get('rest', n, n, F);
    this.first();
    for (const [a, b, second] of this.pairs()) {
      const e = this.toWall(a, b, half);
      g.run(g.program('impose', imposeSource), work, {
        uIn: e, ...this.wall(a, b, half), uGain: this.gainPerPower * Math.sqrt(this.power), uSmooth: it < this.smooth * this.iters,
      });
      g.run(g.program('tilt', tiltSource), rest, { uIn: g.fft(work, { two: true, sign: 1 }), uTilt: half.map((h) => h / n) });
      for (let q = last; q > 0; q--) {
        const s = sums[q];
        g.run(g.program('gather', () => gatherSource(false)), s[1],
          { uIn: rest, uField: g.pool.get(`in${q}`), uSum: s[0], uSecond: second, ...this.rot(q, a, b) });
        s.reverse();
        const back = { uIn: rest, uSum: fold[0], uSecond: second, uPhase: this.state[q][0], ...this.rot(q, a, b) };
        if (q === 1) {
          g.run(g.program('fold', () => backwardSource(true)), fold[1], back);
          fold.reverse();
        } else {
          g.run(g.program('backward', () => backwardSource(false)), work, back);
          g.fft(g.fft(work, { two: true, gap: this.gap(q - 1, true) }), { two: true, sign: 1, dst: rest });
        }
      }
    }
    const r = g.fft(g.fft(fold[0], { two: true, gap: this.gap(0, true) }), { two: true, sign: 1 });
    g.run(g.program('gather1', () => gatherSource(true)), sums[0][1], { uIn: r, uSum: sums[0][0], uSecond: 0, ...this.rot(0, 0, 0) });
    sums[0].reverse();
    const rate = this.rate * Math.min(1, 5 * (1 - it / this.iters) + 0.02);
    this.state.forEach((s, q) => {
      g.run(g.program('update', updateSource), s[1], { uState: s[0], uSum: sums[q][0], uRate: Math.max(0, rate), uStep: it + 1 });
      s.reverse();
    });
    this.iteration++;
    gl.flush();
    return this.progress;
  }

  // Correlation with the targets, the intensity of a white pixel, and the share of light in the window, never on the
  // grid the plates were fitted on: that grid flatters them, because the staircase of rotated pixel edges is learned too.
  // full: four samples per plate pixel (while that stays within a 2048 grid) and all wall points; otherwise the design
  // grid moved by a fresh random offset and a quarter of the wall points, for progress reports.
  measure(full = false, sub = full && 2 * this.sub * this.pixels <= 2048 ? 2 * this.sub : this.sub) {
    this.gridAt(this.pixels * sub);
    if (sub <= this.sub) this.off = [this.rnd() - 0.5, this.rnd() - 0.5];
    if (full) this.scratch();
    const g = this.gpu, { w, h } = this.win, out = g.get('compare', w, h, g.gl.RGBA32F), per = [];
    this.first();
    for (const [a, b, second] of this.pairs()) {
      const s = [0, 1].map(() => [0, 0, 0, 0, 0, 0]);
      for (const half of full ? [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]] : [[0.25, 0.75]]) {
        const e = this.toWall(a, b, half);
        g.run(g.program('compare', compareSource), out, { uIn: e, ...this.wall(a, b, half), uUnit: 1 / this.power });
        const v = g.readFloat(out);
        for (let i = 0; i < v.length; i += 4) for (let q = 0; q <= second; q++) {
          const x = v[i + 2 * q], y = v[i + 2 * q + 1], t = s[q];
          t[0]++; t[1] += x; t[2] += y; t[3] += x * x; t[4] += y * y; t[5] += x * y;
        }
      }
      for (let q = 0; q <= second; q++) per.push(s[q]);
    }
    if (full) this.scratch();
    const corr = per.map(([m, x, y, xx, yy, xy]) => (xy - (x * y) / m) / Math.sqrt((xx - (x * x) / m) * (yy - (y * y) / m)));
    const add = (i) => per.reduce((s, t) => s + t[i], 0);
    this.corr = corr.reduce((a, b) => a + b, 0) / corr.length;
    this.white = add(3) / add(5);
    return { corr: this.corr, samplesPerPixel: sub, corrMin: Math.min(...corr), white: this.white, efficiency: (add(1) / add(0)) * w * h };
  }

  // Give back the working textures; they are made again when needed.
  scratch() { for (const k of ['fft', 'work', 'rest', 'fold', 'sum', 'in']) this.gpu.drop(k); }

  fence() {
    const gl = this.gpu.gl, s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!s) return Promise.resolve();  // context lost
    gl.flush();
    return new Promise((resolve) => {
      const poll = () => {
        if (this.lost || gl.clientWaitSync(s, 0, 0) !== gl.TIMEOUT_EXPIRED) { gl.deleteSync(s); resolve(); } else setTimeout(poll, 1);
      };
      setTimeout(poll, 0);
    });
  }

  // Run to the end, giving the page and the GPU room between steps. onProgress may return false to stop.
  async run(onProgress = null, every = 10) {
    const t0 = performance.now();
    while (this.iteration < this.iters && !this.stopped) {
      this.step();
      await this.fence();
      if (this.iteration % every === 0 && this.iteration < this.iters) this.measure();
      if (onProgress?.(this.progress) === false) break;
    }
    if (this.lost) throw new Error('The graphics chip was reset while the plates were being designed.');
    const m = this.measure(true);
    return { ...m, seconds: (performance.now() - t0) / 1000, iterations: this.iteration };
  }

  stop() { this.stopped = true; }

  // Relief of every plate as P x P levels, 256 levels per wave.
  getPlates() {
    return this.state.map(([s]) => {
      const v = this.gpu.readFloat(s), out = new Uint8Array(this.pixels ** 2);
      for (let i = 0; i < out.length; i++) out[i] = Math.round(v[4 * i] * 256) & 255;
      return out;
    });
  }

  // Everything Engine.load needs besides the plates.
  getReel(extra = {}) {
    if (!this.white) this.measure(true);
    const { w, h, cy } = this.win;
    return { title: '', credit: '', labels: this.angles.map((_, i) => String(i + 1)), fps: 4, white: this.white,
      optics: { wavelength_um: this.wavelengthUm, pitch_um: this.pitchUm, pixels: this.pixels, gaps: this.gaps, colors_um: [],
        waves: 1, win_w: w, win_h: h, win_cy: cy },
      angles: this.angles, metrics: { corr: this.corr }, ...extra };
  }

  dispose() {
    this.lost = true;
    this.gpu.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}
