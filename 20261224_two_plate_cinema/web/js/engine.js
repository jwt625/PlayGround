// Scalar wave optics on the GPU: laser -> rotating phase plates and gaps -> far field on a wall.
// WebGL2, no dependencies. Same physics as scripts/core.py.
//
// Grid: n x n samples over the aperture D (n = 2 per plate pixel, or 1 in lite mode).
// Envelope: point samples of a square pixel behave like dots, not like a filled square. The missing factor,
// sinc(frequency * sample spacing) along the plate's own axes, is applied in the gap after the first plate and on the wall
// (light reaches a middle plate at many angles, and there the factor would take away too much),
// which brings the coarse grid close to a much finer one.
// Gaps: angular spectrum with a Stockham FFT (radix 8, 4, 2; one output per fragment).
// Wall: shift the requested region to zero frequency, low-pass and decimate the field, pad twofold, FFT, then
// interpolate the complex field to the requested points with a 4 x 4 kernel whose roll-off is divided out before
// the FFT. This gives exact wall positions at any zoom and any wavelength from one small FFT.

const TAU = 2 * Math.PI;

// ---------- small WebGL2 layer, shared with solver.js ----------

const VERT = `#version 300 es
layout(location = 0) in vec2 corner;
void main() { gl_Position = vec4(corner, 0., 1.); }`;

const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
const float TAU = 6.283185307179586;
vec2 cis(float turns) { float a = TAU * (turns - floor(turns + .5)); return vec2(cos(a), sin(a)); }
vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float sinc(float x) { return abs(x) < 1e-3 ? 1. : sin(x) / x; }
// Rounds to the 11 significant bits of a 16-bit float. Some chips truncate when storing, which loses 3 percent of the
// light over the whole chain.
vec4 store(vec4 v) {
#ifdef HALF
  return uintBitsToFloat((floatBitsToUint(v) + 0x1000u) & 0xffffe000u);
#else
  return v;
#endif
}
vec4 cmul2(vec4 a, vec2 b) { return vec4(cmul(a.xy, b), cmul(a.zw, b)); }
`;

// Transfer function of a gap, in turns, relative to the axial wave. Written without the cancelling difference.
const GAP = `
uniform vec2 uLayer[4];  // thickness in um, index / wavelength in 1/um
uniform int uLayers;
uniform float uDf;       // frequency step in 1/um
uniform int uN;
float gapTurns(ivec2 p) {
  vec2 f = vec2(p.x < uN / 2 ? p.x : p.x - uN, p.y < uN / 2 ? p.y : p.y - uN) * uDf;
  float f2 = dot(f, f), t = 0.;
  for (int i = 0; i < uLayers; i++) {
    float a = uLayer[i].y;
    t -= uLayer[i].x * f2 / (sqrt(max(a * a - f2, 0.)) + a);
  }
  return t;
}
uniform vec2 uGapRot;    // cos, sin of the plate in front
uniform float uGapPix;   // sample spacing in um, or 0: see envelope note below
float gapEnvelope(ivec2 p) {
  vec2 f = vec2(p.x < uN / 2 ? p.x : p.x - uN, p.y < uN / 2 ? p.y : p.y - uN) * uDf;
  vec2 a = vec2(dot(uGapRot, f), dot(vec2(-uGapRot.y, uGapRot.x), f)) * uGapPix * TAU / 2.;
  return sinc(a.x) * sinc(a.y);
}
`;

export class GPU {
  constructor(canvas, { precision = 'auto', preserve = true } = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: preserve,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('This browser or device does not offer WebGL2, which the light simulation needs.');
    this.gl = gl;
    this.wanted = precision;
    this.init();
  }

  init() {
    const gl = this.gl;
    this.programs = new Map();
    this.pool = new Map();
    this.bytes = 0;
    this.clock = 0;
    // one triangle over the whole view; a real vertex buffer because Firefox emulates drawing without one, slowly
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.maxTexture = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const full = gl.getExtension('EXT_color_buffer_float');
    const half = full || gl.getExtension('EXT_color_buffer_half_float');
    this.precision = null;
    if (full && this.wanted !== 'half' && this.renderable(gl.RG32F) && this.renderable(gl.RGBA32F)) this.precision = 'float';
    else if (half && this.renderable(gl.RG16F) && this.renderable(gl.RGBA16F)) this.precision = 'half';
    if (!this.precision) {
      throw new Error('This graphics chip cannot draw into floating-point textures, which the light simulation needs.');
    }
    const f = this.precision === 'float';
    this.head = f ? HEAD : HEAD.replace('\n', '\n#define HALF\n');
    this.RG = f ? gl.RG32F : gl.RG16F;
    this.RGBA = f ? gl.RGBA32F : gl.RGBA16F;
  }

  renderable(fmt) {
    const gl = this.gl, t = this.texture(4, 4, fmt);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    this.free(t);
    return ok;
  }

  texture(w, h, fmt, data = null) {
    const gl = this.gl;
    const [base, type, size] = {
      [gl.RG32F]: [gl.RG, gl.FLOAT, 8], [gl.RG16F]: [gl.RG, gl.HALF_FLOAT, 4],
      [gl.RGBA32F]: [gl.RGBA, gl.FLOAT, 16], [gl.RGBA16F]: [gl.RGBA, gl.HALF_FLOAT, 8],
      [gl.R32F]: [gl.RED, gl.FLOAT, 4], [gl.R8]: [gl.RED, gl.UNSIGNED_BYTE, 1],
    }[fmt];
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
    if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, base, type, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    this.bytes += w * h * size;
    return { tex, fb, w, h, size: w * h * size, key: null };
  }

  free(t) {
    if (!t) return;
    this.gl.deleteTexture(t.tex);
    this.gl.deleteFramebuffer(t.fb);
    this.bytes -= t.size;
  }

  // A named texture, recreated when its size or format changes.
  get(name, w, h, fmt) {
    let t = this.pool.get(name);
    if (t && t.w === w && t.h === h && t.fmt === fmt) { t.used = ++this.clock; return t; }
    this.free(t);
    t = this.texture(w, h, fmt);
    t.fmt = fmt;
    t.used = ++this.clock;
    this.pool.set(name, t);
    return t;
  }

  drop(prefix) {
    for (const [k, t] of this.pool) if (k.startsWith(prefix)) { this.free(t); this.pool.delete(k); }
  }

  // Keep only the most recently used textures whose name starts with prefix.
  trim(prefix, count) {
    const list = [...this.pool].filter(([k]) => k.startsWith(prefix)).sort((a, b) => b[1].used - a[1].used);
    for (const [k, t] of list.slice(count)) { this.free(t); this.pool.delete(k); }
  }

  program(key, source) {
    let p = this.programs.get(key);
    if (p) return p;
    const gl = this.gl, prog = gl.createProgram();
    const shaders = [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, this.head + source()]].map(([type, src]) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      gl.attachShader(prog, s);
      return s;
    });
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS) && !gl.isContextLost()) {
      throw new Error(`Shader "${key}" failed: ${shaders.map((s) => gl.getShaderInfoLog(s)).join(' ')} ${gl.getProgramInfoLog(prog)}`);
    }
    shaders.forEach((s) => gl.deleteShader(s));
    p = { prog, loc: new Map() };
    const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < count; i++) {
      const u = gl.getActiveUniform(prog, i), name = u.name.replace('[0]', '');
      p.loc.set(name, { at: gl.getUniformLocation(prog, u.name), type: u.type });
    }
    this.programs.set(key, p);
    return p;
  }

  // Run one full-screen pass into dst (null = canvas). Uniform types come from the program itself.
  // Old contents are discarded unless keep is set. rects: optional list of [x, y, w, h] to draw only there.
  run(p, dst, uniforms, w = dst.w, h = dst.h, { keep = false, rects = null } = {}) {
    const gl = this.gl;
    gl.useProgram(p.prog);
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst ? dst.fb : null);
    gl.viewport(0, 0, w, h);
    let unit = 0;
    for (const name in uniforms) {
      const u = p.loc.get(name), v = uniforms[name];
      if (!u) continue;
      switch (u.type) {
        case gl.SAMPLER_2D:
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, v.tex);
          gl.uniform1i(u.at, unit++);
          break;
        case gl.INT: case gl.BOOL: gl.uniform1i(u.at, v); break;
        case gl.INT_VEC2: case gl.BOOL_VEC2: gl.uniform2iv(u.at, v); break;
        case gl.FLOAT: gl.uniform1fv(u.at, v.length ? v : [v]); break;
        case gl.FLOAT_VEC2: gl.uniform2fv(u.at, v); break;
        case gl.FLOAT_VEC3: gl.uniform3fv(u.at, v); break;
        case gl.FLOAT_VEC4: gl.uniform4fv(u.at, v); break;
      }
    }
    if (dst && !keep && !rects) gl.invalidateFramebuffer(gl.FRAMEBUFFER, [gl.COLOR_ATTACHMENT0]);
    if (!rects) { gl.drawArrays(gl.TRIANGLES, 0, 3); return; }
    gl.enable(gl.SCISSOR_TEST);
    for (const r of rects) { gl.scissor(...r); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    gl.disable(gl.SCISSOR_TEST);
  }

  clear(t) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  // Unitary 2D FFT of src. two = two complex fields packed in RGBA. gap = uniforms for a transfer function that
  // multiplies the result. Scratch textures are named by size; src may be one of them.
  // rows / cols: optional spans [[start, count], ...]: rows holding data, and columns wanted in the result.
  fft(src, { sign = -1, two = false, dst = null, gap = null, rows = null, cols = null } = {}) {
    const { w, h } = src, fmt = two ? this.RGBA : this.RG, id = `fft${two ? 2 : 1}:${w}x${h}`;
    const a = this.get(id + 'a', w, h, fmt), b = this.get(id + 'b', w, h, fmt);
    const passes = [];
    for (const [axis, len] of [[0, w], [1, h]]) {
      let ns = 1;
      for (const r of radices(len)) { passes.push({ axis, len, ns, r }); ns *= r; }
    }
    const rects = [rows?.map(([y, k]) => [0, y, w, k]), cols?.map(([x, k]) => [x, 0, k, h])];
    if (rows) for (const t of [a, b]) if (t !== src) this.clear(t);
    let cur = src;
    passes.forEach(({ axis, len, ns, r }, i) => {
      const last = i === passes.length - 1, g = last && gap;
      const out = last && dst ? dst : cur === a ? b : a;
      const p = this.program(`fft${r}${two}${!!g}`, () => fftSource(r, two, !!g));
      this.run(p, out, { uIn: cur, uAxis: axis, uStride: len / r, uNs: ns, uSign: sign, ...(g || {}) }, w, h,
        { rects: rects[axis] });
      cur = out;
    });
    return cur;
  }

  readFloat(t, w = t.w, h = t.h) {
    const gl = this.gl, out = new Float32Array(w * h * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, out);
    return out;
  }

  // Wait for the GPU by reading one pixel. For benchmarks only.
  finish() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
  }
}

export function radices(n) {
  let b = Math.log2(n);
  if (!Number.isInteger(b)) throw new Error(`Grid size ${n} is not a power of two.`);
  const out = [];
  while (b > 4 || b === 3) { out.push(8); b -= 3; }
  while (b >= 2) { out.push(4); b -= 2; }
  if (b) out.push(2);
  return out;
}

function fftSource(r, two, gap) {
  const T = two ? 'vec4' : 'vec2', mul = two ? 'cmul2' : 'cmul', sw = two ? '' : '.xy';
  const x = (i) => `X(${i})`, m = (a, w) => `${mul}(${a}, ${w})`;
  const sum = {
    2: `${x(0)} + ${m(x(1), 'w1')}`,
    4: `${x(0)} + ${m(x(2), 'w2')} + ${m(`${x(1)} + ${m(x(3), 'w2')}`, 'w1')}`,
    8: `${x(0)} + ${m(x(4), 'w4')} + ${m(`${x(2)} + ${m(x(6), 'w4')}`, 'w2')}
      + ${m(`${x(1)} + ${m(x(5), 'w4')} + ${m(`${x(3)} + ${m(x(7), 'w4')}`, 'w2')}`, 'w1')}`,
  }[r];
  return `
uniform sampler2D uIn;
uniform int uAxis, uStride, uNs;
uniform float uSign;
${gap ? GAP : ''}
out vec4 o;
ivec2 base, stp;
${T} X(int i) { return texelFetch(uIn, base + i * stp, 0)${sw}; }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int k = uAxis == 0 ? p.x : p.y, m = uNs * ${r}, kk = k & (m - 1);
  int j = (k / m) * uNs + (k & (uNs - 1));
  base = uAxis == 0 ? ivec2(j, p.y) : ivec2(p.x, j);
  stp = uAxis == 0 ? ivec2(uStride, 0) : ivec2(0, uStride);
  vec2 w1 = cis(uSign * float(kk) / float(m)), w2 = cmul(w1, w1), w4 = cmul(w2, w2);
  ${T} s = (${sum}) * ${(1 / Math.sqrt(r)).toFixed(9)};
  ${gap ? `s = ${mul}(s, cis(-uSign * gapTurns(p))) * gapEnvelope(p);` : ''}
  o = store(${two ? 's' : 'vec4(s, 0., 1.)'});
}`;
}

// ---------- physics helpers ----------

// Fused silica, Malitson 1965 Sellmeier equation, wavelength in um.
export function silicaIndex(wl) {
  const w = wl * wl;
  return Math.sqrt(1 + 0.6961663 * w / (w - 0.0684043 ** 2) + 0.4079426 * w / (w - 0.1162414 ** 2)
    + 0.8974794 * w / (w - 9.896161 ** 2));
}

// Uniforms for one gap: layers of [thickness um, "air" | "silica"].
export function gapUniforms(layers, extra, wl, n, dx) {
  const all = extra ? [...layers, [extra, 'air']] : layers;
  if (all.length > 4) throw new Error('A gap can have at most three layers.');
  const v = new Float32Array(8);
  all.forEach(([d, mat], i) => { v[2 * i] = d; v[2 * i + 1] = (mat === 'air' ? 1 : silicaIndex(wl)) / wl; });
  return { uLayer: v, uLayers: all.length, uDf: 1 / (n * dx), uN: n, uGapRot: [1, 0], uGapPix: 0 };
}

export function aperturePower(n) {
  let s = 0;
  const r2 = (n / 2) ** 2;
  for (let i = 0; i < n; i++) {
    const c = i + 0.5 - n / 2;
    s += 2 * Math.floor(Math.sqrt(Math.max(0, r2 - c * c)) + 0.5);
  }
  return s;
}

// Approximate display colour of a laser line; 532 nm maps to the reference green of the project.
export function laserColor(wl) {
  const pts = [[0.4, 90, 0, 200], [0.44, 50, 40, 255], [0.48, 0, 160, 255], [0.505, 0, 255, 150], [0.532, 30, 255, 60],
    [0.56, 160, 255, 30], [0.59, 255, 200, 20], [0.62, 255, 80, 20], [0.65, 255, 25, 20], [0.7, 200, 0, 10]];
  const x = Math.min(0.7, Math.max(0.4, wl));
  const i = Math.max(1, pts.findIndex((p) => p[0] >= x)), a = pts[i - 1], b = pts[i], t = (x - a[0]) / (b[0] - a[0]);
  return [1, 2, 3].map((k) => (a[k] + (b[k] - a[k]) * t) / 255);
}

function bessel0(x) {
  let s = 1, t = 1;
  for (let k = 1; k < 40; k++) { t *= (x / 2 / k) ** 2; s += t; }
  return s;
}

// Kaiser low-pass for decimation by m, 60 dB, passing |f| <= pass / m cycles per sample. Taps sum to m.
function lowpass(m, pass) {
  if (m === 1) return [1];
  const len = Math.min(MAX_TAPS, 2 * Math.ceil((3.65 * m) / (1 - 2 * pass) / 2)), beta = 5.65;
  const h = Array.from({ length: len }, (_, i) => {
    const t = i - (len - 1) / 2;
    return (Math.sin((Math.PI * t) / m) / (Math.PI * t)) * bessel0(beta * Math.sqrt(1 - ((2 * t) / len) ** 2));
  });
  const s = h.reduce((a, b) => a + b, 0);
  return h.map((v) => (v * m) / s);
}

const MAX_TAPS = 96, KERNEL_BETA = 9.2;

// Fourier transform of the interpolation kernel exp(beta (sqrt(1 - (t/2)^2) - 1)), |t| < 2, at j / len.
function rolloff(len, used) {
  const out = new Float32Array(len).fill(1), q = 200;
  for (let j = 0; j <= Math.min(used, len / 2); j++) {
    let s = 0;
    for (let i = 0; i < q; i++) {
      const t = ((i + 0.5) / q) * 2;
      s += Math.exp(KERNEL_BETA * (Math.sqrt(1 - (t / 2) ** 2) - 1)) * Math.cos((TAU * j * t) / len);
    }
    s *= 4 / q;
    if (j < len) out[j] = 1 / s;
    if (j) out[len - j] = 1 / s;
  }
  return out;
}

// ---------- shaders ----------

const plateSource = (first) => `
${first ? '' : 'uniform sampler2D uIn;'}
uniform sampler2D uPlate;
uniform int uP, uN;
uniform vec2 uRot, uShift;   // cos, sin; shift in um
uniform float uDx, uPitch, uTurns;  // uTurns: turns of phase for a level of 256
uniform float uLevelStep;  // spacing of the etched levels; Safari decodes grey pictures with errors of one level
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 c = vec2(p) + .5 - float(uN) / 2.;
  if (dot(c, c) > float(uN) * float(uN) / 4.) { o = vec4(0., 0., 0., 1.); return; }
  vec2 e = vec2(1., 0.);
  if (uTurns != 0.) {
    vec2 r = c * uDx - uShift;
    vec2 q = vec2(uRot.x * r.x + uRot.y * r.y, -uRot.y * r.x + uRot.x * r.y) / uPitch + float(uP) / 2.;
    float lev = floor(texelFetch(uPlate, clamp(ivec2(floor(q)), 0, uP - 1), 0).r * 255. + .5);
    lev = floor(lev / uLevelStep + .5) * uLevelStep;
    e = cis(lev / 256. * uTurns);
  }
  ${first ? '' : 'e = cmul(e, texelFetch(uIn, p, 0).xy);'}
  o = store(vec4(e, 0., 1.));
}`;

// Shift to the region centre, low-pass, decimate along one axis.
const decimateSource = () => `
uniform sampler2D uIn;
uniform vec2 uTap[${MAX_TAPS}];
uniform int uTaps, uM, uAxis, uN, uMargin;
uniform float uFreq;  // carrier in turns per sample
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int j = (uAxis == 0 ? p.x : p.y) - uMargin, x0 = j * uM + (uM - uTaps) / 2;
  vec2 s = vec2(0.);
  for (int t = 0; t < uTaps; t++) {
    int x = x0 + t;
    if (x < 0 || x >= uN) continue;
    s += cmul(texelFetch(uIn, uAxis == 0 ? ivec2(x, p.y) : ivec2(p.x, x), 0).xy, uTap[t]);
  }
  o = store(vec4(cmul(s, cis(-uFreq * ((float(j) + .5) * float(uM) - float(uN) / 2.))), 0., 1.));
}`;

const padSource = () => `
uniform sampler2D uIn, uRollX, uRollY;
uniform ivec2 uSize, uHave;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 j = ivec2(p.x < uSize.x / 2 ? p.x : p.x - uSize.x, p.y < uSize.y / 2 ? p.y : p.y - uSize.y) + uHave / 2;
  bool ok = all(greaterThanEqual(j, ivec2(0))) && all(lessThan(j, uHave));
  float g = texelFetch(uRollX, ivec2(p.x, 0), 0).r * texelFetch(uRollY, ivec2(p.y, 0), 0).r;
  o = ok ? store(vec4(texelFetch(uIn, j, 0).xy * g, 0., 1.)) : vec4(0., 0., 0., 1.);
}`;

const wallSource = () => `
uniform sampler2D uIn;
uniform ivec2 uSize;     // FFT size
uniform bvec2 uSmooth;   // interpolate along this axis
uniform vec4 uMap;       // bin = uMap.xy + uMap.zw * (pixel + .5), pixel row 0 at the top of the wall
uniform vec4 uWall;      // wall position in design units, same mapping
uniform int uSS;
uniform float uScale, uEnvelope;
uniform vec2 uRot;
out vec4 o;
float ker(float t) { float z = t * .5; return abs(z) < 1. ? exp(${KERNEL_BETA.toFixed(2)} * (sqrt(1. - z * z) - 1.)) : 0.; }
vec2 fetch(ivec2 q) { return texelFetch(uIn, q & (uSize - 1), 0).xy; }
float point(vec2 k) {
  ivec2 b = ivec2(floor(k)) - 1;
  vec4 wx, wy;
  for (int i = 0; i < 4; i++) { wx[i] = ker(k.x - float(b.x + i)); wy[i] = ker(k.y - float(b.y + i)); }
  if (!uSmooth.x) { b.x = int(floor(k.x + .5)); wx = vec4(1., 0., 0., 0.); }
  if (!uSmooth.y) { b.y = int(floor(k.y + .5)); wy = vec4(1., 0., 0., 0.); }
  vec2 s = vec2(0.);
  for (int j = 0; j < (uSmooth.y ? 4 : 1); j++) for (int i = 0; i < (uSmooth.x ? 4 : 1); i++)
    s += wx[i] * wy[j] * fetch(b + ivec2(i, j));
  return dot(s, s);
}
void main() {
  vec2 p = floor(gl_FragCoord.xy);
  float s = 0.;
  for (int j = 0; j < uSS; j++) for (int i = 0; i < uSS; i++) {
    vec2 q = p + (vec2(i, j) + .5) / float(uSS);
    vec2 a = (uWall.xy + uWall.zw * q) * uEnvelope;
    vec2 c = vec2(sinc(dot(uRot, a)), sinc(dot(vec2(-uRot.y, uRot.x), a)));
    s += point(uMap.xy + uMap.zw * q) * c.x * c.x * c.y * c.y;
  }
  // amplitude relative to a white pixel: near 1 in the picture, and in range for 16-bit floats from dark to zero order
  o = store(vec4(sqrt(s * uScale / float(uSS * uSS))));
}`;

const toneSource = () => `
uniform sampler2D uIn;
uniform vec3 uTint;
uniform float uGain, uGamma;
uniform bool uRGB;
uniform int uH;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 i = texelFetch(uIn, ivec2(p.x, uH - 1 - p.y), 0).rgb;
  i *= i * uGain;
  if (uRGB) { o = vec4(pow(min(i, 1.), vec3(1. / uGamma)), 1.); return; }
  float over = .6 * (1. - exp(-max(i.r - 1., 0.) * .25));
  o = vec4(mix(uTint, vec3(1.), over) * pow(min(i.r, 1.), 1. / uGamma), 1.);
}`;

// ---------- engine ----------

export class Engine {
  // maxGrid: largest FFT side allowed. lite: one sample per plate pixel (phones). precision: 'auto' | 'half'.
  // envelope: false gives the bare sampled model, for comparison with the Python model at sub = 2.
  constructor({ maxGrid = 2048, lite = false, precision = 'auto', envelope = true, canvas = null, onlost = null, onrestored = null } = {}) {
    this.canvas = canvas || (typeof document === 'undefined' ? new OffscreenCanvas(16, 16) : document.createElement('canvas'));
    this.maxGrid = maxGrid;
    this.lite = lite;
    this.envelope = envelope;
    this.gpu = new GPU(this.canvas, { precision });
    this.precision = this.gpu.precision;
    this.lost = false;
    this.stats = { ms: 0, grid: 0, fft: 0, mbytes: 0, lite, precision: this.precision, cached: false };
    this.view = { u0: -96, u1: 96, v0: 24, v1: 152, width: 384, height: 256, exposure: 1, gamma: 2.2, supersample: 0 };
    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.lost = true;
      this.shown = null;
      if (!this.disposed) onlost?.();
    });
    this.canvas.addEventListener('webglcontextrestored', () => {
      this.gpu.init();
      this.lost = false;
      if (this.reel) { this.upload(); this.render(); }
      onrestored?.();
    });
  }

  // Fetch and load a published reel folder.
  async loadUrl(url) {
    const base = url.replace(/\/?$/, '/');
    const get = async (f) => {
      const r = await fetch(base + f);
      if (!r.ok) throw new Error(`Could not load ${f} (${r.status}).`);
      return r;
    };
    const reel = await (await get('reel.json')).json();
    const images = await Promise.all(reel.angles[0].map(async (_, i) =>
      createImageBitmap(await (await get(`plate${i}.png`)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })));
    await this.load(reel, images);
    return reel;
  }

  // images: per plate an ImageBitmap, image element, canvas, or Uint8Array of P x P levels. Keep bitmaps open:
  // they are uploaded again after a lost graphics context.
  async load(reel, images) {
    const o = reel.optics, p = o.pixels;
    if (images.length !== o.gaps.length + 1) throw new Error(`Expected ${o.gaps.length + 1} plates, got ${images.length}.`);
    images.forEach((im, i) => {
      const n = im.length ?? (im.naturalWidth || im.width) * (im.naturalHeight || im.height);
      if (n !== p * p) throw new Error(`Plate ${i} is not ${p} x ${p} pixels.`);
    });
    const lim = Math.min(this.maxGrid, this.gpu.maxTexture);
    if (p > lim) throw new Error(`These plates need a ${p}-point grid; this device allows ${lim}.`);
    this.reel = reel;
    this.images = images;
    this.sub = this.lite || 2 * p > lim ? 1 : 2;
    this.n = p * this.sub;
    this.dx = o.pitch_um / this.sub;
    this.power = aperturePower(this.n);
    this.state = {
      angles: [...reel.angles[0]], shift: images.map(() => [0, 0]), extraGap: 0, wavelength: null,
      present: images.map(() => true), etch: 1,
    };
    this.gpu.drop('');
    this.shown = null;
    this.upload();
  }

  upload() {
    const { gl } = this.gpu, p = this.reel.optics.pixels;
    this.plates?.forEach((t) => gl.isTexture(t.tex) && this.gpu.free(t));
    this.rolls?.forEach((t) => gl.isTexture(t.tex) && this.gpu.free(t));
    this.rolls = new Map();
    this.plates = this.images.map((im) => {
      const raw = ArrayBuffer.isView(im), t = this.gpu.texture(p, p, gl.R8, raw ? im : null);
      if (!raw) {
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RED, gl.UNSIGNED_BYTE, im);
      }
      return t;
    });
  }

  setLite(lite) {
    if (lite === this.lite) return;
    this.lite = lite;
    const s = this.state;
    if (this.reel) { this.load(this.reel, this.images); this.state = s; }
  }

  set(s) { Object.assign(this.state, s); }

  // Wavelengths rendered now: three for a colour reel, one otherwise or when a single laser is forced.
  lasers() {
    const o = this.reel.optics, w = this.state.wavelength;
    return w ? [w] : o.colors_um?.length ? o.colors_um : [o.wavelength_um];
  }

  // Field right after the last plate for one wavelength. Reuses the field that reaches the first changed plate.
  field(c, wl) {
    const g = this.gpu, o = this.reel.optics, s = this.state, n = this.n, last = this.plates.length - 1;
    const turns = o.waves * s.etch * (o.wavelength_um / wl) * (silicaIndex(wl) - 1) / (silicaIndex(o.wavelength_um) - 1);
    const keys = [`${wl}`];
    for (let q = 0; q <= last; q++) {
      keys.push(`${keys[q]}|${s.present[q] ? [s.angles[q], s.shift[q], turns] : 'blank'}|${q < last ? s.extraGap : ''}`);
    }
    const exit = g.get('exit', n, n, g.RG);
    if (exit.key === keys[last + 1]) { this.stats.cached = true; return exit; }
    const name = (q) => `enter${c}:${q}`;
    let q = last;
    while (q > 0 && g.pool.get(name(q))?.key !== keys[q]) q--;
    let e = q ? g.pool.get(name(q)) : null;
    for (; q <= last; q++) {
      const out = q === last ? exit : g.get(`fft1:${n}x${n}a`, n, n, g.RG);
      g.run(g.program(`plate${!e}`, () => plateSource(!e)), out, {
        uIn: e, uPlate: this.plates[q], uP: o.pixels, uN: n, uDx: this.dx, uPitch: o.pitch_um,
        uRot: [Math.cos(s.angles[q]), Math.sin(s.angles[q])], uShift: s.shift[q], uTurns: s.present[q] ? turns : 0,
        uLevelStep: ArrayBuffer.isView(this.images[q]) ? 1 : 256 / (this.reel.metrics?.relief_levels || 256),
      });
      if (q < last) {
        const gap = gapUniforms(o.gaps[q], s.extraGap, wl, n, this.dx);
        if (this.envelope && q === 0 && s.present[q]) { gap.uGapPix = this.dx; gap.uGapRot = [Math.cos(s.angles[q]), Math.sin(s.angles[q])]; }
        const spec = g.fft(out, { gap });
        e = g.get(name(q + 1), n, n, g.RG);
        g.fft(spec, { sign: 1, dst: e });
        e.key = keys[q + 1];
      }
    }
    exit.key = keys[last + 1];
    return exit;
  }

  roll(len, used) {
    const id = `${len}:${used}`;
    if (!this.rolls.has(id)) {
      const v = used ? rolloff(len, used) : new Float32Array(len).fill(1);
      this.rolls.set(id, this.gpu.texture(len, 1, this.gpu.gl.R32F, v));
    }
    return this.rolls.get(id);
  }

  // Per axis: decimation, FFT length and filter for a region centred at mid with half-width half (wall units).
  axis(mid, half, ratio) {
    const n = this.n, hw = half * ratio + 2;
    let m = 8;
    while (m > 1 && (hw * m) / n > (m > 2 ? 0.3 : 0.42)) m /= 2;
    while (n / m < 64 && m > 1) m /= 2;
    const len = Math.min((2 * n) / m, Math.max(this.maxGrid, n)), smooth = len > n / m;
    const freq = (mid * ratio) / n, taps = lowpass(m, (hw * m) / n), v = new Float32Array(2 * MAX_TAPS);
    const margin = m > 1 ? Math.ceil(taps.length / 2 / m) : 0, have = n / m + 2 * margin;
    taps.forEach((h, t) => {
      const a = -TAU * freq * (t - (taps.length - 1) / 2);
      v[2 * t] = h * Math.cos(a);
      v[2 * t + 1] = h * Math.sin(a);
    });
    return { m, margin, have, len, smooth, freq, taps: v, count: taps.length, binsPerUnit: (ratio * len * m) / n };
  }

  render(view = {}) {
    if (this.lost || this.gpu.gl.isContextLost()) return false;
    if (!this.reel) throw new Error('No reel loaded.');
    Object.assign(this.view, view);
    const V = this.view, g = this.gpu, gl = g.gl, o = this.reel.optics, n = this.n, t0 = performance.now();
    const w = Math.max(1, Math.round(V.width)), h = Math.max(1, Math.round(V.height));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.stats.cached = false;
    const wall = g.get(`wall:${w}x${h}`, w, h, g.RGBA), list = this.lasers(), white = this.reel.white || 1;
    this.shown = { wall, white, lasers: list.length };
    const mu = (V.u0 + V.u1) / 2, mv = (V.v0 + V.v1) / 2, du = (V.u1 - V.u0) / w, dv = (V.v1 - V.v0) / h;
    const pix = Math.max(du, dv), ss = V.supersample || (pix > 0.75 ? Math.min(4, Math.ceil(pix / 0.5)) : 1);
    list.forEach((wl, c) => {
      const e = this.field(c, wl), ratio = o.wavelength_um / wl;
      const X = this.axis(mu, (V.u1 - V.u0) / 2, ratio), Y = this.axis(mv, (V.v1 - V.v0) / 2, ratio);
      const dec = g.program('decimate', decimateSource);
      const a = g.get(`decx:${X.have}`, X.have, n, g.RG), b = g.get(`decy:${X.have}x${Y.have}`, X.have, Y.have, g.RG);
      const part = (A, axis) => ({ uTap: A.taps, uTaps: A.count, uM: A.m, uAxis: axis, uN: n, uMargin: A.margin, uFreq: A.freq });
      g.run(dec, a, { uIn: e, ...part(X, 0) });
      g.run(dec, b, { uIn: a, ...part(Y, 1) });
      const pad = g.get('fft1:' + X.len + 'x' + Y.len + 'a', X.len, Y.len, g.RG);
      if (pad === e) throw new Error('internal: scratch clash');
      g.run(g.program('pad', padSource), pad, {
        uIn: b, uSize: [X.len, Y.len], uHave: [X.have, Y.have],
        uRollX: this.roll(X.len, X.smooth ? X.have / 2 : 0), uRollY: this.roll(Y.len, Y.smooth ? Y.have / 2 : 0),
      });
      const kx = X.binsPerUnit, ky = Y.binsPerUnit;
      const hr = Math.ceil(Y.have / 2), hc = Math.ceil((V.u1 - mu) * kx) + 3;
      const f = g.fft(pad, {
        rows: 2 * hr < Y.len ? [[0, hr], [Y.len - hr, hr]] : null,
        cols: 2 * hc < X.len ? [[0, hc], [X.len - hc, hc]] : null,
      });
      gl.colorMask(list.length === 1 || c === 0, list.length === 1 || c === 1, list.length === 1 || c === 2, true);
      g.run(g.program('wall', wallSource), wall, {
        uIn: f, uSize: [X.len, Y.len], uSmooth: [X.smooth, Y.smooth], uSS: ss,
        uMap: [(V.u0 - mu) * kx, (V.v1 - mv) * ky, du * kx, -dv * ky],
        uWall: [V.u0, V.v1, du, -dv],
        uRot: [Math.cos(this.state.angles.at(-1)), Math.sin(this.state.angles.at(-1))],
        uEnvelope: this.envelope && this.state.present.at(-1) ? (Math.PI * ratio) / n : 0,
        uScale: (X.len * Y.len) / (this.power * n * n * white),
      }, w, h, { keep: c > 0 });
      gl.colorMask(true, true, true, true);
      this.stats.fft = Math.max(X.len, Y.len);
    });
    this.tone(wall, w, h, list);
    // two views may alternate without making textures anew; older sizes are given back
    for (const [k, count] of [['wall:', 2], ['decx:', 2], ['decy:', 2], ['fft1:', 6]]) g.trim(k, count);
    this.stats.grid = n;
    this.stats.mbytes = Math.round(g.bytes / 2 ** 20);
    this.time(t0);
    return true;
  }

  tone(wall, w, h, list) {
    const V = this.view;
    this.gpu.run(this.gpu.program('tone', toneSource), null, {
      uIn: wall, uH: h, uGain: V.exposure, uGamma: V.gamma,
      uRGB: list.length === 3, uTint: laserColor(list[0]),
    }, w, h);
  }

  // stats.ms: time from submission to GPU completion, polled without blocking (so it lags by a frame or so).
  time(t0) {
    if (this.fence) return;
    const gl = this.gpu.gl;
    this.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!this.fence) return;  // context lost
    gl.flush();
    const poll = () => {
      const s = this.lost ? gl.WAIT_FAILED : gl.clientWaitSync(this.fence, 0, 0);
      if (s === gl.TIMEOUT_EXPIRED) { setTimeout(poll, 1); return; }
      gl.deleteSync(this.fence);
      this.fence = null;
      if (s !== gl.WAIT_FAILED) this.stats.ms = performance.now() - t0;
    };
    setTimeout(poll, 0);
  }

  // Intensity of the last rendered region: width x height x lasers, row 0 at the top of the wall.
  readIntensity() {
    if (!this.shown) throw new Error('Nothing has been rendered yet.');
    const { wall: t, white, lasers: k } = this.shown, a = this.gpu.readFloat(t);
    const out = new Float32Array(t.w * t.h * k);
    for (let i = 0; i < t.w * t.h; i++) for (let c = 0; c < k; c++) out[i * k + c] = a[4 * i + c] ** 2 * white;
    return out;
  }

  dispose() {
    this.disposed = true;
    this.gpu.drop('');
    this.gpu.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}
