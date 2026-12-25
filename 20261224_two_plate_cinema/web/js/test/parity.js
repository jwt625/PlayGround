// Compare the browser engine with reference intensities written by the Python model.
import { Engine } from '../engine.js';

export function compare(a, b) {
  let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, d = 0, m = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    sa += a[i]; sb += b[i]; saa += a[i] * a[i]; sbb += b[i] * b[i]; sab += a[i] * b[i];
    d = Math.max(d, Math.abs(a[i] - b[i])); m = Math.max(m, b[i]);
  }
  const corr = (sab - (sa * sb) / n) / Math.sqrt((saa - (sa * sa) / n) * (sbb - (sb * sb) / n));
  return { corr, power: sa / sb, maxError: d / m };
}

// meta: {frames, shape: [K, h, w, colors]}; ref: Float32Array of that shape.
export async function parity(url, meta, ref, options = {}) {
  const eng = new Engine(options), reel = await eng.loadUrl(url), o = reel.optics;
  const [, h, w, c] = meta.shape, size = h * w * c, out = [];
  meta.frames.forEach((f, i) => {
    eng.set({ angles: reel.angles[f] });
    eng.render({ u0: -o.win_w / 2, u1: o.win_w / 2, v0: o.win_cy - o.win_h / 2, v1: o.win_cy + o.win_h / 2, width: w, height: h });
    out.push({ frame: f, ...compare(eng.readIntensity(), ref.subarray(i * size, (i + 1) * size)) });
  });
  return { frames: out, stats: { ...eng.stats }, eng, reel };
}

// Mean time per frame with every frame waiting for the GPU, stepping through the film.
export function benchmark(eng, reel, view, count = 60) {
  for (let i = 0; i < 4; i++) { eng.set({ angles: reel.angles[i % reel.angles.length] }); eng.render(view); }
  eng.gpu.finish();
  const t = performance.now();
  for (let i = 0; i < count; i++) {
    eng.set({ angles: reel.angles[i % reel.angles.length] });
    eng.render(view);
    eng.gpu.finish();
  }
  return (performance.now() - t) / count;
}
