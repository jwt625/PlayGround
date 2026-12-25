// What does one plate alone give away? Four designs, same optics (256 pixels, 10 um gap, 8 words, window 96 x 32).
// usage: node attack.mjs [trials] [design name contains] ; writes attack.json or attack_<name>.json
import { open, URL0, words } from './lib.mjs';
import { writeFileSync } from 'fs';
const trials = +(process.argv[2] ?? 3);
const { b, p } = await open();
p.on('console', (m) => m.type() === 'log' && console.log(m.text()));
try {
  await p.goto(URL0 + 'scripts/keys/blank.html');
  const out = await p.evaluate(async ([src, trials, only]) => {
    const K = await import('/web/js/keys.js'), { Engine } = await import('/web/js/engine.js'), { Solver } = await import('/web/js/solver.js');
    const P = 256, k = 8, win = { w: 96, h: 32, cy: 40 }, gap = 10, spec = { ...K.SPEC, pixels: P, gap, win }, ang = K.anglesFor(k), cs = ang.map((a) => [Math.cos(a), Math.sin(a)]);
    const LIB = 'MEET ME AT THE OLD CLOCK TOWER MIDNIGHT RED DOOR SEVEN NORTH RIVER BRIDGE BRING MAPS NOBODY KNOWS TRAIN LEAVES PARIS SUNDAY WINTER GARDEN'.split(' ');
    const lib = eval(src)(LIB, 2, win), pick = (n) => { const o = [...LIB.keys()]; for (let i = o.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; } return o.slice(0, n); };
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length, sd = (a) => Math.sqrt(mean(a.map((v) => (v - mean(a)) ** 2)) * a.length / (a.length - 1));
    const corr = (x, y) => { const n = x.length; let a=0,b=0,aa=0,bb=0,ab=0; for (let i=0;i<n;i++){a+=x[i];b+=y[i];aa+=x[i]**2;bb+=y[i]**2;ab+=x[i]*y[i];} return (ab-a*b/n)/Math.sqrt((aa-a*a/n)*(bb-b*b/n)); };
    // solver with chosen plates held fixed and a cryptographic start
    class Held extends Solver {
      constructor(o, plates, held) {
        super(o);
        this.held = held;
        plates.forEach((v, q) => { if (!v) return; const f = new Float32Array(P * P * 4); v.forEach((x, i) => { f[4 * i] = x / 256; });
          this.gpu.free(this.state[q][0]); this.state[q][0] = this.gpu.texture(P, P, this.gpu.gl.RGBA32F, f); });
      }
      step() { const r = super.step(); this.held.forEach((h, q) => h && this.state[q].reverse()); return r; }
    }
    const solve = async (o, plates, held) => { const s = plates ? new Held(o, plates, held) : new Solver(o); const r = await s.run(null, 1e9), pl = s.getPlates(); s.dispose(); return { corr: r.corr, plates: pl }; };
    const base = (T, iters = 120) => ({ pixels: P, targets: T, win, gapUm: gap, iters });
    const eng = new Engine();
    const show = async (pl, present = [true, true]) => { await eng.load(K.reelOf(spec, k), pl); eng.set({ present });
      return ang.map((a) => { eng.set({ angles: [0, a] }); eng.render({ u0: -48, u1: 48, v0: 24, v1: 56, width: 192, height: 64, supersample: 1 }); return eng.readIntensity(); }); };
    // assumed light at the plates for every library word: the solver's public smooth wall phase
    const N = [], M = P * P;
    for (let i = 0; i < M; i++) if (((i % P) + .5 - 128) ** 2 + (Math.floor(i / P) + .5 - 128) ** 2 <= 128 ** 2) N.push(i);
    const field = (T) => { const W = win.w, H = win.h, hr = new Float64Array(H * P), hi = new Float64Array(H * P), g = [new Float32Array(M), new Float32Array(M)];
      for (let j = 0; j < H; j++) { const v = win.cy + 16 - j - .5; for (let x = 0; x < P; x++) for (let i = 0; i < W; i++) { const u = i + .5 - 48, a = Math.sqrt(T[(2 * j) * 192 + 2 * i]);
        if (!a) continue; const t = 2 * Math.PI * (.35 * (u * u / W + (v - win.cy) ** 2 / H) + u * (x + .5 - 128) / P); hr[j * P + x] += a * Math.cos(t); hi[j * P + x] += a * Math.sin(t); } }
      for (let y = 0; y < P; y++) for (let j = 0; j < H; j++) { const t = 2 * Math.PI * (win.cy + 16 - j - .5) * (y + .5 - 128) / P, c = Math.cos(t), s = Math.sin(t);
        for (let x = 0; x < P; x++) { const a = hr[j * P + x], b = hi[j * P + x]; g[0][y * P + x] += a * c - b * s; g[1][y * P + x] += a * s + b * c; } }
      return g; };
    const G = lib.map(field);
    // Pixel reuse: a pixel q of the missing plate meets pixel x_f of the known plate at position f. Its random phase cancels in
    // known(x_f) conj(known(x_f')), which leaves light(word f) conj(light(word f')). Score every pair of words from the list.
    const reuse = (plate, isB) => {
      const use = N.filter((_, i) => i % 2 === 0), n = use.length, at = [], lab = [];
      for (let f = 0; f < k; f++) { const [c, s] = cs[f], a = new Int32Array(n), l = new Int32Array(n);
        use.forEach((i, m) => { const x = (i % P) + .5 - 128, y = Math.floor(i / P) + .5 - 128;
          const X = isB ? c * x + s * y : c * x - s * y, Y = isB ? -s * x + c * y : s * x + c * y;
          const j = Math.min(P - 1, Math.max(0, Math.floor(Y + 128))) * P + Math.min(P - 1, Math.max(0, Math.floor(X + 128)));
          a[m] = j; l[m] = isB ? i : j; }); at.push(a); lab.push(l); }
      // rows: known plate at position f divided by the assumed light of word w
      const rows = at.map((a, f) => G.map((g) => { const r = new Float32Array(2 * n); let e = 0;
        for (let m = 0; m < n; m++) { const t = plate[a[m]] / 256 * 2 * Math.PI, c = Math.cos(t), s = Math.sin(t), gr = g[0][lab[f][m]], gi = g[1][lab[f][m]]; r[2 * m] = c * gr + s * gi; r[2 * m + 1] = s * gr - c * gi; e += gr * gr + gi * gi; }
        const q = 1 / Math.sqrt(e / n); for (let i = 0; i < r.length; i++) r[i] *= q; return r; }));
      const S = {}, L = G.length;
      for (let f = 0; f < k; f++) for (let h = f + 1; h < k; h++) { const t = new Float32Array(L * L);
        for (let a = 0; a < L; a++) for (let c = 0; c < L; c++) { const x = rows[f][a], y = rows[h][c]; let re = 0, im = 0; for (let m = 0; m < 2 * n; m += 2) { re += x[m] * y[m] + x[m + 1] * y[m + 1]; im += x[m + 1] * y[m] - x[m] * y[m + 1]; } t[a * L + c] = (re * re + im * im) / n; }
        S[f + ',' + h] = t; }
      return { total: (w) => { let s = 0; for (let f = 0; f < k; f++) for (let h = f + 1; h < k; h++) s += S[f + ',' + h][w[f] * L + w[h]]; return s; } };
    };
    const guess = (sc) => { let best = null, top = -1; // coordinate ascent over the word list, from several starts
      for (let r = 0; r < 12; r++) { const w = Array.from({ length: k }, () => Math.floor(Math.random() * lib.length)); let s = sc.total(w);
        for (let go = true; go;) { go = false; for (let f = 0; f < k; f++) for (let c = 0; c < lib.length; c++) { const old = w[f]; if (c === old) continue; w[f] = c; const t = sc.total(w); if (t > s + 1e-6) { s = t; go = true; } else w[f] = old; } }
        if (s > top) { top = s; best = [...w]; } } return best; };
    const designs = {
      'solver as shipped, fixed seed': async (T) => (await solve(base(T))),
      'solver, secret random start': async (T) => (await solve(base(T), [K.randomLevels(M), K.randomLevels(M)], [false, false])),
      'random Key A, Key B by solver': async (T) => (await solve(base(T), [K.randomLevels(M), K.randomLevels(M)], [true, false])),
      'one-time pad (used on the page)': async (T) => ({ plates: await K.makeKeys(T, spec) }),
    };
    const out = [];
    let start = null; // plates the fixed seed starts from: public knowledge
    { const s = new Solver(base(lib.slice(0, k))); start = s.getPlates(); s.dispose(); }
    const glass = new Uint8Array(M);
    for (const [name, make] of Object.entries(designs)) {
      if (!name.includes(only)) continue;
      const R = { name, pair: [], pictureOwn: [[], []], pictureOther: [[], []], words: [[], []], reuseZ: [[], []], seed: [[], []], fit: [[], []] };
      for (let t = 0; t < trials; t++) {
        const msg = pick(k), T = msg.map((i) => lib[i]), { plates } = await make(T);
        R.pair.push(mean((await show(plates)).map((I, f) => corr(I, T[f]))));
        for (const q of [0, 1]) {
          // 1. the wall behind this plate alone, against every word of the message at every angle
          const I = await show(q ? [glass, plates[1]] : [plates[0], glass], q ? [false, true] : [true, false]);
          const other = LIB.map((_, i) => i).filter((i) => !msg.includes(i));
          R.pictureOwn[q].push(...I.map((x) => Math.max(...msg.map((i) => corr(x, lib[i])))));
          R.pictureOther[q].push(...I.map((x) => Math.max(...other.slice(0, k).map((i) => corr(x, lib[i])))));
          // 2. the missing plate replaced by the solver's public start
          R.seed[q].push(mean((await show(q ? [start[0], plates[1]] : [plates[0], start[1]])).map((x, f) => corr(x, T[f]))));
          // 3. pixel reuse, with a 24-word list
          const sc = reuse(plates[q], !!q), own = sc.total(msg), decoy = Array.from({ length: 300 }, () => sc.total(pick(k)));
          R.reuseZ[q].push((own - mean(decoy)) / sd(decoy));
          R.words[q].push(guess(sc).filter((w, f) => w === msg[f]).length);
          // 4. optimise the missing plate for the true message and for others; does the true one fit better?
          const fit = async (m) => (await solve(base(m.map((i) => lib[i]), 60), q ? [K.randomLevels(M), plates[1]] : [plates[0], K.randomLevels(M)], q ? [false, true] : [true, false])).corr;
          const mine = await fit(msg), theirs = []; for (let d = 0; d < 5; d++) theirs.push(await fit(d < 3 ? pick(k) : [...msg].sort(() => Math.random() - .5)));
          R.fit[q].push([mine, mean(theirs), Math.max(...theirs)]);
        }
      }
      const r3 = (v) => v.map((x) => +x.toFixed(3));
      const row = { name, pair_corr: +mean(R.pair).toFixed(3) };
      for (const q of [0, 1]) row['AB'[q]] = { picture_best_corr_message_words: +mean(R.pictureOwn[q]).toFixed(3), picture_best_corr_other_words: +mean(R.pictureOther[q]).toFixed(3), picture_max: +Math.max(...R.pictureOwn[q]).toFixed(3),
        public_start_corr: r3(R.seed[q]), reuse_words_right_of_8: R.words[q], reuse_z: r3(R.reuseZ[q]), optimiser_true_fits_best: `${R.fit[q].filter((v) => v[0] > v[2]).length} of ${trials}, chance ${(trials / 6).toFixed(1)}`, optimiser_true_vs_decoy_mean_and_max: R.fit[q].map(r3) };
      console.log(JSON.stringify(row, null, 1)); out.push(row);
    }
    return out;
  }, [words, trials, process.argv[3] ?? '']);
  writeFileSync(new URL(`./attack${process.argv[3] ? '_' + process.argv[3] : ''}.json`, import.meta.url), JSON.stringify({ trials, out }, null, 1));
} finally { await b.close(); }
