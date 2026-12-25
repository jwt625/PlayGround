// The pad itself, at full size: no pixel of A used twice, one fixed message over many key pairs, and a second Key A
// that makes the same Key B show another message.
import { open, URL0, words } from './lib.mjs';
import { writeFileSync } from 'fs';
const { b, p } = await open();
try {
  await p.goto(URL0 + 'scripts/keys/blank.html');
  const r = await p.evaluate(async ([src]) => {
    const K = await import('/web/js/keys.js'), { Engine } = await import('/web/js/engine.js'), P = 1024, k = 8, ang = K.anglesFor(k), M = P * P;
    const W1 = 'MEET AT THE OLD CLOCK TOWER AT MIDNIGHT'.split(' '), W2 = 'THE CAKE IS IN MY LEFT COAT POCKET'.split(' '), T1 = eval(src)(W1), T2 = eval(src)(W2);
    const { use, pair } = K.assign(P, ang), seen = new Uint8Array(M); let twice = 0, used = 0; use.forEach((f, i) => { if (f === 255) return; used++; if (seen[pair[i]]++) twice++; });
    const m1 = await K.messageLevels(T1, ang, use), m2 = await K.messageLevels(T2, ang, use);
    const chi = [[], []], match = [[], []], n = 200, pairs = []; let msgChi = 0;
    const chi2 = (v) => { const h = new Float64Array(256); let c = 0; use.forEach((f, i) => { if (f !== 255) { h[v[i]]++; c++; } }); return h.reduce((s, x) => s + (x - c / 256) ** 2 / (c / 256), 0); };
    // matched filter: attacker knows the exact message side and every rule, everything but the other key
    const filt = (v, m) => { let c = 0, s = 0; for (let i = 0; i < M; i++) if (use[i] !== 255) { const t = (v[i] - m[i]) * Math.PI / 128; c += Math.cos(t); s += Math.sin(t); } return (c * c + s * s) / used; };
    for (let t = 0; t < n; t++) { const [, B] = K.pad(m1, use, pair); chi[0].push(chi2(B)); match[0].push(filt(B, m1)); match[1].push(filt(B, m2)); }
    msgChi = chi2(m1);
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    const [A, B] = K.pad(m1, use, pair), A2 = K.randomLevels(M); for (let i = 0; i < M; i++) if (use[i] !== 255) A2[pair[i]] = (m2[i] - B[i]) & 255;
    const corr = (x, y) => { const n = x.length; let a=0,b=0,aa=0,bb=0,ab=0; for (let i=0;i<n;i++){a+=x[i];b+=y[i];aa+=x[i]**2;bb+=y[i]**2;ab+=x[i]*y[i];} return (ab-a*b/n)/Math.sqrt((aa-a*a/n)*(bb-b*b/n)); };
    const e = new Engine(), shots = [], run = async (pl, T, shot) => { await e.load(K.reelOf(K.SPEC, k), pl); const o = []; for (let f = 0; f < k; f++) { e.set({ angles: [0, ang[f]] }); e.render({ u0: -48, u1: 48, v0: 16, v1: 64, width: 192, height: 96, supersample: 1, exposure: 1e4 }); o.push(corr(e.readIntensity(), T[f])); } return +mean(o).toFixed(3); };
    return { pixelsUsed: used, usedTwice: twice, keys: n, chi2_KeyB_mean_expected_255: +mean(chi[0]).toFixed(1), chi2_message_side: Math.round(msgChi),
      matched_filter_true_message_expected_1: +mean(match[0]).toFixed(3), matched_filter_other_message_expected_1: +mean(match[1]).toFixed(3), standard_error: +(1 / Math.sqrt(n)).toFixed(3),
      corr_true_pair: await run([A, B], T1), corr_other_KeyA_same_KeyB_other_message: await run([A2, B], T2), corr_other_KeyA_with_true_message: await run([A2, B], T1) };
  }, [words]);
  console.log(JSON.stringify(r, null, 1)); writeFileSync(new URL('./padtest.json', import.meta.url), JSON.stringify(r, null, 1));
} finally { await b.close(); }
