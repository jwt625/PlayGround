// Real input on every experiment: mouse, touch, keyboard, all buttons, reduced motion.
// node scripts/input_check.mjs <first> <count>   or   node scripts/input_check.mjs <slug,slug>
// Needs PW (playwright index.js) and CH (headless Chromium). Run through scripts/slot.sh. SHOTS=folder saves a picture of each page with a finding.
import { readFileSync } from 'node:fs';
const { default: pw } = await import(process.env.PW);
const BASE = process.env.BASE ?? 'http://localhost:48650/', [a0 = '0', n0 = '15'] = process.argv.slice(2);
const all = JSON.parse(readFileSync(new URL('../web/x/index.json', import.meta.url))).map((e) => e.slug);
const slugs = /^\d+$/.test(a0) ? all.slice(+a0, +a0 + +n0) : a0.split(',').map((q) => all.find((s) => s.startsWith(q)) ?? q);
const b = await pw.chromium.launch({ executablePath: process.env.CH, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });

// runs in the page before its own scripts
const probe = () => {
  const T = window.__t = { bad: new Set(), raised: new Set(), cancel: 0, frame: 0 };
  const ft = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function (s, ...r) { const u = String(s).match(/.{0,12}10[\u2070\u00b9\u00b2\u00b3\u2074-\u207b]+|10\^.{0,4}/); if (u && T.raised.size < 4) T.raised.add(u[0]); if (/NaN|undefined|Infinity|\[object/.test(s)) T.bad.add('canvas: ' + s); return ft.call(this, s, ...r); };
  T.task = 0; try { new PerformanceObserver((l) => { if (T.on) for (const e of l.getEntries()) T.task = Math.max(T.task, e.duration); }).observe({ type: 'longtask' }); } catch { /* not offered */ }
  const raf = window.requestAnimationFrame;
  window.requestAnimationFrame = (f) => raf((t) => { const a = performance.now(); f(t); if (T.on) T.frame = Math.max(T.frame, performance.now() - a); });
  addEventListener('pointercancel', () => T.cancel++, true);
  T.state = () => [...document.querySelectorAll('#panel input,#stage input')].map((i) => (i.type === 'checkbox' ? i.checked : i.value)).concat([...document.querySelectorAll('[aria-pressed]')].map((q) => q.ariaPressed), [...document.querySelectorAll('.read b,td')].map((q) => q.textContent)).join('|');
  T.pixels = (i) => { const c = document.querySelectorAll('canvas')[i], o = document.createElement('canvas'); o.width = 160; o.height = 100; const g = o.getContext('2d', { willReadFrequently: true }); g.drawImage(c, 0, 0, 160, 100); return g.getImageData(0, 0, 160, 100).data.reduce((h, v) => (Math.imul(h, 31) + v) | 0, 7); };
  // places where a finger is meant to drag in every direction: the page stops the touch there
  T.held = (i) => { const c = document.querySelectorAll('canvas')[i], r = c.getBoundingClientRect(), hit = [], N = 24, M = 32; for (let a = 0; a < N; a++) for (let q = 0; q < M; q++) { const clientX = r.x + r.width * (a + 0.5) / N, clientY = r.y + r.height * (q + 0.5) / M, e = new TouchEvent('touchstart', { cancelable: true, touches: [new Touch({ identifier: 1, target: c, clientX, clientY })] }); c.dispatchEvent(e); if (e.defaultPrevented) hit.push([clientX, clientY]); } return { share: hit.length / N / M, at: hit.filter((h) => h[1] > 60 && h[1] < 800).sort((u, v) => u[0] - v[0])[Math.floor(hit.length / 2)] ?? null }; };
  T.text = () => { const m = document.body.innerText.match(/.{0,30}(NaN|undefined|Infinity|\[object).{0,20}/g); return [...T.bad, ...(m ?? [])]; };
};
const wait = (p, ms) => p.waitForTimeout(ms);
const mk = async (o) => { const c = await b.newContext(o); await c.addInitScript(probe); const p = await c.newPage(); p.setDefaultTimeout(4000); p.log = []; p.on('console', (m) => m.type() === 'error' && p.log.push('console: ' + m.text().slice(0, 160))); p.on('pageerror', (e) => p.log.push('error: ' + e.message.slice(0, 160))); return p; };
const desk = await mk({ viewport: { width: 1280, height: 900 } });
const phone = await mk({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 1 });
const calm = await mk({ viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce' });
const cdp = await phone.context().newCDPSession(phone);
const state = (p) => p.evaluate(() => __t.state());
const open = async (p, slug) => { p.log.length = 0; await p.goto(`${BASE}experiment.html?x=${slug}`, { waitUntil: 'load' }); await p.evaluate(() => localStorage.clear()); await p.waitForFunction(() => document.querySelectorAll('#stage canvas').length && document.querySelector('#pager a'), null, { timeout: 5000 }).catch(() => p.log.push('error: page did not start in 5 s')); await wait(p, 200); };
const canvases = (p) => p.evaluate(() => [...document.querySelectorAll('canvas')].map((c, i) => ({ i, grab: c.style.cursor === 'grab', name: c.getAttribute('aria-label') || '', role: c.getAttribute('role'), shown: c.clientWidth > 0 })).filter((c) => c.shown));
const box = (p, i) => p.evaluate((k) => { const c = document.querySelectorAll('canvas')[k]; c.scrollIntoView({ block: 'center', behavior: 'instant' }); const r = c.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; }, i);
const press = async (p, sel, pick) => { // one real click on each matching button
  const n = await p.evaluate((s) => document.querySelectorAll(s).length, sel); let changed = 0;
  for (let i = 0; i < n; i++) {
    const at = await p.evaluate(([s, k, re]) => { const e = document.querySelectorAll(s)[k]; if (!e || e.disabled || !e.offsetParent || (re && !new RegExp(re, 'i').test(e.textContent))) return null; e.scrollIntoView({ block: 'center', behavior: 'instant' }); const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2, t = document.elementFromPoint(x, y); return { x, y, hit: !!t && (t === e || e.contains(t)), name: e.textContent }; }, [sel, i, pick]);
    if (!at) continue;
    if (!at.hit) { p.log.push(`error: button "${at.name}" is covered`); continue; }
    const s = await state(p); await p.mouse.click(at.x, at.y); await wait(p, 25); if (await state(p) !== s) changed++;
  }
  return changed;
};
const randomClicks = async (p, ms, touch) => {
  const end = Date.now() + ms; let seed = 5; const r = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  while (Date.now() < end) {
    const q = await p.evaluate((u) => { const e = [...document.querySelectorAll('#panel button:not(.i),#panel input,#stage canvas')].filter((x) => !x.disabled && x.offsetParent), t = e[Math.floor(u * e.length)]; if (!t) return null; t.scrollIntoView({ block: 'center', behavior: 'instant' }); const k = t.getBoundingClientRect(); return [k.x, k.y, k.width, k.height]; }, r());
    if (!q) break; const x = q[0] + q[2] * (0.03 + 0.94 * r()), y = Math.max(2, Math.min(840, q[1] + q[3] * (0.03 + 0.94 * r())));
    touch ? await p.touchscreen.tap(x, y) : await p.mouse.click(x, y);
  }
};
const POINTS = [[0.5, 0.5], [0.25, 0.25], [0.7, 0.75]];

let total = 0, stage = '';
let beat = Date.now(); setInterval(() => { if (Date.now() - beat > 40000) { console.log(`HUNG ${stage}`); b.process?.()?.kill(); process.exit(2); } }, 1000).unref();
for (const slug of slugs) {
  const t0 = Date.now(), F = []; let note = '', at = ''; stage = slug; beat = Date.now(); const lap = (n) => { stage = slug + ' after ' + n; at += ` ${n} ${((Date.now() - t0) / 1000).toFixed(1)}`; };
  try {
    // mouse
    await open(desk, slug);
    const says = await desk.evaluate(() => /\bdrag/i.test(document.querySelector('.steps').innerText + [...document.querySelectorAll('figcaption')].map((f) => f.innerText).join(' ')));
    await press(desk, '#panel button:not(.i)', 'clear|undo|remove|delete|forget|start again|new ');
    let cs = await canvases(desk); const moves = new Set(), vertical = new Set();
    for (const c of cs) { if (c.role !== 'img' || c.name.length < 8) F.push(`canvas ${c.i} has no useful text alternative ("${c.name}")`); }
    const mouse = async (k) => { for (const c of cs) for (const [u, v] of c.grab ? POINTS.slice(0, k) : []) {
      const r = await box(desk, c.i), x = r.x + r.w * u, y = Math.max(5, Math.min(890, r.y + r.h * v)), s0 = await state(desk), p0 = await desk.evaluate((i) => __t.pixels(i), c.i);
      await desk.mouse.move(x, y); await desk.mouse.down(); const s1 = await state(desk); await desk.mouse.move(x, y + 25, { steps: 3 }); await desk.mouse.move(x, y + 50, { steps: 2 }); const s2 = await state(desk);
      await desk.mouse.move(x + 60, y + 50, { steps: 4 }); await desk.mouse.up(); await wait(desk, 20); const s3 = await state(desk);
      if (s0 !== s3 || s1 !== s2 || s2 !== s3) moves.add(c.i); else if (p0 !== await desk.evaluate((i) => __t.pixels(i), c.i)) moves.add(c.i + ' pixels'); if (s1 !== s2 && c.grab) vertical.add(c.i);
      const set = () => desk.evaluate(() => [...document.querySelectorAll('#panel input')].map((q) => q.value).join('|')), s4 = await set(); await desk.mouse.move(x - 30, y, { steps: 2 }); if (await set() !== s4 && await (async () => { const q = await set(); await wait(desk, 400); return q === await set(); })()) F.push(`canvas ${c.i} still follows the mouse after release`);
    } };
    await mouse(3);
    lap('mouse'); // keyboard
    await desk.evaluate(() => { scrollTo(0, 0); document.querySelector('header a').focus(); });
    const want = await desk.evaluate(() => [...document.querySelectorAll('#panel button,#panel input,#stage button,#stage input,#stage select')].filter((e) => !e.disabled && e.offsetParent).length); const seen = new Set();
    for (let i = 0; i < 90; i++) {
      await desk.keyboard.press('Tab');
      const e = await desk.evaluate(() => { const e = document.activeElement; if (!e || e === document.body) return null; e.dataset.k ??= String(Math.random()); const s = getComputedStyle(e), r = e.getBoundingClientRect(), lab = e.getAttribute('aria-label') || [...(e.labels ?? [])].map((l) => l.textContent).join(' ') || (e.tagName === 'BUTTON' ? e.textContent : ''); return { k: e.dataset.k, tag: e.tagName, type: e.type, in: !!e.closest('#panel,#stage'), ring: s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 1, name: lab.trim(), value: e.value, max: e.max, out: r.width === 0 || r.bottom < 0 || r.top > innerHeight }; });
      if (!e || seen.has(e.k)) break; if (!e.in) { continue; }
      seen.add(e.k); if (!e.ring) F.push(`no focus ring: ${e.name}`); if (!e.name) F.push(`no name: ${e.tag} ${e.type}`); if (e.out) F.push(`focused out of view: ${e.name}`);
      if (e.type === 'range') { const st = () => desk.evaluate(() => document.activeElement.value); await desk.keyboard.press('ArrowRight'); let v = await st(); if (v === e.value) { await desk.keyboard.press('ArrowLeft'); v = await st(); } if (v === e.value) F.push(`arrow keys do not move "${e.name}"`); }
    }
    const now = await desk.evaluate(() => [...document.querySelectorAll("#panel button,#panel input")].filter((e) => !e.disabled && e.offsetParent && !e.dataset.k).map((e) => e.textContent || e.type)); if (seen.size < want && now.length) F.push(`Tab does not reach: ${now}`);
    lap('keys'); // every button, then the clearing ones twice, then drags with data present, then random clicks
    await desk.evaluate(() => { __t.on = true; });
    await press(desk, '#panel button:not(.i),#stage button'); cs = await canvases(desk); await mouse(1);
    if (says && !moves.size) F.push('text says drag, but dragging changes nothing');
    await press(desk, '#panel button:not(.i)', 'clear|undo|remove|delete|forget|start again|new '); await press(desk, '#panel button:not(.i)', 'clear|undo|remove|delete|forget');
    await randomClicks(desk, 700);
    const d = await desk.evaluate(() => ({ raised: [...__t.raised, ...(document.querySelector('#panel').innerText.match(/.{0,12}10[\u2070\u00b9\u00b2\u00b3\u2074-\u207b]+|10\^.{0,4}/g) ?? []).slice(0, 3)], over: document.documentElement.scrollWidth - innerWidth, bad: __t.text(), frame: __t.frame, task: __t.task }));
    if (d.over > 0) F.push(`sideways overflow ${d.over} px at 1280`); F.push(...d.bad, ...desk.log.map((l) => 'desktop ' + l));
    if (F.length && process.env.SHOTS) await desk.screenshot({ path: `${process.env.SHOTS}/${slug}-d.png` });

    lap('buttons'); // touch
    await desk.goto('about:blank'); await calm.goto('about:blank'); // drawing in three pages at once starves the touch events
    await open(phone, slug); const f1 = F.length; cs = await canvases(phone); await phone.evaluate(() => { __t.on = true; });
    const touch = (type, x, y) => { let ok = false; return Promise.race([cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] }).then(() => { ok = true; }), wait(phone, 1500).then(() => { if (!ok) note += ` (no answer to ${type})`; })]); };
    const swipe = async (x, y, dx, dy) => { await phone.evaluate(() => { __t.cancel = 0; }); const s = await state(phone), y0 = await phone.evaluate(() => scrollY); await touch('touchStart', x, y); for (let k = 1; k <= 6; k++) { await touch('touchMove', x + dx * k / 6, y + dy * k / 6); await wait(phone, 8); } if (dy < -50) await wait(phone, 90); /* no fling */ await touch('touchEnd'); await wait(phone, dy < -50 ? 60 : 25); return { changed: await state(phone) !== s, ...(await phone.evaluate((q) => ({ scroll: Math.round(scrollY - q), cancel: __t.cancel }), y0)) }; };
    const pass = async () => { for (const c of cs) {
      let stuck = 0, across = 0, down = 0; const pts = POINTS.slice(0, c.grab ? 2 : 1);
      for (const [u, v] of pts) {
        let r = await box(phone, c.i); const x = r.x + r.w * u, y = (q) => Math.max(120, Math.min(720, q.y + q.h * v));
        if (c.grab) { const h = await swipe(x, y(r), x > 200 ? -90 : 90, 4); if (h.cancel || Math.abs(h.scroll) > 2) F.push(`touch: sideways drag on canvas ${c.i} at ${u},${v} is cancelled`); across += h.changed; r = await box(phone, c.i); }
        const a = await state(phone); await wait(phone, 40); const auto = a !== await state(phone);
        const w = await swipe(x, y(r), 3, -100); if (Math.abs(w.scroll) < 5) { stuck++; down += w.changed; } else if (c.grab && w.changed && !auto && await (async () => { const q = await state(phone); await wait(phone, 700); return q === await state(phone); })()) F.push(`touch: swiping the page over canvas ${c.i} changes a setting at ${u},${v}`);
      }
      const zone = () => phone.evaluate((i) => __t.held(i), c.i);
      if (c.grab) {
        await box(phone, c.i); let g = await zone();
        if (g.at) { const px = await phone.evaluate((i) => __t.pixels(i), c.i), up = await swipe(...g.at, 0, -40); await box(phone, c.i); g = await zone(); const dn = g.at ? await swipe(...g.at, 0, 45) : up; const same = px === await phone.evaluate((i) => __t.pixels(i), c.i); if (up.cancel || dn.cancel || Math.abs(up.scroll) > 2) F.push(`touch: dragging the mark up or down on canvas ${c.i} is cancelled`); if (!up.changed && !dn.changed && same) F.push(`touch: dragging the mark on canvas ${c.i} up or down does nothing`); note += ` mark ${Math.round(g.share * 100)}%`; if (g.share > 0.6) F.push(`touch: ${Math.round(g.share * 100)}% of canvas ${c.i} blocks scrolling`); }
        else if (vertical.has(c.i)) note += ' VERTICAL-SCROLLS';
      }
      if (stuck === pts.length && pts.length > 1 && c.name) note += ' (both swipes began on a mark)'; else if (stuck === pts.length) F.push(`touch: page cannot be swiped over canvas ${c.i}`);
      note += ` c${c.i}${c.grab ? ':drag' : ''} across ${across} down ${down} stuck ${stuck}/${pts.length}${vertical.has(c.i) ? ' VERT' : ''};`;
    } };
    await pass();
    { // sliders: a page swipe that starts on one leaves it alone, a sideways drag moves it
      const q = () => phone.evaluate(() => { const e = [...document.querySelectorAll('#panel input[type=range]')].find((x) => !x.disabled && x.offsetParent); if (!e) return null; e.scrollIntoView({ block: 'center', behavior: 'instant' }); const r = e.getBoundingClientRect(); return { x: r.x + r.width * (e.value - e.min > (e.max - e.min) / 2 ? 0.15 : 0.85), y: r.y + r.height / 2, v: e.value, mid: r.x + r.width / 2 }; });
      const a = await q(); if (a) { await swipe(a.x, a.y, 2, -100); const c = await q(); if (c.v !== a.v) F.push('touch: swiping the page from a slider changes it'); await swipe(c.x, c.y, (c.mid - c.x) / 2, 3); if ((await q()).v === c.v) F.push('touch: a slider does not follow a sideways drag'); await phone.touchscreen.tap(c.x, c.y); }
    }
    await press(phone, '#panel button:not(.i),#stage button'); await randomClicks(phone, 500, true);
    const m = await phone.evaluate(() => ({ over: Math.max(document.documentElement.scrollWidth, document.body.scrollWidth) - 390, bad: __t.text(), frame: __t.frame, task: __t.task, tiny: [...document.querySelectorAll('#panel button:not(.i)')].filter((e) => e.offsetParent && e.offsetHeight < 28).length }));
    if (m.over > 0) F.push(`sideways overflow ${m.over} px at 390`); if (m.tiny) F.push(`${m.tiny} buttons under 28 px high`); F.push(...m.bad.map((q) => 'phone ' + q), ...phone.log.map((l) => 'phone ' + l));
    if (F.length > f1 && process.env.SHOTS) await phone.screenshot({ path: `${process.env.SHOTS}/${slug}-m.png` });

    lap('touch'); // reduced motion
    await phone.goto('about:blank'); await open(calm, slug); const before = await state(calm), n = await press(calm, '#panel button:not(.i),#stage button'); await wait(calm, 250);
    if (!n && await state(calm) === before) await wait(calm, 1500);
    if (!n && await state(calm) === before) F.push('reduced motion: no button changes anything'); F.push(...(await calm.evaluate(() => __t.text())).map((q) => 'reduced motion ' + q), ...calm.log.map((l) => 'reduced motion ' + l));
    const fr = Math.max(d.frame, m.frame); if (fr > 50) F.push(`longest frame ${Math.round(fr)} ms`);
    note = `mouse moves [${[...moves]}]${note} frame ${Math.round(fr)} ms, longest task ${Math.round(Math.max(d.task, m.task))} ms, ${seen.size} controls by Tab${d.raised.length ? ', powers ' + d.raised.join(' ') : ''}`;
  } catch (e) { F.push('script: ' + e.message.split('\n')[0]); }
  total += F.length ? 1 : 0;
  console.log(`${F.length ? 'FAULT' : 'ok   '} ${slug} ${((Date.now() - t0) / 1000).toFixed(1)} s |${at} | ${note}`); for (const f of new Set(F)) console.log('      - ' + f);
}
console.log(`${slugs.length} pages, ${total} with findings`); await b.close();
