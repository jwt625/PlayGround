import { Bench, CLOTH, MARGIN, THROW, BEAM_HEIGHT } from './bench.js';
import { Engine, silicaIndex, laserColor } from './engine.js';
import { Solver } from './solver.js';

const $ = (s) => document.querySelector(s);
const TAU = Math.PI * 2, DEG = 180 / Math.PI;
const REELS = [['clock', 'Clock'], ['horse', 'Horse'], ['earth', 'Earth'], ['snow', 'Snow'], ['own', 'Your own']];
const PROJECTOR = 20; // angular magnification of the projector for a full size plate
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem('glass-cinema.' + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('glass-cinema.' + k, JSON.stringify(v)); } catch { /* storage off */ } },
};
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const phone = matchMedia('(max-width: 720px)'), calm = matchMedia('(prefers-reduced-motion: reduce)');
const params = new URLSearchParams(location.search), film = params.has('film');
const lite = !film && (matchMedia('(pointer: coarse)').matches || phone.matches || params.has('lite'));
const stage = $('#stage'), wallCanvas = $('#wall'), wallCtx = wallCanvas.getContext('2d', { alpha: false });

const S = {
  name: null, tab: null, reel: null, // name: film in the beam; tab: chosen button, ahead of name while loading or before words are computed
  images: [], view: 'bench', frame: 0, angles: [], present: [], shift: [], shiftSel: 1,
  playing: false, live: false, motion: 'step', jump: null,
};
const DEFAULTS = { speed: 1, dx: 0, dy: 0, gap: 0, etch: 100, wl: 532, exposure: 1, zoom: 1, white: false };
const C = { ...DEFAULTS };
let engine, bench, need = 0, raf = 0, timer = 0, settleTimer = 0, lastTick = 0, lastSettle = 0, loadId = 0;
const OPTICS = 1, SCENE = 2, UI = 4;

// ---------- drawing on demand ----------
function invalidate(what) {
  need |= what;
  if (!raf && !document.hidden && !film) raf = requestAnimationFrame(tick);
}

function tick(t) {
  raf = 0;
  if (!S.reel) { if (bench && need & SCENE && S.view === 'bench') bench.render(); need = 0; return; }
  advance(t);
  const n = need;
  need = 0;
  if (n & OPTICS) drawOptics();
  if (S.view === 'bench' && n & (OPTICS | SCENE)) bench.render();
  if (n & (OPTICS | UI)) drawPanel();
  if (S.view === 'plates' && n & (OPTICS | SCENE)) turnFigures();
  if (n & OPTICS) {
    clearTimeout(settleTimer);
    if (t - lastSettle > 1000) settle(); else settleTimer = setTimeout(settle, 160);
  }
}

function advance(t) {
  const rate = S.reel.fps * C.speed, dt = Math.min(Math.max(100, 1500 / rate), Math.max(0, t - lastTick));
  lastTick = t;
  if (S.jump) { // the movement runs through the real angles between two frames
    const j = S.jump, k = clamp((t - (j.t0 ??= t)) / j.ms, 0, 1), e = k * k * (3 - 2 * k);
    S.angles = j.from.map((a, i) => a + j.delta[i] * e);
    if (k >= 1) { S.jump = null; S.angles = framed(S.frame); }
    if (S.playing) S.acc = (S.acc || 0) + (rate * dt) / 1000; // the jump is part of the frame time
    invalidate(OPTICS);
    return;
  }
  if (S.live || !S.playing) return;
  const n = S.reel.angles.length;
  if (S.motion === 'cont') {
    S.frame = (S.frame + (rate * dt) / 1000) % n;
    S.angles = framed(S.frame);
    invalidate(OPTICS);
  } else {
    S.acc = (S.acc || 0) + (rate * dt) / 1000;
    if (S.acc >= 1) {
      const k = Math.floor(S.acc);
      S.acc -= k;
      goto((Math.round(S.frame) + k) % n, rate <= 2.5);
      need |= OPTICS;
    }
    // sleep until the next frame is due instead of spinning
    const wait = ((1 - S.acc) / rate) * 1000;
    clearTimeout(timer);
    if (wait > 60) timer = setTimeout(() => invalidate(UI), wait);
    else invalidate(UI);
  }
}

// plate angles at a fractional frame, turning the short way round
function framed(f) {
  const a = S.reel.angles, n = a.length, i = Math.floor(f) % n, k = f - Math.floor(f);
  return a[i].map((x, q) => x + wrap(a[(i + 1) % n][q] - x) * k);
}

function goto(f, animate = false) {
  S.frame = f;
  const to = framed(f);
  if (animate && !calm.matches) { // a longer way takes a little longer: 6 degrees in 0.4 s, 30 degrees in 0.8 s
    const delta = to.map((x, i) => wrap(x - S.angles[i])), far = Math.max(...delta.map(Math.abs)) * DEG;
    S.jump = { from: [...S.angles], delta, ms: Math.min(300 + 100 * Math.min(6, far / 6), S.playing ? 400 / (S.reel.fps * C.speed) : Infinity), t0: null };
  }
  else { S.angles = to; S.jump = null; }
  invalidate(OPTICS);
}

function nearest() {
  let best = 0, err = Infinity;
  S.reel.angles.forEach((a, i) => {
    const e = Math.max(...a.map((x, q) => Math.abs(wrap(x - S.angles[q]))));
    if (e < err) { err = e; best = i; }
  });
  return { best, err };
}

// ---------- optics ----------
// The projector is chosen so that one wall unit has the same size on the screen for every plate size.
const power = () => (PROJECTOR * optics().pixels) / 1024;
const unitMM = () => (PROJECTOR * 0.532 * THROW) / 4096;
const optics = () => S.reel.optics;
const isColor = () => optics().colors_um?.length > 0;

function engineState() {
  engine.set({
    angles: [...S.angles], present: [...S.present], shift: S.shift.map((s) => [...s]), extraGap: C.gap, etch: C.etch / 100,
    wavelength: isColor() || C.wl === 532 ? null : C.wl / 1000,
  });
}

// white screen: the picture plus its margin, in wall units
function board() {
  const o = optics(), w = o.win_w * (0.5 + MARGIN), h = o.win_h * (0.5 + MARGIN);
  return { u0: -w, u1: w, v0: o.win_cy - h, v1: o.win_cy + h };
}

function wallRegion() {
  const o = optics(), dpr = Math.min(devicePixelRatio || 1, lite ? 1.5 : 2);
  const width = Math.max(2, Math.round(stage.clientWidth * dpr)), height = Math.max(2, Math.round(stage.clientHeight * dpr));
  const s = Math.max((o.win_w * 1.14) / width, (o.win_h * 1.14) / height) * C.zoom;
  const k = clamp((C.zoom - 1) / 2.5, 0, 1), cv = o.win_cy * (1 - k * k * (3 - 2 * k));
  return { u0: (-s * width) / 2, u1: (s * width) / 2, v0: cv - (s * height) / 2, v1: cv + (s * height) / 2, width, height, s, dpr };
}

function drawOptics() {
  engineState();
  const o = optics();
  if (S.view === 'bench') {
    const u = unitMM(), view = { exposure: C.exposure, gamma: 2.2, supersample: 0 };
    // cloth behind the screen first, then the screen, both at one size so that the engine keeps its textures
    const half = Math.min(512, CLOTH.w / 2 / CLOTH.scale / u), v0 = -BEAM_HEIGHT / u, v1 = Math.min(512, (CLOTH.top - BEAM_HEIGHT) / CLOTH.scale / u);
    const b = board(), width = lite ? 900 : 1400, height = Math.max(360, Math.round((width * (b.v1 - b.v0)) / (b.u1 - b.u0)));
    // On black cloth the stray light is barely visible, so while things move it is refreshed twice a second only.
    const now = performance.now(), moving = S.playing || S.jump;
    S.strayOld = !film && !C.white && moving && now - (S.strayAt || 0) < 500;
    if (!S.strayOld) {
      engine.render({ ...view, u0: -half, u1: half, v0, v1, width, height });
      bench.setStray(engine.canvas, { z0: -half * u, z1: half * u, y0: v0 * u, y1: v1 * u });
      S.strayAt = now;
    }
    engine.render({ ...view, ...b, width, height });
    bench.setPicture(engine.canvas);
    bench.setAngles(S.angles);
  } else if (S.view === 'wall') {
    const r = wallRegion();
    engine.render({ ...r, exposure: C.exposure, gamma: 2.2, supersample: 0 });
    if (wallCanvas.width !== r.width || wallCanvas.height !== r.height) { wallCanvas.width = r.width; wallCanvas.height = r.height; }
    wallCtx.drawImage(engine.canvas, 0, 0);
    const css = r.s * r.dpr, x = (q) => (q - r.u0) / css, y = (q) => (r.v1 - q) / css;
    if (!C.white) { // black cloth around the screen: scale linear light by its reflectance, in display values
      const b = board(), X = (q) => ((q - r.u0) / r.s), Y = (q) => ((r.v1 - q) / r.s);
      wallCtx.beginPath();
      wallCtx.rect(0, 0, r.width, r.height);
      wallCtx.rect(X(b.u0), Y(b.v1), X(b.u1) - X(b.u0), Y(b.v0) - Y(b.v1));
      wallCtx.fillStyle = `rgba(0,0,0,${1 - CLOTH.rho ** (1 / 2.2)})`;
      wallCtx.fill('evenodd');
    }
    $('#marks').hidden = C.zoom < 1.2;
    $('#frameMark').hidden = !C.white;
    Object.assign($('#frameMark').style, { left: x(-o.win_w / 2) + 'px', top: y(o.win_cy + o.win_h / 2) + 'px', width: o.win_w / css + 'px', height: o.win_h / css + 'px' });
    Object.assign($('#zeroMark').style, { left: x(0) + 'px', top: y(0) + 'px' });
  }
}

// Slower readings, once things stand still or about once a second while they move.
function settle() {
  if (!S.reel || document.hidden || engine.lost) return;
  lastSettle = performance.now();
  const o = optics(), k = isColor() ? 3 : 1;
  engineState();
  if (S.warm) S.ms = engine.stats.ms;
  engine.render({ u0: -o.win_w / 2, u1: o.win_w / 2, v0: o.win_cy - o.win_h / 2, v1: o.win_cy + o.win_h / 2, width: o.win_w, height: o.win_h, exposure: C.exposure, gamma: 2.2, supersample: 2 });
  const a = engine.readIntensity(), sum = [0, 0, 0], shown = [0, 0, 0], g = C.exposure / S.reel.white;
  for (let i = 0; i < a.length; i++) { sum[i % k] += a[i]; shown[i % k] += Math.min(1, a[i] * g); }
  S.share = (sum[0] + sum[1] + sum[2]) / k;
  const area = (o.win_w * o.win_h) / (192 * 128), n = o.win_w * o.win_h;
  const lum = shown.map((x) => (x / n) * area);
  S.mean = k === 3 ? lum : beamColor().map((c) => c * c * lum[0]);
  if (S.view === 'bench' && bench) {
    const m = Math.max(...S.mean);
    if (Math.abs(m - (S.glowShown || 0)) > 0.02 * m) { S.glowShown = m; bench.setGlow(S.mean); bench.render(); }
  }
  if (!S.warm) { S.warm = true; setTimeout(measure, 400); }
  if (S.strayOld && !S.playing && !S.jump) invalidate(OPTICS);
  drawReadings();
}

// The first picture includes compiling shaders, so time a fresh one with every plate moved by nothing visible.
function measure() {
  if (!S.reel || S.playing || document.hidden || engine.lost) return;
  engineState();
  engine.set({ angles: S.angles.map((a) => a + 1e-7) });
  engine.render(engine.view);
  setTimeout(() => { S.ms = engine.stats.ms; drawReadings(); }, 300);
}

const beamColor = () => (isColor() ? [1, 1, 1] : laserColor(C.wl / 1000));

// ---------- panel ----------
const CTL = {
  speed: { min: -5, max: 2, step: 0.25, to: (v) => 2 ** v, from: Math.log2, show: (v) => (v >= 1 ? v.toFixed(1) : v.toFixed(2)) + ' x', ui: true },
  dx: { min: -20, max: 20, step: 0.25, show: (v) => v.toFixed(2) + ' \u00b5m' },
  dy: { min: -20, max: 20, step: 0.25, show: (v) => v.toFixed(2) + ' \u00b5m' },
  gap: { min: 0, max: 500, step: 5, show: (v) => v + ' \u00b5m' },
  etch: { min: 70, max: 130, step: 1, show: (v) => v + ' %' },
  wl: { min: 420, max: 680, step: 1, show: (v) => v + ' nm' },
  exposure: { min: -3, max: 5, step: 0.1, to: (v) => 2 ** v, from: Math.log2, show: (v) => (v >= 10 ? v.toFixed(0) : v.toFixed(2)) + ' x' },
  zoom: { min: 1, max: 5, step: 0.05, show: (v) => v.toFixed(2) + ' x' },
};

function buildPanel() {
  for (const [id, name] of REELS) {
    const b = document.createElement('button');
    b.textContent = name;
    b.dataset.reel = id;
    b.onclick = () => choose(id);
    $('#reels').append(b);
  }
  for (const el of document.querySelectorAll('.ctl')) {
    const key = el.dataset.key, d = CTL[key], r = document.createElement('input'), out = document.createElement('output');
    Object.assign(r, { type: 'range', min: d.min, max: d.max, step: d.step });
    r.setAttribute('aria-label', el.textContent);
    el.append(r, out);
    d.el = el;
    d.sync = () => { r.value = d.from ? d.from(C[key]) : C[key]; out.textContent = d.show(C[key]); };
    r.oninput = () => {
      C[key] = d.to ? d.to(+r.value) : +r.value;
      if (key === 'dx' || key === 'dy') S.shift[S.shiftSel] = [C.dx, C.dy];
      if (key === 'wl') bench?.setColor(beamColor());
      out.textContent = d.show(C[key]);
      if (!d.ui) invalidate(OPTICS);
    };
    el.addEventListener('dblclick', () => { C[key] = DEFAULTS[key]; d.sync(); r.oninput(); });
    d.sync();
  }
  $('#play').onclick = togglePlay;
  $('#prev').onclick = () => stepBy(-1);
  $('#next').onclick = () => stepBy(1);
  $('#now').onclick = goLive;
  $('#reset').onclick = reset;
  $('#home button:last-child').onclick = () => bench.view();
  $('#scrub').oninput = (e) => { halt(); goto(+e.target.value); };
  $('#white').onchange = (e) => { C.white = e.target.checked; bench?.setWhite(C.white); S.glowShown = 0; if (S.mean) bench?.setGlow(S.mean); invalidate(OPTICS); };
  $('#whiteInfo').tip = () => `${S.share ? (100 - S.share * 100).toFixed(0) : 95} percent of the light misses the picture and lands around it. Matte black cloth returns about ${CLOTH.rho * 100} percent of what falls on it, so there it is just visible. Tick to paint the wall white and see all of it.`;
  for (const b of document.querySelectorAll('#motion button')) b.onclick = () => setMotion(b.dataset.m);
  for (const b of document.querySelectorAll('#views button')) b.onclick = () => setView(b.dataset.view);
  $('#make').onclick = makeOwn;
  $('#insetSize').onclick = () => { $('#inset').classList.toggle('big'); if (phone.matches) $('#inset').classList.toggle('small', !$('#inset').classList.contains('big')); $('#home').hidden = $('#inset').classList.contains('big'); layout(); };
  addEventListener('keydown', (e) => { // a focused control keeps its own keys
    const t = e.target;
    if (e.metaKey || e.ctrlKey || e.altKey || t.matches?.('textarea, input[type=text], a')) return;
    if (e.key === ' ' && !t.matches?.('button, input[type=checkbox]')) { e.preventDefault(); togglePlay(); }
    if (t.matches?.('input[type=range], #split, [role=tab]')) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); stepBy(e.key === 'ArrowRight' ? 1 : -1); }
  });
  // after a click with the pointer, Space goes back to play and pause
  addEventListener('click', (e) => { if (e.detail) e.target.closest?.('button:not(.i), input[type=checkbox]')?.blur(); });
  $('#views').addEventListener('keydown', (e) => {
    const all = [...document.querySelectorAll('#views button:not(:disabled)')], i = all.indexOf(e.target);
    const j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: all.length - 1 }[e.key];
    if (i < 0 || j === undefined) return;
    e.preventDefault();
    const b = all[(j + all.length) % all.length];
    setView(b.dataset.view);
    b.focus();
  });
  if (phone.matches) $('#inset').classList.add('small');
  const info = $('#platesInfo'), base = info.dataset.tip;
  info.tip = () => base + (S.name === 'clock' && S.reel.angles[1][1] === 0 ? ' The clock has a jumping hour: the minute plate steps 6 degrees every minute, and the hour plate stands still until it steps 30 degrees on the hour. Each has its own motor.' : '');
  tips();
  panelSize();
}

const names = () => (S.name === 'clock' ? ['Fixed', 'Hour', 'Minute'] : S.images.length === 2 ? ['Fixed', 'Turning'] : S.images.map((_, i) => `Plate ${i + 1}`));

function buildPlates() {
  const host = $('#plateRows');
  host.replaceChildren();
  S.rows = names().map((name, i) => {
    const row = document.createElement('div');
    row.className = 'plate';
    row.innerHTML = `<canvas width="80" height="80" aria-hidden="true"></canvas><span></span><input type="text" inputmode="decimal"><input type="checkbox" checked>`;
    const [dial, label, text, box] = row.children;
    label.textContent = name;
    text.setAttribute('aria-label', `${name} plate angle in degrees`);
    box.setAttribute('aria-label', `${name} plate in the beam`);
    box.title = 'Etched plate in the beam';
    box.onchange = () => { S.present[i] = box.checked; bench?.setPresent(S.present); invalidate(OPTICS); };
    text.onchange = () => { const v = parseFloat(text.value); if (Number.isFinite(v)) turn(i, wrap(v / DEG - S.angles[i])); text.blur(); invalidate(UI); };
    text.onkeydown = (e) => { if (e.key === 'Enter') text.onchange(); };
    dragTurn(dial, i);
    dial.addEventListener('wheel', (e) => { e.preventDefault(); turn(i, (-Math.sign(e.deltaY) * (e.shiftKey ? 0.01 : 0.1)) / DEG); }, { passive: false });
    host.append(row);
    return { dial, text, box, ctx: dial.getContext('2d') };
  });
  $('#shiftSel').replaceChildren(...names().slice(1).map((name, i) => {
    const b = document.createElement('button');
    b.textContent = name;
    b.onclick = () => { S.shiftSel = i + 1; [C.dx, C.dy] = S.shift[i + 1]; CTL.dx.sync(); CTL.dy.sync(); syncSeg(); };
    return b;
  }));
  $('#shiftRow').hidden = S.images.length < 3;
  buildFigures();
  syncSeg();
}

function syncSeg() {
  document.querySelectorAll('#shiftSel button').forEach((b, i) => b.setAttribute('aria-pressed', S.shiftSel === i + 1));
  document.querySelectorAll('#motion button').forEach((b) => b.setAttribute('aria-pressed', S.motion === b.dataset.m));
  document.querySelectorAll('#reels button').forEach((b) => b.setAttribute('aria-pressed', S.tab === b.dataset.reel));
  document.querySelectorAll('#views button').forEach((b) => { b.setAttribute('aria-selected', S.view === b.dataset.view); b.tabIndex = S.view === b.dataset.view ? 0 : -1; });
}

const PLAY = '<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9.5-5.5z"/></svg>', PAUSE = '<svg viewBox="0 0 16 16"><path d="M4 3h3v10H4zM9 3h3v10H9z"/></svg>';

function drawPanel() {
  const { best, err } = nearest(), on = err < 0.1 / DEG, lab = $('#label');
  const text = S.tab === 'own' && S.name !== 'own' ? 'Not computed yet' : on || S.jump ? S.reel.labels[S.jump ? Math.round(S.frame) : best] : 'In between';
  if (lab.textContent !== text) lab.textContent = text;
  lab.classList.toggle('long', text.length > 9);
  lab.classList.toggle('off', !on && !S.jump);
  S.off = err;
  if (document.activeElement !== $('#scrub') || S.playing || S.live) $('#scrub').value = S.jump ? S.frame : best;
  const icon = S.playing ? PAUSE : PLAY;
  if (S.icon !== icon) { $('#play').innerHTML = S.icon = icon; $('#play').setAttribute('aria-label', S.playing ? 'Pause' : 'Play'); }
  $('#now').setAttribute('aria-pressed', S.live);
  $('#now').style.background = S.live ? 'var(--active)' : '';
  S.rows.forEach((r, i) => {
    const deg = ((S.angles[i] * DEG) % 360 + 360) % 360;
    if (document.activeElement !== r.text) r.text.value = (deg > 359.995 ? 0 : deg).toFixed(2) + '\u00b0';
    const c = r.ctx;
    c.clearRect(0, 0, 80, 80);
    c.save();
    c.translate(40, 40);
    c.lineWidth = 1.5;
    c.strokeStyle = '#59626b';
    c.beginPath(); c.arc(0, 0, 37, 0, TAU); c.stroke();
    c.rotate(-S.angles[i]);
    c.globalAlpha = S.present[i] ? 1 : 0.15;
    c.drawImage(S.dials[i], -31, -31, 62, 62);
    c.globalAlpha = 1;
    c.fillStyle = '#e8ecef';
    c.fillRect(-1.5, -38, 3, 14);
    c.restore();
  });
  drawReadings();
}

const READ = [
  ['Light in the picture', () => (S.share == null ? 'N/A' : (S.share * 100).toFixed(2) + ' %'), 'Share of the light entering the first plate that lands inside the picture rectangle. The rest is spread over the wall around it. Zoom out and raise the exposure to see it.'],
  ['Angle error', () => (S.off * DEG).toFixed(2) + '\u00b0', 'Largest angle error of any plate against the nearest frame of the film.'],
  ['Picture size', () => { const k = unitMM() * (isColor() ? 1 : C.wl / 532); return `${Math.round(optics().win_w * k)} x ${Math.round(optics().win_h * k)} mm`; }, () => `The plates only bend light by about a degree. A ${power()}x beam expander used backwards multiplies the angles, so a screen one metre away shows a large picture. The wall view is the same light without the bench around it.`],
  ['Computed in', () => (S.ms ? S.ms.toFixed(1) + ' ms' : 'N/A'), () => `Time for one picture on this device: light through ${S.images.length} plates on a ${engine.stats.grid} x ${engine.stats.grid} grid, then out to the wall.`],
];

function drawReadings() {
  if (!S.dd) {
    const dl = $('#read dl');
    S.dd = READ.map(([name, , tip]) => {
      const dt = document.createElement('dt'), dd = document.createElement('dd'), b = document.createElement('button');
      dt.textContent = name;
      b.className = 'i'; b.textContent = 'i'; b.setAttribute('aria-label', `About: ${name}`);
      b.tip = tip;
      dt.append(b);
      dl.append(dt, dd);
      return dd;
    });
  }
  READ.forEach(([, f], i) => { const t = f(); if (S.dd[i].textContent !== t) S.dd[i].textContent = t; });
}

function tips() {
  const tip = $('#tip');
  const show = (b) => {
    const t = b.tip ?? b.dataset.tip;
    tip.textContent = typeof t === 'function' ? t() : t;
    tip.hidden = false;
    b.setAttribute('aria-describedby', 'tip');
    const r = b.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = clamp(r.left + r.width / 2 - w / 2, 6, innerWidth - w - 6) + 'px';
    tip.style.top = (r.bottom + h + 10 < innerHeight ? r.bottom + 6 : Math.max(6, r.top - h - 6)) + 'px';
  };
  const find = (e) => e.target.closest?.('.i');
  document.addEventListener('pointerover', (e) => { const b = find(e); if (b) show(b); });
  document.addEventListener('pointerout', (e) => { if (find(e)) tip.hidden = true; });
  document.addEventListener('focusin', (e) => { const b = find(e); if (b) show(b); });
  document.addEventListener('focusout', () => { tip.hidden = true; });
  document.addEventListener('click', (e) => { const b = find(e); if (b) { e.preventDefault(); show(b); } else tip.hidden = true; });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') tip.hidden = true; });
}

// ---------- turning by hand ----------
function halt() {
  S.playing = S.live = false;
  S.jump = null;
  clearTimeout(timer);
}

function turn(i, d) {
  halt();
  S.angles[i] += d;
  S.frame = nearest().best;
  invalidate(OPTICS);
}

function dragTurn(el, i) {
  let last = null;
  const at = (e) => { const r = el.getBoundingClientRect(); return Math.atan2(r.top + r.height / 2 - e.clientY, e.clientX - r.left - r.width / 2); };
  el.addEventListener('pointerdown', (e) => { last = at(e); el.setPointerCapture(e.pointerId); e.preventDefault(); });
  el.addEventListener('pointermove', (e) => {
    if (last === null) return;
    const a = at(e);
    turn(i, wrap(a - last) * (e.shiftKey ? 0.05 : 1));
    last = a;
  });
  el.addEventListener('pointerup', () => (last = null));
  el.addEventListener('pointercancel', () => (last = null));
}

function wallDrag() { // sideways drag on the flat wall turns the last plate slowly
  let x = null;
  wallCanvas.title = 'Drag sideways to turn the last plate';
  wallCanvas.addEventListener('pointerdown', (e) => { x = e.clientX; wallCanvas.setPointerCapture(e.pointerId); });
  wallCanvas.addEventListener('pointermove', (e) => {
    if (x === null) return;
    turn(S.images.length - 1, ((x - e.clientX) * (e.shiftKey ? 0.005 : 0.05)) / DEG);
    x = e.clientX;
  });
  for (const t of ['pointerup', 'pointercancel']) wallCanvas.addEventListener(t, () => (x = null));
}

// ---------- plates view ----------
function buildFigures() {
  const host = $('#plates'), o = optics(), n = silicaIndex(o.wavelength_um), depth = (o.waves * o.wavelength_um) / (n - 1);
  host.replaceChildren();
  S.figs = S.images.map((im, i) => {
    const f = document.createElement('figure'), c = document.createElement('canvas'), cap = document.createElement('figcaption');
    c.width = c.height = o.pixels;
    c.setAttribute('role', 'img');
    c.setAttribute('aria-label', `Relief of the plate: ${names()[i]}`);
    dragTurn(c, i);
    c.addEventListener('pointermove', (e) => loupe(e, c, i));
    c.addEventListener('pointerleave', () => { $('#loupe').hidden = true; });
    cap.innerHTML = '<b></b> <span></span>';
    cap.firstChild.textContent = names()[i];
    f.append(c, cap);
    host.append(f);
    return { c, cap: cap.lastChild };
  });
  const s = document.createElement('div');
  s.className = 'scale';
  s.innerHTML = `<span>0</span><i></i><span>${depth.toFixed(2)} \u00b5m etch depth</span>`;
  const b = document.createElement('button');
  b.className = 'i';
  b.textContent = 'i';
  b.setAttribute('aria-label', 'About the relief');
  b.tip = `${o.pixels} x ${o.pixels} square cells of ${o.pitch_um} \u00b5m in fused silica. Full scale delays the light by ${o.waves} ${o.waves === 1 ? 'wave' : 'waves'} at 532 nm. Point at a plate to see single cells.`;
  s.append(b);
  host.append(s);
  repaintFigures();
  sizeFigures();
}

function repaintFigures() { // relief maps the right way up, and small copies for the dials
  S.images.forEach((im, i) => {
    for (const c of [S.figs[i].c, S.dials[i]]) {
      const x = c.getContext('2d'), p = c.width;
      x.save();
      x.setTransform(1, 0, 0, -1, 0, p);
      if (p < 100) { x.beginPath(); x.arc(p / 2, p / 2, p / 2, 0, TAU); x.clip(); }
      x.drawImage(im, 0, 0, p, p);
      x.restore();
    }
  });
}

function sizeFigures() {
  if (!S.figs) return;
  const w = stage.clientWidth - 32, h = stage.clientHeight - 100, n = S.figs.length;
  const row = Math.min((w - 24 * (n - 1)) / n, h), col = Math.min(w, h / n - 40);
  const d = Math.max(80, Math.floor(Math.max(row, col)));
  $('#plates').style.flexDirection = col > row ? 'column' : 'row';
  $('#plates').style.flexWrap = col > row ? 'nowrap' : 'wrap';
  for (const f of S.figs) f.c.style.width = f.c.style.height = d + 'px';
}

function turnFigures() {
  S.figs.forEach((f, i) => {
    f.c.style.transform = `rotate(${-S.angles[i]}rad)`;
    f.c.style.opacity = S.present[i] ? 1 : 0.12;
    f.cap.textContent = S.rows[i].text.value;
  });
}

function loupe(e, c, i) {
  const L = $('#loupe'), x = L.firstElementChild.getContext('2d'), r = c.getBoundingClientRect(), s = stage.getBoundingClientRect();
  const d = parseFloat(c.style.width), dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2);
  L.hidden = e.pointerType !== 'mouse' || e.buttons > 0 || Math.hypot(dx, dy) > d / 2;
  if (L.hidden) return;
  const k = c.width / d, a = S.angles[i], z = 6;
  x.save();
  x.fillStyle = '#000';
  x.fillRect(0, 0, 176, 176);
  x.imageSmoothingEnabled = false;
  x.translate(88 - dx * k * z, 88 - dy * k * z);
  x.rotate(-a);
  x.scale(z, z);
  x.beginPath(); x.arc(0, 0, c.width / 2, 0, TAU); x.clip();
  x.drawImage(c, -c.width / 2, -c.width / 2);
  x.restore();
  const px = e.clientX - s.left, py = e.clientY - s.top;
  L.style.left = (px + 200 > s.width ? px - 194 : px + 16) + 'px';
  L.style.top = clamp(py - 89, 4, s.height - 182) + 'px';
}

// ---------- playing ----------
function togglePlay() {
  if (!S.reel) return;
  const on = !(S.playing || S.live);
  halt();
  S.playing = on;
  S.acc = 0;
  lastTick = performance.now();
  if (on) goto(S.motion === 'cont' ? S.frame : Math.round(S.frame) % S.reel.angles.length);
  invalidate(UI);
}

function stepBy(d) {
  if (!S.reel) return;
  const n = S.reel.angles.length, at = S.jump ? Math.round(S.frame) : nearest().best; // count from the picture being moved to
  halt();
  goto((at + d + n) % n, true);
}

function setMotion(m) {
  S.motion = m;
  C.speed = m === 'cont' ? 0.0625 : 1;
  CTL.speed.sync();
  S.frame = m === 'step' ? Math.round(S.frame) % S.reel.angles.length : S.frame;
  syncSeg();
  if (S.live && m === 'cont') { S.live = false; S.playing = true; }
  invalidate(UI);
}

// frame whose label is the local time
const minuteNow = () => { const d = new Date(); return Math.max(0, S.reel.labels.indexOf(`${d.getHours() % 12 || 12}:${String(d.getMinutes()).padStart(2, '0')}`)); };

function goLive() {
  halt();
  S.live = true;
  follow(false);
}

function follow(animate = true) { // jump at the full minute, like a railway station clock
  clearTimeout(timer);
  if (!S.live || S.name !== 'clock') return;
  const m = minuteNow();
  if (m !== S.frame || !animate) goto(m, animate);
  timer = setTimeout(() => follow(), 60050 - (Date.now() % 60000));
}

function reset() {
  Object.assign(C, DEFAULTS, { speed: S.motion === 'cont' ? 0.0625 : 1 });
  S.present.fill(true);
  S.shift = S.images.map(() => [0, 0]);
  S.rows?.forEach((r) => (r.box.checked = true));
  Object.values(CTL).forEach((d) => d.sync());
  $('#white').checked = false;
  bench?.setWhite(false);
  bench?.setPresent(S.present);
  bench?.setColor(beamColor());
  if (S.name === 'clock' && !S.playing) goLive(); else goto(nearest().best);
}

// ---------- views and layout ----------
function setView(v) {
  S.view = v;
  CTL.zoom.el.querySelector('input').disabled = v !== 'wall';
  $('#bench').hidden = v !== 'bench';
  $('#inset').hidden = v !== 'bench' || film;
  $('#home').hidden = v !== 'bench' || $('#inset').classList.contains('big');
  wallCanvas.hidden = v !== 'wall';
  $('#marks').hidden = true;
  $('#plates').hidden = v !== 'plates';
  $('#loupe').hidden = true;
  CTL.zoom.el.classList.toggle('off', v !== 'wall');
  syncSeg();
  layout();
  history.replaceState(null, '', hash());
}
const hash = () => `#${S.name || 'clock'}${S.view === 'bench' ? '' : '/' + S.view}`;

function layout() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  if (film) $('#marks').style.display = 'none';
  if (S.view === 'bench' && bench) {
    bench.resize(w, h, film ? devicePixelRatio : Math.min(devicePixelRatio || 1, lite ? 1.5 : 2));
    const i = $('#inset'), b = i.getBoundingClientRect(), s = stage.getBoundingClientRect(), bar = 24;
    bench.setInset(i.hidden || i.classList.contains('small') ? null : { x: b.left - s.left + 1, y: b.top - s.top + bar, w: b.width - 2, h: b.height - bar - 1 });
  }
  sizeFigures();
  invalidate(OPTICS | SCENE | UI);
}

function panelSize() {
  const root = document.documentElement.style, split = $('#split'), grip = $('#grip');
  const setW = (w, save) => { w = clamp(w, 240, Math.min(560, innerWidth - 320)); root.setProperty('--panel-w', w + 'px'); if (save) store.set('width', w); return w; };
  const setH = (h, save) => { h = clamp(h, 200, innerHeight * 0.8); root.setProperty('--sheet-h', h + 'px'); if (save) store.set('sheet', h); };
  let width = setW(store.get('width', 300));
  if (store.get('sheet')) setH(store.get('sheet'));
  const close = (c) => { document.body.classList.toggle('closed', c); store.set('closed', c); };
  close(store.get('closed', phone.matches));
  $('#toggle').onclick = () => close(!document.body.classList.contains('closed'));
  let from = null;
  split.onpointerdown = (e) => { from = e.clientX + width; split.setPointerCapture(e.pointerId); e.preventDefault(); };
  split.onpointermove = (e) => { if (from !== null) width = setW(from - e.clientX); };
  split.onpointerup = split.onpointercancel = () => { if (from !== null) setW(width, true); from = null; };
  split.onkeydown = (e) => { const d = { ArrowLeft: 16, ArrowRight: -16 }[e.key]; if (d) width = setW(width + d, true); };
  let y0 = null, moved = false;
  grip.onpointerdown = (e) => { y0 = e.clientY; moved = false; grip.setPointerCapture(e.pointerId); };
  grip.onpointermove = (e) => {
    if (y0 === null || (Math.abs(e.clientY - y0) < 6 && !moved)) return;
    if (!moved && document.body.classList.contains('closed')) close(false);
    moved = true;
    setH(innerHeight - e.clientY);
  };
  grip.onpointerup = (e) => { if (moved) { if (innerHeight - e.clientY < 150) close(true); else setH(innerHeight - e.clientY, true); } y0 = null; };
  grip.onclick = () => { if (!moved) close(!document.body.classList.contains('closed')); };
}

// ---------- loading ----------
let messageTimer = 0;
const message = (t, ms = 0) => {
  clearTimeout(messageTimer);
  $('#msg').textContent = t || '';
  $('#msg').hidden = !t;
  if (ms) messageTimer = setTimeout(() => message(''), ms);
};

// Files may be replaced while they are being read. reel.json is written last, so take it before and after the
// plates and start over if it changed in between.
async function fetchReel(name) {
  const get = async (f, cache = 'no-cache') => {
    const r = await fetch(`data/${name}/${f}`, { cache });
    if (!r.ok) throw new Error(`${f}: ${r.status}`);
    return r;
  };
  for (let tries = 0; ; tries++) {
    try {
      const text = await (await get('reel.json')).text(), reel = JSON.parse(text), v = reel.version;
      const images = await Promise.all(reel.angles[0].map(async (_, i) => createImageBitmap(
        await (await get(`plate${i}.png${v ? `?v=${encodeURIComponent(v)}` : ''}`, v ? 'default' : 'no-cache')).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })));
      if (images.some((im) => im.width !== reel.optics.pixels)) throw new Error('plate size');
      if (text === await (await get('reel.json')).text()) return { reel, images };
      images.forEach((im) => im.close());
      if (tries >= 4) throw new Error('files keep changing');
    } catch (e) { if (tries >= 4 || /: 404/.test(e.message)) throw e; }
    await new Promise((r) => setTimeout(r, 400));
  }
}

async function choose(name) {
  const id = ++loadId; // also drops a load still under way
  S.tab = name;
  syncSeg();
  $('#own').hidden = name !== 'own';
  if (name !== 'own') stopDesign();
  if (name === S.name && S.reel) { message(''); return; }
  if (name === 'own') { // until words are computed the present film stays in the beam
    message('');
    if (document.body.classList.contains('closed')) $('#toggle').click();
    $('.scroll').scrollTop = 0;
    if (S.own) await show(S.own.reel, S.own.images, { name, raw: S.own.raw });
    return;
  }
  message('Loading plates');
  try {
    const { reel, images } = await fetchReel(name);
    if (id !== loadId) { images.forEach((im) => im.close()); return; }
    await show(reel, images, { name });
  } catch (e) {
    console.error(e);
    if (id !== loadId) return;
    S.tab = S.name; // the old film, if any, is still running
    $('#own').hidden = S.tab !== 'own';
    syncSeg();
    message(`${REELS.find(([r]) => r === name)[1]} could not be loaded. Select it again to retry.`, S.reel ? 6000 : 0);
  }
}

async function show(reel, images, { name, raw = null, still = false }) {
  await engine.load(reel, raw ?? images);
  message('');
  halt();
  const old = S.images;
  Object.assign(S, { name, reel, images, share: null, warm: false, ms: 0, jump: null, acc: 0, glowShown: 0, strayAt: 0 });
  {
    S.frame = 0;
    S.present = images.map(() => true);
    S.shift = images.map(() => [0, 0]);
    S.shiftSel = images.length - 1;
    Object.assign(C, DEFAULTS, { zoom: C.zoom, speed: C.speed, white: C.white });
    Object.values(CTL).forEach((d) => d.sync());
  }
  CTL.wl.el.hidden = isColor();
  S.dials = images.map(() => Object.assign(document.createElement('canvas'), { width: 62, height: 62 }));
  $('#inset .i').dataset.tip = $('#inset .i').dataset.tip.replace(/area is [\d.]+ mm/, `area is ${(reel.optics.pixels * reel.optics.pitch_um / 1000).toFixed(1).replace('.0', '')} mm`);
  $('#home .i').dataset.tip = $('#home .i').dataset.tip.replace(/the same expander turned around as|a (\d+x) expander turned around as/, power() === PROJECTOR ? 'the same expander turned around as' : `a ${power()}x expander turned around as`);
  bench?.setPlates(images, reel.optics.pixels);
  bench?.setLasers(isColor() ? reel.optics.colors_um.map(laserColor) : [beamColor()]);
  bench?.setColor(beamColor());
  const u = unitMM(), o = reel.optics;
  bench?.setScreen({ z0: (-o.win_w / 2) * u, z1: (o.win_w / 2) * u, y0: (o.win_cy - o.win_h / 2) * u, y1: (o.win_cy + o.win_h / 2) * u });
  bench?.setPresent(S.present);
  S.angles = framed(S.frame);
  const n = reel.angles.length;
  $('#scrub').max = n - 1;
  $('#now').hidden = S.name !== 'clock';
  $('#credit').textContent = reel.title;
  $('#creditInfo').tip = `${reel.credit}.\n${reel.metrics?.psnr_db ? `Fidelity ${reel.metrics.psnr_db.toFixed(1)} dB (peak signal to noise), correlation with the source picture ${reel.metrics.corr.toFixed(3)}, mean over the tested frames.\n` : ''}3D drawing: three.js, MIT licence.`;
  buildPlates();
  old.forEach((im) => { if (!images.includes(im)) im.close?.(); });
  layout();
  history.replaceState(null, '', hash());
  if (S.name === 'clock' && S.motion === 'step' && !film) goLive();
  else if (!still && !film && !calm.matches) { S.playing = true; lastTick = performance.now(); invalidate(OPTICS); }
}

// ---------- your own words ----------
let design = null;

function stopDesign() {
  if (!design) return;
  design.dead = true;
  design.solver.stop();
}

function pictures(list, w, h, k) { // white text on black, k samples per wall unit
  const c = document.createElement('canvas'), g = c.getContext('2d', { willReadFrequently: true }), font = (s) => `600 ${s}px Helvetica, Arial, sans-serif`;
  c.width = w * k;
  c.height = h * k;
  Object.assign(g, { textAlign: 'center' });
  g.font = font(100);
  // one size for all words, so the film does not jump
  const widest = Math.max(...list.map((s) => g.measureText(s).width)), size = Math.min(c.height * 0.95, (c.width * 0.94 * 100) / widest);
  return list.map((s) => {
    g.fillStyle = '#000';
    g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = '#fff';
    g.font = font(size);
    g.fillText(s, c.width / 2, c.height / 2 + size * 0.36);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    return Float32Array.from({ length: c.width * c.height }, (_, i) => d[4 * i] / 255);
  });
}

function paint(canvas, levels) {
  const p = canvas.width, x = canvas.getContext('2d'), im = x.createImageData(p, p);
  for (let i = 0; i < levels.length; i++) { im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = levels[i]; im.data[4 * i + 3] = 255; }
  x.putImageData(im, 0, 0);
}

async function makeOwn() {
  if (design) { design.solver.stop(); return; }
  const all = $('#words').value.trim().split(/\s+/).filter(Boolean), list = all.slice(0, 12).map((s) => s.slice(0, 10));
  const say = (t) => ($('#makeState').textContent = t);
  if (list.length < 2) { say('Type at least two words'); return; }
  const pixels = lite ? 256 : 512, win = { w: (3 * pixels) / 8, h: pixels / 8, cy: (5 * pixels) / 32 };
  let solver;
  try {
    solver = new Solver({ pixels, targets: pictures(list, win.w, win.h, 2), win, iters: 120 });
  } catch (e) { say(e.message); return; }
  const me = (design = { solver, dead: false });
  halt();
  $('#make').textContent = 'Stop here';
  $('#makeBar').hidden = false;
  say(all.length > 12 ? 'First 12 words' : 'Starting from noise');
  const images = solver.angles[0].map(() => Object.assign(document.createElement('canvas'), { width: pixels, height: pixels }));
  const credit = 'Computed in your browser from the words you typed';
  let shown = false;
  const update = async (still) => { // put the present state of the plates into the beam
    const raw = solver.getPlates(), reel = solver.getReel({ title: 'Your own words', credit, labels: list, fps: 0.8 });
    raw.forEach((v, i) => paint(images[i], v));
    if (!shown || !still) {
      const f = S.frame;
      await show(reel, images, { name: 'own', raw, still });
      if (shown) { S.frame = Math.min(f, list.length - 1); S.angles = framed(S.frame); }
      shown = true;
    } else {
      const state = engine.state;
      await engine.load(reel, raw);
      engine.set(state);
      S.reel = reel;
      bench?.refreshPlates();
      repaintFigures();
    }
    invalidate(OPTICS | UI);
    return { reel, raw };
  };
  try {
    let last = 0;
    const res = await solver.run((p) => {
      if (me.dead) return false;
      $('#makeBar i').style.width = p.fraction * 100 + '%';
      say(`Step ${p.iteration} of ${p.total}${p.corr ? `, match ${(p.corr * 100).toFixed(0)} %` : ''}`);
      if (p.iteration % 5 === 0 && p.iteration !== last && p.corr) { last = p.iteration; update(true).catch(console.error); }
      return true;
    }, 5);
    if (!me.dead) {
      S.own = { images, ...(await update(false)) };
      say(`Match ${(res.corr * 100).toFixed(0)} % after ${res.seconds.toFixed(0)} s`);
    }
  } catch (e) { say(e.message); console.error(e); } finally {
    solver.dispose();
    design = null;
    $('#make').textContent = 'Compute plates';
    $('#makeBar').hidden = true;
  }
}

// ---------- start ----------
async function start() {
  buildPanel();
  const [reel, view] = location.hash.slice(1).split('/');
  try {
    engine = new Engine({ maxGrid: 2048, lite, onlost: () => message('The graphics chip was reset. Waiting for it to return.'), onrestored: () => { message(''); invalidate(OPTICS); } });
  } catch (e) { message(e.message); return; }
  try {
    bench = new Bench($('#bench'), { invalidate: () => invalidate(SCENE), onTurnStart: halt, onTurn: turn, onTurnEnd() {}, lite, film });
  } catch (e) { console.error(e); S.view = 'wall'; document.querySelector('[data-view=bench]').disabled = true; }
  wallDrag();
  new ResizeObserver(layout).observe(stage);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { cancelAnimationFrame(raf); raf = 0; clearTimeout(settleTimer); return; }
    lastTick = performance.now();
    if (S.live) follow();
    invalidate(OPTICS | SCENE);
  });
  setView(['bench', 'wall', 'plates'].includes(view) && (bench || view !== 'bench') ? view : S.view);
  await Promise.all(REELS.filter(([r]) => r !== 'own').map(async ([r, name]) => {
    const ok = await fetch(`data/${r}/reel.json`, { method: 'HEAD', cache: 'no-cache' }).then((q) => q.ok, () => false);
    const b = document.querySelector(`[data-reel=${r}]`);
    b.disabled = !ok;
    if (!ok) b.title = `${name} is not available yet`;
  }));
  const open = REELS.map(([r]) => r).filter((r) => r !== 'own' && !document.querySelector(`[data-reel=${r}]`).disabled);
  if (!open.length) { message('No reel is available.'); return; }
  await choose(open.includes(reel) ? reel : open[0]);
}

// Deterministic frames for filming: open with ?film=1 (interface hidden, nothing moves by itself), then for example
// await cinema.setReel('clock'); cinema.setCamera([x, y, z], [x, y, z]); cinema.setFrame(12.5); cinema.renderOnce();
function renderOnce() {
  if (!S.reel) return false;
  halt();
  settle();
  if (S.view === 'bench') bench.setGlow(S.mean);
  drawOptics();
  if (S.view === 'bench') bench.render();
  drawPanel();
  if (S.view === 'plates') turnFigures();
  need = 0;
  return true;
}

window.cinema = {
  ready: null,
  setReel: (name) => choose(name),
  setFrame(f) { halt(); const n = S.reel.angles.length; S.frame = ((f % n) + n) % n; S.angles = framed(S.frame); invalidate(OPTICS); },
  setAngles(rad) { halt(); S.angles = [...rad]; invalidate(OPTICS); },
  setControls(c) { Object.assign(C, c); if ('white' in c) { $('#white').checked = c.white; bench?.setWhite(c.white); } if ('dx' in c || 'dy' in c) S.shift[S.shiftSel] = [C.dx, C.dy]; Object.values(CTL).forEach((d) => d.sync()); invalidate(OPTICS); },
  setPresent(p) { S.present = [...p]; bench?.setPresent(S.present); S.rows.forEach((r, i) => (r.box.checked = p[i])); invalidate(OPTICS); },
  setView,
  setInset(on) { $('#inset').hidden = !on; layout(); }, // the enlarged plates, off by default while filming
  setCamera(pos, target, fov) {
    if (!pos) { bench.view(); return; }
    if (fov) { bench.camera.fov = fov; bench.camera.updateProjectionMatrix(); }
    bench.camera.position.set(...pos);
    bench.controls.target.set(...target);
    bench.controls.update();
    bench.moved = true;
  },
  getCamera: () => ({ pos: bench.camera.position.toArray(), target: bench.controls.target.toArray(), fov: bench.camera.fov }),
  renderOnce,
};
window.glassCinema = { S, C, get engine() { return engine; }, get bench() { return bench; } };
document.body.classList.toggle('film', film);
window.cinema.ready = start();
