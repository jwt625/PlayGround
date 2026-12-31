// Shell: scroll drives the story, the step after the assembly is a free review, then come the print plates.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { DATA, V, load, now, place } from './model.js';
import { STORIES, HOME, LIMITS } from './story.js';
import { platesView } from './plates.js';
import { sheet, order, slices, costPanel } from './buy.js';
import { measure } from './measure.js';
import { quick } from './quick.js';
import { board } from './board.js';
import { BODY, BOM, VER, blocked, extras, S, fullList, gapMeter, inConfig, lift, present, screwOn, shopping } from './roles.js';

const $ = (id) => document.getElementById(id), VH = 170, DEG = Math.PI / 180, FOV = 26;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), seg = (q, a, b) => clamp((q - a) / (b - a)), lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => { const x = clamp(t); return x * x * (3 - 2 * x); };
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches, store = { get: (k, d) => { try { return localStorage.getItem('xy-' + k) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem('xy-' + k, v); } catch { /* private mode */ } } };

VER.v = store.get('stand', 'manual') === 'motor' ? 'motor' : 'manual'; VER.b = store.get('board', 'four') === 'one' ? 'one' : 'four';
let STORY, N, RV, CUM, SUM; let qm = null, bm = null; const track = $('track');
function layout() { STORY = STORIES[VER.key]; N = STORY.length; RV = STORY.findIndex((s) => s.rail === 'Review'); CUM = STORY.reduce((a, s) => [...a, a.at(-1) + (s.span ?? 1)], [0]); SUM = CUM[N]; track.style.height = `${SUM * VH + 100}vh`; }
layout();
const maxScroll = () => Math.max(1, track.offsetHeight - innerHeight);
const warp = (f) => { const y = clamp(f) * SUM; let k = 0; while (k < N - 1 && y >= CUM[k + 1]) k++; return k + (y - CUM[k]) / (CUM[k + 1] - CUM[k]); };
const toScroll = (x) => { const k = Math.min(N - 1, Math.floor(x)); return ((CUM[k] + (x - k) * (CUM[k + 1] - CUM[k])) / SUM) * maxScroll(); };

// scene
const r = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, powerPreference: 'high-performance' });
r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 0.92; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x101317);
const pm = new THREE.PMREMGenerator(r); scene.environment = pm.fromScene(new RoomEnvironment(), 0.03).texture; scene.environmentRotation.set(Math.PI / 2, 0, 0); scene.environmentIntensity = 0.6;
const cam = new THREE.PerspectiveCamera(FOV, 1, 5, 5000); cam.up.set(0, 0, 1);
const sun = new THREE.DirectionalLight(0xfff4e6, 2.1); sun.position.set(-260, 420, 620); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.target.position.set(0, -60, 120);
Object.assign(sun.shadow.camera, { left: -330, right: 330, top: 380, bottom: -330, near: 50, far: 1500 }); sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.5; scene.add(sun, sun.target);
const rim = new THREE.DirectionalLight(0xbcd2ff, 1.5); rim.position.set(380, -300, 260); scene.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(900, 96), new THREE.MeshStandardMaterial({ color: 0x0c0e11, roughness: 0.95, metalness: 0 })); floor.receiveShadow = true; scene.add(floor);
scene.fog = new THREE.Fog(0x101317, 1800, 3200);

let parts = [], W = 1, H = 1, PANEL = 300, mmPerPx = 0.1;
const phone = () => W <= 760, user = { az: 0, el: 0, zoom: 1, pan: V(0, 0, 0) };
const review = { cfg: '10x', mag: '2x', explode: 0, printed: true, bought: true, existing: true, ...HOME };
const pick = (sel) => parts.filter((p) => !p.never && present(p) && sel(p));

// free rectangle for the model, px
function rect(k) {
  if (phone()) return { x0: 14, x1: W - 14, y0: 128, y1: H - (panelOn() ? H * 0.4 + 70 : STORY[k].inset ? 230 : 72) };
  return { x0: Math.min(W * 0.27, 400) + 50, x1: W - PANEL - 50, y0: 40, y1: H - 92 };
}
const basis = (az, el) => { const a = az * DEG, e = el * DEG; return { f: V(Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)), r: V(-Math.cos(a), Math.sin(a), 0), u: V(-Math.sin(a) * Math.sin(e), -Math.cos(a) * Math.sin(e), Math.cos(e)) }; };
/** az 0 = seen by the operator in front (+Y), positive toward +X. Distance and target so that the points fill the free rectangle. */
function fit(c, k) {
  const { f, r: R, u } = basis(c.az, c.el), R0 = rect(k), T = Math.tan((FOV / 2) * DEG), pts = c.pts ?? (c.pts = c.box ? c.box.map((v) => V(...v)) : [...pick(c.fit).flatMap((p) => (c.off && !c.plus ? p.corners.map((v) => v.clone().add(V(...c.off))) : p.corners)), ...(c.plus ? pick(c.plus).flatMap((p) => p.corners.map((v) => v.clone().add(V(...c.off)))) : []), ...(c.also ?? []).map((v) => V(...v))]);
  if (!pts.length) return { t: V(0, 0, 100), d: 900, az: c.az, el: c.el };
  const px = (H / 2) / T, w = (R0.x1 - R0.x0) / (c.m ?? 1.1), h = (R0.y1 - R0.y0) / (c.m ?? 1.1); let t = pts.reduce((a, p) => a.add(p), V(0, 0, 0)).divideScalar(pts.length), d = 900;
  for (let i = 0; i < 12; i++) { // perspective-correct extents, iterated
    let a0 = 1e9, a1 = -1e9, b0 = 1e9, b1 = -1e9;
    for (const p of pts) { const v = p.clone().sub(t), z = Math.max(20, d - v.dot(f)), a = (v.dot(R) / z) * px, b = (v.dot(u) / z) * px; a0 = Math.min(a0, a); a1 = Math.max(a1, a); b0 = Math.min(b0, b); b1 = Math.max(b1, b); }
    t.addScaledVector(R, ((a0 + a1) / 2 / px) * d).addScaledVector(u, ((b0 + b1) / 2 / px) * d); d *= Math.max((a1 - a0) / w, (b1 - b0) / h);
  }
  return { t, d, az: c.az, el: c.el };
}
let fitKey = '', fits = new Map();
const fitted = (c, k) => { const key = `${W}x${H}/${PANEL}/${panelOn()}`; if (key !== fitKey) { fitKey = key; fits = new Map(); } if (!fits.has(c)) fits.set(c, fit(c, k)); return fits.get(c); };
function camera(k, q) {
  const own = STORY[k].cam, prev = k ? [[0, STORY[k - 1].cam.at(-1)[1], k - 1]] : [], ks = [...prev, ...own.map(([a, c]) => [a, c, k])]; let i = 0; while (i < ks.length - 2 && q > ks[i + 1][0]) i++;
  const A = ks[i], B = ks[Math.min(i + 1, ks.length - 1)], u = B[0] > A[0] ? ease((q - A[0]) / (B[0] - A[0])) : 1, a = fitted(A[1], A[2]), b = fitted(B[1], B[2]);
  return { t: a.t.clone().lerp(b.t, u), d: Math.exp(lerp(Math.log(a.d), Math.log(b.d), u)), az: lerp(a.az, b.az, u), el: lerp(a.el, b.el, u) };
}

// story -> part states
function prepare() {
  for (const p of parts) { p.ev = []; p.orphan = false; p.first = inConfig(p, 'today'); }
  // [selector, from, to, {from, to}]: offsets as a vector in mm, a function of the part, or nothing for the part's own explode vector -> seat
  const vec = (o, p, d) => (o == null ? d : typeof o === 'function' ? V(...o(p)) : V(...o)), zero = V(0, 0, 0);
  const cuts = (list, k, on) => { for (const [sel, a, b, o = {}] of list ?? []) {
    const P = pick(sel).filter((p) => !/^mpe_.*_5x$/.test(p.id)), n = P.length, w = (b - a) / (1 + 0.25 * (n - 1)), one = !o.move && !o.whole && P.every((p) => p.screw);
    P.forEach((p, i) => { const s0 = one ? a + i * 0.25 * w : a; const e = { k, a: s0, b: one ? s0 + w : b, on, move: !!o.move, v0: on ? vec(o.from, p, p.exp) : vec(o.from, p, zero), v1: on ? vec(o.to, p, zero) : vec(o.to, p, p.exp) }; p.ev.push(e);
      if (p.screw && !o.move && !o.whole) { // a screw only ever moves along its own axis: straight above its hole, down to where the thread catches, then turned in
        const seat = on ? e.v1 : e.v0, far = on ? e.v0 : e.v1, h = p.screw.axis; e.seat = seat; e.up = Math.max(far.clone().sub(seat).dot(h), p.screw.len + 6);
      } });
  } };
  STORY.forEach((s, k) => { cuts(s.rem, k, false); cuts(s.add, k, true); });
  parts.forEach((p) => { p.ev.sort((x, y) => x.k + x.a - y.k - y.a); if (present(p) && !p.first && !p.never && !p.pose && !/_5x$/.test(p.id) && !p.ev.some((e) => e.on)) p.orphan = true; });
}
const bolt = () => bolt.p ?? (bolt.p = parts.find(S.msBolt));
function story(k, q) {
  const kin = { ...HOME }; for (let i = 0; i <= k; i++) Object.assign(kin, STORY[i].anim?.(i < k ? 1 : q) ?? {});
  for (const p of parts) {
    let on = p.first ? 1 : 0, spin = 0; p.offv.set(0, 0, 0);
    for (const e of p.ev) {
      if (e.k > k || (e.k === k && q <= e.a)) break;
      const u = e.k < k ? 1 : seg(q, e.a, e.b); spin = 0;
      if (e.seat) { // t: 0 seated, 1 clear of the hole. One turn per thread pitch, clockwise seen from the head when going in
        const t = e.on ? 1 - u : u, { engage, pitch, axis } = p.screw, s = t < 0.6 ? (engage * t) / 0.6 : lerp(engage, e.up, ease((t - 0.6) / 0.4));
        p.offv.copy(e.seat).addScaledVector(axis, s); spin = (2 * Math.PI * Math.min(s, engage)) / pitch;
      } else p.offv.lerpVectors(e.v0, e.v1, ease(u));
      if (!e.move) on = e.on ? clamp(u * 6) : 1 - clamp((u - 0.75) / 0.25);
    }
    if (kin.bench && p.offv.lengthSq() < 2500 && !p.ev.some((e) => e.k === k)) on *= 1 - kin.bench; // bench view: only what is being put together
    p.tw = null; if (kin.table) { const w = screwOn(p, bolt(), kin.table, kin.pre ?? 1); if (w) { p.offv.z += w.up; p.tw = w; } }
    if (kin.seeBase && S.msBase(p)) on *= 1 - 0.7 * kin.seeBase; if (kin.seeTape && S.msTape(p)) on *= 1 - 0.75 * kin.seeTape;
    if (kin.see && S.msCover(p)) on *= 1 - 0.9 * kin.see;
    p.a = on; p.spin = spin;
  }
  return kin;
}
function free() {
  const mpe = review.cfg === 'mpe';
  for (const p of parts) { p.a = inConfig(p, review.cfg, review.mag) && review[p.kind] ? 1 : 0; p.offv.copy(p.exp); p.offv.z += lift(p); p.offv.multiplyScalar(review.explode); p.spin = 0; p.tw = null; }
  return { ...HOME, wire: review.explode > 0.02 || !review.bought ? 0 : 1, wire2: review.explode > 0.02 || !review.bought ? 0 : 1, flatOnly: !mpe, X: review.X, Y: review.Y, Z: review.Z, turn: mpe ? review.turn : 0, tilt: mpe ? review.tilt : 0, slide: mpe ? review.slide : 0, flat: mpe ? 0 : review.slide, cfg: review.cfg, spread: true };
}

const isReview = (k = Math.min(N - 1, Math.floor(p))) => k === RV, isPlate = (k = Math.min(N - 1, Math.floor(p))) => k > RV;
/** the review view, also the start of the way to the first plate. Orbit, zoom and pan of the review are kept in hand while the plates are shown */
let hand = { az: 0, el: 0, zoom: 1, pan: V(0, 0, 0) }, zone = false, pv2 = null;
const swap = (pl) => { if (pl === zone) return; zone = pl; const c = (o) => ({ az: o.az, el: o.el, zoom: o.zoom, pan: o.pan.clone() }), b = pl ? { az: 0, el: 0, zoom: 1, pan: V(0, 0, 0) } : c(hand); if (pl) hand = c(user); Object.assign(user, b); };
function reviewCam() { const k = RV, f0 = fitted(review.cfg === 'mpe' ? STORY[k].camMpe : STORY[k].cam.at(-1)[1], k), w = clamp(review.explode * 3), fx = w ? fit({ az: f0.az, el: f0.el, pts: parts.filter((x) => inConfig(x, review.cfg, review.mag) && review[x.kind] && x.a0 > 0).flatMap((x) => [now(x, x.box.min), now(x, x.box.max)]) }, k) : f0; return { ...f0, t: f0.t.clone().lerp(fx.t, w), d: lerp(f0.d, fx.d, w) }; }
let p = 0, target = 0, dirty = true, frozen = false, last = performance.now(), playing = false, playY = 0, ex = null, viewKey = '';
function draw() {
  const k = Math.min(N - 1, Math.floor(p)), q = clamp(p - k), rv = isReview(k), pl = isPlate(k), s = rv || pl ? free() : story(k, q); swap(pl);
  document.body.classList.toggle('review', rv); for (const x of parts) if (x.pose) x.a *= (x.pose === 'reclamped') === (Math.abs(s.body) <= Math.abs(BODY) / 2) ? 1 : 0; if (s.ghost) for (const x of parts) if (/^ring_?light/.test(x.id)) x.a *= 1 - 0.93 * s.ghost; no = rv && review.cfg === 'mpe' && !review.explode ? blocked(s, review.mag) : null; gapNow = rv && gap && review.cfg === 'mpe' && !review.explode ? gap(s, review.mag) : null; { const was = touching; touching = gapNow != null && gapNow < 0.5; if (was !== touching) tint(); } for (const x of parts) x.a0 = x.a; if (pl) { const a = k === RV + 1 ? 1 - ease(seg(q, 0, 0.22)) : 0; for (const x of parts) x.a *= a; if (a < 0.6) s.wire = s.wire2 = 0; } place(parts, s); ex.update(s, k, q, STORY[k]); pv2.update(pl ? STORY[k].plate : null, q); light(pl ? pv2.area(STORY[k].plate) : null);
  let c; if (rv) { const f = reviewCam(), o = fitted(STORY[k - 1].cam.at(-1)[1], k - 1), u = review.touched ? 1 : ease(seg(q, 0, 0.6)); c = { t: o.t.clone().lerp(f.t, u), d: lerp(o.d, f.d, u), az: lerp(o.az, f.az, u), el: lerp(o.el, f.el, u) }; }
  else if (k === RV + 1) { const a = reviewCam(), b = fitted(STORY[k].cam.at(-1)[1], k), u = ease(seg(q, 0, 0.45)); let z0 = a.az + hand.az; z0 -= 360 * Math.round((z0 - b.az) / 360); c = { t: a.t.clone().add(hand.pan).lerp(b.t, u), d: Math.exp(lerp(Math.log(a.d * hand.zoom), Math.log(b.d), u)), az: lerp(z0, b.az, u), el: lerp(clamp(a.el + hand.el, -25, 88), b.el, u) }; }
  else c = camera(k, q);
  const el = clamp(c.el + user.el, -25, 88), { f } = basis(c.az + user.az, el), t = c.t.clone(), d = c.d * (rv ? user.zoom : 1); if (rv) t.add(user.pan);
  cam.position.copy(t).addScaledVector(f, d); cam.lookAt(t); cam.near = Math.max(1, d / 30); cam.far = d + 3600; scene.fog.near = d + 700; scene.fog.far = d + 1500; cam.aspect = W / H;
  const R = rect(k); cam.setViewOffset(W, H, W / 2 - (R.x0 + R.x1) / 2, H / 2 - (R.y0 + R.y1) / 2, W, H); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
  view = { d, az: c.az + user.az, el }; mmPerPx = (2 * d * Math.tan((FOV / 2) * DEG)) / H; r.render(scene, cam); overlay(k, q, s);
}
/** shadow area: the whole rig, or only the plates on screen */
let lit = ''; function light(a) { const key = String(a); if (key === lit) return; lit = key; const [x, y, z, h] = a ?? [0, -60, 120, 0], c = sun.shadow.camera; sun.target.position.set(x, y, z); sun.position.set(x - 260, y + 480, z + 500); if (a) sun.position.set(x - 330, y - 260, z + 640); Object.assign(c, a ? { left: -h, right: h, top: h, bottom: -h } : { left: -330, right: 330, top: 380, bottom: -330 }); c.updateProjectionMatrix(); }
let view = null, gap = null, gapNow = null, touching = false, no = null;

const pv = V(0, 0, 0), scr = (v) => { pv.copy(v).project(cam); return [((pv.x + 1) / 2) * W, ((1 - pv.y) / 2) * H]; };
function drawLabels(list) {
  let svg = '', html = '', R = rect(Math.min(N - 1, Math.floor(p)));
  for (const [t, at, ox, oy] of list) {
    const [X, Y] = scr(at), f = phone() ? 0.5 : 1; if (X < 0 || X > (phone() ? W : W - PANEL) || Y < 0 || Y > H) continue; const ax = X + ox * f, ay = clamp(Y + oy * f, 16, H - 20), left = ox < 0;
    svg += `<line x1="${X}" y1="${Y}" x2="${ax}" y2="${ay}"/><circle cx="${X}" cy="${Y}" r="2.5"/>`; html += `<div style="top:${ay - 10}px;${left ? `right:${W - ax}px` : `left:${ax}px`}">${t}</div>`;
  }
  const out = (svg ? `<svg>${svg}</svg>` : '') + html; if (out === drawLabels.last) return; $('labels').innerHTML = drawLabels.last = out;
  for (const e of $('labels').querySelectorAll('div')) { const b = e.getBoundingClientRect(), hi = phone() ? W - 6 : R.x1 + 40; if (b.right > hi) e.style.transform = `translateX(${hi - b.right}px)`; else if (b.left < 6) e.style.transform = `translateX(${6 - b.left}px)`; }
}
let shown = -1, shownCfg = '';
function overlay(k, q, s) {
  const t = STORY[k];
  if (k !== shown) { shown = k; $('name').textContent = t.name; { const w = t.line.split(' '), l = w.pop(), n = document.createElement('span'); n.style.whiteSpace = 'nowrap'; n.append(l, $('info')); $('linetext').textContent = w.join(' ') + ' '; $('linetext').append(n); } $('pop').innerHTML = t.info.map((x) => `<p>${x}</p>`).join(''); [...$('rail').children].forEach((b, i) => b.classList.toggle('on', i === k)); panel(k); if (isReview(k) && phone() && store.get('panel') == null) dirty = true; }
  if (isReview(k) && shownCfg !== review.cfg) { shownCfg = review.cfg; panel(k); }
  $('touch').classList.toggle('on', touching || !!no); { const m = touching ? 'In this pose the lens touches the module' : no === 'lens' ? 'Pose not allowed: too close to the lens' : 'Pose not allowed: carrier too close to the stand'; if ($('touch').textContent !== m) $('touch').textContent = m; }
  const ge = $('gap'); if (ge && isReview(k)) { ge.textContent = gapNow == null ? '' : touching ? 'touches' : `${gapNow.toFixed(0)} mm`; ge.style.color = touching ? '#ff6b5e' : gapNow < 5 ? '#ffc861' : ''; }
  const L = []; for (const [sel, text, ox, oy, a = 0, b = 1.01, pt] of t.labels ?? []) if (q >= a && q <= b) { const P = pick(sel).filter((x) => x.a > 0.5); if (P.length) L.push([text, now(P[0], pt ? V(...pt) : P[0].center), ox, oy]); }
  sheet($('sheet'), t.sheet ?? null);
  if (isPlate(k) && !t.sheet) L.push(...pv2.labels(STORY[k].plate, q));
  drawLabels(L); $('inset').classList.toggle('on', !!t.inset && q > (t.inset[0] ?? 0) && q < (t.inset[1] ?? 2)); if ($('inset').classList.contains('on')) ex.inset($('scan'), $('sT'), $('sF'), q);
  const want = mmPerPx * 110, e = 10 ** Math.floor(Math.log10(want)), v = [5, 2, 1].map((x) => x * e).find((x) => x <= want) ?? e; $('scale').firstElementChild.style.width = `${v / mmPerPx}px`; $('scale').lastElementChild.textContent = `${+v.toPrecision(1)} mm`;
}

// panel
const KIND = { printed: 'Printed', bought: 'Bought', existing: 'Already owned' };
const choice = () => `<h2>Module stand</h2><div class="seg">${[['manual', 'Manual'], ['motor', 'Motorized']].map(([v, t]) => `<button class="b${VER.v === v ? ' on' : ''}" data-v="${v}" aria-pressed="${VER.v === v}">${t}</button>`).join('')}</div>${VER.v === 'motor' && DATA.one ? `<h2>Controllers</h2><div class="seg">${[['motor', 'Four Pololu boards'], ['one', 'One board']].map(([k, t]) => `<button class="b${VER.key === k ? ' on' : ''}" data-b="${k}" aria-pressed="${VER.key === k}">${t}</button>`).join('')}</div>` : ''}`;
const panelOn = () => !document.body.classList.contains('nopanel');
const rows = (list) => list.map((b) => `<div class="part${b.away ? ' gone' : ''}" data-key="${b.key}" title="${[b.away ? 'Not in the view shown' : '', b.tip ?? ''].filter(Boolean).join('. ')}"><i class="sw ${b.kind}"></i><span>${b.name}</span><b>${b.qty}</b></div>`).join('');
const FMT = { X: (v) => `${v.toFixed(1)} mm`, Y: (v) => `${v.toFixed(1)} mm`, Z: (v) => `${v.toFixed(0)} mm`, turn: (v) => `${v.toFixed(0)}\u00b0`, tilt: (v) => `${v.toFixed(0)}\u00b0`, slide: (v) => `${v.toFixed(0)} mm`, explode: (v) => `${Math.round(v * 100)} %` };
const NAME = { X: 'X', Y: 'Y', Z: 'Rail height', turn: 'Turn', tilt: 'Tilt', slide: 'Slide', explode: 'Exploded' };
function slider(n) { const [a, b, st] = n === 'explode' ? [0, 1, 0.01] : LIMITS[n](review.cfg), off = review.cfg !== 'mpe' && ['turn', 'tilt'].includes(n); review[n] = clamp(review[n], a, b); return `<label class="row${off ? ' off' : ''}"><span>${NAME[n]}</span><input type="range" data-s="${n}" min="${a}" max="${b}" step="${st}" value="${review[n]}" ${off ? 'disabled' : ''} aria-label="${NAME[n]}"><b>${FMT[n](review[n])}</b></label>`; }
function panel(k) {
  const b = $('pbody'), keys = (act) => `<div class="key">${Object.entries(KIND).map(([a, t]) => (act ? `<button class="b${review[a] ? '' : ' off'}" data-k="${a}" aria-pressed="${review[a]}"><i class="sw ${a}"></i>${t}</button>` : `<span style="display:flex;gap:7px;align-items:center;margin-right:8px"><i class="sw ${a}"></i>${t}</span>`)).join('')}</div>`;
  const steps = () => '<h2>Steps</h2>' + STORY.map((s, i) => `<div class="part step${i === k ? ' hot' : ''}" data-step="${i}" style="cursor:pointer;grid-template-columns:18px 1fr"><b>${i + 1}</b><span>${s.rail}</span></div>`).join('');
  if (isPlate(k)) b.innerHTML = choice() + (STORY[k].sheet ? costPanel() : pv2.panel(STORY[k].plate, rows)) + steps();
  else if (!isReview(k)) {
    const of = (l) => BOM([...new Set((l ?? []).filter((e) => !e[3]?.move).flatMap(([sel]) => pick(sel)))]), stays = (b) => parts.some((x) => x.key === b.key && x.kind === 'existing' && x.src === 'rig' && x.setup === 'both' && !/^(slider_old|module)$/.test(x.group)), a0 = of(STORY[k].add), r0 = of(STORY[k].rem), both = (b, l) => l.some((x) => x.key === b.key), rem = r0.filter((b) => !stays(b) && !both(b, a0)), add = a0.filter((b) => !stays(b) && !both(b, r0)), h = (t, l) => (l.length ? `<h2>${t}</h2>${rows(l)}` : '');
    b.innerHTML = choice() + h('Removed', rem) + h('Added', add) + `<h2>Colors</h2>${keys(false)}` + steps();
  } else {
    const list = fullList(parts, review.cfg, review.mag), g = (kind) => { const l = list.filter((x) => x.kind === kind); return l.length ? `<h2>${KIND[kind]}</h2>${rows(l)}` : ''; };
    b.innerHTML = `${choice()}<h2>Setup</h2><div class="seg"><button class="b${review.cfg === '10x' ? ' on' : ''}" data-c="10x">10x objective</button><button class="b${review.cfg === 'mpe' ? ' on' : ''}" data-c="mpe">MP-E lens</button></div>${review.cfg === 'mpe' ? `<div class="seg" style="margin-top:6px">${['2x', '5x'].map((m) => `<button class="b${review.mag === m ? ' on' : ''}" data-m="${m}">${m}</button>`).join('')}</div>` : ''}<h2>Move</h2>${['X', 'Y', 'Z', 'turn', 'tilt', 'slide', 'explode'].map(slider).join('')}${review.cfg === 'mpe' ? '<div class="row" title="Smallest gap between the lens and the module with its carrier. The lens is taken as round; the barrel width is a photo estimate, good to 2 mm."><span style="grid-column:1/3">Gap, lens to module</span><b id="gap"></b></div>' : ''}<h2>Show</h2>${keys(true)}${g('printed')}${g('bought')}${g('existing')}`;
  }
}
$('pbody').addEventListener('input', (e) => { const n = e.target.dataset.s; if (!n) return; review[n] = +e.target.value; e.target.nextElementSibling.textContent = FMT[n](review[n]); dirty = true; });
$('pbody').addEventListener('click', (e) => {
  const t = e.target.closest('[data-c],[data-m],[data-k],[data-step],[data-v],[data-b],[data-plate]'); if (!t) return;
  if (t.dataset.v) version(t.dataset.v === 'motor' && VER.b === 'one' ? 'one' : t.dataset.v);
  if (t.dataset.b) version(t.dataset.b);
  if (t.dataset.c) { review.cfg = t.dataset.c; Object.assign(review, { ...HOME, ...STORY[RV].home?.(review.cfg, review.mag) }); Object.assign(user, { zoom: 1, pan: V(0, 0, 0), az: 0, el: 0 }); review.touched = true; }
  if (t.dataset.m) { review.mag = t.dataset.m; Object.assign(review, { Z: ({ ...HOME, ...STORY[RV].home?.('mpe', review.mag) }).Z }); panel(RV); }
  if (t.dataset.k) { review[t.dataset.k] = !review[t.dataset.k]; t.classList.toggle('off'); t.setAttribute('aria-pressed', review[t.dataset.k]); }
  if (t.dataset.plate) go(RV + 1 + +t.dataset.plate);
  if (t.dataset.step) go(+t.dataset.step); dirty = true;
});
let hot = null; const TOUCH = (x) => S.load(x) || /^mpe_(barrel|ring)/.test(x.id);
const tint = () => { for (const x of pv2.items) x.mesh.material.emissive.set(hot && x.key === hot ? 0x3a5f8a : 0); for (const x of parts) x.mesh.material.emissive.set(hot && x.key === hot ? 0x3a5f8a : touching && TOUCH(x) ? 0xb01208 : 0); };
const setHot = (key) => { if (key === hot) return; hot = key; tint(); document.querySelectorAll('#pbody .part[data-key]').forEach((e) => e.classList.toggle('hot', e.dataset.key === key)); dirty = true; };
$('pbody').addEventListener('pointerover', (e) => setHot(e.target.closest('[data-key]')?.dataset.key ?? null)); $('pbody').addEventListener('pointerleave', () => setHot(null));
const sizePanel = () => { const w = clamp(+store.get('panelw', 300), 230, Math.max(240, W * 0.45)); PANEL = panelOn() && !phone() ? w : 0; const st = document.documentElement.style; st.setProperty('--pw', `${w}px`); st.setProperty('--pr', `${PANEL}px`); $('ptoggle').classList.toggle('on', panelOn()); dirty = true; };
$('ptoggle').onclick = () => { document.body.classList.toggle('nopanel'); store.set('panel', panelOn() ? '1' : '0'); sizePanel(); $('ptoggle').blur(); };
$('split').addEventListener('pointerdown', (e) => { $('split').setPointerCapture(e.pointerId); const mv = (v) => { store.set('panelw', Math.round(W - v.clientX)); sizePanel(); }; $('split').addEventListener('pointermove', mv); $('split').addEventListener('pointerup', () => $('split').removeEventListener('pointermove', mv), { once: true }); e.preventDefault(); });

// scroll, play, keys
const go = (i) => { stop(); i = clamp(i, 0, N - 1); scrollTo({ top: i === N - 1 ? maxScroll() : toScroll(i + 0.985), behavior: 'instant' }); };
const dots = () => $('rail').replaceChildren(...STORY.map((s, i) => { const b = document.createElement('button'); b.textContent = s.rail; b.onclick = () => { go(i); b.blur(); }; return b; })); dots();
/** switch the module stand or its controllers (manual, motor, one): stay on the same step where both versions have it, else on the first step that differs */
function version(v) {
  if (v === VER.key) return; stop(); const same = v !== 'manual' && VER.v === 'motor'; const old = STORY, k = Math.min(N - 1, Math.floor(p)), q = p - k, rv = isReview(k); VER.key = v; store.set('stand', VER.v); store.set('board', VER.b); layout(); prepare(); dots(); hot = null; shown = -1;
  const i = STORY.findIndex((s) => s === old[k] || (same && s.rail === old[k].rail) || (s.rail === 'Controllers' && old[k].rail === 'Controllers') || (s.plate != null && s.rail === old[k].rail)), j = rv ? RV : old[k].plate != null && i < 0 ? N - 1 : i >= 0 ? i : STORY.findIndex((s, n) => s !== old[n] && s.rail !== old[n]?.rail); if (!same) { review.cfg = rv || v !== 'manual' ? 'mpe' : '10x'; Object.assign(review, HOME, STORY[RV].home(review.cfg, review.mag)); }
  const x = rv || i >= 0 ? j + q : j + (j === N - 1 ? 0.985 : 0.02); scrollTo({ top: toScroll(x), behavior: 'instant' }); p = target = x; tint(); dirty = true; if (frozen) draw();
}
const readScroll = () => { if (!frozen) target = warp(scrollY / maxScroll()); };
function tick(t) {
  const dt = Math.min(100, t - last); last = t;
  if (playing) { const k = Math.min(N - 1, Math.floor(target)); playY = Math.min(maxScroll(), playY + (dt / 5600) * (maxScroll() / SUM) * (STORY[k].speed ?? 1)); scrollTo({ top: playY, behavior: 'instant' }); target = warp(playY / maxScroll()); if (playY >= maxScroll()) stop(); }
  const g = reduced || frozen ? 1 : 1 - Math.exp(-dt / 110), np = Math.abs(target - p) < 1e-5 ? target : p + (target - p) * g;
  if (np !== p || dirty) { p = np; dirty = false; draw(); }
  requestAnimationFrame(tick);
}
function stop() { playing = false; $('play').textContent = 'Play'; }
function play() { if (scrollY >= maxScroll() - 2) scrollTo({ top: 0, behavior: 'instant' }); playY = scrollY; playing = true; $('play').textContent = 'Pause'; }
$('play').onclick = () => { playing ? stop() : play(); $('play').blur(); };
const step = (d) => { const k = Math.min(N - 1, Math.floor(target)); go(d < 0 ? k - 1 : target - k > 0.95 ? k + 1 : k); }; // forward first finishes the step on screen
$('next').onclick = () => { step(1); $('next').blur(); }; $('prev').onclick = () => { step(-1); $('prev').blur(); };
$('frame').onclick = () => { Object.assign(user, { az: 0, el: 0, zoom: 1, pan: V(0, 0, 0) }); if (isReview()) { Object.assign(review, { explode: 0 }, HOME, STORY[RV].home?.(review.cfg, review.mag)); panel(RV); } dirty = true; $('frame').blur(); };
addEventListener('scroll', () => { if (!playing) readScroll(); }, { passive: true });
for (const e of ['wheel', 'touchmove']) addEventListener(e, () => playing && stop(), { passive: true });
addEventListener('keydown', (e) => {
  if (/INPUT/.test(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); playing ? stop() : play(); } else if (e.code === 'ArrowRight') step(1); else if (e.code === 'ArrowLeft') step(-1); else if (/Arrow|Page|Home|End/.test(e.code)) stop();
});

// pointer: drag orbits everywhere; the review step adds pinch and Ctrl + wheel zoom (the plain wheel scrolls on), right-drag or two-finger pan
const cv = $('view'), ptr = new Map(); 
cv.addEventListener('contextmenu', (e) => e.preventDefault());
cv.addEventListener('wheel', (e) => { if (!isReview() || !(e.ctrlKey || e.metaKey)) return; e.preventDefault(); user.zoom = clamp(user.zoom * Math.exp(clamp(e.deltaY, -60, 60) * 0.0022), 0.12, 2.5); dirty = true; }, { passive: false });
const pan = (dx, dy) => { const { r: R, u } = basis(view.az, view.el); user.pan.addScaledVector(R, -dx * mmPerPx).addScaledVector(u, dy * mmPerPx); };
cv.addEventListener('pointerdown', (e) => { ptr.set(e.pointerId, [e.clientX, e.clientY]); cv.setPointerCapture(e.pointerId); cv.classList.add('drag'); $('tip').style.display = 'none'; });
cv.addEventListener('pointermove', (e) => {
  const o = ptr.get(e.pointerId); if (!o) return hover(e); const dx = e.clientX - o[0], dy = e.clientY - o[1], rv = isReview();
  if (ptr.size === 2 && rv) { const other = [...ptr.entries()].find(([i]) => i !== e.pointerId)[1], a = Math.hypot(o[0] - other[0], o[1] - other[1]), b = Math.hypot(e.clientX - other[0], e.clientY - other[1]); user.zoom = clamp((user.zoom * a) / Math.max(b, 1), 0.12, 2.5); pan(dx / 2, dy / 2); }
  else if (rv && (e.buttons & 2 || e.shiftKey)) pan(dx, dy); else { user.az += dx * 0.3; if (e.pointerType !== 'touch' || rv) user.el += dy * 0.25; }
  ptr.set(e.pointerId, [e.clientX, e.clientY]); dirty = true;
});
for (const e of ['pointerup', 'pointercancel']) cv.addEventListener(e, (x) => { ptr.delete(x.pointerId); if (!ptr.size) cv.classList.remove('drag'); if (x.pointerType === 'touch' && e === 'pointerup' && isReview()) hover(x); });
cv.addEventListener('pointerleave', () => { $('tip').style.display = 'none'; setHot(null); });
const ray = new THREE.Raycaster(); let hq = null;
function hover(e) { hq = [e.clientX, e.clientY]; if (hover.on) return; hover.on = true; requestAnimationFrame(() => {
  hover.on = false; const tip = $('tip'); ray.setFromCamera(new THREE.Vector2((hq[0] / W) * 2 - 1, 1 - (hq[1] / H) * 2), cam); const h = ray.intersectObjects([...parts, ...(isPlate() ? pv2.items : [])].filter((x) => x.mesh.visible && x.a > 0.5).map((x) => x.mesh), false)[0]?.object.userData.part;
  setHot(isReview() || isPlate() ? h?.key ?? null : null); if (!h) { tip.style.display = 'none'; return; } tip.innerHTML = `${h.label}<small>${KIND[h.kind].toLowerCase()}</small>`; tip.style.display = 'block'; tip.style.left = `${Math.min(hq[0] + 14, W - tip.offsetWidth - 8)}px`; tip.style.top = `${Math.max(6, hq[1] - 34)}px`; }); }
$('sheet').addEventListener('pointerover', (e) => { const h = e.target.closest('[data-s]'), f = h?.closest('figure'); for (const x of $('sheet').querySelectorAll('[data-s]')) x.classList.toggle('dim', !!f && x.closest('figure') === f && x.dataset.s !== h.dataset.s); const i = e.target.closest('.n, path[data-n]'), tip = $('tip'); if (!i) { tip.style.display = 'none'; return; } const b = i.getBoundingClientRect(); tip.textContent = i.dataset.n; tip.classList.add('long'); tip.style.display = 'block'; tip.style.left = `${Math.min(b.right + 8, W - tip.offsetWidth - 8)}px`; tip.style.top = `${Math.min(b.top, H - tip.offsetHeight - 8)}px`; });
$('sheet').addEventListener('pointerleave', () => { $('sheet').querySelectorAll('.dim').forEach((x) => x.classList.remove('dim')); $('tip').style.display = 'none'; $('tip').classList.remove('long'); });
const pop = $('pop'); let hide = 0;
for (const el of [$('info'), pop]) { el.addEventListener('mouseenter', () => { clearTimeout(hide); pop.classList.add('on'); }); el.addEventListener('mouseleave', () => { if (!pop.pin) hide = setTimeout(() => pop.classList.remove('on'), 160); }); }
$('info').onclick = (e) => { e.stopPropagation(); pop.pin = !pop.pin; pop.classList.toggle('on', pop.pin); }; addEventListener('click', (e) => { if (pop.pin && !pop.contains(e.target)) { pop.pin = false; pop.classList.remove('on'); } });
const size = () => { W = innerWidth; H = innerHeight; r.setPixelRatio(Math.min(2, devicePixelRatio)); r.setSize(W, H, false); sizePanel(); readScroll(); };

(async () => {
  if (store.get('panel', innerWidth <= 760 ? '0' : '1') === '0') document.body.classList.add('nopanel');
  parts = await load(scene); measure(parts, $('sheet')); qm = quick(parts); if (!DATA.quick) $('tiltmount').hidden = true; $('tiltmount').onclick = () => { $('tiltmount').blur(); stop(); qm.open(); }; bm = board(store); $('boardview').onclick = () => { $('boardview').blur(); stop(); bm.open(); }; ex = extras(scene, parts, DATA); gap = gapMeter(parts); prepare(); floor.position.z = Math.min(...parts.filter((x) => x.first).map((x) => x.box.min.z)) - 0.2; pv2 = platesView(scene, parts.geo, floor.position.z);
  if (VER.v === 'motor') review.cfg = 'mpe'; Object.assign(review, HOME, STORY[RV].home?.(review.cfg, review.mag)); addEventListener('resize', size); size(); draw(); r.compile(scene, cam); requestAnimationFrame(tick);
  window.__fm = { version, get quick() { return qm; }, get board() { return bm; }, cables: () => ex.cables.map((w) => w.mesh), get ver() { return VER.key; }, shopping: () => shopping(parts).map((b) => [b.name, b.qty]), blocked, present, THREE: { Matrix4: THREE.Matrix4, Vector3: THREE.Vector3, Raycaster: THREE.Raycaster }, gap: (s, m = '2x') => gap({ ...HOME, ...STORY[RV].home('mpe', m), ...s }, m),  set(x) { frozen = true; stop(); p = target = x; draw(); return { calls: r.info.render.calls, tris: r.info.render.triangles }; }, free() { frozen = false; }, user, review, redraw() { panel(Math.min(N - 1, Math.floor(p))); draw(); }, get N() { return N; }, slices, order: (v) => order(v).map((r) => [r.bom ?? null, r.n, r.k, r.price, r.cost, r.url ?? null, !!r.optional]), get R() { return RV; }, plates: pv2.items, get orphans() { return parts.filter((x) => x.orphan).map((x) => x.id); }, parts, screen: (v) => scr(V(...v)), get names() { return STORY.map((s) => s.rail); } };
  window.__ready = true;
})();
