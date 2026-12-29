// Ring light adapter page. Same shell as main.js (scroll, rail, play, orbit); different parts and story.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { STORY } from './ringstory.js';
import { Cover, P, bench, objective, std } from './parts.js';
import { Solid, ringLight, sleeveGeometry } from './ringparts.js';

const $ = (id) => document.getElementById(id), N = STORY.length, VH = 230, DEG = Math.PI / 180, FOV = 26;
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x), seg = (q, a, b) => clamp01((q - a) / (b - a)), lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => { const x = clamp01(t); return x * x * (3 - 2 * x); };
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const CUM = STORY.reduce((a, s) => [...a, a.at(-1) + s.span], [0]), SUM = CUM[N];
const track = $('track'); track.style.height = `${SUM * VH + 100}vh`;
const warp = (f) => { const y = clamp01(f) * SUM; let k = 0; while (k < N - 1 && y >= CUM[k + 1]) k++; return k + (y - CUM[k]) / STORY[k].span; };
const maxScroll = () => Math.max(1, track.offsetHeight - innerHeight);
const toScroll = (x) => { const k = Math.min(N - 1, Math.floor(x)); return ((CUM[k] + (x - k) * STORY[k].span) / SUM) * maxScroll(); };
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

// scene
const r = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, stencil: true, powerPreference: 'high-performance' });
r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.localClippingEnabled = true;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0d10); document.body.className = 'ring';
const pm = new THREE.PMREMGenerator(r); scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.62;
const cam = new THREE.PerspectiveCamera(FOV, 1, 5, 1500);
const sun = new THREE.DirectionalLight(0xfff2e0, 2.3); sun.position.set(-90, 120, 130); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -90, right: 90, top: 90, bottom: -90, near: 20, far: 420 }); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.12; scene.add(sun, sun.target); sun.target.position.set(0, -50, 0);
const model = () => { const g = new THREE.Group(); g.rotation.x = Math.PI / 2; scene.add(g); return g; }; // z down
const gO = model(), gA = model(), gL = new THREE.Group(), rig = bench(); scene.add(rig.group); gO.add(objective('objNew')); gA.add(gL);
const fingers = new Cover('adapter'), sleeve = new Solid(sleeveGeometry(), std(0x2b8c93, 0.56, 0), 3), light = ringLight(); gA.add(fingers.group, sleeve.group); gL.add(light.group); scene.add(fingers.cap, sleeve.cap, light.cap);
const bed = new THREE.Mesh(new THREE.BoxGeometry(130, 3, 90), new THREE.MeshStandardMaterial({ color: 0x24272c, roughness: 0.9 })); bed.receiveShadow = true; scene.add(bed);
const lamps = [0, 1, 2].map((i) => { const l = new THREE.SpotLight(0xf3f6ff, 0, 160, 0.42, 0.7, 0); l.target.position.set(0, -95, 0); scene.add(l, l.target); return l; });

const A = P.adapter, LIGHT = P.ringlight, O = P.objective, WD = O.working_distance, STAGE = -(O.new.length + WD), SEAT = -A.seat_gap, FRONT = A.z[1], OFF = 60, UNDER = 44; // UNDER: clear of the nose, still above the sample
const C = (t, h, w, az, el) => ({ t, h, w, az, el });
const CAM = [
  [[0, C([0, -82, 0], 205, 150, -40, 14)], [1, C([0, -88, 0], 200, 150, -30, 16)]],
  [[0.7, C([0, -98, 0], 112, 165, -30, 24)], [1, C([0, -98, 0], 108, 160, -26, 26)]],
  [[0.3, C([14, -91, 0], 74, 92, 0, 3)], [0.55, C([33, -88, 0], 38, 46, 0, 2)], [0.85, C([33, -88, 0], 36, 44, 0, 2)], [1, C([10, -90, 0], 96, 120, -20, 16)]],
  [[0.3, C([0, -64, 0], 150, 125, -30, 8)], [0.75, C([0, -44, 0], 108, 155, -34, 10)], [1, C([0, -42, 0], 106, 155, -34, 8)]],
  [[0.45, C([0, -36, 0], 72, 104, 0, 2)], [0.75, C([18, -31, 0], 28, 34, 0, 1)], [1, C([18, -31, 0], 28, 34, 0, 1)]],
  [[0.35, C([0, -58, 0], 128, 140, -30, 2)], [0.75, C([0, -58, 0], 120, 140, -44, -14)], [1, C([0, -58, 0], 120, 140, -50, -14)]],
  [[0.15, C([0, -56, 0], 122, 145, -46, 4)], [1, C([0, -58, 0], 124, 145, -30, 6)]],
  [[0.6, C([0, -86, 0], 78, 96, -28, 30)], [1, C([0, -86, 0], 78, 96, -18, 30)]],
];
const fitD = (c) => Math.max(c.h, c.w / cam.aspect) / 2 / Math.tan((FOV / 2) * DEG);
function camera(k, q) {
  const prev = k ? [0, CAM[k - 1].at(-1)[1]] : null, ks = prev ? [prev, ...CAM[k]] : CAM[k]; let i = 0; while (i < ks.length - 2 && q > ks[i + 1][0]) i++;
  const [qa, a] = ks[i], [qb, b] = ks[Math.min(i + 1, ks.length - 1)], u = qb > qa ? ease((q - qa) / (qb - qa)) : 1;
  return { t: V(...a.t).lerp(V(...b.t), u), d: Math.exp(lerp(Math.log(fitD(a)), Math.log(fitD(b)), u)), az: lerp(a.az, b.az, u), el: lerp(a.el, b.el, u) };
}
const Z1 = V(0, 0, 1);
/** s: adapter below its seat, L: light below the adapter, t: screws driven 0..1, cut: section, stage 0..1, lit 0..1 */
function state(k, q) {
  const e = (a, b) => ease(seg(q, a, b)), s = { s: OFF, L: 48, t: 0, cut: 0, stage: 0, lit: 0, lift: 0, bed: 0, plot: null };
  if (k === 1) s.L = 48 * (1 - e(0.08, 0.72));
  if (k === 2) { s.L = 0; s.cut = e(0, 0.25) * (1 - e(0.86, 0.98)); s.t = seg(q, 0.36, 0.78); }
  if (k > 2) { s.L = 0; s.t = 1; }
  if (k === 3) { s.s = q < 0.45 ? lerp(OFF, 18, e(0, 0.45)) : q < 0.68 ? lerp(18, 13, seg(q, 0.45, 0.68)) : q < 0.78 ? lerp(13, 1.2, e(0.68, 0.78)) : lerp(1.2, SEAT, seg(q, 0.78, 0.94)); s.plot = q > 0.4 ? 'on' : null; }
  if (k > 3) s.s = SEAT;
  if (k === 4) s.cut = e(0.05, 0.42);
  if (k === 5) { s.cut = 1 - e(0, 0.2); s.stage = e(0.1, 0.45); s.lit = e(0.5, 0.7); }
  if (k === 6) { s.stage = s.lit = 1; s.s = q < 0.5 ? lerp(SEAT, 1.2, seg(q, 0.15, 0.5)) : lerp(1.2, UNDER, e(0.5, 0.92)); s.plot = q > 0.04 && q < 0.8 ? 'off' : null; }
  if (k === 7) { s.s = UNDER; s.stage = 1 - e(0, 0.15); s.lit = 1 - e(0, 0.1); s.t = 1 - seg(q, 0.02, 0.2); s.lift = 230 * e(0.2, 0.62); s.bed = e(0.35, 0.65); }
  return s;
}
const user = { az: 0, el: 0 }; let mmPerPx = 0.1, W = 1, H = 1, cur = null;
function draw() {
  const k = Math.min(N - 1, Math.floor(p)), q = clamp01(p - k), s = (cur = state(k, q));
  gO.position.y = rig.group.position.y = s.lift; rig.stage.visible = s.stage > 0.01; rig.stage.position.y = STAGE - 130 * (1 - s.stage);
  gA.position.y = -s.s; gL.position.z = s.L - s.lift; light.screws(s.t); light.lit(s.lit);
  bed.visible = s.bed > 0; bed.position.y = -(FRONT + s.s) - 1.5 - 70 * (1 - s.bed);
  lamps.forEach((l, i) => { const a = (i * 2 + 0.5) * Math.PI / 3; l.position.set(37 * Math.cos(a), -s.s - FRONT - 1, 37 * Math.sin(a)); l.intensity = 2.4 * s.lit; });
  const i = fingers.index(0, s.s); fingers.pose(i);
  const o = V(0, 0, 0.02); fingers.cut(Z1, o, s.cut, 48); sleeve.cut(Z1, o, s.cut, 48); light.cut(Z1, o, s.cut, 48);
  const c = camera(k, q), az = (c.az + user.az) * DEG, el = Math.max(-80, Math.min(85, c.el + user.el)) * DEG;
  cam.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(c.d).add(c.t); cam.lookAt(c.t); cam.near = c.d / 20; cam.far = c.d * 8; cam.updateProjectionMatrix();
  cam.setViewOffset(W, H, W <= 700 ? 0 : -W * 0.13, H * (W <= 700 ? (s.plot ? 0.05 : -0.03) : 0), W, H); cam.updateMatrixWorld();
  r.render(scene, cam); mmPerPx = (2 * c.d * Math.tan((FOV / 2) * DEG)) / H; overlay(k, q, s, i);
}
// labels: [text, x, y, z, dx px, dy px]
const RO = A.outer_d / 2, side = (rad, y, sgn) => { const d = V(0, 0, 0).setFromMatrixColumn(cam.matrixWorld, 0).setY(0).normalize().multiplyScalar(rad * sgn); return [d.x, y, d.z]; };
function labels(k, q, s) {
  if (k === 0 && q < 0.8) return [['Objective', ...side(17, -34, 1), 60, -10], ['Adapter', ...side(RO, -94, 1), 60, -10], ['Ring light', ...side(LIGHT.outer_d / 2, -146, 1), 24, -26]];
  if (k === 1 && q > 0.8) return [['Three screws, 120 degrees apart', 57, -A.screw_z - s.s + 3, 0, 10, -60]];
  if (k === 2 && q > 0.58 && q < 0.85) return [['Countersink', RO - 1, -A.screw_z - s.s - 3, 0, 60, 96], ['Rigid sleeve', RO - 3.4, -A.screw_z - s.s + 6.4, 0, 60, -44], ['Finger, free to bend', 18, -A.screw_z - s.s - 4, 0, -50, 70]];
  if (k === 4 && q > 0.78) return [['Lip behind the back edge', 16.8, -23.3, 0, 60, -60], ['Cone on the front edge', 16.8, -37.7, 0, 60, 60], ['Gap, so the screws never press on the fingers', 20.2, -30, 0, 60, 0]];
  if (k === 5 && q > 0.5 && q < 0.97) return [['Light to sample 47 mm', ...side(38, (-FRONT + STAGE) / 2, 1), 8, 0, 1, WD / 2 + 6.5]];
  if (k === 7 && q > 0.72) return [['Countersinks at the lip end', ...side(RO, -A.screw_z - s.s, 1), 40, -40]];
  return [];
}
const pv = V(0, 0, 0);
function drawLabels(list) {
  let svg = '', html = '';
  for (const [t, x, y, z, ox, oy, bare, span] of list) {
    if (span) { const e = [span, -span].map((v) => { pv.set(x, y + v, z).project(cam); return [((pv.x + 1) / 2) * W, ((1 - pv.y) / 2) * H]; }); svg += `<line x1="${e[0][0]}" y1="${e[0][1]}" x2="${e[1][0]}" y2="${e[1][1]}"/>` + e.map(([a, b]) => `<line x1="${a - 6}" y1="${b}" x2="${a + 6}" y2="${b}"/>`).join(''); }
    pv.set(x, y, z).project(cam); const X = ((pv.x + 1) / 2) * W, Y = ((1 - pv.y) / 2) * H, f = W < 700 ? 0.45 : 1, ex = X + ox * f, ey = Y + oy * f, left = ox < 0 && !bare;
    if (!bare) svg += `<line x1="${X}" y1="${Y}" x2="${ex}" y2="${ey}"/><circle cx="${X}" cy="${Y}" r="2.5"/>`;
    html += `<div style="top:${ey - 10}px;${left ? `right:${W - ex + 6}px` : `left:${ex + (ox || bare ? 6 : -20)}px`}${ox === 0 && !bare ? ';margin-top:12px' : ''}">${t}</div>`;
  }
  const out = (svg ? `<svg>${svg}</svg>` : '') + html; if (out !== drawLabels.last) { $('labels').innerHTML = drawLabels.last = out; for (const e of $('labels').querySelectorAll('div')) { const b = e.getBoundingClientRect(), over = b.right - (W - 8); if (over > 0) e.style.transform = `translateX(${-over}px)`; else if (b.left < 8) e.style.transform = `translateX(${8 - b.left}px)`; } }
}
let shown = -1;
function overlay(k, q, s, i) {
  if (k !== shown) { shown = k; const t = STORY[k]; $('config').textContent = t.name; $('linetext').innerHTML = t.line; $('pop').innerHTML = t.info.map((x) => `<p>${x}</p>`).join(''); [...$('rail').children].forEach((b, i) => b.classList.toggle('on', i === k)); }
  drawLabels(labels(k, q, s));
  const m = $('meter'), c = fingers, F = s.plot === 'off' ? 16 : 7; m.style.opacity = s.plot ? 1 : 0; m.style.visibility = s.plot ? '' : 'hidden';
  if (s.plot) { plot(s.plot, c, i); const f = c.at(i, F); $('mF').previousElementSibling.textContent = F === 16 ? 'Pull' : 'Push'; $('mF').textContent = `${Math.abs(f) < 0.5 ? 0 : f.toFixed(0)} N`; $('lU').textContent = 'Fingers open'; $('mU').textContent = `${c.at(i, 9).toFixed(1)} mm`; $('mE').textContent = `${(100 * c.at(i, 12)).toFixed(1)} %`; }
  const want = mmPerPx * 130, e = 10 ** Math.floor(Math.log10(want)), v = [5, 2, 1].map((x) => x * e).find((x) => x <= want) ?? e; $('scale').firstElementChild.style.width = `${v / mmPerPx}px`; $('scale').lastElementChild.textContent = `${+v.toPrecision(1)} mm`;
}
function plot(kind, c, i) {
  const cv = $('plot'), dpr = Math.min(2, devicePixelRatio), w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const on = kind === 'on', o = on ? 6 : 15, x0 = on ? 17.5 : 0, x1 = on ? 0 : 17.5, R = c.rec.filter((q) => q[1] <= 17.5), hi = Math.max(...R.map((q) => q[o + 2])) * 1.08, lo = Math.min(0, ...R.map((q) => q[o])) * 1.08, L = 26, B = 28, T = 6, X = (v) => L + ((v - x0) / (x1 - x0)) * (w - L - 6), Y = (v) => T + ((hi - v) / (hi - lo)) * (h - T - B);
  g.font = '10px -apple-system, Inter, sans-serif'; g.fillStyle = '#8d96a1'; g.strokeStyle = '#2a2f36'; g.lineWidth = 1; g.textAlign = 'right';
  for (let v = Math.ceil(lo / 20) * 20; v <= hi; v += 20) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - 6, Y(v)); g.stroke(); g.fillText(`${v}`, L - 5, Y(v) + 3); }
  g.textAlign = 'center'; for (let v = 0; v <= 15; v += 5) g.fillText(`${v}`, X(v), h - 15); g.fillText(on ? 'Travel to go (mm)' : 'Travel from the seat (mm)', L + (w - L) / 2, h - 3); g.save(); g.translate(8, T + (h - T - B) / 2); g.rotate(-Math.PI / 2); g.fillText(on ? 'Push (N)' : 'Pull (N)', 0, 0); g.restore();
  g.fillStyle = 'rgba(255,180,84,.2)'; g.beginPath(); R.forEach((q, j) => g[j ? 'lineTo' : 'moveTo'](X(q[1]), Y(q[o + 2]))); [...R].reverse().forEach((q) => g.lineTo(X(q[1]), Y(q[o]))); g.fill();
  g.strokeStyle = '#ffb454'; g.lineWidth = 2; g.beginPath(); R.forEach((q, j) => g[j ? 'lineTo' : 'moveTo'](X(q[1]), Y(q[o + 1]))); g.stroke();
  const x = c.at(i, 1); if (x <= 17.5) { g.fillStyle = '#fff'; g.beginPath(); g.arc(X(x), Y(c.at(i, o + 1)), 4, 0, 7); g.fill(); }
}

// shell
let p = 0, target = 0, dirty = true, frozen = false, last = performance.now(), playing = false, playY = 0;
STORY.forEach((s, i) => { const b = document.createElement('button'); b.textContent = s.rail; b.onclick = () => { stop(); scrollTo({ top: toScroll(i + 0.97) + 1, behavior: 'instant' }); }; $('rail').append(b); });
const readScroll = () => { if (!frozen) target = warp(scrollY / maxScroll()); };
function tick(now) {
  const dt = Math.min(100, now - last); last = now;
  if (playing) { const y = Math.min(maxScroll(), (playY += (dt / 5200) * (maxScroll() / SUM))); scrollTo({ top: y, behavior: 'instant' }); target = warp(y / maxScroll()); if (y >= maxScroll()) stop(); }
  const g = reduced || frozen ? 1 : 1 - Math.exp(-dt / 110), np = Math.abs(target - p) < 1e-5 ? target : p + (target - p) * g;
  if (np !== p || dirty) { p = np; dirty = false; draw(); }
  requestAnimationFrame(tick);
}
function stop() { playing = false; $('play').textContent = 'Play'; }
function play() { if (scrollY >= maxScroll() - 2) scrollTo({ top: 0, behavior: 'instant' }); playY = scrollY; playing = true; $('play').textContent = 'Pause'; }
$('play').onclick = () => { playing ? stop() : play(); $('play').blur(); };
$('frame').onclick = () => { Object.assign(user, { az: 0, el: 0 }); dirty = true; };
addEventListener('scroll', () => { if (!playing) readScroll(); }, { passive: true });
for (const e of ['wheel', 'touchmove']) addEventListener(e, () => playing && stop(), { passive: true });
addEventListener('keydown', (e) => {
  if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); playing ? stop() : play(); }
  else if (['ArrowRight', 'ArrowLeft'].includes(e.code)) { stop(); const i = e.code === 'ArrowRight' ? Math.floor(target - 0.96) + 1 : Math.ceil(target - 0.98) - 1; scrollTo({ top: toScroll(Math.max(0, Math.min(N - 1, i) + 0.97)) + 1, behavior: 'instant' }); }
  else if (['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End'].includes(e.code)) stop();
});
const cv = $('view'); let grab = null;
cv.addEventListener('pointerdown', (e) => { grab = [e.clientX, e.clientY, user.az, user.el]; cv.setPointerCapture(e.pointerId); cv.classList.add('drag'); });
cv.addEventListener('pointermove', (e) => { if (!grab) return; user.az = grab[2] - (e.clientX - grab[0]) * 0.3; if (e.pointerType !== 'touch') user.el = grab[3] + (e.clientY - grab[1]) * 0.25; dirty = true; });
for (const e of ['pointerup', 'pointercancel']) cv.addEventListener(e, () => { grab = null; cv.classList.remove('drag'); });
const pop = $('pop'); let hide = 0;
for (const el of [$('info'), pop]) { el.addEventListener('mouseenter', () => { clearTimeout(hide); pop.classList.add('on'); }); el.addEventListener('mouseleave', () => { if (!pop.pin) hide = setTimeout(() => pop.classList.remove('on'), 160); }); }
$('info').onclick = (e) => { e.stopPropagation(); pop.pin = !pop.pin; pop.classList.toggle('on', pop.pin); }; addEventListener('click', (e) => { if (pop.pin && !pop.contains(e.target)) { pop.pin = false; pop.classList.remove('on'); } });
const size = () => { W = innerWidth; H = innerHeight; r.setPixelRatio(Math.min(2, devicePixelRatio)); r.setSize(W, H, false); cam.aspect = W / H; readScroll(); dirty = true; };
addEventListener('resize', size); size(); draw(); window.__ready = true;
window.__fm = { set(x) { frozen = true; stop(); p = target = x; draw(); return { calls: r.info.render.calls, tris: r.info.render.triangles }; }, user, renderer: r, N };
requestAnimationFrame(tick);
