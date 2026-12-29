// Page shell (scroll, rail, play, orbit, scale bar) follows the 2-2-2-2 fractal memory page; the scene is an assembly instead of a zoom.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { STORY } from './story.js';
import { Cover, P, bench, objective } from './parts.js';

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
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0d10);
const pm = new THREE.PMREMGenerator(r); scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.62;
const cam = new THREE.PerspectiveCamera(FOV, 1, 5, 1500);
const sun = new THREE.DirectionalLight(0xfff2e0, 2.3); sun.position.set(-90, 120, 130); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -90, right: 90, top: 90, bottom: -90, near: 20, far: 420 }); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.12; scene.add(sun, sun.target); sun.target.position.set(0, -50, 0);
const model = () => { const g = new THREE.Group(); g.rotation.x = Math.PI / 2; scene.add(g); return g; }; // z down
const gNew = model(), gOld = model(), gS = model(), gA = model(), rig = bench(); scene.add(rig.group);
gNew.add(objective('objNew')); gOld.add(objective('objOld'));
const side = new Cover('side'), axial = new Cover('axial'); gS.add(side.group); gA.add(axial.group); scene.add(side.cap, axial.cap);
const bed = new THREE.Mesh(new THREE.BoxGeometry(130, 3, 80), new THREE.MeshStandardMaterial({ color: 0x24272c, roughness: 0.9 })); bed.receiveShadow = true; scene.add(bed);

const SL = P.side.slide, ZR = P.objective.ring_z, STAGE = -(P.objective.new.length + P.objective.working_distance), BOT = P.cover.floor_z + P.cover.floor_t;
const LEDGE = 0.8; // older nose sits this much deeper in the cup
/** Everything that depends on progress. cam: t target, h visible height in mm at the target, w needed width. */
const C = (t, h, w, az, el) => ({ t, h, w, az, el });
const CAM = [
  [[0, C([0, -48, 0], 150, 110, -62, -19)], [1, C([0, -44, 0], 150, 100, -48, 8)]],
  [[0.75, C([0, -34, 0], 62, 62, -30, 6)]],
  [[0.22, C([14, -50, 0], 125, 120, -38, 13)], [0.55, C([0, -46, 0], 84, 84, -62, 24)], [1, C([0, -46, 0], 84, 84, -62, 20)]],
  [[0.25, C([0, -44, 0], 78, 74, -66, 6)], [0.55, C([0, -30, 0], 40, 46, -76, 6)], [0.72, C([0, -30, 0], 40, 46, -76, 6)], [1, C([0, -46, 0], 100, 90, -58, 8)]],
  [[0.18, C([0, -72, 0], 170, 120, -34, 8)], [0.48, C([0, -62, 0], 140, 100, -34, 8)], [0.7, C([0, -36, 0], 66, 64, -30, 4)], [1, C([0, -36, 0], 66, 64, -30, 4)]],
  [[0.45, C([0, -44, 0], 74, 64, 0, 4)], [0.8, C([-15, -27, 0], 26, 26, 0, 3)], [1, C([-15, -27, 0], 26, 26, 0, 3)]],
  [[0.5, C([0, -62, 0], 92, 100, 0, 0)], [1, C([0, -62, 0], 90, 100, 0, 0)]],
  [[0.6, C([0, -44, 0], 92, 112, -28, 22)], [1, C([0, -44, 0], 92, 112, -20, 20)]],
];
const fitD = (c) => Math.max(c.h, c.w / cam.aspect) / 2 / Math.tan((FOV / 2) * DEG);
function camera(k, q) {
  const prev = k ? [0, CAM[k - 1].at(-1)[1]] : null, ks = prev ? [prev, ...CAM[k]] : CAM[k]; let i = 0; while (i < ks.length - 2 && q > ks[i + 1][0]) i++;
  const [qa, a] = ks[i], [qb, b] = ks[Math.min(i + 1, ks.length - 1)], u = qb > qa ? ease((q - qa) / (qb - qa)) : 1;
  return { t: V(...a.t).lerp(V(...b.t), u), d: Math.exp(lerp(Math.log(fitD(a)), Math.log(fitD(b)), u)), az: lerp(a.az, b.az, u), el: lerp(a.el, b.el, u) };
}
const X1 = V(-1, 0, 0), Z1 = V(0, 0, 1);
function state(k, q) {
  const s = { sv: false, dx: -75, ss: SL, sx: 0, sc: 0, av: false, as: 60, ax: 0, ac: 0, drop: 0, stage: 1, on: 1, ox: 0, old: 0, bed: 0, plot: null };
  if (k === 2) { s.sv = true; const a = seg(q, 0, 0.42), b = seg(q, 0.42, 0.94); s.dx = lerp(-85, -20, 1 - (1 - a) ** 2) + 20 * b * (1.15 - 0.15 * b); s.dx = Math.min(0, s.dx); s.plot = q > 0.3 ? 'lat' : null; }
  if (k === 3) { s.sv = true; s.dx = 0; s.ss = SL * (1 - lerp(0.86 * ease(seg(q, 0.05, 0.4)), 1, seg(q, 0.5, 0.75))); if (seg(q, 0.05, 0.4) < 1 && q < 0.5) s.ss = SL * (1 - 0.86 * ease(seg(q, 0.05, 0.4))); s.plot = q < 0.93 ? 'up' : null; }
  if (k === 4) { const out = ease(seg(q, 0, 0.12)); s.sv = out < 1; s.dx = 0; s.ss = SL * ease(seg(q, 0, 0.04)); if (q > 0.04) { s.dx = -85 * ease(seg(q, 0.04, 0.12)); s.ss = SL; } s.drop = 30 * ease(seg(q, 0, 0.1));
    s.av = q > 0.1; const e = seg(q, 0.12, 0.92); s.as = e < 0.45 ? lerp(56, 18, ease(e / 0.45)) : e < 0.68 ? lerp(18, 13, (e - 0.45) / 0.23) : e < 0.8 ? lerp(13, 1, ease((e - 0.68) / 0.12)) : lerp(1, 0, (e - 0.8) / 0.2); s.ax = 0; s.plot = q > 0.4 ? 'ax' : null; if (q <= 0.12) s.as = 56; }
  if (k === 5) { s.av = true; s.as = 0; s.drop = 30; s.ac = ease(seg(q, 0.05, 0.45)); }
  if (k === 6) { const e = ease(seg(q, 0, 0.5)); s.av = s.sv = true; s.as = 0; s.ac = 1; s.dx = 0; s.ss = 0; s.stage = 1 - e; s.ox = -25 * e; s.ax = s.ox; s.old = e; s.sx = 25 + 70 * (1 - e); s.sc = 1; s.drop = 30 + 60 * e; }
  if (k === 7) { const e = ease(seg(q, 0, 0.55)); s.av = s.sv = true; s.as = 0; s.dx = 0; s.ss = 0; s.ac = s.sc = 1 - e; s.ox = -25; s.ax = -25; s.sx = 25; s.old = 1; s.lift = 190 * e; s.stage = 0; s.bed = ease(seg(q, 0.3, 0.7)); }
  return s;
}
const user = { az: 0, el: 0 }; let mmPerPx = 0.1, W = 1, H = 1, cur = null;
function draw() {
  const k = Math.min(N - 1, Math.floor(p)), q = clamp01(p - k), s = (cur = state(k, q)), lift = s.lift ?? 0;
  gNew.position.set(s.ox, lift, 0); rig.group.position.x = s.ox; rig.group.children[0].visible = true; rig.group.position.y = lift; rig.stage.position.y = STAGE - s.drop - (1 - s.stage) * 120; rig.stage.visible = s.stage > 0.02;
  gOld.visible = s.old > 0; gOld.position.set(25 + 70 * (1 - s.old), lift, 0);
  side.group.visible = s.sv; axial.group.visible = s.av; bed.visible = s.bed > 0; bed.position.y = -BOT - 1.5 - 60 * (1 - s.bed);
  const oldSeat = k >= 6 ? LEDGE : 0; // older objective rests deeper, so the cover sits higher by that much
  gS.position.set(s.sx - s.dx, -s.ss + (k === 6 ? oldSeat : k === 7 ? oldSeat * (1 - s.bed) : 0), 0); gA.position.set(s.ax, -s.as, 0);
  const is = side.index(s.dx, s.ss), ia = axial.index(0, s.as); if (s.sv) side.pose(k < 7 ? is : lift > 15 ? 0 : side.index(0, Math.min(lift, SL - 0.5))); if (s.av) axial.pose(k < 7 ? ia : axial.index(0, lift)); // lifting the objective out bends the lips again
  axial.cut(Z1, V(s.ax, 0, 0.02), s.ac); if (k >= 5 && s.sc) side.cut(Z1, V(s.sx, 0, 0.02), s.sc); else side.cut(X1, V(0, 0, 0), 0);
  const c = camera(k, q), az = (c.az + user.az) * DEG, el = Math.max(-80, Math.min(85, c.el + user.el)) * DEG;
  cam.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(c.d).add(c.t); cam.lookAt(c.t); cam.near = c.d / 20; cam.far = c.d * 8; cam.updateProjectionMatrix();
  const vy = k === 6 ? 0.25 * ease(q / 0.5) : k === 7 ? 0.25 * (1 - ease(q / 0.6)) : 0, vx = W <= 700 ? 0 : k === 6 ? lerp(0.15, 0.17, ease(q / 0.5)) : k === 7 ? lerp(0.17, 0.06, ease(seg(q, 0.35, 0.8))) : 0.15; // vertical shift, not tilt: keeps the section edge-on
  cam.setViewOffset(W, H, -W * vx, H * ((W <= 700 && s.plot ? 0.07 : 0) - vy), W, H); cam.updateMatrixWorld();
  r.render(scene, cam); mmPerPx = (2 * c.d * Math.tan((FOV / 2) * DEG)) / H;
  overlay(k, q, s, is, ia);
}
// labels: [text, x, y, z, dx px, dy px]
const Rb = P.objective.body_d / 2, Rr = P.objective.ring_d / 2;
const camSide = (rad, y, sgn) => { const d = V(0, 0, 0).setFromMatrixColumn(cam.matrixWorld, 0).setY(0).normalize().multiplyScalar(rad * sgn); return [d.x, y, d.z]; };
function labels(k, q, s) {
  if (k === 0 && q < 0.7) return [['Lens to sample 34 mm', ...camSide(24, STAGE + 17, 1), 8, 0, 1, 17]];
  if (k === 1 && q > 0.45) return [['Grip ring ø 34.0 mm', ...camSide(Rr, -30, 1), 60, -20], ['Barrel ø 32.2 mm', ...camSide(Rb, -52, 1), 60, 14], ['Back edge, 23 mm from the mount', ...camSide(Rr - 0.5, -ZR[0] - 0.4, 1), 60, -46]];
  if (k === 3 && q > 0.52 && q < 0.8) return [[s.ss > 0.65 ? 'Lip riding on the ring' : 'Lip behind the back edge', ...camSide(16.9, -(P.objective.ring_z[0] - 0.4 + s.ss), -1), -70, -34]];
  if (k === 5 && q > 0.72) return [['Grip ring', -14.5, -30, 8.6, 70, 20], ['Lip, 45 degree catch', -16.9, -22.9, 0, -70, -30], ['Finger, 1.2 mm', -17.9, -32, 0, -70, 24]];
  if (k === 6 && q > 0.55) return [['Chamfered nose, 2.0 mm gap', s.ox, -62, 0, 0, 74, 0, 1], ['Rubber-ring nose, 0.7 mm gap', 25, -61.85, 0, 0, 74, 0, 0.35]];
  if (k === 7 && q > 0.7) return [['Slide-on', -25, -BOT, 26, -24, 16, 1], ['Side-click', 25, -BOT, 26, -24, 16, 1]];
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
function overlay(k, q, s, is, ia) {
  if (k !== shown) { shown = k; const t = STORY[k]; $('config').textContent = t.name; $('linetext').innerHTML = t.line; $('pop').innerHTML = t.info.map((x) => `<p>${x}</p>`).join(''); [...$('rail').children].forEach((b, i) => b.classList.toggle('on', i === k)); }
  drawLabels(labels(k, q, s));
  const m = $('meter'), c = s.plot === 'ax' ? axial : side, i = s.plot === 'ax' ? ia : is; m.style.opacity = s.plot ? 1 : 0; m.style.visibility = s.plot ? '' : 'hidden';
  if (s.plot) { plot(s.plot, c, i); const f = c.at(i, 7); $('mF').textContent = `${Math.abs(f) < 0.05 ? '0.0' : f.toFixed(1)} N`; $('lU').textContent = s.plot === 'ax' ? 'Fingers open' : 'Arms open'; $('mU').textContent = `${c.at(i, 9).toFixed(1)} mm`; $('mE').textContent = `${(100 * c.at(i, 12)).toFixed(1)} %`; }
  const want = mmPerPx * 130, e = 10 ** Math.floor(Math.log10(want)), v = [5, 2, 1].map((x) => x * e).find((x) => x <= want) ?? e; $('scale').firstElementChild.style.width = `${v / mmPerPx}px`; $('scale').lastElementChild.textContent = `${+v.toPrecision(1)} mm`;
}
function plot(kind, c, i) {
  const cv = $('plot'), dpr = Math.min(2, devicePixelRatio), w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const n = c.rec.length, split = side.rec.findIndex((q) => q[1] < SL - 1e-6); const [a, b, col, x0, x1, name] = kind === 'lat' ? [0, split - 1, 0, -20, 0, 'Sideways travel to go (mm)'] : kind === 'up' ? [split, n - 1, 1, SL, 0, 'Upward travel to go (mm)'] : [0, n - 1, 1, 17.5, 0, 'Upward travel to go (mm)'];
  const R = c.rec.slice(a, b + 1), hi = Math.max(...R.map((q) => q[8])) * 1.08, lo = Math.min(0, ...R.map((q) => q[6])) * 1.08, L = 26, B = 28, T = 6, X = (v) => L + ((v - x0) / (x1 - x0)) * (w - L - 6), Y = (v) => T + ((hi - v) / (hi - lo)) * (h - T - B);
  g.font = '10px -apple-system, Inter, sans-serif'; g.fillStyle = '#8d96a1'; g.strokeStyle = '#2a2f36'; g.lineWidth = 1; g.textAlign = 'right'; const st = hi - lo > 14 ? 10 : hi - lo > 9 ? 5 : 2;
  for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - 6, Y(v)); g.stroke(); g.fillText(`${v}`, L - 5, Y(v) + 3); }
  g.textAlign = 'center'; const xs = kind === 'up' ? 2 : 5; for (let v = 0; v <= Math.abs(x0 - x1); v += xs) g.fillText(`${v}`, X(Math.sign(x0) * v), h - 15); g.fillText(name, L + (w - L) / 2, h - 3); g.save(); g.translate(8, T + (h - T - B) / 2); g.rotate(-Math.PI / 2); g.fillText('Push (N)', 0, 0); g.restore();
  g.fillStyle = 'rgba(255,180,84,.2)'; g.beginPath(); R.forEach((q, j) => g[j ? 'lineTo' : 'moveTo'](X(q[col]), Y(q[8]))); [...R].reverse().forEach((q) => g.lineTo(X(q[col]), Y(q[6]))); g.fill();
  g.strokeStyle = '#ffb454'; g.lineWidth = 2; g.beginPath(); R.forEach((q, j) => g[j ? 'lineTo' : 'moveTo'](X(q[col]), Y(q[7]))); g.stroke();
  const x = c.at(Math.max(a, Math.min(b, i)), col); g.fillStyle = '#fff'; g.beginPath(); g.arc(X(x), Y(c.at(Math.max(a, Math.min(b, i)), 7)), 4, 0, 7); g.fill();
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
