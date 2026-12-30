// Ring light and drop-in cover page. Same shell as ring.js: first the light goes on (same steps as there), then the cover. Chapters are keyed by id.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { STORY } from './dropinstory.js';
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
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0d10); document.body.className = 'ring dropin';
const pm = new THREE.PMREMGenerator(r); scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.62;
const cam = new THREE.PerspectiveCamera(FOV, 1, 5, 1500);
const sun = new THREE.DirectionalLight(0xfff2e0, 2.3); sun.position.set(-90, 120, 130); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -90, right: 90, top: 90, bottom: -90, near: 20, far: 420 }); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.12; scene.add(sun, sun.target); sun.target.position.set(0, -50, 0);
const model = () => { const g = new THREE.Group(); g.rotation.x = Math.PI / 2; scene.add(g); return g; }; // z down
const gO = model(), gA = model(), gL = new THREE.Group(), rig = bench(); scene.add(rig.group); gO.add(objective('objNew')); gA.add(gL);
const fingers = new Cover('adapter'), caps = ['x2', 'x4'].map((v, j) => Object.assign(new Cover(`cap_${v}`, { id: 5 + j, base: new THREE.Color(0xa3b0c0), max: 0.005, face: 0xa9c4ec }), { v: { ...P.dropin, ...P.dropin_variants[v] }, tag: `${v[1]}x`, color: ['#7fb2ff', '#ffb454'][j], band: ['rgba(127,178,255,.2)', 'rgba(255,180,84,.2)'][j] })), cap = caps[0], // side by side while pushing up and in section, the first one elsewhere
 
  sleeve = new Solid(sleeveGeometry(), std(0x2b8c93, 0.56, 0), 3), light = ringLight(); gA.add(fingers.group, sleeve.group, ...caps.map((c) => c.group)); gL.add(light.group); scene.add(fingers.cap, sleeve.cap, light.cap, ...caps.map((c) => c.cap)); const TEAL = '#2b8c93', GREY = '#a3b0c0';
const bed = new THREE.Mesh(new THREE.BoxGeometry(180, 3, 90), new THREE.MeshStandardMaterial({ color: 0x24272c, roughness: 0.9 })); bed.receiveShadow = true; scene.add(bed);
const lamps = [0, 1, 2].map((i) => { const l = new THREE.SpotLight(0xf3f6ff, 0, 160, 0.42, 0.7, 0); l.target.position.set(0, -95, 0); scene.add(l, l.target); return l; });

const A = P.adapter, LIGHT = P.ringlight, O = P.objective, WD = O.working_distance, STAGE = -(O.new.length + WD), SEAT = -A.seat_gap, FRONT = A.z[1], OFF = 60, UNDER = 44, D = cap.v, DROP = D.drop, OUT = -78, FAR = -190, BOT = D.floor_z + D.floor_t; // cover positions relative to its seat
const C = (t, h, w, az, el) => ({ t, h, w, az, el });
const CAM = {
  parts: [[0, C([-22, -76, 0], 205, 205, -34, 12)], [1, C([0, -88, 0], 200, 150, -30, 16)]],
  lighton: [[0.7, C([0, -98, 0], 112, 165, -30, 24)], [1, C([0, -98, 0], 108, 160, -26, 26)]],
  screws: [[0.3, C([14, -91, 0], 74, 92, 0, 3)], [0.55, C([33, -88, 0], 38, 46, 0, 2)], [0.85, C([33, -88, 0], 36, 44, 0, 2)], [1, C([10, -90, 0], 96, 120, -20, 16)]],
  snapon: [[0.3, C([0, -64, 0], 150, 125, -30, 8)], [0.75, C([0, -44, 0], 108, 155, -34, 10)], [1, C([0, -42, 0], 106, 155, -34, 8)]],
  grip: [[0.45, C([0, -36, 0], 72, 104, 0, 2)], [0.75, C([18, -31, 0], 28, 34, 0, 1)], [1, C([18, -31, 0], 28, 34, 0, 1)]],
  lit: [[0.35, C([0, -58, 0], 128, 140, -30, 2)], [0.75, C([0, -58, 0], 120, 140, -44, -14)], [1, C([0, -58, 0], 120, 140, -50, -14)]],
  overview: [[0, C([-14, -60, 0], 128, 190, -38, 10)], [1, C([-16, -58, 0], 124, 185, -32, 6)]],
  slots: [[0.4, C([0, -50, 0], 88, 132, -40, -56)], [1, C([0, -50, 0], 84, 126, -20, -60)]],
  cover: [[0, C([FAR, -61, 0], 60, 90, 62, 26)], [1, C([FAR, -61, 0], 54, 84, 28, 24)]],
  slidein: [[0, C([-26, -64, 0], 110, 175, -30, 9)], [0.25, C([-22, -66, 0], 92, 150, -28, 8)], [0.8, C([-4, -64, 0], 74, 104, -14, 6)], [1, C([-2, -62, 0], 70, 100, -12, 5)]],
  pushup: [[0.25, C([0, -56, 0], 66, 70, -30, -8)], [1, C([0, -55, 0], 64, 68, -36, -8)]],
  latch: [[0.35, C([-4, -52, 0], 60, 58, 0, 2)], [0.62, C([-19, -53, 0], 30, 24, 0, 1)], [1, C([-19, -53, 0], 30, 24, 0, 1)]],
  release: [[0.3, C([0, -58, 0], 64, 92, -34, -6)], [0.55, C([-4, -60, 0], 78, 110, -30, 4)], [1, C([-14, -62, 0], 118, 180, -36, 8)]],
  snapoff: [[0.15, C([0, -56, 0], 122, 145, -46, 4)], [1, C([0, -58, 0], 124, 145, -30, 6)]],
  print: [[0.6, C([-46, -84, 0], 126, 262, -24, 34)], [1, C([-46, -84, 0], 126, 262, -14, 34)]],
};
const fitD = (c) => Math.max(c.h, c.w / cam.aspect) / 2 / Math.tan((FOV / 2) * DEG);
function camera(k, q) {
  const prev = k ? [0, CAM[STORY[k - 1].id].at(-1)[1]] : null, own = CAM[STORY[k].id], ks = prev ? [prev, ...own] : own; let i = 0; while (i < ks.length - 2 && q > ks[i + 1][0]) i++;
  const [qa, a] = ks[i], [qb, b] = ks[Math.min(i + 1, ks.length - 1)], u = qb > qa ? ease((q - qa) / (qb - qa)) : 1;
  return { t: V(...a.t).lerp(V(...b.t), u), d: Math.exp(lerp(Math.log(fitD(a)), Math.log(fitD(b)), u)), az: lerp(a.az, b.az, u), el: lerp(a.el, b.el, u) };
}
const Z1 = V(0, 0, 1);
const AT = Object.fromEntries(STORY.map((s, i) => [s.id, i]));
/** s: adapter below its seat, L: light below the adapter, t: screws driven, x and d: cover sideways and down from its latched place on the adapter,
 *  sq: legs squeezed 0..1, cut: section, stage 0..1, lit 0..1 */
function state(k, q) {
  const id = STORY[k].id, e = (a, b) => ease(seg(q, a, b)), s = { s: SEAT, L: 0, t: 1, x: FAR, d: DROP, sq: 0, cut: 0, stage: 0, lit: 0, lift: 0, bed: 0, plot: null };
  if (id === 'parts') Object.assign(s, { s: OFF, L: 48, t: 0, x: OUT, d: -58 });
  if (id === 'lighton') Object.assign(s, { s: OFF, L: 48 * (1 - e(0.08, 0.72)), t: 0, x: lerp(OUT, FAR, e(0, 0.25)), d: -58 });
  if (id === 'screws') { s.s = OFF; s.cut = e(0, 0.25) * (1 - e(0.86, 0.98)); s.t = seg(q, 0.36, 0.78); }
  if (id === 'snapon') { s.s = q < 0.45 ? lerp(OFF, 18, e(0, 0.45)) : q < 0.68 ? lerp(18, 13, seg(q, 0.45, 0.68)) : q < 0.78 ? lerp(13, 1.2, e(0.68, 0.78)) : lerp(1.2, SEAT, seg(q, 0.78, 0.94)); s.plot = q > 0.4 ? 'on' : null; }
  if (id === 'grip') s.cut = e(0.05, 0.42);
  if (id === 'lit') { s.cut = 1 - e(0, 0.2); s.stage = e(0.1, 0.45); s.lit = e(0.5, 0.7); }
  if (k >= AT.overview) s.stage = 1;
  if (id === 'overview') { s.x = lerp(FAR, OUT, e(0, 0.5)); s.lit = 1 - e(0.8, 1); }
  if (id === 'slots') s.x = lerp(OUT, FAR, e(0, 0.3));
  if (id === 'slidein') s.x = lerp(OUT, 0, e(0.12, 0.85));
  if (id === 'pushup') { s.x = 0; s.d = q < 0.4 ? lerp(DROP, 4, e(0.1, 0.4)) : lerp(4, 0, seg(q, 0.4, 0.86)); s.plot = q > 0.04 ? 'cover' : null; }
  if (id === 'latch') { s.x = s.d = 0; s.cut = e(0.04, 0.34) * (1 - e(0.93, 1)); }
  if (id === 'release') { s.sq = e(0.08, 0.26) * (1 - e(0.5, 0.58)); s.d = DROP * e(0.3, 0.48); s.x = OUT * e(0.56, 0.84); s.lit = e(0.8, 0.95); }
  if (id === 'snapoff') { s.x = lerp(OUT, FAR, e(0, 0.22)); s.lit = 1; s.s = q < 0.5 ? lerp(SEAT, 1.2, seg(q, 0.22, 0.5)) : lerp(1.2, UNDER, e(0.5, 0.92)); s.plot = q > 0.08 && q < 0.8 ? 'off' : null; } // the cover is gone before the cable comes down
  if (id === 'print') { s.s = UNDER; s.stage = 1 - e(0, 0.15); s.lit = 1 - e(0, 0.1); s.t = 1 - seg(q, 0.02, 0.2); s.lift = 230 * e(0.2, 0.58); s.bed = e(0.35, 0.62); s.x = lerp(FAR, -62, e(0.5, 0.76)); s.d = FRONT - BOT; }
  return s;
}
const user = { az: 0, el: 0 }; let mmPerPx = 0.1, W = 1, H = 1, cur = null;
function draw() {
  const k = Math.min(N - 1, Math.floor(p)), q = clamp01(p - k), s = (cur = state(k, q));
  gO.position.y = rig.group.position.y = s.lift;  rig.stage.position.y = STAGE - 130 * (1 - s.stage);
  gA.position.y = -s.s; gL.position.z = s.L - s.lift; light.screws(s.t); light.lit(s.lit);
  bed.visible = s.bed > 0; bed.position.y = -(FRONT + s.s) - 1.5 - 70 * (1 - s.bed); bed.position.x = -60;
  lamps.forEach((l, i) => { const a = (i * 2 + 0.5) * Math.PI / 3; l.position.set(37 * Math.cos(a), -s.s - FRONT - 1, 37 * Math.sin(a)); l.intensity = 2.4 * s.lit; });
  const fm = k < AT.overview || STORY[k].id === 'snapoff' ? 0.007 : 1; if (fingers.max !== fm) { fingers.max = fm; fingers.last = -1; } // finger strain is coloured only in the ring light steps
  const fi = fingers.index(0, s.s); fingers.pose(fi);
  const id = STORY[k].id, poses = caps.map((c, j) => { // the last three poses are held, squeezed, relaxed
    const last = c.rec.length - 1, i = s.sq ? (s.d >= DROP ? last - s.sq : last - 2 + s.sq) : c.index(0, s.d < 0 ? DROP : s.d);
    c.group.position.set(s.x - (id === 'print' ? 58 * j : 0), 0, id === 'print' ? FRONT - c.v.floor_z - c.v.floor_t : s.d); if (!j || id === 'print' || id === 'pushup' || id === 'latch') c.pose(i); return i;
  });
  const o = V(0, 0, 0.02); fingers.cut(Z1, o, s.cut, 48); sleeve.cut(Z1, o, s.cut, 48); light.cut(Z1, o, s.cut, 48);
  // one full view, or a column for title and plot plus one view per cover
  const u = id === 'pushup' ? ease(seg(q, 0, 0.1)) : id === 'latch' ? 1 - ease(seg(q, 0.93, 1)) : 0, phone = W <= 700, col = phone ? 0 : 0.29, pw = (1 - col) / 2;
  const panes = u > 0 ? [{ x: col * W * u, w: lerp(W, pw * W - 10, u) }, { x: W - pw * W * u, w: pw * W - 10 }] : [{ x: 0, w: W }];
  document.body.classList.toggle('split', u > 0); r.setScissorTest(false); r.setViewport(0, 0, W, H); r.setClearColor(0x0b0d10); r.clear(); r.setScissorTest(true); svg = html = '';
  panes.forEach((pane, n) => {
    caps.forEach((c, j) => { c.group.visible = u > 0 ? j === n : (!j || id === 'print') && (s.x > FAR || id === 'cover'); c.cut(Z1, o, s.cut, 48); });
    r.setViewport(pane.x, 0, pane.w, H); r.setScissor(pane.x, 0, pane.w, H); cam.aspect = pane.w / H;
    const c = camera(k, q), az = (c.az + user.az) * DEG, el = Math.max(-80, Math.min(85, c.el + user.el)) * DEG;
    cam.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(c.d).add(c.t); cam.lookAt(c.t); rig.stage.visible = s.stage > 0.01 && (cam.position.y > STAGE - 4 || !['slots', 'cover'].includes(id)); // out of the way when looking up at the slots
    cam.near = c.d / 20; cam.far = c.d * 8; cam.updateProjectionMatrix();
    cam.setViewOffset(pane.w, H, phone ? 0 : -W * 0.13 * (n ? 0 : 1 - u), H * (phone ? (s.plot ? 0.05 : -0.03) : 0), pane.w, H); cam.updateMatrixWorld();
    r.render(scene, cam); mmPerPx = (2 * c.d * Math.tan((FOV / 2) * DEG)) / H; collect(labels(k, q, s, caps[n]), pane);
    if (u > 0.98) html += `<div class="which${id === 'latch' ? ' low' : ''}" style="left:${pane.x}px;width:${pane.w}px"><b style="color:${caps[n].color}">${caps[n].tag} latch force</b><br>Legs ${(26 - caps[n].v.leg_in).toFixed(1)} mm, floor ${caps[n].v.floor_t.toFixed(1)} mm</div>`;
  });
  overlay(k, q, s, s.plot === 'cover' ? poses : fi);
}
// labels: [text, x, y, z, dx px, dy px]
const RO = A.outer_d / 2, side = (rad, y, sgn) => { const d = V(0, 0, 0).setFromMatrixColumn(cam.matrixWorld, 0).setY(0).normalize().multiplyScalar(rad * sgn); return [d.x, y, d.z]; };
function labels(k, q, s, own) {
  const id = STORY[k].id;
  if (id === 'parts' && q < 0.8) return [['Objective', ...side(17, -34, 1), 60, -10], ['Adapter', ...side(RO, -94, 1), 60, -10], ['Ring light', ...side(LIGHT.outer_d / 2, -146, 1), 24, -26], ['Lens cover', OUT + 12, -BOT - s.s - s.d + 1, 23, 30, 50]];
  if (id === 'lighton' && q > 0.8) return [['Three screws, 120 degrees apart', 57, -A.screw_z - s.s + 3, 0, 10, -60]];
  if (id === 'screws' && q > 0.58 && q < 0.85) return [['Countersink', RO - 1, -A.screw_z - s.s - 3, 0, 60, 96], ['Rigid sleeve', RO - 3.4, -A.screw_z - s.s + 6.4, 0, 60, -44], ['Finger, free to bend', 18, -A.screw_z - s.s - 4, 0, -50, 70]];
  if (id === 'grip' && q > 0.78) return [['Lip behind the back edge', 16.8, -23.3, 0, 60, -60], ['Cone on the front edge', 16.8, -37.7, 0, 60, 60], ['Gap, so the screws never press on the fingers', 20.2, -30, 0, 60, 0]];
  if (id === 'lit' && q > 0.5 && q < 0.97) return [['Light to sample 47 mm', ...side(38, (-FRONT + STAGE) / 2, 1), 8, 0, 1, WD / 2 + 6.5]];
  if (id === 'overview' && q > 0.5 && q < 0.9) return [['Ring light on its adapter', ...side(LIGHT.outer_d / 2, -40, 1), 30, -46], ['Lens', 10, -O.new.length, 0, 90, 26], ['Cover', OUT + 10, -BOT - s.d + 2, 20, 30, 50]];
  if (id === 'slots' && q > 0.45) return [['Slot, one of three', 25.4 * Math.cos(Math.PI / 3), -FRONT, 25.4 * Math.sin(Math.PI / 3), 70, 90]];
  if (id === 'cover' && q > 0.4) return [['Low front edge lets the barrel in', FAR + 17, -D.front_rim_z - s.d, 3, 60, 70], ['Cradle stops it on center', FAR - 13, -D.cradle_z - s.d, -11, -40, -70], ['Spring leg with a latch bump', FAR + 13, -45.2 - s.d, 23, 50, -70]];
  if (id === 'slidein' && q > 0.86) return [[`${(BOT + DROP - O.new.length).toFixed(1)} mm below the nose`, ...side(30, -(O.new.length + BOT + s.d) / 2, 1), 8, 0, 1, (BOT + s.d - O.new.length) / 2]];
  if (id === 'latch' && q > 0.64 && q < 0.92) return [['Latch bump', -26.3, -45.1, 0, 50, 70], ['Leg', -(26 + own.v.leg_in) / 2 - 0.05, -57, 0, 60, 0], ['Rounded corner', -(own.v.leg_in - 0.9), -62.2, 0, 50, -50], ['Floor', -21.5, -own.v.floor_z - own.v.floor_t / 2, 0, 40, 50]];
  if (id === 'release' && q > 0.2 && q < 0.32) return [['Squeeze here', 13, -56, 22.8, 60, 60]];
  if (id === 'print' && q > 0.8) return [['Adapter with slots', ...side(RO, -FRONT - s.s + 14, 1), 16, 90], ...caps.map((c, j) => [`${c.tag} cover`, -62 - 58 * j, -FRONT - s.s + 22, 24, -40, -80])];
  return [];
}
const pv = V(0, 0, 0); let svg = '', html = '';
function collect(list, pane) {
  for (const [t, x, y, z, ox, oy, bare, span] of list) {
    if (span) { const e = [span, -span].map((v) => { pv.set(x, y + v, z).project(cam); return [pane.x + ((pv.x + 1) / 2) * pane.w, ((1 - pv.y) / 2) * H]; }); svg += `<line x1="${e[0][0]}" y1="${e[0][1]}" x2="${e[1][0]}" y2="${e[1][1]}"/>` + e.map(([a, b]) => `<line x1="${a - 6}" y1="${b}" x2="${a + 6}" y2="${b}"/>`).join(''); }
    pv.set(x, y, z).project(cam); const X = pane.x + ((pv.x + 1) / 2) * pane.w, Y = ((1 - pv.y) / 2) * H, f = W < 700 ? 0.45 : 1, ex = X + ox * f, ey = Y + oy * f, left = ox < 0 && !bare;
    if (!bare) svg += `<line x1="${X}" y1="${Y}" x2="${ex}" y2="${ey}"/><circle cx="${X}" cy="${Y}" r="2.5"/>`;
    html += `<div style="top:${ey - 10}px;${left ? `right:${W - ex + 6}px` : `left:${ex + (ox || bare ? 6 : -20)}px`}${ox === 0 && !bare ? ';margin-top:12px' : ''}">${t}</div>`;
  }
}
function drawLabels() {
  const out = (svg ? `<svg>${svg}</svg>` : '') + html; if (out !== drawLabels.last) { $('labels').innerHTML = drawLabels.last = out; for (const e of $('labels').querySelectorAll('div:not(.which)')) { const b = e.getBoundingClientRect(), over = b.right - (W - (W > 700 ? 56 : 8)); if (over > 0) e.style.transform = `translateX(${-over}px)`; else if (b.left < 8) e.style.transform = `translateX(${8 - b.left}px)`; } }
}
let shown = -1;
function overlay(k, q, s, i) {
  if (k !== shown) { shown = k; const t = STORY[k]; $('config').textContent = t.name; $('linetext').innerHTML = t.line; $('pop').innerHTML = t.info.map((x) => `<p>${x}</p>`).join(''); [...$('rail').children].forEach((b, i) => b.classList.toggle('on', i === k)); }
  drawLabels();
  const m = $('meter'), own = s.plot === 'cover', F = s.plot === 'off' ? 16 : 7; m.style.opacity = s.plot ? 1 : 0; m.style.visibility = s.plot ? '' : 'hidden';
  if (s.plot) {
    const cs = own ? caps : [fingers], at = own ? i : [i]; plot(s.plot, cs, at);
    const row = (col, fmt) => cs.map((c, j) => (own ? `<small style="color:${c.color}">${c.tag}</small> ` : '') + fmt(c.at(at[j], col))).join('<br>');
    $('mF').previousElementSibling.textContent = F === 16 ? 'Pull' : 'Push'; $('mF').innerHTML = row(F, (f) => `${Math.abs(f) < (own ? 0.05 : 0.5) ? 0 : f.toFixed(own ? 1 : 0)} N`);
    $('lU').textContent = own ? 'Legs bend' : 'Fingers open'; $('mU').innerHTML = row(9, (x) => `${x.toFixed(1)} mm`); $('mE').previousElementSibling.textContent = own ? 'Leg strain' : 'Peak strain'; $('mE').innerHTML = row(12, (x) => `${(100 * x).toFixed(own ? 2 : 1)} %`);
    $('ramp').lastElementChild.textContent = `Strain ${own ? 0.5 : 0.7} %`; $('ramp').firstElementChild.style.background = `linear-gradient(to right, ${own ? GREY : TEAL}, #ffd24a 50%, #ff4a2b)`;
  }
  const want = mmPerPx * 130, e = 10 ** Math.floor(Math.log10(want)), v = [5, 2, 1].map((x) => x * e).find((x) => x <= want) ?? e; $('scale').firstElementChild.style.width = `${v / mmPerPx}px`; $('scale').lastElementChild.textContent = `${+v.toPrecision(1)} mm`;
}
function plot(kind, cs, at) {
  const cv = $('plot'), dpr = Math.min(2, devicePixelRatio), w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const on = kind !== 'off', own = kind === 'cover', far = own ? 5 : 17.5, dv = own ? 5 : 20, dx = own ? 1 : 5, o = on ? 6 : 15, x0 = on ? far : 0, x1 = on ? 0 : far, RS = cs.map((c) => c.rec.filter((q) => q[1] <= far && (!own || q[1] >= 0))), R = RS.flat(), hi = Math.max(...R.map((q) => q[o + 2])) * 1.08, lo = Math.min(0, ...R.map((q) => q[o])) * 1.08, L = 26, B = 28, T = 6, X = (v) => L + ((v - x0) / (x1 - x0)) * (w - L - 6), Y = (v) => T + ((hi - v) / (hi - lo)) * (h - T - B);
  g.font = '10px -apple-system, Inter, sans-serif'; g.fillStyle = '#8d96a1'; g.strokeStyle = '#2a2f36'; g.lineWidth = 1; g.textAlign = 'right';
  for (let v = Math.ceil(lo / dv) * dv; v <= hi; v += dv) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - 6, Y(v)); g.stroke(); g.fillText(`${v}`, L - 5, Y(v) + 3); }
  g.textAlign = 'center'; for (let v = 0; v <= far; v += dx) g.fillText(`${v}`, X(v), h - 15); g.fillText(on ? 'Travel to go (mm)' : 'Travel from the seat (mm)', L + (w - L) / 2, h - 3); g.save(); g.translate(8, T + (h - T - B) / 2); g.rotate(-Math.PI / 2); g.fillText(on ? 'Push (N)' : 'Pull (N)', 0, 0); g.restore();
  cs.forEach((c, n) => {
    const R = RS[n], i = at[n]; g.fillStyle = c.band ?? 'rgba(255,180,84,.2)'; g.beginPath(); R.forEach((q, j) => g[j ? 'lineTo' : 'moveTo'](X(q[1]), Y(q[o + 2]))); [...R].reverse().forEach((q) => g.lineTo(X(q[1]), Y(q[o]))); g.fill();
    g.strokeStyle = c.color ?? '#ffb454'; g.lineWidth = 2; g.beginPath(); R.forEach((q, j) => g[j ? 'lineTo' : 'moveTo'](X(q[1]), Y(q[o + 1]))); g.stroke();
    const x = c.at(i, 1); if (x <= far && (!own || x >= 0)) { g.fillStyle = '#fff'; g.beginPath(); g.arc(X(x), Y(c.at(i, o + 1)), 4, 0, 7); g.fill(); }
  });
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
