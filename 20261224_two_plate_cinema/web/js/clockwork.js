// The drive of the glass clock, from the CAD export: data/clockwork/clock_drive.glb and motion.json (lengths in mm, beam along the model's z).
import * as THREE from 'three';
import { OrbitControls } from '../vendor/three/OrbitControls.js';
import { GLTFLoader } from '../vendor/three/loaders/GLTFLoader.js';
import { Engine } from './engine.js';

const $ = (s) => document.querySelector(s);
const RAD = Math.PI / 180, clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem('glass-cinema.' + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('glass-cinema.' + k, JSON.stringify(v)); } catch { /* storage off */ } },
};
const phone = matchMedia('(max-width: 720px)'), calm = matchMedia('(prefers-reduced-motion: reduce)');
const params = new URLSearchParams(location.search);
const LID = ['Lid', 'Lid screw', 'Exit window', 'Dust cover', 'Minute motor', 'Minute motor shaft', 'Minute pinion'];
const WHOLE = new Set(['Fixed plate', 'Hour plate', 'Minute plate', 'Hour seat ball', 'Minute seat ball', 'Hour groove ring', 'Minute groove ring']); // never cut
const CUT_FROM = -118.6, CUT_TO = -1.4; // degrees about the beam, just beside the axes of pins and motors
const REST = 3000; // ms between steps

const S = { minute: 0, t: 0, moving: false, playing: false, once: false, mode: 'quick', speed: 1 / 8, restUntil: 0, explode: 0, cut: true, cover: false };
let M, reel, engine, scene, camera, renderer, controls, beam, raf = 0, last = 0, timer = 0, laser = null;
const groups = {}, meshes = [], springs = [];

// ---------- the movement ----------
const local = () => { const d = new Date(); return (d.getHours() % 12) * 60 + d.getMinutes(); };
const isHour = () => S.minute % 60 === 59;
const stages = () => { const T = M.time_s, h = isHour(); return h ? [2 * T.lift, T.hour_turn, 2 * T.lift] : [T.lift, T.minute_turn, T.lift]; };
const length = () => stages().reduce((a, b) => a + b);
const smooth = (x) => x - Math.sin(2 * Math.PI * x) / (2 * Math.PI);

// Where everything is, a time t in seconds into the step that starts at the current minute.
function pose() {
  const [up, turn, down] = stages(), h = isHour(), top = h ? M.both_lifted_deg : M.minute_lifted_deg, t = S.t;
  const cam = t < up ? (top * t) / up : t < up + turn ? top : top * (1 - clamp((t - up - turn) / down, 0, 1));
  const k = smooth(clamp((t - up) / turn, 0, 1));
  const f = clamp(cam / 2, 0, M.rows.length - 1), i = Math.min(M.rows.length - 2, Math.floor(f)), r = M.rows[i], q = M.rows[i + 1];
  const [hourGear, minuteGear, hourCell, minuteCell] = [1, 2, 3, 4].map((c) => r[c] + (q[c] - r[c]) * (f - i));
  return {
    cam, hourGear, minuteGear, hourCell, minuteCell,
    minute: (S.minute + k) * 6, hour: (Math.floor(S.minute / 60) + (h ? k : 0)) * 30,
    text: t <= 0 || t >= up + turn + down ? 'Both plates seated, laser on'
      : t < up ? (h && cam > 45 ? 'Lifting the hour plate' : 'Lifting the minute plate')
        : t < up + turn ? (h ? 'Turning both, 30 and 6 degrees' : 'Turning the minute plate, 6 degrees')
          : h && cam > 45 ? 'Lowering the hour plate' : 'Lowering the minute plate',
    seated: t <= 0 || t >= up + turn + down,
  };
}

function place(p) {
  const set = (name, z, deg) => {
    const g = groups[name], c = M.pivots_mm[name], a = deg * RAD;
    if (!g) return;
    g.rotation.z = a;
    if (c) g.position.set(c[0] - (c[0] * Math.cos(a) - c[1] * Math.sin(a)), c[1] - (c[0] * Math.sin(a) + c[1] * Math.cos(a)), z);
    else g.position.z = z;
  };
  set('hour cell', p.hourCell, p.hour);
  set('minute cell', p.minuteCell, p.minute);
  set('hour carrier', p.hourGear, p.hour);
  set('minute carrier', p.minuteGear, p.minute);
  set('hour elevator', p.hourGear, 0);
  set('minute elevator', p.minuteGear, 0);
  set('hour pinion', 0, p.hour * M.pinion_ratio);
  set('minute pinion', 0, p.minute * M.pinion_ratio);
  set('cam', 0, -p.cam);
  set('cam cage', 0, -p.cam / 2);
  set('lift pinion', 0, -p.cam * M.lift_pinion_turns_per_cam_turn);
  for (const s of springs) { // the upper end stays, the lower end rides on the lifting arm
    const lift = s.name[0] === 'H' ? p.hourGear : p.minuteGear, [z0, z1] = s.ends, k = (z1 - z0 - lift) / (z1 - z0);
    s.mesh.scale.z = k;
    s.mesh.position.z = z1 * (1 - k) - lift + S.explode * M.explode_mm[s.name];
  }
}

function commit() { S.minute = (S.minute + 1) % 720; S.t = 0; S.moving = false; }

function advance(now) {
  const dt = Math.min(100, now - last) / 1000;
  last = now;
  if (S.moving) {
    S.t += dt * S.speed;
    if (S.t >= length()) {
      commit();
      if (S.once) { S.once = S.playing = false; }
      S.restUntil = now + REST;
    }
  } else if (S.playing) {
    if (S.mode === 'real' && !S.once ? local() !== S.minute : now >= S.restUntil) {
      if (S.mode === 'real' && !S.once && (local() - S.minute + 720) % 720 > 1) { S.minute = local(); S.t = 0; } else S.moving = true;
    }
  }
}

// ---------- drawing on demand ----------
function invalidate() { if (!raf && !document.hidden) raf = requestAnimationFrame(tick); }

function tick(now) {
  raf = 0;
  if (!M) return;
  advance(now);
  const p = pose();
  place(p);
  if (beam) beam.visible = p.seated;
  panel(p);
  drawWall(p.seated);
  renderer.render(scene, camera);
  if (S.moving || controls.update()) invalidate();
  else if (S.playing) { clearTimeout(timer); timer = setTimeout(() => { last = performance.now(); invalidate(); }, S.mode === 'real' && !S.once ? 250 : Math.max(16, S.restUntil - now)); }
}

function drawWall(on) {
  const c = $('#wallpic'), key = on ? S.minute + (S.t > 0 ? 1 : 0) : -1;
  if (key === laser) return;
  const x = c.getContext('2d', { alpha: false });
  if (!on) {
    x.fillStyle = '#050607'; x.fillRect(0, 0, c.width, c.height);
    x.fillStyle = '#8b949d'; x.font = '26px system-ui, sans-serif'; x.textAlign = 'center'; x.fillText('Laser off', c.width / 2, c.height / 2 + 9);
    laser = -1;
  } else if (engine) {
    const o = reel.optics, w = o.win_w * 0.56, h = w / 2.8;
    engine.set({ angles: [...reel.angles[key % 720]] });
    if (engine.render({ u0: -w, u1: w, v0: o.win_cy - h, v1: o.win_cy + h, width: 560, height: 200, exposure: 1, gamma: 2.2, supersample: 0 }) === false) return;
    if (c.width !== 560) { c.width = 560; c.height = 200; }
    x.drawImage(engine.canvas, 0, 0, 560, 200);
    laser = key;
  }
}

// ---------- panel ----------
const PLAY = '<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9.5-5.5z"/></svg>', PAUSE = '<svg viewBox="0 0 16 16"><path d="M4 3h3v10H4zM9 3h3v10H9z"/></svg>';
const text = (s, t) => { const e = $(s); if (e.textContent !== t) e.textContent = t; };
const clock = (m) => `${Math.floor(m / 60) % 12 || 12}:${String(m % 60).padStart(2, '0')}`;

function panel(p) {
  const on = S.playing && !S.once;
  if ($('#play').dataset.on !== String(on)) { $('#play').dataset.on = on; $('#play').innerHTML = on ? PAUSE : PLAY; $('#play').setAttribute('aria-label', on ? 'Pause' : 'Play'); }
  text('#label', clock(S.t >= length() ? (S.minute + 1) % 720 : S.minute));
  text('#phase', p.text);
  text('#ha', `${(p.hour % 360).toFixed(1)}\u00b0`);
  text('#ma', `${(p.minute % 360).toFixed(1)}\u00b0`);
  text('#hl', `${p.hourCell.toFixed(2)} mm`);
  text('#ml', `${p.minuteCell.toFixed(2)} mm`);
  if (document.activeElement !== $('#within') || S.moving || S.t === 0) $('#within').value = S.t / length();
  text('#withinOut', `${S.t.toFixed(2)} s`);
  text('#speedOut', S.speed === 1 ? 'real' : `1/${Math.round(1 / S.speed)}`);
  text('#explodeOut', `${Math.round(S.explode * 100)} %`);
  for (const b of document.querySelectorAll('#mode button')) b.setAttribute('aria-pressed', b.dataset.m === S.mode);
}

function wake() { last = performance.now(); clearTimeout(timer); invalidate(); }
function finish() { if (S.t >= length()) commit(); }

function toggle() {
  finish();
  if (S.playing && !S.once) { S.playing = S.moving = false; } else { S.playing = true; S.once = false; S.moving = S.t > 0; S.restUntil = 0; }
  wake();
}
function single() { // finish the step in hand, or run the next one
  finish();
  if (S.mode === 'real') S.mode = 'quick';
  if (!S.playing) { S.playing = S.once = true; }
  S.moving = true;
  wake();
}
function toHour() {
  S.mode = 'quick';
  S.minute = Math.floor(S.minute / 60) * 60 + 59;
  S.t = 0; S.moving = false;
  if (!S.playing) S.playing = S.once = true;
  S.restUntil = performance.now() + 700;
  wake();
}

function build() {
  $('#play').onclick = toggle;
  $('#step').onclick = single;
  $('#hour').onclick = toHour;
  $('#within').oninput = (e) => {
    S.playing = S.moving = S.once = false;
    if (S.mode === 'real') S.mode = 'quick';
    S.t = +e.target.value * length();
    wake();
  };
  $('#speed').oninput = (e) => { S.speed = 2 ** +e.target.value; wake(); };
  for (const b of document.querySelectorAll('#mode button')) b.onclick = () => {
    S.mode = b.dataset.m;
    S.once = false;
    if (S.mode === 'real') { S.minute = local(); S.t = 0; S.moving = false; S.playing = true; }
    wake();
  };
  $('#explode').oninput = (e) => { explode(+e.target.value); wake(); };
  $('#cut').onchange = (e) => { S.cut = e.target.checked; look(); wake(); };
  $('#cover').onchange = (e) => { S.cover = e.target.checked; look(); wake(); };
  $('#reset').onclick = () => { home(); wake(); };
  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.target.matches?.('a, input[type=text]')) return;
    if (e.key === ' ' && !e.target.matches?.('button, input[type=checkbox]')) { e.preventDefault(); toggle(); }
    if (e.key === 'ArrowRight' && !e.target.matches?.('input, #split')) single();
  });
  addEventListener('click', (e) => { if (e.detail) e.target.closest?.('button:not(.i), input[type=checkbox]')?.blur(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) wake(); });
}

// ---------- scene ----------
const SIZE = 118; // mm in view when assembled
const reach = (f) => Math.max(SIZE + 300 * f, 104 / camera.aspect); // mm that must fit the height of the view
function home() {
  const a = camera.aspect, d = (reach(S.explode) / 2 / Math.tan(13 * RAD)) * 1.06;
  const el = 27 * RAD, az = -62 * RAD;
  controls.target.set(0, (a < 0.8 ? 0 : -8) + 30 * S.explode, 0);
  camera.position.set(Math.cos(el) * Math.cos(az), Math.sin(el), -Math.cos(el) * Math.sin(az)).multiplyScalar(d).add(controls.target);
  controls.update();
}

function explode(f) {
  const k = reach(f) / reach(S.explode), dy = 30 * (f - S.explode);
  const off = camera.position.clone().sub(controls.target).multiplyScalar(k);
  S.explode = f;
  controls.target.y += dy;
  camera.position.copy(controls.target).add(off);
  for (const m of meshes) m.position.z = f * M.explode_mm[m.userData.name];
  const [a, b] = [-62 - 150 * f, 48 + 200 * f];
  beam.scale.y = b - a;
  beam.position.y = (a + b) / 2;
}

const outward = (deg, sign) => new THREE.Plane(new THREE.Vector3(sign * Math.sin(deg * RAD), 0, sign * Math.cos(deg * RAD)), 0);
const CUT = [outward(CUT_FROM, 1), outward(CUT_TO, -1)];
const removed = (p) => CUT.every((c) => c.distanceToPoint(p) < 0);

function look() {
  for (const m of meshes) {
    m.visible = S.cover || !LID.includes(m.userData.name);
    const cut = S.cut && !WHOLE.has(m.userData.name);
    m.material.clippingPlanes = cut ? CUT : null;
    m.material.needsUpdate = true;
    if (m.userData.inside) m.userData.inside.visible = cut;
  }
}

async function scenery() {
  renderer = new THREE.WebGLRenderer({ canvas: $('#view'), antialias: true });
  renderer.localClippingEnabled = true;
  renderer.setClearColor(0x090b0d);
  renderer.toneMapping = THREE.NeutralToneMapping;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(26, 1, 20, 6000);
  controls = new OrbitControls(camera, $('#view'));
  controls.minDistance = 40; controls.maxDistance = 3000; controls.enableDamping = false;
  controls.addEventListener('change', invalidate);

  // soft boxes for the metal to reflect
  const room = new THREE.Scene(), box = (x, y, z, w, h, power) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(power, power, power), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
  };
  room.background = new THREE.Color(0.11, 0.12, 0.135);
  box(5, 6, 4, 5, 3, 7); box(-7, 2, 3, 2, 6, 3); box(1, 8, -5, 7, 3, 4); box(0, -7, 2, 8, 8, 0.8); box(8, 0, 1, 1, 6, 2); box(3, 0.5, 8, 7, 3, 1.6);
  const pm = new THREE.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(room, 0.03).texture;
  pm.dispose();
  const sun = new THREE.DirectionalLight(0xffffff, 1.3);
  sun.position.set(120, 200, 140);
  scene.add(sun);

  const gltf = await new GLTFLoader().loadAsync('data/clockwork/clock_drive.glb');
  const clockNode = gltf.scene.children[0];
  clockNode.scale.setScalar(1); // file is in metres, work in mm
  scene.add(gltf.scene);
  for (const g of clockNode.children) groups[g.userData.name || g.name] = g;
  clockNode.traverse((m) => { if (m.isMesh) meshes.push(m); });
  for (const m of meshes) {
    const name = m.userData.name = m.userData.name || m.name.replaceAll('_', ' ');
    const src = m.material;
    m.material = src.clone();
    m.material.clipIntersection = true;
    m.material.envMapIntensity = 1.35;
    if (src.transparent) { m.material.depthWrite = false; m.renderOrder = 2; } else { // flat back faces read as the cut surface, pulled forward a little where a pin touches its bore
      const inside = new THREE.Mesh(m.geometry, new THREE.MeshBasicMaterial({ color: src.color.clone().multiplyScalar(0.62), side: THREE.BackSide, clippingPlanes: CUT, clipIntersection: true, toneMapped: false, polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: -110 }));
      inside.raycast = () => {};
      m.add(inside);
      m.userData.inside = inside;
    }
    if (name.endsWith('spring')) { springs.push({ name, mesh: m, ends: M.spring_mm[name] }); }
  }
  beam = new THREE.Mesh(new THREE.CylinderGeometry(2.05, 2.05, 1, 40, 1, true), new THREE.MeshBasicMaterial({ color: 0x2fe06a, transparent: true, opacity: 0.2, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  beam.renderOrder = 3;
  scene.add(beam);
  explode(0);
}

function layout() {
  const el = $('#stage'), w = el.clientWidth, h = el.clientHeight;
  if (!w || !h || !renderer) return;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, phone.matches ? 1.75 : 2));
  renderer.setSize(w, h, false);
  const first = !layout.done, old = camera.aspect;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (first || Math.abs(old - camera.aspect) > 0.25) home();
  layout.done = true;
  invalidate();
}

// ---------- names on hover ----------
const PLAIN = {
  'Hour carrier': 'Hour gear', 'Minute carrier': 'Minute gear', 'Hour elevator': 'Hour lifting arm', 'Minute elevator': 'Minute lifting arm',
  'Hour carrier nut': 'Hour bearing nut', 'Minute carrier nut': 'Minute bearing nut', 'Hour cell': 'Hour plate holder', 'Minute cell': 'Minute plate holder',
  'Fixed plate hub': 'Fixed plate holder', 'Thrust ball cage': 'Cam ball cage', 'Thrust balls': 'Cam balls', 'Thrust washer': 'Cam washer',
};
let lit = null;
function names() {
  const ray = new THREE.Raycaster(), at = new THREE.Vector2(), tag = $('#name'), el = $('#view');
  let e0 = null, busy = 0;
  const clear = () => { tag.hidden = true; if (lit) { lit.material.emissive.setHex(0); lit = null; invalidate(); } };
  const find = () => {
    busy = 0;
    if (!e0 || !M) return;
    const r = el.getBoundingClientRect();
    at.set(((e0.clientX - r.left) / r.width) * 2 - 1, 1 - ((e0.clientY - r.top) / r.height) * 2);
    ray.setFromCamera(at, camera);
    const cutOff = (h) => S.cut && !WHOLE.has(h.object.userData.name) && removed(h.point);
    const hit = ray.intersectObjects(meshes.filter((m) => m.visible), false).find((h) => !cutOff(h) && h.object.userData.name !== 'Dust cover');
    if (!hit) return clear();
    if (lit !== hit.object) { clear(); lit = hit.object; lit.material.emissive.setHex(0x26303a); invalidate(); }
    const n = lit.userData.name;
    tag.textContent = PLAIN[n] || n;
    tag.hidden = false;
    tag.style.left = clamp(e0.clientX - r.left + 14, 4, r.width - tag.offsetWidth - 4) + 'px';
    tag.style.top = clamp(e0.clientY - r.top + 16, 4, r.height - tag.offsetHeight - 4) + 'px';
  };
  const ask = (e) => { e0 = e; if (!busy) busy = requestAnimationFrame(find); };
  let down = null;
  el.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse' && !e.buttons) ask(e); });
  el.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; clear(); });
  el.addEventListener('pointerup', (e) => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6) ask(e); down = null; });
  el.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { e0 = null; clear(); } });
}

// ---------- shared page parts: popovers and panel size ----------
function tips() {
  const tip = $('#tip'), find = (e) => e.target.closest?.('.i');
  const show = (b) => {
    tip.textContent = b.dataset.tip;
    tip.hidden = false;
    b.setAttribute('aria-describedby', 'tip');
    const r = b.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = clamp(r.left + r.width / 2 - w / 2, 6, innerWidth - w - 6) + 'px';
    tip.style.top = (r.bottom + h + 10 < innerHeight ? r.bottom + 6 : Math.max(6, r.top - h - 6)) + 'px';
  };
  document.addEventListener('pointerover', (e) => { const b = find(e); if (b) show(b); });
  document.addEventListener('pointerout', (e) => { if (find(e)) tip.hidden = true; });
  document.addEventListener('focusin', (e) => { const b = find(e); if (b) show(b); });
  document.addEventListener('focusout', () => { tip.hidden = true; });
  document.addEventListener('click', (e) => { const b = find(e); if (b) { e.preventDefault(); show(b); } else tip.hidden = true; });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') tip.hidden = true; });
}

function panelSize() {
  const root = document.documentElement.style, split = $('#split'), grip = $('#grip');
  const setW = (w, save) => { w = clamp(w, 240, Math.max(240, Math.min(560, innerWidth - 320))); root.setProperty('--panel-w', w + 'px'); if (save) store.set('width', w); return w; };
  const setH = (h, save) => { h = clamp(h, 200, innerHeight * 0.8); root.setProperty('--sheet-h', h + 'px'); if (save) store.set('sheet', h); };
  let width = setW(store.get('width', 300)), from = null, y0 = null, moved = false;
  if (store.get('sheet')) setH(store.get('sheet'));
  const close = (c, save = true) => { document.body.classList.toggle('closed', c); if (save) store.set('closed', c); };
  close(store.get('closed', phone.matches), false);
  $('#toggle').onclick = () => close(!document.body.classList.contains('closed'));
  split.onpointerdown = (e) => { from = e.clientX + width; split.setPointerCapture(e.pointerId); e.preventDefault(); };
  split.onpointermove = (e) => { if (from !== null) width = setW(from - e.clientX); };
  split.onpointerup = split.onpointercancel = () => { if (from !== null) setW(width, true); from = null; };
  split.onkeydown = (e) => { const d = { ArrowLeft: 16, ArrowRight: -16 }[e.key]; if (d) width = setW(width + d, true); };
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

// ---------- start ----------
async function wall() { // the page works without it
  try {
    const get = async (f) => { const r = await fetch(`data/clock/${f}`); if (!r.ok) throw new Error(f); return r; };
    const r = await (await get('reel.json')).json(), v = r.version ? `?v=${encodeURIComponent(r.version)}` : '';
    const images = await Promise.all(r.angles[0].map(async (_, i) => createImageBitmap(await (await get(`plate${i}.png${v}`)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })));
    const e = new Engine({ maxGrid: 1024, lite: true });
    await e.load(r, images);
    reel = r; engine = e; laser = null;
    invalidate();
  } catch (err) { console.warn(err); $('#picture').hidden = true; }
}

async function start() {
  tips();
  panelSize();
  try {
    M = null;
    const r = await fetch('data/clockwork/motion.json');
    if (!r.ok) throw new Error('motion.json is missing');
    const m = await r.json();
    M = m;
    await scenery();
  } catch (err) {
    console.error(err);
    M = null;
    $('#msg').textContent = document.createElement('canvas').getContext('webgl2') ? 'The mechanism could not be loaded. Reload to try again.' : 'The mechanism could not be shown. It needs WebGL2.';
    return;
  }
  const b = M.budget;
  $('#bh').textContent = `${b.hour_um} \u00b5m`; $('#bm').textContent = `${b.minute_um} \u00b5m`; $('#br').textContent = `${b.rotation_mrad} mrad`;
  document.querySelectorAll('.lim').forEach((e) => { e.textContent = `${b.limit_um} \u00b5m`; });
  $('#rl').textContent = `${b.limit_mrad.toFixed(1)} mrad`;
  build();
  look();
  names();
  new ResizeObserver(layout).observe($('#stage'));
  layout();
  $('#msg').hidden = true;
  S.minute = params.has('minute') ? clamp(parseInt(params.get('minute')) || 0, 0, 719) : local();
  S.playing = !calm.matches && !params.has('still');
  S.restUntil = performance.now() + 1500;
  wake();
  if (params.has('test')) window.clockwork = { S, M, groups, meshes, pose, wake, home, look, explode, camera, controls, place, renderer, scene, get engine() { return engine; } };
  wall();
}
start();
