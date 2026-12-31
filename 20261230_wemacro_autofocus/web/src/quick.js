// The loose wedges for the 4-way slider: a full-window view with its own renderer. Shows them on the rig, alone, and on the print plate.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import M from 'model-data';

const Q = M.quick, RAD = Math.PI / 180, HASH = '#tilt-mount', hm = (m) => m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
const CSS = `
#qbox { width: 100vw; max-width: none; height: 100dvh; max-height: none; padding: 0; margin: 0; border: 0; overflow: hidden; background: #14181c; color: var(--fg); outline: 0; }
#qbox .in { height: 100%; display: grid; grid-template-columns: 1fr 320px; } #qbox .pic { position: relative; min-width: 0; min-height: 0; overflow: hidden; } #qbox canvas { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; cursor: grab; } #qbox canvas:active { cursor: grabbing; }
#qbox .ttl { position: absolute; left: 32px; top: 30px; max-width: 46%; pointer-events: none; text-shadow: 0 1px 10px #0b0d10; } #qbox .ttl h1 { font-size: clamp(22px, 2.2vw, 36px); font-weight: 650; letter-spacing: -.02em; line-height: 1.08; } #qbox .ttl p { margin-top: 8px; color: #c3cad2; font-size: 15px; }
#qbox .warn { position: absolute; left: 50%; transform: translateX(-50%); bottom: 24px; background: #c22a1c; color: #fff; padding: 8px 14px; font-size: 15px; font-weight: 600; white-space: nowrap; } #qbox .warn[hidden] { display: none; }
#qbox .side { border-left: 1px solid var(--line); padding: 14px; overflow: auto; font-size: 13px; scrollbar-width: thin; scrollbar-color: #444d58 transparent; } #qbox .side h2 { margin: 16px 0 6px; } #qbox .side h2:first-child { margin-top: 0; } #qbox .side ul, #qbox .side ol { padding: 0; margin: 0; } #qbox .side li { margin: 0 0 6px 18px; color: #d5dae0; } #qbox .side .close { width: 100%; margin-bottom: 14px; }
@media (max-width: 760px) { #qbox .in { grid-template-columns: 1fr; grid-template-rows: 52% 48%; } #qbox .side { border-left: 0; border-top: 1px solid var(--line); padding: 10px; } #qbox .ttl { left: 12px; top: 10px; max-width: 80%; } #qbox .ttl p { font-size: 13px; margin-top: 4px; } }`;

/** parts: the page's loaded parts, only read. open: elements that open the view */
export function quick(parts) {
  if (!Q) return { open() {} };
  const st = { tab: 'rig', kind: 'osfp', wedge: 'wedge_55', turn: '0', mag: '2x', lens: true }, cams = { rig: [52, 20, 1], lens: [-90, 89, 1], alone: [40, 26, 1], plate: [180, 52, 1] }; let R, scene, cam, G, items, rig, bed, az, el, zoom, pan = new THREE.Vector3(), radius = 100, mid = new THREE.Vector3();
  const css = document.createElement('style'); css.textContent = CSS; document.head.append(css);
  const box = document.createElement('dialog'); box.id = 'qbox'; box.setAttribute('aria-label', 'Wedges'); document.body.append(box);
  box.innerHTML = '<div class="in"><div class="pic"><canvas></canvas><div class="ttl"><h1></h1><p></p></div><div class="warn" role="status" hidden>Lens and module are less than 2 mm apart here</div></div><div class="side"></div></div>';
  const pic = box.querySelector('.pic'), cv = box.querySelector('canvas'), side = box.querySelector('.side'), warn = box.querySelector('.warn');
  const std = (color, metalness = 0, roughness = 0.62) => new THREE.MeshStandardMaterial({ color, metalness, roughness, side: THREE.DoubleSide }), COLOR = { printed: 0xf26a1b, bought: 0xc9d0d7 };
  const mat4 = (R, p) => new THREE.Matrix4().set(...R[0], p[0], ...R[1], p[1], ...R[2], p[2], 0, 0, 0, 1);
  const mesh = (geo, m) => { const o = new THREE.Mesh(geo, m); o.matrixAutoUpdate = false; o.castShadow = o.receiveShadow = true; return o; };

  function start() {
    if (R) return;
    R = new THREE.WebGLRenderer({ canvas: cv, antialias: true }); R.toneMapping = THREE.ACESFilmicToneMapping; R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFSoftShadowMap; R.setClearColor(0x14181c);
    scene = new THREE.Scene(); const pm = new THREE.PMREMGenerator(R); scene.environment = pm.fromScene(new RoomEnvironment(), 0.03).texture; pm.dispose(); scene.environmentRotation.set(Math.PI / 2, 0, 0); scene.environmentIntensity = 0.6;
    const sun = new THREE.DirectionalLight(0xffffff, 1.9); sun.position.set(260, 320, 520); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.4; Object.assign(sun.shadow.camera, { left: -260, right: 260, top: 260, bottom: -260, near: 10, far: 1400 }); scene.add(sun);
    cam = new THREE.PerspectiveCamera(26, 1, 1, 6000); cam.up.set(0, 0, 1);
    G = new THREE.Group(); G.position.set(...Q.at); scene.add(G);
    items = Q.parts.map((r) => { const src = r.kind === 'existing' ? parts.find((p) => p.mesh_ === r.mesh || M.parts.find((q) => q.id === p.id)?.mesh === r.mesh) : null, m = src ? src.mesh.material.clone() : std(COLOR[r.kind], r.kind === 'bought' ? 0.7 : 0, r.kind === 'bought' ? 0.32 : 0.62); m.opacity = 1; m.transparent = false; m.emissive?.set(0); const o = mesh(parts.geo[r.mesh], m); G.add(o); return { ...r, o, base: mat4(r.rot, r.pos) }; });
    // the rig as it stands today. The slider is moved so that the tilt axis lies under the MP-E; the lens is raised to its focus on that axis
    rig = [];
    for (const p of parts) {
      if (p.src !== 'rig' || !(['stand', 'rail_fixed', 'rail_moving', 'mpe_optics', 'slider_old'].includes(p.group) || (p.group === 'camera' && p.setup === 'mpe')) || (p.setup === '10x')) continue;
      const m = p.mesh.material.clone(); m.opacity = 1; m.transparent = false; m.depthWrite = true; m.emissive?.set(0); const o = mesh(p.mesh.geometry, m); scene.add(o);
      const up = p.group !== 'slider_old' ? null : /base_block|mount_screw/.test(p.id) ? [0, 0] : /upper|top|rubber/.test(p.id) ? [1, 1] : [1, 0]; rig.push({ p, o, up, lens: ['rail_moving', 'mpe_optics', 'camera'].includes(p.group), optic: ['mpe_optics', 'camera'].includes(p.group), mag: /_[25]x$/.exec(p.id)?.[0].slice(1) });
    }
    bed = new THREE.Group(); scene.add(bed); const b = new THREE.Mesh(new THREE.BoxGeometry(180, 180, 2), std(0x343b45, 0.1, 0.85)); b.position.z = -1.05; b.receiveShadow = true; bed.add(b);
    const l = []; for (let i = 0; i <= 9; i++) { const t = -90 + i * 20; l.push(t, -90, 0, t, 90, 0, -90, t, 0, 90, t, 0); } bed.add(new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(l, 3)), new THREE.LineBasicMaterial({ color: 0x59636f })));
    for (const q of Q.plate) { const it = items.find((x) => x.kind === 'printed' && x.wedge === q.file), o = mesh(it.o.geometry, std(COLOR.printed)), t = q.t; o.matrix.set(t[0], t[3], 0, t[9] - 90, t[1], t[4], 0, t[10] - 90, 0, 0, 1, -q.low, 0, 0, 0, 1); bed.add(o); }
    for (const o of bed.children.slice(2)) { const b = o.geometry.boundingBox; o.matrix.elements[12] -= b.min.x; o.matrix.elements[13] -= b.min.y; }
  }

  const gapAt = () => Q.gap[st.wedge][st.kind][st.mag[0]];
  function pose() {
    const onRig = st.tab === 'rig' || st.tab === 'lens', plate = st.tab === 'plate', c = new THREE.Vector3(...Q.point[st.wedge][st.kind]), Z = new THREE.Matrix4().makeRotationZ(+st.turn * RAD); c.applyMatrix4(Z);
    // the slider is moved so that the point on the board lies under the MP-E, and the lens is raised to its focus there
    const dx = -Q.at[0] - c.x, dy = (M.rig.mpe?.axis_y?.v ?? 15.3) - Q.at[1] - c.y; G.position.set(Q.at[0] + dx, Q.at[1] + dy, Q.at[2]); G.visible = !plate; bed.visible = plate;
    for (const x of items) { x.o.visible = x.wedge === st.wedge && (!x.on || x.on === st.kind); x.o.matrix.copy(x.base).premultiply(Z); }
    const dz = Q.at[2] + c.z - M.rig.motion.home[`mpe_${st.mag}`].focus_z_at_dz0, optics = st.tab === 'rig' && st.lens;
    for (const x of rig) { x.o.visible = onRig && !(x.optic && !optics) && !(st.tab === 'lens' && !x.up) && (!x.mag || x.mag === st.mag); x.o.matrix.copy(x.p.base); if (x.lens) x.o.matrix.elements[14] += dz; if (x.up) { x.o.matrix.elements[12] += x.up[0] * dx; x.o.matrix.elements[13] += x.up[1] * dy; } }
    const g = gapAt(); warn.hidden = !(st.tab === 'rig' && st.lens && g < 2); const o = side.querySelector('[data-gap]'); if (o) o.textContent = `${g.toFixed(g < 10 ? 1 : 0)} mm`;
    if (plate) { mid.set(0, 0, 0); radius = 130; } else { mid.set(0, 15.3, Q.at[2] + c.z - (st.tab === 'lens' ? 0 : onRig ? 12 : 8)); radius = st.tab === 'lens' ? 62 : onRig ? 108 : 68; }
  }
  function draw() {
    if (!box.open) return; const w = pic.clientWidth, h = pic.clientHeight; if (!w || !h) return; pose();
    R.setPixelRatio(Math.min(2, devicePixelRatio)); R.setSize(w, h, false); cam.aspect = w / h; const half = Math.atan(Math.tan(13 * RAD) * Math.min(1, cam.aspect)), d = (radius / Math.sin(half)) * zoom, t = mid.clone().add(pan);
    cam.position.set(Math.cos(el * RAD) * Math.cos(az * RAD), Math.cos(el * RAD) * Math.sin(az * RAD), Math.sin(el * RAD)); if (st.tab === 'plate') cam.position.set(0, -Math.cos(el * RAD), Math.sin(el * RAD)).applyAxisAngle(new THREE.Vector3(0, 0, 1), (az - 180) * RAD);
    cam.position.multiplyScalar(d).add(t); cam.lookAt(t); cam.updateProjectionMatrix(); R.render(scene, cam);
  }
  const seg = (k, l) => `<div class="seg">${l.map(([v, t]) => `<button class="b${st[k] === v ? ' on' : ''}" data-set="${k}" data-to="${v}" aria-pressed="${st[k] === v}">${t}</button>`).join('')}</div>`;
  function panel() {
    const row = (n, c, kind) => `<div class="part"><i class="sw ${kind}"></i><span>${n}</span><b>${c}</b></div>`, T = Q.slicer, H = { rig: ['Tilt wedges', 'Put one on the 4-way slider and turn it by hand.'], lens: ['What the camera sees', 'Straight down through the lens.'], alone: ['Tilt wedges', 'The module lies in the corner by its weight.'], plate: ['Print plate', `All three: ${hm(T.wedges_all.minutes)}, ${Math.round(T.wedges_all.g)} g PLA.`] }[st.tab];
    box.querySelector('h1').textContent = H[0]; box.querySelector('.ttl p').textContent = H[1];
    const what = `<h2>Tilt</h2>${seg('wedge', Object.entries(Q.tilts).map(([k, a]) => [k, `${a}\u00b0`]))}<h2>Module</h2>${seg('kind', [['osfp', 'OSFP'], ['qsfp', 'QSFP']])}<h2>Turn on the slider, by hand</h2><label class="row"><span>Turn</span><input type="range" min="0" max="360" step="5" data-turn value="${st.turn}"><b>${st.turn}\u00b0</b></label>`;
    side.innerHTML = `<button class="b close" data-x>Back to the full assembly</button>${seg('tab', [['rig', 'Rig'], ['lens', 'Top'], ['alone', 'Alone'], ['plate', 'Print']])}` + (st.tab === 'plate' ? `<h2>Print</h2>${Object.entries(Q.tilts).map(([k, a]) => row(`Wedge ${a}\u00b0`, `${hm(T[k].minutes)}, ${Math.round(T[k].g)} g`, 'printed')).join('')}<h2>Settings</h2><p>Bambu Lab A1 mini, PLA, 0.2 mm layers, 2 walls, 8 percent infill. No support. Not printed yet.</p>`
      : `${what}${st.tab === 'rig' ? `<h2>MP-E lens</h2>${seg('mag', [['2x', '2x'], ['5x', '5x']])}<label class="row" style="margin-top:6px"><span>Show lens</span><input type="checkbox" data-lens ${st.lens ? 'checked' : ''}></label><div class="row" title="Smallest gap between lens and module. Calculated, barrel 62 mm wide from a photo."><span style="grid-column:1/3">Gap, lens to module</span><b data-gap></b></div>` : ''}<h2>Use</h2><ul><li>The board sits ${Math.round(Q.at[2] + Q.point[st.wedge][st.kind][2] - 94)} mm higher than it does now: raise the carriage first.</li><li>Lay the module in with its rear end down, against the stop and the low side.</li><li>55\u00b0 is the isometric view: the module is turned 45\u00b0 on the slope.</li></ul>`);
  }
  const home = () => { [az, el, zoom] = cams[st.tab]; pan.set(0, 0, 0); };
  function open() { start(); if (!box.open) box.showModal(); home(); panel(); draw(); }
  box.addEventListener('close', () => { if (location.hash === HASH) history.replaceState(null, '', location.pathname + location.search); });
  side.addEventListener('input', (e) => { if (!('turn' in e.target.dataset)) return; st.turn = e.target.value; e.target.nextElementSibling.textContent = `${st.turn}\u00b0`; draw(); });
  side.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; if ('x' in b.dataset) return box.close(); if (b.dataset.set) { st[b.dataset.set] = b.dataset.to; if (b.dataset.set === 'tab') { home(); side.scrollTop = 0; } } panel(); draw(); });
  side.addEventListener('input', (e) => { if ('lens' in e.target.dataset) st.lens = e.target.checked; draw(); });
  box.addEventListener('keydown', (e) => e.stopPropagation()); for (const n of ['wheel', 'touchmove']) box.addEventListener(n, (e) => { e.stopPropagation(); if (!side.contains(e.target)) e.preventDefault(); }, { passive: false });
  cv.addEventListener('wheel', (e) => { zoom = Math.min(4, Math.max(0.25, zoom * Math.exp(e.deltaY * 0.0012))); draw(); });
  const P = new Map(); let span = 0; cv.addEventListener('pointerdown', (e) => { P.set(e.pointerId, [e.clientX, e.clientY]); cv.setPointerCapture(e.pointerId); span = 0; }); for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, (e) => { P.delete(e.pointerId); span = 0; }); cv.addEventListener('contextmenu', (e) => e.preventDefault());
  cv.addEventListener('pointermove', (e) => { const o = P.get(e.pointerId); if (!o) return; const mx = e.clientX - o[0], my = e.clientY - o[1]; P.set(e.pointerId, [e.clientX, e.clientY]);
    if (P.size === 2) { const [a, b] = [...P.values()], s = Math.hypot(a[0] - b[0], a[1] - b[1]); if (span) zoom = Math.min(4, Math.max(0.25, (zoom * span) / s)); span = s; }
    else if (e.buttons & 2 || e.shiftKey) { const k = (2 * radius * zoom) / pic.clientHeight; pan.add(new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0).multiplyScalar(-mx * k)).add(new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1).multiplyScalar(my * k)); }
    else { az -= mx * 0.4; el = Math.max(-20, Math.min(89, el + my * 0.4)); } draw(); });
  addEventListener('resize', draw); addEventListener('hashchange', () => { if (location.hash === HASH) open(); }); if (location.hash === HASH) open();
  return { open, st, draw: () => { panel(); draw(); }, get cam() { return [az, el, zoom]; } };
}
