// Dummy battery: assembly page. Part frame as in scripts/cad_dummy_battery.py, turned so that the label side is up.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import D from 'parts';
const $ = (i) => document.getElementById(i), V = (...a) => new THREE.Vector3(...a), cl = (x) => Math.min(1, Math.max(0, x)), seg = (q, a, b) => { const x = cl((q - a) / (b - a)); return x * x * (3 - 2 * x); };
const STEPS = [
  { rail: 'Parts', name: 'Printed block, lid, two strips', line: 'Plus two inserts, two M3 x 8 screws and two wires.', info: 'Outer size 37.9 x 56.8 x 19.9 mm, 0.3 mm smaller than the battery all around, with its full length kept. Size and slot positions come from a public CAD model of the LP-E6 and agree with your photos.', cam: [85, -150, 120, 0, -28, 8] },
  { rail: 'Inserts', name: 'Two inserts for the lid', line: 'Press them in hot, flush with the posts.', info: 'Holes are 4.2 mm wide, 9 mm deep, for your M3 x 5.7 inserts.', cam: [50, -125, 95, 0, -31, -4] },
  { rail: 'Strips', name: 'Bend each strip', line: 'A shallow bow for spring force, then a right-angle foot.', info: 'Copper, brass or the metal of a pull tab. 0.15 to 0.2 mm thick is best: springy, and it still bends by hand. At most 0.25 mm fits. Steel needs acid flux to take solder.', cam: [0, 14, 52, 0, -6, 9.5] },
  { rail: 'Solder', name: 'Solder a wire to each foot', line: 'Before the strips go into the plastic. Use the outer half of the foot.', info: 'PLA softens at about 60 C, so never solder in place. Keep the inner 3 mm of the foot flat and clean: the lid holds it there.', cam: [22, -46, 46, 0, -11, 9.5] },
  { rail: 'Mount', name: 'Drop the strips into their slots', line: 'Each strip lies against the outer wall of its slot. The wires leave at the far end, one per hole or both through one.', info: 'The foot stops at the end wall, so the strip cannot slide out toward the camera.', cam: [26, -72, 78, 0, -19, -3] },
  { rail: 'Lid', name: 'The lid locks both strips', line: 'A rib under the lid sits behind each foot. Two screws hold it.', info: 'Foot between wall and rib with 0.15 mm of play. 0.8 mm of plastic between the two slots, 2.7 mm between the strips.', cam: [16, -46, 62, 0, -15, -3] },
  { rail: 'Camera', name: 'The camera contact pushes the strip aside', line: 'About 0.5 mm, so the strip presses back.', info: 'The thickness of the camera contact is not measured. 0.6 mm is drawn, the slot width in the CAD model of the battery. Test the fit without power first. T and C stay empty, and the 80D may object to that.', cam: [0, 20, 40, 0, -3, -2] },
  { rail: 'Check', name: 'Measure before it goes in', line: 'Polarity and voltage at the slots, with a multimeter.', info: 'Reversed polarity can kill the camera. 3 A is an estimate of the peaks. Keep the wires to about 1 m.', cam: [46, 52, 62, 0, -26, -4] }];
const N = STEPS.length, r = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true });
r.toneMapping = THREE.ACESFilmicToneMapping; r.shadowMap.enabled = true;
const sc = new THREE.Scene(); sc.background = new THREE.Color(0x101317); sc.environment = new THREE.PMREMGenerator(r).fromScene(new RoomEnvironment(), 0.03).texture; sc.environmentIntensity = 0.55;
const cam = new THREE.PerspectiveCamera(30, 1, 1, 900); cam.up.set(0, 0, 1);
const sun = new THREE.DirectionalLight(0xfff4e6, 2.2); sun.position.set(-50, 40, 110); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 10, far: 260 }); sun.shadow.normalBias = 0.05; sun.shadow.bias = -0.0005; sc.add(sun);
const ctl = new OrbitControls(cam, r.domElement); ctl.enableDamping = true; let free = false; ctl.addEventListener('start', () => { free = true; });
const G = new THREE.Group(); G.rotation.x = Math.PI; sc.add(G); // label side (z = 0) up, contact end toward +y
const mat = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.55, metalness: 0, side: THREE.DoubleSide, ...o }), metal = (c, q = 0.3) => mat(c, { metalness: 1, roughness: q });
const add = (g, m) => { const x = new THREE.Mesh(g, m); x.castShadow = x.receiveShadow = true; G.add(x); return x; };
const geo = (b) => { const u = Uint8Array.from(atob(b), (c) => c.charCodeAt(0)), g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(u.buffer), 3)); g.computeVertexNormals(); return g; };
const mBody = mat(0xff9a4d), mLid = mat(0xffc08a), body = add(geo(D.body), mBody), lid = add(geo(D.lid), mLid);
const zCyl = (d, h, n = 40) => new THREE.CylinderGeometry(d / 2, d / 2, h, n).rotateX(Math.PI / 2);
const ring = (o, i, h) => { const s = new THREE.Shape(); s.absarc(0, 0, o / 2, 0, Math.PI * 2); const k = new THREE.Path(); k.absarc(0, 0, i / 2, 0, Math.PI * 2); s.holes.push(k); return new THREE.ExtrudeGeometry(s, { depth: h, bevelEnabled: false, curveSegments: 32 }); };
const inserts = D.screws.map(() => add(ring(4.6, 2.9, 5.7), metal(0xd9a441)));
const screws = D.screws.map(() => { const g = new THREE.Group(), m = metal(0xaab2bb), h = new THREE.Shape(); h.absarc(0, 0, 2.75, 0, Math.PI * 2); const k = new THREE.Path(); for (let i = 0; i < 6; i++) k[i ? 'lineTo' : 'moveTo'](1.44 * Math.cos(i * Math.PI / 3), 1.44 * Math.sin(i * Math.PI / 3)); h.holes.push(k); const a = new THREE.Mesh(new THREE.ExtrudeGeometry(h, { depth: 1.6, bevelEnabled: false, curveSegments: 32 }), m), b = new THREE.Mesh(zCyl(5.5, 1.4), m), c = new THREE.Mesh(zCyl(2.9, 8), m); b.position.z = 2.3; c.position.z = 7; g.add(a, b, c); G.add(g); return g; });
// strips: middle line with every bend scaled by q, so it folds from flat to its final shape
const RIGHT = [D.free, D.pressed];
function line(s, q, press) {
  const P = RIGHT[0].map((p, i) => [p[0] + (RIGHT[1][i][0] - p[0]) * press, p[1]]), K = 20, O = P.map((p) => p.slice()), dir = (i) => Math.atan2(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) * q, len = (i) => Math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]);
  for (let i = K; i < P.length - 1; i++) { const a = dir(i); O[i + 1] = [O[i][0] + Math.sin(a) * len(i), O[i][1] + Math.cos(a) * len(i)]; }
  for (let i = K - 1; i >= 0; i--) { const a = dir(i); O[i] = [O[i + 1][0] - Math.sin(a) * len(i), O[i + 1][1] - Math.cos(a) * len(i)]; }
  return O.map((p) => [s * p[0], p[1]]);
}
function ribbon(P) {
  const t = D.T / 2, L = [], R = [], v = [];
  P.forEach((p, i) => { const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)], u = [p[0] - a[0], p[1] - a[1]], w = [b[0] - p[0], b[1] - p[1]], n1 = Math.hypot(...u) || 1, n2 = Math.hypot(...w) || 1, A = i ? [-u[1] / n1, u[0] / n1] : [-w[1] / n2, w[0] / n2], B = i < P.length - 1 ? [-w[1] / n2, w[0] / n2] : A, m = [A[0] + B[0], A[1] + B[1]], k = 2 * t / (m[0] * m[0] + m[1] * m[1]); L.push([p[0] + m[0] * k, p[1] + m[1] * k]); R.push([p[0] - m[0] * k, p[1] - m[1] * k]); });
  const q = (a, b, c, d) => v.push(...a, ...b, ...c, ...a, ...c, ...d), lo = (p) => [...p, D.Z0], hi = (p) => [...p, D.Z1], n = P.length - 1;
  for (let i = 0; i < n; i++) { q(lo(L[i]), lo(L[i + 1]), hi(L[i + 1]), hi(L[i])); q(lo(R[i]), hi(R[i]), hi(R[i + 1]), lo(R[i + 1])); q(lo(L[i]), lo(R[i]), lo(R[i + 1]), lo(L[i + 1])); q(hi(L[i]), hi(L[i + 1]), hi(R[i + 1]), hi(R[i])); }
  q(lo(L[0]), hi(L[0]), hi(R[0]), lo(R[0])); q(lo(L[n]), lo(R[n]), hi(R[n]), hi(L[n])); const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.computeVertexNormals(); return g;
}
const sides = [-1, 1].map((s) => ({ s, strip: add(new THREE.BufferGeometry(), metal(0xd98a5b, 0.32)), wire: add(new THREE.BufferGeometry(), mat(s > 0 ? 0xc8302a : 0x23272d, { roughness: 0.45 })), core: add(new THREE.BufferGeometry(), metal(0xd98a5b)), blob: add(new THREE.SphereGeometry(1, 28, 18), metal(0xc9ced4, 0.22)) }));
const blades = [-1, 1].map((s) => { const m = add(new THREE.BoxGeometry(D.BLADE, 9, 2.6), metal(0xe4c05a, 0.25)); m.userData.x = s * 1.25; return m; }), socket = add(new THREE.BoxGeometry(9, 3, 7), mat(0x3a424c));
const labels = [], label = (txt, p, on) => { const e = document.createElement('div'); e.textContent = txt; $('labels').append(e); labels.push({ e, p, on }); };
let t = 0, goal = 0, playing = false, see = false, last = 0, key = '';
const S = {};
function pose() {
  const ph = (i) => t - i;
  const ins = seg(ph(1), 0.15, 0.75), bend = seg(ph(2), 0.15, 0.85), sol = seg(ph(3), 0.2, 0.7), drop = seg(ph(4), 0.45, 0.9), thread = seg(ph(4), 0.18, 0.5), ld = seg(ph(5), 0.1, 0.5), scr = seg(ph(5), 0.55, 0.9), plug = seg(ph(6), 0.1, 0.8) * (1 - seg(ph(7), 0, 0.2));
  const solo = t >= 1.9 && t < 3.97, fadeBody = seg(t, 1.85, 2) * (1 - seg(t, 4, 4.18)); S.solo = solo;
  body.position.z = 40 * fadeBody; body.visible = fadeBody < 0.98; G.updateMatrixWorld();
  const up = -(t < 1.9 ? 16 : 0) - (1 - drop) * 12; // label side is up, so up = -z
  lid.position.set(0, 0, -34 * (1 - ld)); lid.visible = !(t > 0.99 && t < 5.01);
  D.screws.forEach(([x, y], i) => { inserts[i].position.set(x, y, D.LID - 20 * (1 - ins)); inserts[i].visible = body.visible; inserts[i].position.z += body.position.z;
    screws[i].position.set(x, y, 0.3 - (1 - scr) * 22 - 34 * (1 - ld)); screws[i].visible = lid.visible; if (scr > 0 && scr < 1) screws[i].rotation.z = -scr * 25; });
  const press = cl((plug - 0.55) / 0.3);
  for (const q of sides) {
    const P = line(q.s, bend, press), e = P.at(-1), c = P.at(-2), m = [c[0] + (e[0] - c[0]) * 0.78, c[1] + (e[1] - c[1]) * 0.78]; q.strip.geometry.dispose(); q.strip.geometry = ribbon(P); q.strip.visible = t < 0.99 || t > 1.9; q.strip.position.set(t < 1.9 ? q.s * 24 : 0, 0, up);
    const w = sol; q.blob.visible = t > 3 && sol > 0.55; q.blob.scale.setScalar(1).set(1.3, 0.5, 0.95).multiplyScalar(seg(sol, 0.55, 1) || 0.01); q.blob.position.set(m[0], m[1] + 0.6, 2.5 + up);
    q.wire.visible = q.core.visible = t > 3.02; if (t > 3.02) {
      const s = q.s, z = 2.5 + up, k = thread, out = (a, b) => a + (b - a) * k, off = (1 - w) * 9, A = V(m[0], m[1] + 0.7 + off, z), B = V(m[0], m[1] + 3.2 + off, z + 0.2), loose = [V(s * 8.8, 22 + off, z + 0.5), V(s * 8.8, 30 + off, z + 0.5), V(s * 8.8, 40 + off, z + 0.5)], fixed = [V(s * 8.8, 22, 6.9), V(s * 8.8, 50, 6.9), V(s * 8.8, 78, 6.9)], C = loose.map((p, i) => V(out(p.x, fixed[i].x), out(p.y, fixed[i].y), out(p.z, fixed[i].z)));
      q.wire.geometry.dispose(); q.wire.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3([B, V(s * 8.8, B.y + 2.6, (B.z + C[0].z) / 2), ...C]), 70, 0.85, 14); q.core.geometry.dispose(); q.core.geometry = new THREE.TubeGeometry(new THREE.LineCurve3(A, B), 2, 0.33, 10);
    }
  }
  const by = -4.1 + 4.4 - 14 * (1 - plug) - 0.4; blades.forEach((m) => { m.visible = t > 5.97 && t < 7.2; m.position.set(m.userData.x, by, 2.4); }); socket.visible = t > 5.97 && t < 7.2; socket.position.set(0, by - 5.9, 2.6);
  const clear = see || (t > 5.05 && t < 5.95 && ld > 0.1) || (t >= 5.95 && t < 7); mLid.transparent = clear; mLid.opacity = clear ? 0.28 : 1; mLid.depthWrite = !clear; mBody.transparent = see; mBody.opacity = see ? 0.35 : 1; mBody.depthWrite = !see; S.up = up;
}
label('-', () => V(-1.25, 13, 0.5), () => t > 4.9 && t < 5.05 || t >= 7); label('+', () => V(1.25, 13, 0.5), () => t > 4.9 && t < 5.05 || t >= 7);
label('Spring bow', () => V(0, 2.5, 1.5 + S.up), () => t > 2.85 && t < 3.1); label('Foot', () => V(6.5, 12, 1.5 + S.up), () => t > 2.85 && t < 3.1);
label('Rib of the lid', () => V(-3, 13.2, 1), () => t > 5.5 && t < 6.05); label('Solder joint', () => V(8.6, 12.4, 1), () => t > 5.5 && t < 6.05);
label('Camera contact', () => V(0, -4.5, 0), () => t > 6.6 && t < 7.05); label('T, C empty', () => V(8.3, 4, 0), () => t > 6.6 && t < 7.05);
labels[0].p = () => V(-1.6, -2, 0.5); labels[1].p = () => V(1.6, -2, 0.5);
// flat pattern with the real lengths
{ const P = RIGHT[0], d = (a, b) => P.slice(a, b + 1).reduce((s, p, i, A) => (i ? s + Math.hypot(p[0] - A[i - 1][0], p[1] - A[i - 1][1]) : 0), 0), bow = d(0, 20), mid = bow + d(20, P.length - 2), all = mid + d(P.length - 2, P.length - 1), f = (x) => x.toFixed(1);
  const dim = (a, b, y, s) => `<path d="M${a} ${y}H${b}M${a} ${y - 0.35}v.7M${b} ${y - 0.35}v.7" stroke="#99a2ad" stroke-width=".07" fill="none"/><text x="${(a + b) / 2}" y="${y - 0.35}" text-anchor="middle">${s}</text>`;
  $('pat').innerHTML = `<rect width="${all}" height="2" fill="#d98a5b"/><path d="M${mid} -.3v2.6" stroke="#101317" stroke-width=".12" stroke-dasharray=".4 .25"/>${dim(0, bow, -0.7, `bow ${f(bow)}`)}${dim(bow, mid, -0.7, f(mid - bow))}${dim(mid, all, -0.7, `foot ${f(all - mid)}`)}${dim(0, all, 3.9, `${f(all)} long, 2.0 wide`)}<text x="${mid}" y="5.2" text-anchor="middle">bend 90</text>`; }
const view = (k) => { const c = STEPS[k].cam, tall = cam.aspect < 1 ? 1.9 : 1, T = V(c[3], c[4], c[5]); return { T, P: V(c[0], c[1], c[2]).sub(T).multiplyScalar(tall).add(T) }; };
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (playing) { t += dt / 4.2; if (t >= N - 0.001) { t = N - 0.001; playing = false; } } else if (Math.abs(goal - t) > 1e-4) t += Math.sign(goal - t) * Math.min(Math.abs(goal - t), dt * Math.max(0.45, Math.abs(goal - t) * 1.2));
  pose(); const k = Math.min(N - 1, Math.floor(t + 1e-6)), a = view(Math.max(0, k - 1)), b = view(k), u = k ? seg(t - k, 0, 0.3) : 1;
  if (!free) { cam.position.lerpVectors(a.P, b.P, u); ctl.target.lerpVectors(a.T, b.T, u); } ctl.update();
  const kk = `${k}${playing}${see}`; if (kk !== key) { key = kk; const s = STEPS[k]; $('name').textContent = s.name; $('text').textContent = s.line; $('pop').textContent = s.info; $('flat').classList.toggle('on', k === 2); $('set').classList.toggle('on', k === 7); [...$('steps').children].forEach((e, i) => e.classList.toggle('on', i === k)); $('play').textContent = playing ? 'Pause' : 'Play'; $('see').classList.toggle('on', see); }
  $('t').value = t; r.render(sc, cam);
  for (const l of labels) { const on = l.on(); l.e.style.display = on ? '' : 'none'; if (on) { const p = G.localToWorld(l.p()).project(cam); l.e.style.left = `${(p.x + 1) / 2 * innerWidth}px`; l.e.style.top = `${(1 - p.y) / 2 * innerHeight}px`; } }
  requestAnimationFrame(frame);
}
const size = () => { r.setPixelRatio(Math.min(2, devicePixelRatio)); r.setSize(innerWidth, innerHeight, false); cam.aspect = innerWidth / innerHeight; cam.setViewOffset(innerWidth, innerHeight, innerWidth > 760 ? -innerWidth * 0.06 : 0, innerWidth > 760 ? 20 : -20, innerWidth, innerHeight); cam.updateProjectionMatrix(); };
addEventListener('resize', size); size();
const go = (k) => { k = Math.max(0, Math.min(N - 1, k)); playing = false; free = false; if (k < Math.floor(t)) t = k; goal = k + 0.97; if (k === Math.floor(t) && t > k + 0.9) t = k; };
const cur = () => Math.floor(t + 1e-6);
STEPS.forEach((s, i) => { const b = document.createElement('button'); b.className = 'b'; b.textContent = s.rail; b.onclick = () => { t = i; go(i); }; $('steps').append(b); });
$('play').onclick = () => { if (playing) { playing = false; goal = t; } else { if (t > N - 0.1) t = 0; free = false; playing = true; } }; $('prev').onclick = () => go(cur() - 1); $('next').onclick = () => { const k = Math.min(N - 1, cur() + 1); t = Math.max(t, k); go(k); };
$('t').max = N - 0.001; $('t').oninput = (e) => { playing = false; free = false; t = goal = +e.target.value; }; $('see').onclick = () => { see = !see; }; $('reset').onclick = () => { free = false; };
addEventListener('keydown', (e) => { if (e.target.id === 't') return; if (e.key === ' ') { e.preventDefault(); $('play').click(); } else if (e.key === 'ArrowRight') $('next').click(); else if (e.key === 'ArrowLeft') $('prev').click(); });
const h = /t=([\d.]+)/.exec(location.hash); t = goal = h ? +h[1] : 0; window.seek = (x) => { playing = false; free = false; t = goal = x; }; requestAnimationFrame(frame);
