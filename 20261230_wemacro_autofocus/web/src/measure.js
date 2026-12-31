// Popup for the open point "Measure three things": the part in 3D, with dimension lines on the edges to measure and the size used now.
// Has its own renderer, scene and camera, made on first use. It only reads the page's meshes. All numbers come from the exported settings.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import M from 'model-data';

const V = (a) => new THREE.Vector3(...a), P = Object.fromEntries(Object.entries(M.params).map(([k, s]) => [k, Object.fromEntries(Object.entries(s).map(([n, x]) => [n, x.v]))]));
const num = (x) => String(+x.toFixed(2)), add = (a, b) => a.map((x, i) => x + b[i]), RAD = Math.PI / 180, NS = 'http://www.w3.org/2000/svg';
/** d(name, value, how, a, b, o, at): from point a to point b, line moved off the part by o.
 *  at: place of the label in a wide and in a tall picture: mid, a, b (past that end), left, right, up, down; empty = in the line if it fits, else past b */
const d = (n, v, how, a, b, o, at = [], more = {}) => ({ n, v, how, a, b, o, at, ...more });

// each view: which meshes, what to measure, points that must stay in the picture, camera direction (azimuth, height) for a wide and a tall picture
function stage() {
  const S = P.stage, e = S.size / 2, z = S.axis_h_low, [a0, a1] = S.block_a, [k0, k1] = S.knob_a, w = S.block_b, lo = z + S.block_c[0], hi = z + S.block_c[1], r = S.knob_d / 2, edge = S.layers[0], end = S.button[0];
  const along = (n, how, y, from, off, at) => d(n, y - e, how, [-Math.min(off, e), e, edge], [-from, y, edge], [-off, 0, 0], at, { line: [[-off, e, edge], [-off, y, edge]] }); // on the height of the plate edge, so the arrows touch it
  return { title: 'Micrometer', use: (p) => /^stage_(lower|middle|top|micrometer_|sleeve_|knob_|lock_)/.test(p.id), under: 'stage_lower',
    say: 'Set both scales to the middle of the travel first. Distances start at the edge of the fixed bottom plate, marked with the thick line. Do both micrometers.',
    also: `Is the block flush with the underside of the stage? Do ten full knob turns move the stage ${num(10 * P.drive.pitch_mm_per_turn)} mm?`,
    line: [[-e, e, edge], [-w, e, edge]], keep: [[-e, 12, 0], [w, 12, S.top_h], [r, end, z], [-r, end, 0]], keepTall: [[w + 28, e, 0], [w, 34, S.top_h], [r, end, z]], wide: [156, 40], tall: [102, 50],
    dims: [
      d('Knob diameter', S.knob_d, 'Rough part of the knob, over the peaks.', [-r, k1, z], [r, k1, z], [0, end - k1 + 9, 0], ['left', 'down']),
      d('Block width', 2 * w, 'Black block behind the sleeve, side to side.', [-w, a1, hi - S.block_chamfer], [w, a1, hi - S.block_chamfer], [0, 0, 14], ['left', 'left']),
      d('Block height', hi - lo, 'Underside to top of the black block.', [-w, a1, lo], [-w, a1, hi], [-7, 0, 0], ['left', 'a']),
      along('Near face', 'Plate edge to the side of the block that faces the stage.', a0, w, 22, ['a', 'a']),
      along('Outer face', 'Plate edge to the side of the block where the silver sleeve comes out.', a1, w, 36, ['a', 'a']),
      along('Knurl start', 'Plate edge to where the rough part begins.', k0, r / 2.2, 50),
      along('Knurl end', 'Plate edge to where the rough part ends, without the push button.', k1, r / 2.2, 64)] };
}
function plate() {
  const B = P.base_plate, t = B.thickness, f = B.front_y, h = B.hole_x, w = B.width / 2, [fx, fy] = B.foot_screw, R = B.hole_y, back = R.at(-1) - 30, nth = ['First', 'Second', 'Third', 'Fourth'];
  return { title: 'Base plate', use: (p) => /^(base_plate|foot_(screw_)?\d)$/.test(p.id),
    say: 'The plate your rig stands on. Measure to the middle of the holes. The front is the side you stand at.', keep: [[-w, f, 0], [w, f, -t], [w, -110, 0], [-w, -110, 0]], wide: [68, 50], tall: [84, 58],
    dims: [
      d('Thickness', t, 'Plate only, without the rubber feet.', [w, back, -t], [w, back, 0], [16, 0, 0]),
      d('Hole to hole', 2 * h, 'Threaded holes at the left and right side.', [-h, R[0], 0], [h, R[0], 0], [0, 0, 34]),
      ...R.map((y, i) => d(`${nth[i]} hole`, f - y, 'Front edge to the hole.', [h, f, 0], [h, y, 0], [w - h + 16 + 20 * i, 0, 0], ['mid', ['a', 'mid', 'b'][i]])),
      d('Screw to screw', 2 * fx, 'The two front screws that hold the rubber feet.', [-fx, fy, 0], [fx, fy, 0], [0, f - fy + 26, 0]),
      d('Foot screw', f - fy, 'Front edge to the screw.', [-fx, f, 0], [-fx, fy, 0], [fx - w - 16, 0, 0])] };
}
function insert() {
  const m = M.meshes[M.parts.find((p) => p.stem === 'insert_m3').mesh], r = +m.hi[0].toFixed(3), l = +(m.hi[2] - m.lo[2]).toFixed(3); // the bought part has no settings of its own: sizes of its model
  return { title: 'M3 insert', make: () => [[insertShape(r, l), new THREE.MeshStandardMaterial({ color: 0xc9a24a, metalness: 0.75, roughness: 0.34, side: THREE.DoubleSide })]],
    say: 'The brass heat-set inserts you have. Measure three of them.', keep: [0, l].flatMap((z) => Array.from({ length: 24 }, (_, i) => [r * Math.cos(i * 15 * RAD), r * Math.sin(i * 15 * RAD), z])), wide: [60, 28], tall: [60, 28],
    dims: [d('Outside diameter', 2 * r, 'Over the knurls, at the widest place.', ...across(60, r, l), [0, 0, 1.5]), d('Length', l, 'End to end.', ...upright(60, r, l))] };
}
// dimensions of a round part, square to the default view
const across = (az, r, z) => { const s = [-Math.sin(az * RAD) * r, Math.cos(az * RAD) * r, z]; return [[-s[0], -s[1], z], s]; };
const upright = (az, r, z) => { const s = [-Math.sin(az * RAD), Math.cos(az * RAD)]; return [[s[0] * r, s[1] * r, 0], [s[0] * r, s[1] * r, z], [s[0] * 1.6, s[1] * 1.6, 0]]; };
const VIEWS = { stage, plate, insert };

/** heat-set insert for the picture: crossed knurls in two bands, groove between, threaded bore. Outside radius r and length l are exact */
function insertShape(r, l) {
  const nt = 288, nz = 160, pos = [], ix = [], rings = [], tri = (x) => Math.abs(2 * (x - Math.floor(x + 0.5))), base = r * 0.84;
  const bands = [[0.06, 0.46], [0.54, 0.96]].map((b) => b.map((x) => x * l));
  // 24 crossed grooves each way. They run along the diagonals of the grid, and the bands slope down at both ends
  const outer = (i, j) => { const z = (l * i) / nz, b = bands.find(([p, q]) => z > p && z < q); if (!b) return base; const cut = Math.min(tri((j + i) / 12), tri((j - i) / 12)); return Math.min(r * (1 - 0.13 * Math.max(0, 1 - 1.6 * cut)), base + Math.min(z - b[0], b[1] - z) * 0.9); };
  const bore = (i, j) => 1.5 - 0.2 * tri((l * i) / nz / 0.5 - j / nt);
  for (let i = 0; i <= nz; i++) rings.push([outer, i]);
  for (let i = nz; i >= 0; i--) rings.push([bore, i]);
  rings.push(rings[0]);
  const rad = rings.map(([f, i]) => Array.from({ length: nt + 1 }, (_, j) => f(i, j % nt)));
  rings.forEach(([, i], n) => { for (let j = 0; j <= nt; j++) { const t = (2 * Math.PI * j) / nt; pos.push(rad[n][j] * Math.cos(t), rad[n][j] * Math.sin(t), (l * i) / nz); } });
  for (let i = 0; i < rings.length - 1; i++) for (let j = 0; j < nt; j++) { const a = i * (nt + 1) + j, b = a + nt + 1; if (Math.abs(rad[i][j] - rad[i + 1][j + 1]) < Math.abs(rad[i][j + 1] - rad[i + 1][j])) ix.push(a, a + 1, b + 1, a, b + 1, b); else ix.push(a, a + 1, b, b, a + 1, b + 1); }
  let g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(ix); g = g.toNonIndexed(); g.computeVertexNormals(); return g;
}

const CSS = `
.msb { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; } .msb button { height: auto; min-height: 28px; padding: 3px 9px; max-width: 100%; }
#mpre { position: fixed; z-index: 4; display: none; pointer-events: none; width: 260px; height: 170px; background: #14181c; border: 1px solid #4a535e; } #mpre img, #mpre svg { position: absolute; inset: 0; width: 100%; height: 100%; }
#mbox { width: min(1120px, calc(100vw - 48px)); max-width: none; height: min(820px, calc(100dvh - 48px)); max-height: none; padding: 0; margin: auto; overflow: hidden; background: #14181c; color: var(--fg); border: 1px solid #4a535e; } #mbox::backdrop { background: rgba(6, 8, 10, .72); }
#mbox .in { height: 100%; display: flex; flex-direction: column; } #mbox .top { display: flex; gap: 6px; padding: 8px; border-bottom: 1px solid var(--line); } #mbox .seg { flex: 1; max-width: 620px; } #mbox .top > :nth-child(2) { margin-left: auto; }
#mbox .pic { position: relative; flex: 1; min-height: 0; overflow: hidden; } #mbox canvas { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; cursor: grab; } #mbox canvas:active { cursor: grabbing; }
#mbox .pic svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.ms g { stroke: #6fc7ff; fill: #6fc7ff; stroke-width: 1.4; } .ms .ext { stroke-width: 1; opacity: .75; } .ms .edge { stroke: #ffd27a; stroke-width: 4; } .ms polygon { stroke: none; } #mpre .ms g { stroke-width: 1; } #mpre .ms .edge { stroke-width: 2; } .ms g.back { opacity: .3; } .ms g.hot { stroke: #fff; fill: #fff; stroke-width: 2.2; }
#mbox .lab { position: absolute; left: 0; top: 0; pointer-events: none; background: rgba(13, 16, 19, .92); padding: 0 6px; font-size: 13px; line-height: 20px; white-space: nowrap; color: #d5dae0; } #mbox .lab b { font-weight: 650; color: #fff; margin-left: 6px; font-variant-numeric: tabular-nums; } #mbox .lab.back { opacity: .45; } #mbox .lab.hot { background: #2f3b47; }
#mbox .txt { flex: none; max-height: 40%; overflow: auto; overscroll-behavior: contain; border-top: 1px solid var(--line); padding: 10px 14px 12px; font-size: 13px; scrollbar-width: thin; scrollbar-color: #444d58 transparent; } #mbox .txt p { color: #c3cad2; } #mbox .txt p + div, #mbox .txt div + p { margin-top: 8px; }
#mbox .dim { display: grid; grid-template-columns: 150px 74px 1fr; gap: 10px; padding: 2px 6px; margin: 0 -6px; } #mbox .dim:hover { background: #2a3038; } #mbox .dim b { font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; } #mbox .dim span:last-child { color: var(--dim); }
@media (max-width: 760px) {
  #mbox { width: calc(100vw - 12px); height: calc(100dvh - 12px); } #mbox .top { flex-wrap: wrap; gap: 5px; padding: 6px; } #mbox .seg { order: 3; flex: 1 0 100%; } #mbox .top button { padding: 0 4px; height: 34px; font-size: 12px; } #mbox .top > :nth-child(2) { margin-left: 0; flex: 1; } #mbox .top > :nth-child(3) { flex: 1; }
  #mbox .lab { font-size: 11.5px; line-height: 14px; padding: 1px 4px; text-align: center; } #mbox .lab b { display: block; margin: 0; font-size: 13px; }
  #mbox .txt { font-size: 12px; padding: 8px 10px; max-height: 38%; } #mbox .dim { grid-template-columns: 108px 58px 1fr; gap: 6px; }
}`;

/** parts: the page's loaded parts. host: element holding the buttons with data-m */
export function measure(parts, host) {
  const el = (t, h = '', p = document.body) => { const e = document.createElement(t); e.innerHTML = h; p.append(e); return e; };
  el('style', '', document.head).textContent = CSS;
  const made = {}; let R, scene, cam, key = null, view, az = 0, up = 0, labs = [];
  const box = el('dialog'), pre = el('div'); box.id = 'mbox'; pre.id = 'mpre'; box.setAttribute('aria-label', 'What to measure');
  box.innerHTML = `<div class="in"><div class="top"><div class="seg">${Object.keys(VIEWS).map((k) => `<button class="b" data-v="${k}">${VIEWS[k]().title}</button>`).join('')}</div><button class="b" data-r>Reset view</button><button class="b" data-x>Close</button></div><div class="pic"><canvas></canvas><svg class="ms"></svg></div><div class="txt"></div></div>`;
  const pic = box.querySelector('.pic'), cv = pic.querySelector('canvas'), svg = pic.querySelector('svg'), txt = box.querySelector('.txt');

  function start() {
    if (R) return;
    R = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true }); R.toneMapping = THREE.ACESFilmicToneMapping; R.setClearColor(0, 0);
    scene = new THREE.Scene(); const pm = new THREE.PMREMGenerator(R); scene.environment = pm.fromScene(new RoomEnvironment(), 0.03).texture; pm.dispose(); scene.environmentRotation.set(Math.PI / 2, 0, 0); scene.environmentIntensity = 0.62;
    cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 4000); cam.up.set(0, 0, 1); cam.add(new THREE.DirectionalLight(0xffffff, 1.7)); cam.children[0].position.set(-0.5, 0.9, 0.7); cam.add(cam.children[0].target); cam.children[0].target.position.set(0, 0, -1); scene.add(cam);
  }
  function get(k) {
    if (made[k]) return made[k];
    const v = VIEWS[k](), g = new THREE.Group(), z = v.under ? parts.find((p) => p.id === v.under).pos[2] : 0;
    for (const p of v.use ? parts.filter(v.use) : []) { // the page fades and hides its own materials, so these are copies; the shapes are shared
      const m = p.mesh.material.clone(); m.opacity = 1; m.transparent = false; m.depthWrite = true; m.emissive?.set(0);
      const o = new THREE.Mesh(p.mesh.geometry, m); o.matrixAutoUpdate = false; o.matrix.copy(v.place ? v.place(p) : p.base); if (z) o.matrix.elements[14] -= z; g.add(o);
    }
    for (const [geo, mat] of v.make?.() ?? []) g.add(new THREE.Mesh(geo, mat));
    g.visible = false; scene.add(g); g.updateMatrixWorld(true); v.group = g; return (made[k] = v);
  }
  const ray = new THREE.Raycaster();
  /** draw view v into a picture w x h. Everything named in keep and every dimension line stays inside. out: svg element, labels: their elements or null */
  function draw(v, w, h, a, e, out, labels) {
    const small = !labels, padX = small ? 12 : w < 600 ? 34 : 60, padY = small ? 10 : 26;
    for (const x of Object.values(made)) x.group.visible = x === v;
    const dir = V([Math.cos(e * RAD) * Math.cos(a * RAD), Math.cos(e * RAD) * Math.sin(a * RAD), Math.sin(e * RAD)]);
    cam.position.copy(dir).multiplyScalar(1500); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(); const inv = cam.matrixWorldInverse;
    const tall = h > w * 0.9, ends = v.dims.map((q) => q.line ?? [add(q.a, q.o), add(q.b, q.o)]), pts = [...(tall && v.keepTall || v.keep), ...ends.flat()].map((q) => V(q).applyMatrix4(inv));
    const x0 = Math.min(...pts.map((q) => q.x)), x1 = Math.max(...pts.map((q) => q.x)), y0 = Math.min(...pts.map((q) => q.y)), y1 = Math.max(...pts.map((q) => q.y));
    const s = Math.min((w - 2 * padX) / (x1 - x0), (h - 2 * padY) / (y1 - y0)), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2; // pixels per mm
    Object.assign(cam, { left: cx - w / 2 / s, right: cx + w / 2 / s, top: cy + h / 2 / s, bottom: cy - h / 2 / s }); cam.updateProjectionMatrix(); R.render(scene, cam);
    const px = (q) => { const c = V(q).applyMatrix4(inv); return [w / 2 + (c.x - cx) * s, h / 2 - (c.y - cy) * s]; };
    const seen = (q) => { ray.set(V(q).addScaledVector(dir, 0.3), dir); ray.far = 1400; return !ray.intersectObject(v.group, true).length; };
    const L = (p, q, c = '') => `<line ${c} x1="${p[0].toFixed(1)}" y1="${p[1].toFixed(1)}" x2="${q[0].toFixed(1)}" y2="${q[1].toFixed(1)}"/>`, T = small ? 5 : 9;
    const tip = (p, ux, uy) => `<polygon points="${[[0, 0], [-T, T * 0.32], [-T, -T * 0.32]].map(([i, j]) => `${(p[0] + i * ux - j * uy).toFixed(1)},${(p[1] + i * uy + j * ux).toFixed(1)}`).join(' ')}"/>`; // points along u
    const boxes = [], G = v.dims.map((q, i) => {
      const [A, B] = ends[i].map(px), len = Math.hypot(B[0] - A[0], B[1] - A[1]) || 1, u = [(B[0] - A[0]) / len, (B[1] - A[1]) / len], back = !small && !ends[i].some(seen), l = labels?.[i];
      const off = Math.hypot(...q.o), past = q.o.map((x) => (x / off) * (4 / s)); // extension lines run a little past the dimension line
      let t = L(px(q.a), px(add(ends[i][0], past)), 'class="ext"') + L(px(q.b), px(add(ends[i][1], past)), 'class="ext"');
      const tight = len < 3 * T; // too short for arrows inside: put them outside, pointing in
      t += tight ? L([A[0] - u[0] * 2.4 * T, A[1] - u[1] * 2.4 * T], [B[0] + u[0] * 2.4 * T, B[1] + u[1] * 2.4 * T]) + tip(A, u[0], u[1]) + tip(B, -u[0], -u[1]) : L(A, B) + tip(A, -u[0], -u[1]) + tip(B, u[0], u[1]);
      if (l) {
        const lw = l.offsetWidth, lh = l.offsetHeight, half = Math.min(lw / 2 / Math.max(Math.abs(u[0]), 1e-6), lh / 2 / Math.max(Math.abs(u[1]), 1e-6)), far = half + (tight ? 2.6 * T : 6), m = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2];
        const at = q.at[tall ? 1 : 0] || (len > 2 * half + 4 * T ? 'mid' : 'b'), side = { left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1] }[at];
        const c = side ? [m[0] + side[0] * (lw / 2 + 12), m[1] + side[1] * (lh / 2 + 12)] : at === 'a' ? [A[0] - u[0] * far, A[1] - u[1] * far] : at === 'b' ? [B[0] + u[0] * far, B[1] + u[1] * far] : m;
        boxes.push({ x: c[0], y: c[1], w: lw, h: lh, l, home: c, from: at === 'a' ? A : at === 'b' ? B : m, back });
      }
      return [t, back];
    });
    const clampBox = (b) => { b.x = Math.min(w - b.w / 2 - 4, Math.max(b.w / 2 + 4, b.x)); b.y = Math.min(h - b.h / 2 - 4, Math.max(b.h / 2 + 4, b.y)); };
    boxes.forEach(clampBox);
    for (let n = 0, hit = true; n < 80 && hit; n++) { hit = false; // labels push each other apart
      for (let i = 0; i < boxes.length; i++) for (let j = 0; j < i; j++) { const p = boxes[i], q = boxes[j], ox = (p.w + q.w) / 2 + 4 - Math.abs(p.x - q.x), oy = (p.h + q.h) / 2 + 3 - Math.abs(p.y - q.y); if (ox <= 0 || oy <= 0) continue; hit = true; if (oy <= ox) { const m = ((p.y >= q.y ? 1 : -1) * (oy + 0.2)) / 2; p.y += m; q.y -= m; } else { const m = ((p.x >= q.x ? 1 : -1) * (ox + 0.2)) / 2; p.x += m; q.x -= m; } clampBox(p); clampBox(q); } }
    for (const [i, b] of boxes.entries()) { b.l.style.transform = `translate(${(b.x - b.w / 2).toFixed(1)}px, ${(b.y - b.h / 2).toFixed(1)}px)`; b.l.classList.toggle('back', b.back); if (Math.hypot(b.x - b.home[0], b.y - b.home[1]) > 12) G[i][0] += L(b.from, [b.x, b.y], 'class="ext"'); }
    out.setAttribute('viewBox', `0 0 ${w} ${h}`); out.innerHTML = (v.line ? `<g>${L(...v.line.map(px), 'class="edge"')}</g>` : '') + G.map(([t, back], i) => `<g data-i="${i}" class="${back ? 'back' : ''}">${t}</g>`).join('');
  }
  const paint = () => { if (!key) return; const w = pic.clientWidth, h = pic.clientHeight; if (!w || !h) return; R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.setSize(w, h, false); draw(view, w, h, az, up, svg, labs); };
  const home = () => { [az, up] = pic.clientWidth > pic.clientHeight * 1.15 ? view.wide : view.tall; };
  function show(k) {
    start(); pre.style.display = 'none'; if (!box.open) box.showModal(); key = k; view = get(k);
    for (const b of box.querySelectorAll('[data-v]')) b.classList.toggle('on', b.dataset.v === k);
    txt.innerHTML = `<p>${view.say} Numbers are the sizes used now, in mm. Drag to turn the part.</p><div>${view.dims.map((q, i) => `<div class="dim" data-i="${i}"><span>${q.n}</span><b>${num(q.v)} mm</b><span>${q.how}</span></div>`).join('')}</div>${view.also ? `<p>Also: ${view.also}</p>` : ''}`; txt.scrollTop = 0;
    for (const l of labs) l.remove(); labs = view.dims.map((q) => { const l = el('div', `${q.n}<b>${num(q.v)}</b>`, pic); l.className = 'lab'; return l; }); home(); paint();
  }
  box.addEventListener('close', () => { key = null; });
  box.addEventListener('click', (e) => { if (e.target === box) return box.close(); const b = e.target.closest('button'); if (!b) return; if (b.dataset.v) show(b.dataset.v); else if ('r' in b.dataset) { home(); paint(); } else box.close(); });
  box.addEventListener('keydown', (e) => { e.stopPropagation(); const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (s) { const n = Object.keys(VIEWS); show(n[(n.indexOf(key) + s + n.length) % n.length]); box.querySelector('.seg .on').focus(); e.preventDefault(); } }); // the page must not step along
  for (const n of ['wheel', 'touchmove']) box.addEventListener(n, (e) => { e.stopPropagation(); if (!txt.contains(e.target) || txt.scrollHeight <= txt.clientHeight) e.preventDefault(); }, { passive: false });
  let grab = null; cv.addEventListener('pointerdown', (e) => { grab = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', (e) => { if (!grab) return; az -= (e.clientX - grab[0]) * 0.45; up = Math.max(-80, Math.min(89, up + (e.clientY - grab[1]) * 0.45)); grab = [e.clientX, e.clientY]; paint(); });
  for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { grab = null; });
  const mark = (i) => { for (const x of [...svg.querySelectorAll('g[data-i]')]) x.classList.toggle('hot', x.dataset.i === i); labs.forEach((l, j) => l.classList.toggle('hot', String(j) === i)); };
  txt.addEventListener('pointerover', (e) => mark(e.target.closest('.dim')?.dataset.i)); txt.addEventListener('pointerleave', () => mark());
  addEventListener('resize', () => { if (key) { home(); paint(); } });

  // small picture while the pointer rests on a button, drawn once per part
  const shots = {};
  function preview(k) {
    if (shots[k]) return shots[k]; start(); const v = get(k), s = document.createElementNS(NS, 'svg'); s.setAttribute('class', 'ms');
    R.setPixelRatio(2); R.setSize(260, 170, false); draw(v, 260, 170, ...v.wide, s, null); return (shots[k] = `<img alt="" src="${cv.toDataURL()}">${s.outerHTML}`);
  }
  host.addEventListener('pointerover', (e) => { const b = e.target.closest('[data-m]'); if (!b || e.pointerType === 'touch') { pre.style.display = 'none'; return; } pre.innerHTML = preview(b.dataset.m); const r = b.getBoundingClientRect(); pre.style.display = 'block'; pre.style.left = `${Math.max(8, Math.min(r.left, innerWidth - 268))}px`; pre.style.top = `${r.top > 186 ? r.top - 178 : r.bottom + 8}px`; });
  host.addEventListener('pointerleave', () => { pre.style.display = 'none'; });
  host.addEventListener('click', (e) => { const b = e.target.closest('[data-m]'); if (b) show(b.dataset.m); });
}
