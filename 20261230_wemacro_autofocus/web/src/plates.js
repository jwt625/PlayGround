// The print plates after the review: one step per plate, then all of them side by side. Positions come from the print files themselves.
import * as THREE from 'three';
import M from 'model-data';
import { VER } from './roles.js';
import { PRINTED } from './model.js';
import { buySteps } from './buy.js';

const BED = 180, PITCH = 222, hm = (m) => `${m >= 60 ? `${Math.floor(m / 60)} h ` : ''}${m % 60} min`, box8 = (x0, x1, y0, y1, z0, z1) => [x0, x1].flatMap((x) => [y0, y1].flatMap((y) => [z0, z1].map((z) => [x, y, z])));
const Z0 = -40, CAMS = []; // drawn at this height, then everything is moved to the real floor once the model is loaded
/** plates of a version (manual, motor, one) in the order shown. alt: time and weight without the pieces that version does not need */
const PL = (v) => M.plates.filter((p) => p.ver.includes(v));
const print = (p, v) => p.alt?.[v] ?? p, skipped = (x, v) => !!x.skip?.includes(v);
const grid = (v) => { const L = PL(v), c = 3, r = Math.ceil(L.length / c); return L.map((_, i) => [((i % c) - (c - 1) / 2) * PITCH, ((r - 1) / 2 - Math.floor(i / c)) * PITCH]); };
const SLICE = 'Bambu Lab A1 mini, 180 x 180 mm bed. PLA, 0.2 mm layers, 4 walls, 25 percent infill, no supports. Times and weights come from the slicer. Nothing has been printed yet.';
export function plateSteps(v) {
  const L = PL(v), at = grid(v), T = M.plate_totals[v], tests = L.filter((p) => p.test), real = L.length - tests.length;
  const S = L.map((p, i) => { const [x, y] = at[i], c = { box: box8(x - 92, x + 92, y - 92, y + 92, Z0, Z0 + 12), az: 168, el: 50, m: 1.06 }, pr = print(p, v), part = p.alt?.[v], gray = part && p.parts.filter((x) => skipped(x, v)).length > 1;
    return { rail: p.rail, name: part?.name ? `${p.rail}: ${part.name}` : p.name, line: part ? `${hm(pr.min)}, ${pr.g} g${part.with ?? ''}. Leave out the gray piece${gray ? 's' : ''}.` : `${hm(pr.min)}, ${pr.g} g.`, span: 0.9, plate: i, cam: [[0.45, c], [1, c]],
      info: [...(part ? [gray ? 'The gray pieces belong to the manual stand. Delete them from the plate before slicing.' : 'The gray piece belongs to the version with four Pololu boards. Delete it from the plate before slicing.'] : []), ...(p.stage ? ['Print this as soon as the stage is here, before plate 2. The ring goes on the micrometer knob; slice, spacer and jaw go on the block behind it.'] : p.test ? ['Print this first. These are short pieces cut out of the real parts, to try the fits before the long prints.'] : []), SLICE, 'The label marks the front edge of the bed.'] }; });
  const xs = at.map((a) => a[0]), ys = at.map((a) => a[1]), o = { box: box8(Math.min(...xs) - 92, Math.max(...xs) + 92, Math.min(...ys) - 92, Math.max(...ys) + 112, Z0, Z0 + 12), az: 176, el: 56, m: 1.04 };
  CAMS.push(o, ...S.map((s) => s.cam[1][1]));
  const all = { rail: 'All plates', name: 'All print plates', line: `${real} plates, ${hm(T.min)}, ${T.g} g, plus ${['no', 'one', 'two', 'three', 'four'][tests.length]} test plate${tests.length === 1 ? '' : 's'}.`, span: 1, plate: 'all', cam: [[0.6, o], [1, o]], info: [SLICE, 'Print the test plates first.', ...(v === 'manual' ? [] : ['The gray pieces belong to another version and are left out of the time and weight.'])] };
  return [...S, all, ...(M.purchase ? buySteps(v, o) : [])];
}
export function platesView(scene, geo, floorZ) {
  const root = new THREE.Group(), items = [], G = new Map(); scene.add(root); root.position.z = floorZ - Z0; root.visible = false; for (const c of CAMS) c.box = c.box.map(([x, y, z]) => [x, y, z + floorZ - Z0]);
  for (const p of M.plates) {
    const g = new THREE.Group(), lines = []; g.visible = false; root.add(g);
    const bed = new THREE.Mesh(new THREE.BoxGeometry(BED, BED, 2), new THREE.MeshStandardMaterial({ color: 0x343b45, roughness: 0.85, metalness: 0.1, transparent: true })); bed.position.z = Z0 + 1.2; bed.receiveShadow = true; bed.renderOrder = -2; g.add(bed);
    for (let i = 0; i <= 9; i++) { const t = -90 + i * 20; lines.push(t, -90, 0, t, 90, 0, -90, t, 0, 90, t, 0); }
    const gl = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(lines, 3)), new THREE.LineBasicMaterial({ color: 0x59636f, transparent: true })); gl.position.z = Z0 + 2.25; gl.renderOrder = -1; g.add(gl);
    const mine = p.parts.map((x) => { const [a, b, c, d, X, Y] = x.t, m = new THREE.Mesh(geo[x.mesh], new THREE.MeshStandardMaterial({ color: PRINTED, metalness: 0, roughness: 0.62, side: THREE.DoubleSide, transparent: true })); m.matrixAutoUpdate = false; m.matrix.set(a, c, 0, X - BED / 2, b, d, 0, Y - BED / 2, 0, 0, 1, Z0 + 2.3, 0, 0, 0, 1); m.castShadow = m.receiveShadow = true;
      const it = { ...x, key: x.name, label: x.name, kind: 'printed', mesh: m, a: 0, plate: p }; m.userData.part = it; g.add(m); items.push(it); return it; });
    G.set(p, { g, bed, gl, mine });
  }
  let here = [], key = '';
  return { items,
    /** k: step's plate (index or 'all') or null, q: progress in that step */
    update(plate, q) {
      root.visible = plate != null; if (plate == null) return; const v = VER.key, L = PL(v), at = grid(v), u = Math.min(1, Math.max(0, (q - 0.08) / 0.3));
      for (const [p, o] of G) { const i = L.indexOf(p), a = i < 0 ? 0 : plate === 'all' ? (i === L.length - 1 ? 1 : u) : i === plate ? u : i === plate - 1 ? 1 - u : 0; o.g.visible = a > 0.004; if (!o.g.visible) { o.mine.forEach((x) => { x.a = 0; }); continue; }
        o.g.position.set(at[i][0], at[i][1], 0); o.bed.material.opacity = a; o.gl.material.opacity = a;
        for (const x of o.mine) { const off = skipped(x, v), m = x.mesh.material; x.a = a; m.opacity = off ? a * 0.22 : a; x.mesh.castShadow = !off && a > 0.6; m.color.set(off ? 0xaab2bc : PRINTED); m.depthWrite = !off; x.mesh.renderOrder = off ? 2 : 0; x.label = off ? `${x.name}, not needed here` : x.name; } }
      here = plate === 'all' ? L.map((p, i) => [p, at[i]]) : [[L[plate], at[plate]]];
    },
    /** center and half width of what is on screen, for the shadow */
    area(plate) { const at = grid(VER.key); return plate === 'all' ? [0, 0, floorZ, 480] : [...at[plate], floorZ, 150]; },
    labels(plate, q) { if (q < 0.4) return []; const z = floorZ + 2.5, V3 = (x, y) => new THREE.Vector3(x, y, z); return plate === 'all' ? here.map(([p, [x, y]]) => [p.rail, V3(x - 86, y + 90), 0, -14]) : here.map(([, [x, y]]) => ['Front', V3(x, y - 90), 14, 24]); },
    /** side panel */
    panel(plate, rows) {
      const v = VER.key, L = PL(v), count = (l) => { const m = new Map(); for (const x of l) m.set(x.name, (m.get(x.name) ?? 0) + 1); return [...m].map(([name, qty]) => ({ key: name, name, qty, kind: 'printed' })); };
      if (plate === 'all') { const T = M.plate_totals[v], n = L.filter((p) => p.test).length, k0 = L.map((p) => { const pr = print(p, v); return `<div class="part" data-plate="${L.indexOf(p)}" style="cursor:pointer;grid-template-columns:1fr auto 52px" title="${p.name}"><span>${p.rail}</span><b>${hm(pr.min)}</b><b style="text-align:right">${pr.g} g</b></div>`; }).join('');
        return `<h2>Print plates</h2>${k0}<div class="part" style="grid-template-columns:1fr auto 52px;border-top:1px solid var(--line)" title="${n === 1 ? 'Test plate' : 'Test plates'} not included"><span>Total without tests</span><b>${hm(T.min)}</b><b style="text-align:right">${T.g} g</b></div>`; }
      const p = L[plate], need = p.parts.filter((x) => !skipped(x, v)), out = p.parts.filter((x) => skipped(x, v)); return `<h2>On this plate</h2>${rows(count(need))}${out.length ? `<h2>Leave out</h2>${rows(count(out).map((x) => ({ ...x, kind: 'existing' })))}` : ''}`;
    } };
}
