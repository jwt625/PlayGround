// Loads packed parts and places them. World frame is the CAD frame: mm, Z up, origin on the lens axis at the top of the base plate.
import * as THREE from 'three';
import M from 'model-data';
import { role, links } from './roles.js';

export const DATA = M, V = (x, y, z) => new THREE.Vector3(x, y, z);
export const PRINTED = 0xf26a1b;

async function geometries() {
  const bin = Uint8Array.from(atob(M.blob), (c) => c.charCodeAt(0));
  const buf = await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return M.meshes.map((m) => {
    const n = m.nv, big = n > 65535, a = new Uint16Array(buf.slice(m.off, m.off + n * 6)), at = m.off + n * 6;
    const p = new Float32Array(n * 3); for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) p[i * 3 + c] = m.lo[c] + (a[c * n + i] / 65535) * m.s;
    const ix = new (big ? Uint32Array : Uint16Array)(buf.slice(at, at + m.nt * 3 * (big ? 4 : 2)));
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setIndex(new THREE.BufferAttribute(ix, 1)); g.computeVertexNormals(); g.computeBoundingBox(); g.computeBoundingSphere(); return g;
  });
}

function material(r) {
  const c = new THREE.Color(r.kind === 'printed' ? PRINTED : (r.color ?? '#888')); const h = {}; c.getHSL(h);
  const black = r.kind !== 'printed' && h.l < 0.17; if (black) c.setRGB(0.045 + c.r * 0.6, 0.048 + c.g * 0.6, 0.053 + c.b * 0.6); // black anodize must still show its shape on a dark page
  return new THREE.MeshStandardMaterial({ color: c, metalness: r.kind === 'printed' ? 0 : black ? 0.12 : Math.min(r.metal ?? 0.2, 0.8), roughness: r.kind === 'printed' ? 0.62 : Math.max(r.rough ?? 0.5, black ? 0.5 : 0.28), side: THREE.DoubleSide });
}

export async function load(scene) {
  const geo = await geometries(), parts = M.parts.map((r) => {
    const mesh = new THREE.Mesh(geo[r.mesh], material({ ...r, ...role(r) })), R = r.rot ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]], q = r.pos ?? [0, 0, 0];
    const base = new THREE.Matrix4().set(...R[0], q[0], ...R[1], q[1], ...R[2], q[2], 0, 0, 0, 1);
    mesh.matrixAutoUpdate = false; mesh.castShadow = mesh.receiveShadow = true; scene.add(mesh);
    const b = geo[r.mesh].boundingBox, corners = []; for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) corners.push(V(x, y, z).applyMatrix4(base));
    const box = new THREE.Box3().setFromPoints(corners);
    const p = { ...r, ...role(r), mesh, base, corners, center: box.getCenter(V(0, 0, 0)), box };
    if (r.thread) { const h = V(...r.thread.h); p.screw = { ...r.thread, local: h, axis: h.clone().transformDirection(base) }; } // head side of the screw's own axis, in the part's and in the world frame
    let e = V(...(r.explode ?? [0, 0, 0])); const l = e.length() || 1; p.dir = r.explode ? e.clone().divideScalar(l) : V(0, 0, 1); p.dist = r.explode ? e.length() : 0; mesh.userData.part = p; p.exp = p.dir.clone().multiplyScalar(p.dist); p.offv = V(0, 0, 0); return p;
  });
  parts.geo = geo; return parts;
}

const m1 = new THREE.Matrix4(), m2 = new THREE.Matrix4();
/** s: kinematic state. each part carries .offv (mm away from its seat), .spin (rad), .a (opacity) */
export function place(parts, s) {
  const L = links(s);
  for (const p of parts) {
    const a = p.a * (p.hide ? 0 : 1); p.mesh.visible = a > 0.004; if (!p.mesh.visible) continue;
    const t = a < 0.996; if (p.mesh.material.transparent !== t) { p.mesh.material.transparent = t; p.mesh.material.needsUpdate = true; } p.mesh.material.opacity = a; p.mesh.castShadow = a > 0.6;
    const mw = p.mesh.matrix; mw.copy(p.base); if (p.spin) mw.multiply(m1.makeRotationAxis(p.screw.local, p.spin)); // about the screw's own axis, which runs through the origin of its frame
    if (p.tw) mw.premultiply(m1.makeTranslation(...p.tw.at).multiply(m2.makeRotationAxis(V(...p.tw.axis), p.tw.a)).multiply(m2.makeTranslation(...p.tw.at.map((x) => -x)))); // about a fixed axis, on top of the seat
    const l = L[p.link], off = () => { if (p.offv) { m2.makeTranslation(...p.offv); mw.premultiply(m2); } }; // in the exploded view parts spread along the fixed axes, also when tilted
    p.spread = !!s.spread; if (!p.spread) off(); if (l) mw.premultiply(l); if (p.spread) off(); p.link4 = l; p.mesh.matrixWorldNeedsUpdate = true;
  }
}
/** where a point fixed to the part (given in the home assembly) is right now */
export const now = (p, v) => { const o = v.clone(); if (p.offv && !p.spread) o.add(p.offv); if (p.link4) o.applyMatrix4(p.link4); if (p.offv && p.spread) o.add(p.offv); return o; };
