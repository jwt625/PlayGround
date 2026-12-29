// Ring light stand-in, its screws, and rigid parts that can be cut open. Model frame as in parts.js: z from the mounting shoulder to the sample.
import * as THREE from 'three';
import { DATA, MAT, P, dec, pos, std } from './parts.js';

const A = P.adapter, L = P.ringlight;
export function sleeveGeometry() {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos(DATA.sleeve.pos), 3)); g.setIndex(new THREE.BufferAttribute(dec(DATA.sleeve.idx, Uint32Array), 1)); g.computeVertexNormals(); return g;
}
/** Closed rigid mesh with a filled section face. bit: its own slot in the draw order. */
export class Solid {
  constructor(geo, mat, bit, capColor = 0xe9c79a) {
    this.clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e4); const cp = [this.clip]; this.mats = [mat]; mat.clippingPlanes = cp; mat.clipShadows = true; mat.side = THREE.DoubleSide;
    const st = (side, op) => new THREE.MeshBasicMaterial({ side, clippingPlanes: cp, colorWrite: false, depthWrite: false, depthTest: false, stencilWrite: true, stencilFunc: THREE.AlwaysStencilFunc, stencilFail: op, stencilZFail: op, stencilZPass: op });
    const mk = (m, ro) => { const x = new THREE.Mesh(geo, m); x.renderOrder = ro + bit * 10; x.frustumCulled = false; return x; };
    this.group = new THREE.Group(); this.skin = mk(mat, 1); this.skin.castShadow = this.skin.receiveShadow = true;
    this.sten = [mk(st(THREE.BackSide, THREE.IncrementWrapStencilOp), 2), mk(st(THREE.FrontSide, THREE.DecrementWrapStencilOp), 2)]; this.group.add(this.skin, ...this.sten);
    this.cap = new THREE.Mesh(new THREE.PlaneGeometry(260, 400), std(capColor, 0.8, 0, { side: THREE.DoubleSide, stencilWrite: true, stencilRef: 0, stencilFunc: THREE.NotEqualStencilFunc, stencilFail: THREE.ZeroStencilOp, stencilZFail: THREE.ZeroStencilOp, stencilZPass: THREE.ZeroStencilOp }));
    this.cap.renderOrder = 3 + bit * 10; this.cap.visible = false;
  }
  cut(n, c, amount, reach) {
    const on = amount > 0; this.cap.visible = on; this.sten.forEach((m) => { m.visible = on; }); if (!on) { this.clip.constant = 1e4; return; }
    const q = c.clone().addScaledVector(n, (1 - amount) * reach); this.clip.setFromNormalAndCoplanarPoint(n.clone().negate(), q); this.cap.position.copy(q); this.cap.lookAt(q.clone().add(n));
  }
}

const lathe = (pts) => { const p = pts.flatMap((v) => [v, v]).slice(1).concat([pts[0]]), g = new THREE.LatheGeometry(p.map(([x, y]) => new THREE.Vector2(x, y)), 160); g.rotateX(Math.PI / 2); return g; };
const SHANK = 24, PITCH = 0.5, TRAVEL = 6.5; // M3; travel from flush with the bore to the bottom of the hole
function screw() {
  const g = new THREE.Group(), pr = [[0, 0], [1.1, 0], [1.25, 0.4]]; for (let x = 0.6; x < SHANK - 4; x += PITCH) pr.push([1.25, x], [1.5, x + PITCH / 2]); pr.push([1.5, SHANK], [0, SHANK]);
  const add = (geo, mat, z = 0) => { const m = new THREE.Mesh(geo, mat); m.position.z = z; m.castShadow = m.receiveShadow = true; g.add(m); };
  const steel = std(0xc9ccd1, 0.32, 0.95); add(lathe(pr), steel);
  const s = new THREE.Shape(), n = 36; for (let i = 0; i < n * 2; i++) { const a = (i / n) * Math.PI, r = i % 2 ? 3.3 : 3.6; s[i ? 'lineTo' : 'moveTo'](r * Math.cos(a), r * Math.sin(a)); } // knurled head
  add(new THREE.ExtrudeGeometry(s, { depth: 7, bevelEnabled: true, bevelSize: 0.25, bevelThickness: 0.25, bevelSegments: 1 }), steel, SHANK);
  add(new THREE.BoxGeometry(6.4, 0.9, 0.12), MAT.black, SHANK + 7.3); return g;
}
export function ringLight() {
  const z0 = A.z[0], h = L.height, ro = L.outer_d / 2, ri = L.bore_d / 2, rc = ro - 7;
  // outside, then the light-emitting front (tilted in, behind a clear window), then the bore
  const prof = [[ri, z0], [ri + 0.6, z0 - 0], [rc - 0.8, z0], [rc, z0 + 0.8], [rc, z0 + 13], [ro - 1, z0 + 15.5], [ro, z0 + 16.5], [ro, z0 + h], [ro - 1.4, z0 + h], [ro - 1.4, z0 + h - 3], [ri + 1.4, z0 + h - 6], [ri + 1.4, z0 + h], [ri, z0 + h]];
  const solid = new Solid(lathe(prof), std(0x1a1c20, 0.42, 0.35), 4, 0x4a4e55), group = solid.group, cp = [solid.clip];
  const led = std(0xf4f1da, 0.18, 0, { emissive: 0xffffff, emissiveIntensity: 0, clippingPlanes: cp }), geo = new THREE.CapsuleGeometry(1.25, 1.6, 4, 12), n = 48, leds = new THREE.InstancedMesh(geo, led, n * 3), m = new THREE.Object3D();
  for (let row = 0; row < 3; row++) for (let i = 0; i < n; i++) { const f = (row + 0.5) / 3, rr = ri + 2.6 + f * (ro - ri - 5.2), z = z0 + h - 6 + ((rr - ri - 1.4) / (ro - ri - 2.8)) * 3 + 0.9, a = ((i + row * 0.5) / n) * Math.PI * 2; m.position.set(rr * Math.cos(a), rr * Math.sin(a), z); m.rotation.set(0, 0, 0); m.up.set(0, 0, 1); m.lookAt(0, 0, z + 80); m.rotateX(Math.PI / 2); m.updateMatrix(); leds.setMatrixAt(row * n + i, m.matrix); }
  leds.frustumCulled = false; group.add(leds);
  const glass = new THREE.Mesh(new THREE.RingGeometry(ri + 1.4, ro - 1.4, 128), new THREE.MeshPhysicalMaterial({ color: 0xffffff, transparent: true, opacity: 0.1, roughness: 0.05, side: THREE.DoubleSide, clippingPlanes: cp, depthWrite: false })); glass.position.z = z0 + h - 0.4; glass.renderOrder = 90; group.add(glass);
  // cable gland and cable, between two screws, at the back
  const cable = new THREE.CatmullRomCurve3([[-ro + 3, 0, 0], [-ro - 8, 0, 0], [-ro - 20, 3, -4], [-ro - 30, 14, -22], [-ro - 34, 30, -60], [-ro - 34, 40, -120]].map((v) => new THREE.Vector3(...v)));
  const cg = new THREE.Group(), rubber = std(0x15161a, 0.7, 0, { clippingPlanes: cp }); cg.position.z = z0 + 21.5; cg.rotation.z = -0.12; cg.add(new THREE.Mesh(new THREE.TubeGeometry(cable, 80, 1.9, 12), rubber)); const gl = new THREE.Mesh(new THREE.CylinderGeometry(3.2, 3.8, 9, 24), rubber); gl.rotation.z = Math.PI / 2; gl.position.x = -ro - 2; cg.add(gl); cg.traverse((o) => { o.castShadow = true; }); group.add(cg);
  const set = A.outer_d / 2 - A.hole_depth + 0.02, sc = [0, 1, 2].map((i) => { const h0 = new THREE.Group(), s = screw(); h0.rotation.z = (i * 2 * Math.PI) / 3; const t = new THREE.Group(); t.position.z = A.screw_z; t.rotation.y = Math.PI / 2; t.add(s); h0.add(t); group.add(h0); if (i) s.traverse((o) => { if (o.material) { o.material = o.material.clone(); o.material.clippingPlanes = cp; } }); return s; }); // the screw in the section plane stays whole
  return {
    group, cap: solid.cap, cut: (...a) => solid.cut(...a),
    screws(t) { for (const s of sc) { s.position.z = set + (1 - t) * TRAVEL; s.rotation.z = ((1 - t) * TRAVEL * 2 * Math.PI) / PITCH; } },
    lit(v) { led.emissiveIntensity = 3 * v; },
  };
}
