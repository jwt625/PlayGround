// Geometry: covers deform from the solved poses; objective and bench are rigid. Model frame: z from the mounting shoulder to the sample.
import * as THREE from 'three';
import M from 'model-data'; // chosen in build.mjs

export const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
export const pos = (s) => Float32Array.from(dec(s, Int16Array), (v) => (v / 32767) * 80);
export const P = M.params, DATA = M;
export const STRAIN_MAX = 0.007;

export const std = (color, roughness, metalness, extra = {}) => new THREE.MeshPhysicalMaterial({ color, roughness, metalness, ...extra });
export const MAT = {
  chrome: std(0xd3d6da, 0.34, 0.92), gold: std(0xd9b65c, 0.32, 0.95), black: std(0x101113, 0.6, 0.1),
  lens: std(0x0d1a24, 0.04, 0.0, { clearcoat: 1, clearcoatRoughness: 0.02, iridescence: 0.6, iridescenceIOR: 1.6, iridescenceThicknessRange: [120, 260] }),
  yellow: std(0xf2c500, 0.5, 0.1), anod: std(0x1a1c20, 0.48, 0.55), stage: std(0x33373d, 0.55, 0.6), chip: std(0x6a5d86, 0.18, 0.75),
};

function engraving() {
  const c = document.createElement('canvas'); c.width = 1024; c.height = 512; const g = c.getContext('2d');
  g.fillStyle = '#15171a'; g.textAlign = 'center'; g.font = '600 104px Helvetica, Arial, sans-serif';
  g.fillText('M Plan Apo', 512, 120); g.fillText('10× / 0.28', 512, 270); g.font = '500 92px Helvetica, Arial, sans-serif'; g.fillText('∞ / 0   f = 200', 512, 412);
  const t = new THREE.CanvasTexture(c); t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace; return t;
}

export function objective(which) {
  const d = M[which], g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos(d.pos), 3)); g.setIndex(new THREE.BufferAttribute(dec(d.idx, Uint32Array), 1)); g.computeVertexNormals();
  let s = 0; d.groups.forEach((n, i) => { g.addGroup(s * 3, n * 3, i); s += n; });
  const o = new THREE.Group(), m = new THREE.Mesh(g, [MAT.chrome, MAT.gold, MAT.lens, MAT.black]); m.castShadow = m.receiveShadow = true; o.add(m);
  const band = (r, z0, z1, mat, a0 = 0, a = Math.PI * 2) => { const b = new THREE.Mesh(new THREE.CylinderGeometry(r, r, z1 - z0, 128, 1, true, a0, a), mat); b.rotation.x = -Math.PI / 2; b.position.z = (z0 + z1) / 2; b.receiveShadow = true; o.add(b); return b; };
  const r = P.objective.body_d / 2 + 0.015;
  band(r, 39.4, 41.2, MAT.yellow);
  band(r, 43.2, 55.4, new THREE.MeshStandardMaterial({ map: engraving(), transparent: true, roughness: 0.5, polygonOffset: true, polygonOffsetFactor: -1 }), (-46 * Math.PI) / 180 - 0.8, 1.6);
  return o;
}

export function bench() { // adapter with the matching thread hole, tube above it, sample at the working distance (world frame, y up)
  const g = new THREE.Group(), lathe = (pts, mat, n = 128) => { const m = new THREE.Mesh(new THREE.LatheGeometry(pts.map(([x, y]) => new THREE.Vector2(x, y)), n), mat); m.castShadow = m.receiveShadow = true; g.add(m); return m; };
  const flat = (p) => p.flatMap((v, i) => (i && i < p.length - 1 ? [v, v] : [v])); // doubled points keep the edges sharp
  lathe(flat([[13.05, 0.02], [22.2, 0.02], [23, 0.8], [23, 11.2], [22.2, 12], [19, 12], [19, 120], [16, 120], [16, 12], [13.05, 8], [13.05, 0.02]]), MAT.anod);
  const st = new THREE.Group(), add = (geo, mat, y) => { const m = new THREE.Mesh(geo, mat); m.position.y = y; m.castShadow = m.receiveShadow = true; st.add(m); };
  add(new THREE.CylinderGeometry(46, 46, 8, 128), MAT.stage, -4.6); add(new THREE.BoxGeometry(16, 0.6, 16), MAT.chip, -0.3);
  const c = document.createElement('canvas'); c.width = c.height = 256; const x = c.getContext('2d'); x.fillStyle = '#3f3852'; x.fillRect(0, 0, 256, 256); x.fillStyle = '#c7a75a';
  for (let i = 0; i < 14; i++) { x.fillRect(10 + i * 17, 6, 9, 9); x.fillRect(10 + i * 17, 241, 9, 9); } x.strokeStyle = '#8f86b8'; for (let i = 0; i < 9; i++) x.strokeRect(34 + i * 10, 34 + i * 10, 188 - i * 20, 188 - i * 20);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; const top = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), new THREE.MeshStandardMaterial({ map: t, roughness: 0.3, metalness: 0.5 })); top.rotation.x = -Math.PI / 2; top.position.y = 0.02; st.add(top);
  g.add(st); return { group: g, stage: st };
}

const c0 = new THREE.Color(0x2b8c93), c1 = new THREE.Color(0xffd24a), c2 = new THREE.Color(0xff4a2b), tmp = new THREE.Color();
const ramp = (c0) => { const RAMP = new Float32Array(257 * 3); for (let i = 0; i <= 256; i++) { const t = i / 256; (t < 0.5 ? tmp.copy(c0).lerp(c1, t * 2) : tmp.copy(c1).lerp(c2, t * 2 - 1)).toArray(RAMP, i * 3); } return RAMP; };

export class Cover {
  constructor(name, { id = name === 'side' ? 1 : 2, base = c0, max = STRAIN_MAX, face = 0xe9c79a } = {}) { // id: stencil slot in the draw order, one per cover
    this.ramp = ramp(base); this.max = max;
    const d = (this.d = M[name]), n = d.n; this.name = name; this.rec = d.rec; this.rest = pos(d.pos);
    this.mu = dec(d.mu, Int16Array); this.me = dec(d.me, Int16Array); this.seam = dec(d.seam, Uint8Array);
    const g = (this.geo = new THREE.BufferGeometry());
    g.setAttribute('position', new THREE.BufferAttribute(this.rest.slice(), 3)); g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3)); g.setIndex(new THREE.BufferAttribute(dec(d.idx, Uint32Array), 1));
    const h = (d.half * Math.PI) / 180; this.planes = [[0, 1], [-Math.sin(h), Math.cos(h)]];
    this.clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e4);
    const o = (this.group = new THREE.Group()), cp = [this.clip];
    const skin = std(0xffffff, 0.56, 0, { vertexColors: true, clippingPlanes: cp, side: THREE.DoubleSide, clipShadows: true });
    const st = (side, op) => new THREE.MeshBasicMaterial({ side, clippingPlanes: cp, colorWrite: false, depthWrite: false, depthTest: false, stencilWrite: true, stencilFunc: THREE.AlwaysStencilFunc, stencilFail: op, stencilZFail: op, stencilZPass: op });
    const back = st(THREE.BackSide, THREE.IncrementWrapStencilOp), front = st(THREE.FrontSide, THREE.DecrementWrapStencilOp);
    this.sten = [];
    for (let i = 0; i < Math.round(180 / d.half); i++) for (const s of [1, -1]) {
      const m = new THREE.Matrix4().makeRotationZ(2 * h * i).multiply(new THREE.Matrix4().makeScale(1, s, 1));
      for (const [mat, ro] of [[skin, 1 + id * 10], [back, 2 + id * 10], [front, 2 + id * 10]]) {
        const x = new THREE.Mesh(g, mat); x.matrixAutoUpdate = false; x.matrix.copy(m); x.renderOrder = ro; x.frustumCulled = false;
        if (mat === skin) x.castShadow = x.receiveShadow = true; else this.sten.push(x); o.add(x);
      }
    }
    const cap = (this.cap = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), std(face, 0.8, 0, { side: THREE.DoubleSide, stencilWrite: true, stencilRef: 0, stencilFunc: THREE.NotEqualStencilFunc, stencilFail: THREE.ZeroStencilOp, stencilZFail: THREE.ZeroStencilOp, stencilZPass: THREE.ZeroStencilOp })));
    cap.renderOrder = 3 + id * 10; cap.visible = false;
    this.last = -1; this.pose(0);
  }
  /** Fractional pose index for objective offset dx (side) and remaining axial travel s. */
  index(dx, s) {
    const r = this.rec, key = this.name === 'side' && s >= P.side.slide - 1e-6 ? 0 : 1, v = key ? s : dx, lo = key && this.name === 'side' ? r.findIndex((q) => q[1] < P.side.slide - 1e-6) - 1 : 0, hi = key ? r.length - 1 : r.findIndex((q) => q[1] < P.side.slide - 1e-6) - 1;
    const up = key ? -1 : 1; if ((v - r[lo][key]) * up <= 0) return lo;
    for (let i = lo; i < hi; i++) if ((v - r[i + 1][key]) * up <= 0) { const w = r[i + 1][key] - r[i][key]; return i + (w ? (v - r[i][key]) / w : 0); }
    return hi;
  }
  at(i, c) { const k = Math.min(this.rec.length - 1, Math.floor(i)), f = i - k, a = this.rec[k], b = this.rec[Math.min(k + 1, this.rec.length - 1)]; return a[c] + (b[c] - a[c]) * f; }
  pose(i) {
    if (i === this.last) return; this.last = i;
    const d = this.d, n = d.n, p = this.geo.attributes.position.array, k = Math.min(d.cu.length - 1, Math.floor(i)), k2 = Math.min(k + 1, d.cu.length - 1), f = i - k, mix = (c) => c[k].map((v, j) => v + (c[k2][j] - v) * f);
    const cu = mix(d.cu), ce = mix(d.ce), RAMP = this.ramp, col = this.geo.attributes.color.array; p.set(this.rest);
    cu.forEach((c, m) => { const q = c / 32767, o = m * n * 3; if (Math.abs(c) > 1e-5) for (let j = 0; j < n * 3; j++) p[j] += q * this.mu[o + j]; });
    for (let v = 0; v < n; v++) { let e = 0; for (let m = 0; m < d.ke; m++) e += ce[m] * this.me[m * n + v]; const t = Math.max(0, Math.min(256, Math.round((e / 32767 / this.max) * 256))) * 3; col[v * 3] = RAMP[t]; col[v * 3 + 1] = RAMP[t + 1]; col[v * 3 + 2] = RAMP[t + 2]; }
    this.geo.computeVertexNormals(); const N = this.geo.attributes.normal.array;
    for (let v = 0; v < n; v++) if (this.seam[v]) { const [a, b] = this.planes[this.seam[v] - 1], j = v * 3, q = N[j] * a + N[j + 1] * b; N[j] -= q * a; N[j + 1] -= q * b; const L = Math.hypot(N[j], N[j + 1], N[j + 2]) || 1; N[j] /= L; N[j + 1] /= L; N[j + 2] /= L; }
    for (const a of ['position', 'color', 'normal']) this.geo.attributes[a].needsUpdate = true;
  }
  /** Cut everything on the +n side of the world plane through point c. amount 0..1 slides the plane in from outside. */
  cut(n, c, amount, reach = 24) {
    const on = amount > 0; this.cap.visible = on && this.group.visible; this.sten.forEach((m) => { m.visible = on; });
    if (!on) { this.clip.constant = 1e4; return; }
    const q = c.clone().addScaledVector(n, (1 - amount) * reach); this.clip.setFromNormalAndCoplanarPoint(n.clone().negate(), q);
    this.cap.position.copy(q); this.cap.lookAt(q.clone().add(n));
  }
}
