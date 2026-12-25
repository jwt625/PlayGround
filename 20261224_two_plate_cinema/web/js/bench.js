// The optical bench. Units: millimetres. The beam runs along +x at one height, y is up, and +z is to the
// right when looking downstream, so plate coordinates (x right, y up) map to scene (z, y).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const AXIS = 100; // beam height above the table top
const APERTURE = 4.096; // clear diameter of a full size plate
const EXIT = 160; // last lens of the projector
export const THROW = 1000; // last lens to screen
const SCREEN_X = EXIT + THROW;
export const MARGIN = 0.04; // white border of the screen around the picture, on each side
const CLOTH_X = SCREEN_X + 100; // curtain behind the screen
export const CLOTH = { w: 2600, top: 1190, rho: 0.015, scale: (CLOTH_X - EXIT) / THROW }; // reflectance of matte black cloth
export const BEAM_HEIGHT = AXIS;
const RING_X = [-13.5, -5.4, 5.4]; // fixed plate holder, first and second gear
const HOLE = 25;
const TAU = Math.PI * 2;

const std = (color, metalness, roughness, extra = {}) => new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });

export class Bench {
  constructor(canvas, { onTurnStart, onTurn, onTurnEnd, invalidate, lite, film }) {
    this.cb = { onTurnStart, onTurn, onTurnEnd };
    this.invalidate = invalidate;
    this.canvas = canvas;
    this.lite = lite;
    const r = (this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: !!film, powerPreference: 'high-performance' }));
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    r.shadowMap.autoUpdate = false;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.0;
    r.autoClear = false;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x050607);
    this.camera = new THREE.PerspectiveCamera(24, 1, 5, 9000);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: false, minDistance: 90, maxDistance: 4000, maxPolarAngle: 1.52, zoomToCursor: true });
    this.controls.addEventListener('change', () => { this.moved = true; this.invalidate(); });
    this.mat = {
      black: std(0x1b1d20, 0.55, 0.5),
      alu: std(0xa9afb5, 0.95, 0.38),
      steel: std(0xc4c8cc, 1, 0.24),
      brass: std(0xb8903f, 1, 0.34),
      brass2: std(0x9a7a45, 1, 0.42),
      glass: new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 0, roughness: 0.05, transparent: true, opacity: 0.25 }),
      chrome: std(0x55595e, 1, 0.18),
      dark: std(0x060708, 0.2, 0.9),
    };
    this.environment();
    this.static();
    this.wall();
    this.insetScene();
    this.pick();
    this.view(false);
  }

  // Dim room with a few soft boxes, only used for reflections in the metal parts.
  environment() {
    const s = new THREE.Scene();
    const box = (x, y, z, w, h, d, i, c = 0xffffff) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(i) }));
      m.position.set(x, y, z);
      s.add(m);
    };
    s.add(new THREE.Mesh(new THREE.BoxGeometry(20, 12, 20), new THREE.MeshBasicMaterial({ color: 0x0b0d10, side: THREE.BackSide })));
    box(-3, 5.4, 2, 5, 0.1, 1.6, 7, 0xeef3ff);
    box(5, 5.4, -4, 3, 0.1, 1, 6, 0xfff8f0);
    box(-8, 1.5, 6, 0.1, 3, 2, 5, 0xeef3ff);
    box(-9.5, 2, -3, 0.1, 5, 7, 0.7);
    box(2, 2, 9.5, 4, 1.2, 0.1, 2, 0xdfe8ff);
    const p = new THREE.PMREMGenerator(this.renderer);
    this.env = p.fromScene(s, 0.03).texture;
    this.scene.environment = this.env;
    this.scene.environmentIntensity = 1.6;
    p.dispose();
    const key = new THREE.SpotLight(0xf2f5ff, 7, 0, 0.62, 0.8, 0);
    key.position.set(-420, 780, 420);
    key.target.position.set(60, 60, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 300;
    key.shadow.camera.far = 2200;
    key.shadow.bias = -0.0006;
    key.shadow.normalBias = 0.6;
    const fill = new THREE.DirectionalLight(0xf2f5ff, 0.55);
    fill.position.set(300, 420, -500);
    this.scene.add(key, key.target, fill, new THREE.AmbientLight(0xffffff, 0.35));
  }

  add(geo, mat, x = 0, y = 0, z = 0, parent = this.scene) {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, y, z);
    m.castShadow = m.receiveShadow = true;
    parent.add(m);
    return m;
  }

  // Cylinder along x (beam), y or z. r1 is the radius at the positive end.
  cyl(axis, r0, r1, len, mat, x, y, z, parent, seg = 72) {
    const g = new THREE.CylinderGeometry(r1, r0, len, seg);
    if (axis === 'x') g.rotateZ(-Math.PI / 2);
    if (axis === 'z') g.rotateX(Math.PI / 2);
    return this.add(g, mat, x, y, z, parent);
  }

  // Tube around the beam, centred at x.
  tube(ro, ri, len, mat, x, parent = this.scene, seg = 64) {
    const s = new THREE.Shape().absarc(0, 0, ro, 0, TAU, false);
    s.holes.push(new THREE.Path().absarc(0, 0, ri, 0, TAU, true));
    return this.extrudeX(s, len, mat, x, parent, seg * 1.5);
  }

  // Extrude a (z, y) outline along the beam, centred at x, relative to the beam axis.
  extrudeX(shape, len, mat, x, parent = this.scene, seg = 24, bevel = 0) {
    const g = new THREE.ExtrudeGeometry(shape, {
      depth: len - 2 * bevel, curveSegments: seg, bevelEnabled: bevel > 0, bevelSize: bevel, bevelThickness: bevel, bevelOffset: -bevel, bevelSegments: 1,
    });
    g.translate(0, 0, -(len - 2 * bevel) / 2);
    g.rotateY(-Math.PI / 2); // shape x -> +z, extrusion -> -x
    return this.add(g, mat, x, parent === this.scene ? AXIS : 0, 0, parent);
  }

  capScrew(x, y, z, r = 5, h = 6, parent = this.scene) { // standing on a horizontal face at height y
    this.cyl('y', r, r, h, this.mat.steel, x, y + h / 2, z, parent, 24);
    this.cyl('y', r * 0.5, r * 0.5, 0.6, this.mat.dark, x, y + h, z, parent, 6);
  }

  faceScrew(x, y, z, dir, r = 2.4, h = 2.4, parent = this.scene) { // on a vertical face, head pointing to dir (+1 or -1) along x
    this.cyl('x', r, r, h, this.mat.steel, x + (dir * h) / 2, y, z, parent, 20);
    this.cyl('x', r * 0.5, r * 0.5, 0.4, this.mat.dark, x + dir * h, y, z, parent, 6);
  }

  // Post, holder and slotted base; screws go into table holes at z +-25 around the grid point (x, z).
  post(x, top, z0 = 0, parent = this.scene) {
    this.add(new THREE.BoxGeometry(25, 10, 70), this.mat.black, x, 5, z0, parent);
    for (const z of [z0 - HOLE, z0 + HOLE]) {
      this.add(new THREE.BoxGeometry(7, 0.4, 14), this.mat.dark, x, 10, z, parent);
      this.capScrew(x, 10.2, z, 5, 6, parent);
    }
    this.cyl('y', 12.5, 12.5, 40, this.mat.black, x, 30, z0, parent);
    this.cyl('y', 6.35, 6.35, top - 12, this.mat.steel, x, (top + 12) / 2, z0, parent);
    this.cyl('z', 2, 2, 8, this.mat.steel, x, 42, z0 + 15, parent);
    this.cyl('z', 5.5, 5.5, 7, this.mat.black, x, 42, z0 + 21.5, parent, 18);
  }

  static() {
    const { mat } = this;
    // table: 25 mm grid of threaded holes
    const x0 = -512.5, x1 = SCREEN_X + 52.5, zw = 500;
    this.add(new THREE.BoxGeometry(x1 - x0, 60, zw), std(0x23262a, 0.75, 0.46), (x0 + x1) / 2, -30, 0);
    const nx = Math.floor((x1 - x0) / HOLE), nz = zw / HOLE - 1;
    const holes = new THREE.InstancedMesh(new THREE.CircleGeometry(3.2, 16).rotateX(-Math.PI / 2), mat.dark, nx * nz);
    const rims = new THREE.InstancedMesh(new THREE.RingGeometry(3.2, 4.1, 16).rotateX(-Math.PI / 2), std(0x7d838a, 0.9, 0.4), nx * nz);
    const m = new THREE.Matrix4();
    for (let i = 0, q = 0; i < nx; i++) for (let j = 0; j < nz; j++, q++) {
      m.setPosition(x0 + 12.5 + i * HOLE, 0.12, -zw / 2 + HOLE + j * HOLE);
      holes.setMatrixAt(q, m);
      rims.setMatrixAt(q, m);
    }
    holes.receiveShadow = rims.receiveShadow = true;
    this.scene.add(holes, rims);
    // legs and floor
    for (const x of [x0 + 90, x1 - 90]) for (const z of [-190, 190]) this.add(new THREE.BoxGeometry(80, 640, 80), mat.black, x, -380, z);
    this.add(new THREE.PlaneGeometry(9000, 9000).rotateX(-Math.PI / 2), std(0x15171a, 0, 0.95), 0, -700, 0);

    // 20x Galilean expander, and the same part reversed as the projector
    const barrel = (dir, xs, clamp) => {
      const p = (d) => xs + dir * d; // distance from the small end
      const c = (r0, r1, a, b, mt) => (dir > 0 ? this.cyl('x', r0, r1, b - a, mt, p((a + b) / 2), AXIS, 0) : this.cyl('x', r1, r0, b - a, mt, p((a + b) / 2), AXIS, 0));
      c(11, 11, 0, 22, mat.black);
      c(12.2, 12.2, 22, 34, mat.alu); // focus ring
      c(13, 13, 34, 66, mat.black);
      c(13, 20, 66, 80, mat.black);
      this.tube(20, 16, 25, mat.black, p(92.5));
      const lens = this.add(new THREE.SphereGeometry(40, 40, 12, 0, TAU, 0, 0.412).rotateZ((-dir * Math.PI) / 2), new THREE.MeshPhysicalMaterial({ color: 0x20283a, metalness: 0.2, roughness: 0.04, clearcoat: 1 }), p(101 - 40), AXIS, 0);
      lens.castShadow = false;
      this.cyl('x', 3.2, 3.2, 0.4, mat.dark, p(-0.1), AXIS, 0);
      // split clamp ring on a post
      const s = new THREE.Shape();
      s.absarc(0, 0, 21, -0.95, Math.PI + 0.95, false);
      s.lineTo(-12.2, -25);
      s.lineTo(12.2, -25);
      s.closePath();
      s.holes.push(new THREE.Path().absarc(0, 0, 13, 0, TAU, true));
      this.extrudeX(s, 14, mat.alu, clamp, undefined, 40, 0.5);
      this.cyl('y', 2.6, 2.6, 4, mat.steel, clamp, AXIS + 22.6, 0, undefined, 20);
      this.post(clamp, AXIS - 25);
    };
    barrel(1, -175, -125);
    barrel(-1, EXIT, 100 + 10);
    this.movementGroup = new THREE.Group();
    this.scene.add(this.movementGroup);
    this.beams();
  }

  // Laser head pointing along +x with its window at the origin of the returned group, on two posts at -121 and -21.
  // edge: local x of the table edge that its cable drops over.
  laserHead(parent, color, edge) {
    const g = new THREE.Group(), { mat } = this;
    parent.add(g);
    this.add(new THREE.BoxGeometry(130, 40, 44), mat.black, -71, AXIS, 0, g);
    for (let i = 0; i < 11; i++) this.add(new THREE.BoxGeometry(3, 9, 44), mat.black, -131 + i * 11, AXIS + 24, 0, g);
    this.add(new THREE.BoxGeometry(140, 6, 60), mat.alu, -71, AXIS - 23, 0, g);
    for (const x of [-121, -21]) {
      this.post(x, AXIS - 26, 0, g);
      for (const z of [-26, 26]) this.capScrew(x, AXIS - 20, z, 3, 3, g);
    }
    this.cyl('x', 9, 9, 6, mat.alu, -3, AXIS, 0, g);
    this.cyl('x', 3, 3, 0.4, mat.dark, 0.1, AXIS, 0, g);
    const led = this.add(new THREE.BoxGeometry(5, 2.4, 0.6), new THREE.MeshBasicMaterial({ color: new THREE.Color(...color.map((c) => 0.25 + 0.75 * c)) }), -18, AXIS + 8, 22.3, g);
    const lie = edge < -200 ? [[-162, 14], [-180, 3.2], [edge + 12, 3.2]] : [[-160, 60]];
    const cable = new THREE.CatmullRomCurve3([[-134, AXIS], [-148, AXIS - 5], ...lie, [edge - 5, 2], [edge - 9, -60], [edge - 9, -690]].map(([x, y]) => new THREE.Vector3(x, y, 0)));
    this.add(new THREE.TubeGeometry(cable, 80, 3, 10), mat.dark, 0, 0, 0, g);
    this.cyl('x', 5, 5, 6, mat.alu, -138, AXIS, 0, g);
    return { g, led };
  }

  // One laser, or three (red, green, blue) joined by two dichroic mirrors ahead of the expander.
  setLasers(colors) {
    const key = colors.length === 3 ? 'three' : 'one';
    if (this.laserKey === key) return;
    this.laserKey = key;
    this.lasers ??= new THREE.Group();
    this.scene.add(this.lasers);
    this.lasers.traverse((o) => o.geometry?.dispose());
    this.lasers.clear();
    const L = this.lasers, edge = -512.5, three = key === 'three';
    const main = this.laserHead(L, colors[0], three ? edge + 329 : edge + 204);
    main.g.position.x = three ? -329 : -204;
    this.led = three ? null : main.led;
    this.thin.visible = !three;
    if (three) {
      const ray = (a, b, z0, z1, c) => { // pencil beam along x at z = 0, or along z at x = a
        const alongX = a !== b, len = alongX ? b - a : z1 - z0, m = this.beamMats[0].clone();
        m.uniforms.color.value.setRGB(...c);
        const g = new THREE.CylinderGeometry(0.45, 0.45, len, 20, 1, true);
        alongX ? g.rotateZ(-Math.PI / 2) : g.rotateX(Math.PI / 2);
        const o = new THREE.Mesh(g, m);
        o.position.set((a + b) / 2, AXIS, (z0 + z1) / 2);
        L.add(o);
      };
      const sum = (...cs) => { const v = [0, 1, 2].map((i) => cs.reduce((t, c) => t + c[i], 0)), m = Math.max(1, ...v); return v.map((x) => x / m); };
      ray(-329, -300, 0, 0, colors[0]);
      ray(-300, -225, 0, 0, sum(colors[0], colors[1]));
      ray(-225, -175, 0, 0, [1, 1, 1]);
      [[-300, colors[1]], [-225, colors[2]]].forEach(([x, c]) => {
        const side = this.laserHead(L, c, -171);
        side.g.rotation.y = -Math.PI / 2;
        side.g.position.set(x, 0, -79);
        ray(x, x, -79, 0, c);
        // one inch dichroic mirror at 45 degrees in a ring mount, coated face towards the side laser
        this.post(x, AXIS - 17, 0, L);
        const m = new THREE.Group();
        m.position.set(x, AXIS, 0);
        m.rotation.y = Math.PI / 4;
        L.add(m);
        const ring = this.tube(17, 12.9, 8, this.mat.black, 0, m);
        ring.position.y = 0;
        this.cyl('x', 12.9, 12.9, 3, new THREE.MeshPhysicalMaterial({ color: new THREE.Color(...c), metalness: 0.3, roughness: 0.05, transparent: true, opacity: 0.35 }), 0, 0, 0, m).castShadow = false;
      });
    }
    this.renderer.shadowMap.needsUpdate = true;
  }

  gearShape(teeth, module, bore) {
    const s = new THREE.Shape(), rp = (teeth * module) / 2, ro = rp + module, rr = rp - 1.2 * module;
    for (let i = 0; i < teeth; i++) {
      const a = (i / teeth) * TAU, w = TAU / teeth;
      const pt = (r, f) => [r * Math.cos(a + f * w), r * Math.sin(a + f * w)];
      for (const [r, f] of [[rr, -0.36], [rp, -0.24], [ro, -0.12], [ro, 0.12], [rp, 0.24], [rr, 0.36]]) {
        const [x, y] = pt(r, f);
        i === 0 && f === -0.36 ? s.moveTo(x, y) : s.lineTo(x, y);
      }
    }
    s.closePath();
    s.holes.push(new THREE.Path().absarc(0, 0, bore, 0, TAU, true));
    return s;
  }

  // Two end plates on a common base. The fixed plate sits on a nose tube in the first end plate; each moving
  // plate sits in a ring gear that runs in a bearing of the nearest end plate and is driven by its own stepper.
  movement(n) {
    const g = this.movementGroup, { mat } = this;
    g.traverse((o) => o.geometry?.dispose());
    g.clear();
    g.position.set(0, AXIS, 0);
    this.gears = [];
    this.plateFaces = [];
    const base = -AXIS;
    this.add(new THREE.BoxGeometry(75, 10, 125), mat.black, 0, base + 5, 0, g);
    for (const x of [-HOLE, HOLE]) for (const z of [-50, 50]) this.capScrew(x, base + 10, z, 5, 6, g);
    const outline = () => {
      const s = new THREE.Shape();
      s.moveTo(-44, base + 10);
      s.lineTo(-52, -18); s.lineTo(-52, 16); s.lineTo(-20, 16);
      s.absarc(0, 0, 22.5, Math.PI - 0.72, 0.72, true);
      s.lineTo(20, 16); s.lineTo(52, 16); s.lineTo(52, -18); s.lineTo(44, base + 10);
      s.lineTo(26, base + 10); s.lineTo(22, base + 32); s.lineTo(-22, base + 32); s.lineTo(-26, base + 10);
      s.closePath();
      s.holes.push(new THREE.Path().absarc(0, 0, 15, 0, TAU, true));
      return s;
    };
    for (const x of [-18, 18]) {
      this.extrudeX(outline(), 5, mat.alu, x, g, 40, 0.4);
      for (const z of [-35, 35]) this.add(new THREE.BoxGeometry(12, 10, 14), mat.alu, x + Math.sign(x) * 8.4, base + 15, z, g), this.capScrew(x + Math.sign(x) * 9, base + 20, z, 2.6, 3, g);
    }
    // spacers between the end plates
    for (const z of [-44, 44]) for (const y of [-34]) {
      this.cyl('x', 3, 3, 31, mat.steel, 0, y, z, g, 20);
      for (const d of [-1, 1]) this.faceScrew(d * 20.5, y, z, d, 3, 2.6, g);
    }
    const nose = (x, len, flange, parent) => { // thin tube that carries the glass at its tip
      this.tube(10, 9, len, mat.black, x, parent);
      if (flange) this.tube(19, 9, 2.5, mat.black, flange, parent);
    };
    // fixed plate: nose through the bearing of the first gear, flange screwed to the end plate
    nose(-10.9, 21, -21.75, g);
    for (let i = 0; i < 4; i++) {
      const a = Math.PI / 4 + (i * Math.PI) / 2;
      this.faceScrew(-23, 17 * Math.sin(a), 17 * Math.cos(a), -1, 1.4, 1.2, g);
    }
    this.plateFaces.push(this.glassPlate(g, -0.6));
    const count = n - 1;
    for (let q = 0; q < 2; q++) {
      const side = q === 0 ? -1 : 1; // which end plate carries it
      const xg = side * 7.5;
      this.tube(15, 12.6, 4.6, mat.steel, side * 18, g); // bearing
      if (q >= count) continue;
      const rot = new THREE.Group();
      g.add(rot);
      const gear = this.extrudeX(this.gearShape(60, 1, 18), 7, q ? mat.brass2 : mat.brass, xg, rot, 40);
      this.tube(18.2, 11, 3, mat.black, xg, rot); // web
      this.tube(12.6, 11, 12, mat.black, side * 14, rot); // hub in the bearing
      if (side < 0) this.tube(11.6, 10.4, 6.6, mat.black, -2.9, rot); // cup around the nose tube
      else this.tube(11, 9, 6.4, mat.black, 4.1, rot);
      // index marks on the gear face: long at zero, short every 30 degrees
      for (let i = 0; i < 12; i++) {
        const a = (i / 12) * TAU, l = i ? 3 : 8;
        const mk = this.add(new THREE.BoxGeometry(0.3, l, i ? 0.8 : 1.6), std(0xe8eaec, 0, 0.6), 0, 0, 0, rot);
        mk.position.x = xg - 3.55;
        mk.position.y = Math.cos(a) * (28 - l / 2);
        mk.position.z = Math.sin(a) * (28 - l / 2);
        mk.rotation.x = a;
        mk.castShadow = false;
        const mk2 = mk.clone();
        mk2.position.x = xg + 3.55;
        rot.add(mk2);
      }
      this.plateFaces.push(this.glassPlate(rot, side < 0 ? 0 : 0.6, side < 0 ? 11.4 : 10));
      gear.userData.plate = q + 1;
      // stepper on the outside of the end plate, 28 mm square, pinion of 12 teeth
      const zm = -side * 36, xm = side * (20.5 + 16);
      this.add(new THREE.BoxGeometry(28, 28, 28), mat.black, xm, 0, zm, g);
      this.add(new THREE.BoxGeometry(4, 28.2, 28.2), mat.alu, side * 22.5, 0, zm, g);
      this.add(new THREE.BoxGeometry(4, 28.2, 28.2), mat.alu, side * 50.5, 0, zm, g);
      for (const a of [-11, 11]) for (const b of [-11, 11]) this.faceScrew(side * 52.5, a, zm + b, side, 1.6, 1.2, g);
      this.cyl('x', 2.5, 2.5, 26, mat.steel, side * 11, 0, zm, g, 20).castShadow = false;
      const pinion = new THREE.Group();
      pinion.position.set(0, 0, zm);
      g.add(pinion);
      const ps = this.gearShape(12, 1, 2.5);
      const pm = this.extrudeX(ps, 7.6, mat.steel, xg, pinion, 16);
      pm.castShadow = false;
      const cab = new THREE.CatmullRomCurve3([[side * 52.5, -6, zm], [side * 60, -8, zm], [side * 64, -40, zm * 1.25], [side * 62, base + 8, zm * 1.6], [side * 54, base + 3, zm * 2.4], [side * 40, base + 2.2, -side * 255], [side * 40, base - 40, -side * 262], [side * 40, base - 690, -side * 262]].map((p) => new THREE.Vector3(...p)));
      this.add(new THREE.TubeGeometry(cab, 90, 1.8, 8), mat.dark, 0, 0, 0, g);
      this.gears.push({ rot, gear, pinion, side });
    }
    this.renderer.shadowMap.needsUpdate = true;
  }

  // 20 mm glass disc, chromed except for the clear aperture that carries the relief.
  glassPlate(parent, x, r = 10) {
    const s = new THREE.Shape().absarc(0, 0, r, 0, TAU, false);
    s.holes.push(new THREE.Path().absarc(0, 0, this.aperture / 2, 0, TAU, true));
    const c = this.extrudeX(s, 0.45, this.mat.chrome, x, parent, 48);
    c.castShadow = false;
    const d = new THREE.Mesh(new THREE.CircleGeometry(this.aperture / 2, 48).rotateY(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x9aa4ad, side: THREE.DoubleSide }));
    d.position.x = x - 0.23;
    parent.add(d);
    return d;
  }

  beams() {
    // side scatter of a round beam: brightest through the middle, additive
    const beamMat = (gain) => new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.FrontSide,
      uniforms: { color: { value: new THREE.Color(0x30ff60) }, gain: { value: gain } },
      vertexShader: 'varying vec3 n, e; void main(){ vec4 p = modelViewMatrix*vec4(position,1.); n = normalMatrix*normal; e = -p.xyz; gl_Position = projectionMatrix*p; }',
      fragmentShader: 'varying vec3 n, e; uniform vec3 color; uniform float gain; void main(){ float c = abs(dot(normalize(n), normalize(e))); gl_FragColor = vec4(color*gain*c*c, 1.); }',
    });
    this.beamMats = [];
    const b = (r, a, z, gain) => {
      const m = beamMat(gain);
      this.beamMats.push(m);
      const g = new THREE.CylinderGeometry(r, r, z - a, 32, 1, true).rotateZ(-Math.PI / 2);
      const o = new THREE.Mesh(g, m);
      o.position.set((a + z) / 2, AXIS, 0);
      this.scene.add(o);
      return o;
    };
    this.thin = b(0.45, -203.8, -175, 1.6);
    b(8, -74, -1, 0.2);
    this.after = b(APERTURE / 2, 1, 59, 0.55);
    // Light between projector and screen. Past the first centimetres it already has the shape of the picture,
    // so the haze at any depth is the wall picture scaled towards the last lens.
    this.haze = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, depthTest: true, blending: THREE.AdditiveBlending, side: THREE.BackSide,
      uniforms: {
        map: { value: null }, apex: { value: new THREE.Vector3(EXIT, AXIS, 0) }, rect: { value: new THREE.Vector4() },
        clip: { value: new THREE.Vector4() }, len: { value: THROW - 4 }, gain: { value: 1 },
      },
      vertexShader: 'varying vec3 w; void main(){ w = position; gl_Position = projectionMatrix*viewMatrix*vec4(position,1.); }',
      fragmentShader: `
        varying vec3 w; uniform sampler2D map; uniform vec3 apex; uniform vec4 rect, clip; uniform float len, gain;
        void main(){
          vec3 d = normalize(w - cameraPosition); float t1 = distance(w, cameraPosition);
          // march back from the exit face to the entry face of the light pyramid
          vec3 a = cameraPosition - apex; float t0 = 0.;
          vec4 s = clip; // z0 y0 z1 y1 slopes
          vec4 num = vec4(a.z - s.x*a.x, a.y - s.y*a.x, s.z*a.x - a.z, s.w*a.x - a.y);
          vec4 den = vec4(d.z - s.x*d.x, d.y - s.y*d.x, s.z*d.x - d.z, s.w*d.x - d.y);
          for (int i=0;i<4;i++) if (den[i] > 1e-6) t0 = max(t0, -num[i]/den[i]);
          if (d.x > 1e-6) t0 = max(t0, -a.x/d.x); else if (d.x < -1e-6) t0 = max(t0, (len-a.x)/d.x);
          float jit = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898,78.233)))*43758.5453);
          vec3 c = vec3(0.); float dt = max(0., t1-t0)/STEPS.;
          for (int i=0;i<STEPS;i++){
            vec3 p = a + d*(t0 + (float(i)+jit)*dt);
            float x = max(p.x, 1.);
            vec2 uv = (p.zy/x - rect.xy)*rect.zw;
            c += textureLod(map, uv, 2.).rgb * min(1., 260.*260./(x*x)) * (1. - .85*smoothstep(.45, 1., x/len));
          }
          gl_FragColor = vec4(c*dt*gain*0.0045, 1.);
        }`.replaceAll('STEPS', this.lite ? '20' : '48'),
    }));
    this.haze.frustumCulled = false;
    this.haze.renderOrder = 5;
    this.scene.add(this.haze);
  }

  wall() {
    // dark room wall, and a curtain on a floor-standing pipe frame
    this.add(new THREE.PlaneGeometry(9000, 5000).rotateY(-Math.PI / 2), std(0x1b1d20, 0, 0.95), CLOTH_X + 400, 1800, 0).castShadow = false;
    const px = CLOTH_X + 22, half = CLOTH.w / 2 + 20;
    this.cyl('z', 16, 16, half * 2 + 60, this.mat.alu, px, CLOTH.top + 4, 0);
    for (const z of [-half, half]) {
      this.cyl('y', 16, 16, CLOTH.top + 700, this.mat.alu, px, (CLOTH.top - 700) / 2, z);
      this.add(new THREE.BoxGeometry(420, 10, 320), this.mat.black, px, -695, z);
    }
    // The cloth is lit through the same lens, so its light pattern is the angular pattern scaled to its distance;
    // the screen and its posts stand in the way. Reflectance uRho.
    this.cloth = new THREE.Mesh(new THREE.PlaneGeometry(CLOTH.w, CLOTH.top + 690).rotateY(-Math.PI / 2), new THREE.ShaderMaterial({
      uniforms: { map: { value: null }, rect: { value: new THREE.Vector4() }, box: { value: new THREE.Vector4() }, posts: { value: 0 }, rho: { value: CLOTH.rho }, white: { value: 0 } },
      vertexShader: 'varying vec3 w; void main(){ w = (modelMatrix*vec4(position,1.)).xyz; gl_Position = projectionMatrix*viewMatrix*vec4(w,1.); }',
      fragmentShader: `varying vec3 w; uniform sampler2D map; uniform vec4 rect, box; uniform float posts, rho, white;
        void main(){
          vec2 q = vec2(w.z, w.y - ${AXIS}.) / ${CLOTH.scale.toFixed(4)};  // where this ray crossed the screen plane, mm from the axis
          vec2 uv = (q - rect.xy) * rect.zw;
          float lit = step(0., uv.x)*step(uv.x, 1.)*step(0., uv.y)*step(uv.y, 1.);
          vec2 a = step(box.xy, q)*step(q, box.zw);
          lit *= 1. - a.x*a.y;
          lit *= 1. - step(abs(abs(q.x) - posts), 6.35)*step(q.y, box.y);
          float fold = .62 + .25*sin(w.z*.085 + 1.3*sin(w.z*.019)) + .13*sin(w.z*.031 + .6);
          fold = mix(fold, 1., white);
          vec3 base = mix(vec3(.0042, .0044, .0048), vec3(.010, .011, .012), white) * (1. - .45*clamp(length(w.zy - vec2(0., 300.))/1500., 0., 1.));
          gl_FragColor = vec4(texture2D(map, uv).rgb*lit*rho*mix(.7 + .3*fold, 1., white) + base*fold, 1.);
          #include <colorspace_fragment>
        }`,
    }));
    this.cloth.position.set(CLOTH_X, (CLOTH.top - 690) / 2, 0);
    this.scene.add(this.cloth);
    this.stand = new THREE.Group();
    this.scene.add(this.stand);
    this.face = new THREE.ShaderMaterial({
      uniforms: { map: { value: null } },
      vertexShader: 'varying vec2 q; void main(){ q = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }',
      fragmentShader: `varying vec2 q; uniform sampler2D map;
        void main(){ gl_FragColor = vec4(texture2D(map, q).rgb + vec3(.013, .0135, .014), 1.);
          #include <colorspace_fragment>
        }`,
    });
    // light returned by the screen onto the table
    this.glow = new THREE.PointLight(0x30ff60, 0, 0, 2);
    this.glow.position.set(SCREEN_X - 160, 260, 0);
    this.scene.add(this.glow);
  }

  setWhite(on) {
    this.white = on;
    this.cloth.material.uniforms.rho.value = on ? 1 : CLOTH.rho;
    this.cloth.material.uniforms.white.value = on ? 1 : 0;
  }

  // White board of the size of the picture plus its margin, clamped to two posts on the table.
  // box: picture rectangle in mm relative to the beam axis {z0, z1, y0, y1}
  setScreen(box) {
    const key = Object.values(box).join();
    if (key === this.boxKey) return;
    this.boxKey = key;
    this.box = box;
    const g = this.stand, mz = (box.z1 - box.z0) * MARGIN, my = (box.y1 - box.y0) * MARGIN;
    const z0 = box.z0 - mz, z1 = box.z1 + mz, y0 = box.y0 - my, y1 = box.y1 + my, w = z1 - z0, h = y1 - y0, yc = AXIS + (y0 + y1) / 2;
    this.board = { z0, z1, y0, y1 };
    g.traverse((o) => o.geometry?.dispose());
    g.clear();
    const f = new THREE.Mesh(new THREE.PlaneGeometry(w, h).rotateY(-Math.PI / 2), this.face);
    f.position.set(SCREEN_X, yc, 0);
    g.add(f);
    this.add(new THREE.BoxGeometry(5, h, w), this.mat.black, SCREEN_X + 2.8, yc, 0, g).castShadow = false;
    for (const s of [-1, 1]) { // thin black edge trim
      this.add(new THREE.BoxGeometry(8, 4, w + 8), this.mat.black, SCREEN_X + 2, yc + s * (h / 2 + 2), 0, g).castShadow = false;
      this.add(new THREE.BoxGeometry(8, h, 4), this.mat.black, SCREEN_X + 2, yc, s * (w / 2 + 2), g).castShadow = false;
    }
    const zp = Math.max(50, Math.round((w * 0.3) / HOLE) * HOLE), xp = SCREEN_X + 15;
    for (const z of [-zp, zp]) {
      this.post(xp, yc + h * 0.32, z, g);
      for (const y of [yc - h * 0.3, yc + h * 0.26]) this.add(new THREE.BoxGeometry(18, 16, 26), this.mat.alu, SCREEN_X + 14.5, y, z, g);
    }
    const u = this.cloth.material.uniforms;
    u.box.value.set(z0 - 4, y0 - 4, z1 + 4, y1 + 4);
    u.posts.value = zp / (1 + 15 / THROW);
    this.haze.material.uniforms.rect.value.set(z0 / THROW, y0 / THROW, THROW / w, THROW / h);
    this.setHaze(box);
    this.renderer.shadowMap.needsUpdate = true;
    if (!this.moved) this.view(false);
  }

  // Take over the picture just painted on source. Uploaded at once, because the engine paints both on one canvas.
  setPicture(source) { // the board
    const t = this.grab('faceTex', source);
    this.face.uniforms.map.value = this.haze.material.uniforms.map.value = t;
  }

  setStray(source, r) { // the light around it. r: region in mm relative to the axis, in the plane of the screen
    this.cloth.material.uniforms.map.value = this.grab('strayTex', source);
    this.cloth.material.uniforms.rect.value.set(r.z0, r.y0, 1 / (r.z1 - r.z0), 1 / (r.y1 - r.y0));
  }

  grab(name, source) {
    let t = this[name];
    if (!t || t.userData.w !== source.width || t.userData.h !== source.height) {
      t?.dispose();
      t = this[name] = new THREE.CanvasTexture(source);
      t.colorSpace = THREE.SRGBColorSpace;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.anisotropy = 8;
      t.userData = { w: source.width, h: source.height };
    }
    t.needsUpdate = true;
    this.renderer.initTexture(t);
    return t;
  }

  setGlow(mean) {
    const m = Math.max(...mean);
    this.glow.color.setRGB(...mean.map((c) => c / Math.max(1e-6, m)));
    this.glow.intensity = Math.min(1, m) * (this.white ? 200000 : 60000);
  }

  setHaze(b) {
    const L = THROW - 4, f = L / THROW, a = [EXIT, AXIS, 0];
    const c = [[b.z0, b.y0], [b.z1, b.y0], [b.z1, b.y1], [b.z0, b.y1]].map(([z, y]) => [EXIT + L, AXIS + y * f, z * f]);
    const tri = [];
    for (let i = 0; i < 4; i++) tri.push(...a, ...c[i], ...c[(i + 1) % 4]);
    tri.push(...c[0], ...c[2], ...c[1], ...c[0], ...c[3], ...c[2]);
    this.haze.geometry.dispose();
    this.haze.geometry = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(tri, 3));
    this.haze.material.uniforms.clip.value.set(b.z0 / THROW, b.y0 / THROW, b.z1 / THROW, b.y1 / THROW);
  }

  // ---- enlarged plates, drawn into a corner of the same canvas ----
  insetScene() {
    const s = (this.inset = new THREE.Scene());
    s.background = new THREE.Color(0x0b0d0f);
    s.environment = this.env;
    s.environmentIntensity = 0.8;
    const l = new THREE.DirectionalLight(0xffffff, 1.6);
    l.position.set(-4, 3, 3);
    s.add(l, new THREE.AmbientLight(0xffffff, 0.5));
    this.insetCam = new THREE.PerspectiveCamera(24, 1, 0.1, 60);
    this.insetPlates = [];
    this.insetGroup = new THREE.Group();
    s.add(this.insetGroup);
  }

  // images: canvases or bitmaps that hold the reliefs. Repaint them and call refreshPlates to update.
  refreshPlates() { this.texes.forEach((t) => (t.needsUpdate = true)); }

  setPlates(images, pixels) {
    this.aperture = pixels * 0.004;
    this.after.scale.set(1, this.aperture / APERTURE, this.aperture / APERTURE);
    this.movement(images.length);
    const g = this.insetGroup;
    g.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
    g.clear();
    this.texes?.forEach((t) => t.dispose());
    this.texes = images.map((im) => {
      const t = new THREE.CanvasTexture(im);
      t.flipY = false; // image row 0 is the lower edge of the plate
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 8;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.magFilter = THREE.NearestFilter;
      return t;
    });
    const n = images.length, gap = 1.55;
    this.insetPlates = images.map((_, i) => {
      const p = new THREE.Group();
      p.position.x = (i - (n - 1) / 2) * gap;
      const face = new THREE.Mesh(new THREE.CircleGeometry(1, 96).rotateY(-Math.PI / 2), new THREE.MeshStandardMaterial({ map: this.texes[i], metalness: 0.1, roughness: 0.35, transparent: true, opacity: 0.93, side: THREE.DoubleSide, emissive: 0xffffff, emissiveMap: this.texes[i], emissiveIntensity: 0.18 }));
      face.position.x = -0.026;
      face.userData.plate = i;
      const rimS = new THREE.Shape().absarc(0, 0, 1.12, 0, TAU, false);
      rimS.holes.push(new THREE.Path().absarc(0, 0, 1, 0, TAU, true));
      const rg = new THREE.ExtrudeGeometry(rimS, { depth: 0.05, bevelEnabled: false, curveSegments: 96 }).translate(0, 0, -0.025).rotateY(-Math.PI / 2);
      const rim = new THREE.Mesh(rg, i ? std(i === 1 ? 0xc79a45 : 0xa98550, 0.55, 0.45) : std(0x8a9097, 0.55, 0.45));
      rim.userData.plate = i;
      p.add(face, rim);
      for (let k = 0; k < 60; k++) {
        const big = k % 5 === 0, len = k === 0 ? 0.1 : big ? 0.06 : 0.03, a = (k / 60) * TAU;
        const t = new THREE.Mesh(new THREE.BoxGeometry(0.004, len, k === 0 ? 0.03 : 0.01), new THREE.MeshBasicMaterial({ color: k ? 0x14161a : 0xffffff }));
        t.position.set(-0.028, Math.cos(a) * (1.115 - len / 2), Math.sin(a) * (1.115 - len / 2));
        t.rotation.x = a;
        p.add(t);
      }
      g.add(p);
      return { group: p, face, rim };
    });
    this.plateFaces.forEach((d, i) => { d.material.map = this.texes[i]; d.material.needsUpdate = true; });
    // beam through the row
    const len = n * gap + 1.4;
    const bm = this.beamMats[2].clone();
    bm.uniforms.gain.value = 0.05;
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, len, 64, 1, true).rotateZ(-Math.PI / 2), bm);
    this.insetBeam = bm;
    g.add(beam);
    const col = this.beamMats[0].uniforms.color.value;
    bm.uniforms.color.value.copy(col);
    this.frameInset();
  }

  frameInset() {
    const n = this.insetPlates.length || 2, c = this.insetCam, a = c.aspect || 1.5;
    const dir = new THREE.Vector3(-0.80, 0.24, 0.55).normalize();
    // fit the row in both directions
    const half = Math.tan((c.fov * Math.PI) / 360), needH = 1.36 + (n - 1) * 0.1, needW = 0.95 + (n - 1) * 0.44 + 0.12;
    c.position.copy(dir).multiplyScalar(Math.max(needH / half, needW / (half * a)) + (n - 1) * 0.5);
    c.lookAt(0, 0, 0);
    c.updateProjectionMatrix();
  }

  setAngles(rad) {
    this.insetPlates.forEach((p, i) => (p.group.rotation.x = -(rad[i] || 0)));
    this.gears?.forEach((g, i) => {
      const a = -(rad[i + 1] || 0);
      g.rot.rotation.x = a;
      g.pinion.rotation.x = -a * 5 + TAU / 24; // 60 to 12 teeth, half a tooth out of phase
    });
  }

  setPresent(p) {
    this.insetPlates.forEach((q, i) => {
      const on = p[i] !== false;
      q.face.material.opacity = on ? 0.93 : 0.12;
      q.face.material.map = on ? this.texes[i] : null;
      q.face.material.emissiveMap = on ? this.texes[i] : null;
      q.face.material.needsUpdate = true;
    });
    this.plateFaces.forEach((d, i) => { d.material.map = p[i] !== false ? this.texes[i] : null; d.material.needsUpdate = true; });
  }

  setColor(rgb) {
    for (const m of [...this.beamMats, this.insetBeam]) m?.uniforms.color.value.setRGB(...rgb);
    this.led?.material.color.setRGB(...rgb.map((c) => 0.25 + 0.75 * c));
  }

  // ---- camera, size, picking ----
  // Put the camera so that the whole picture and the plate movement fit, whatever the shape of the window.
  view(user = true) {
    const cam = this.camera, a = cam.aspect, k = THREE.MathUtils.smoothstep(a, 0.6, 1.35);
    const lerp = THREE.MathUtils.lerp, ty = Math.tan((cam.fov * Math.PI) / 360), tx = ty * a;
    const f = new THREE.Vector3(1010, lerp(-330, -200, k), lerp(-120, -350, k)).normalize();
    const r = new THREE.Vector3().crossVectors(f, cam.up).normalize(), up = new THREE.Vector3().crossVectors(r, f);
    const b = this.board ?? { z0: -190, z1: 190, y0: 80, y1: 210 }, pts = [];
    for (const z of [b.z0 - 8, b.z1 + 8]) for (const y of [b.y0, b.y1 + 8]) pts.push([SCREEN_X, AXIS + y, z]);
    for (const x of [-30, 40]) for (const y of [40, 135]) for (const z of [-45, 55]) pts.push([x, y, z]);
    // limits of the free area in the frame: the enlarged plates cover a lower corner on phones
    const low = this.insetRect && this.insetRect.y > this.h * 0.4 ? -1 + (2 * (this.h - this.insetRect.y)) / this.h + 0.04 : -0.94;
    const lim = { x: [-0.95, 0.95], y: [low, 0.95] };
    const v = pts.map((p) => { const q = new THREE.Vector3(...p); return { x: q.dot(r), y: q.dot(up), z: q.dot(f) }; });
    const fit = (key, t, [lo, hi]) => ({ A: Math.max(...v.map((p) => p[key] - t * hi * p.z)), B: Math.min(...v.map((p) => p[key] - t * lo * p.z)), lo: t * lo, hi: t * hi });
    const X = fit('x', tx, lim.x), Y = fit('y', ty, lim.y);
    const cz = Math.min((X.B - X.A) / (X.hi - X.lo), (Y.B - Y.A) / (Y.hi - Y.lo));
    const mid = (q) => (q.A + q.hi * cz + q.B + q.lo * cz) / 2;
    cam.position.set(0, 0, 0).addScaledVector(r, mid(X)).addScaledVector(up, mid(Y)).addScaledVector(f, cz);
    const depth = new THREE.Vector3(250, AXIS, 0).dot(f) - cz;
    this.controls.target.copy(cam.position).addScaledVector(f, depth);
    this.controls.update();
    this.moved = false;
    if (user) this.invalidate();
  }

  resize(w, h, dpr) {
    this.w = w;
    this.h = h;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setInset(rect) { // css px relative to the canvas, or null
    this.insetRect = rect;
    if (rect) {
      this.insetCam.aspect = rect.w / rect.h;
      this.frameInset();
    }
    if (!this.moved) this.view(false);
  }

  hit(e) {
    const b = this.canvas.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top, r = this.insetRect;
    const inside = r && x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
    const cam = inside ? this.insetCam : this.camera;
    const v = inside ? new THREE.Vector2(((x - r.x) / r.w) * 2 - 1, 1 - ((y - r.y) / r.h) * 2) : new THREE.Vector2((x / b.width) * 2 - 1, 1 - (y / b.height) * 2);
    this.ray ??= new THREE.Raycaster();
    this.ray.setFromCamera(v, cam);
    return { inside, cam };
  }

  plateAngle(e, plane) { // polar angle of the pointer on the plane x = const, seen looking downstream
    this.hit(e);
    const o = this.ray.ray.origin, d = this.ray.ray.direction;
    if (Math.abs(d.x) < 0.2) return null;
    const t = (plane.x - o.x) / d.x;
    return Math.atan2(o.y + d.y * t - plane.y, o.z + d.z * t);
  }

  pick() {
    const el = this.canvas;
    let drag = null;
    const find = (e) => {
      const { inside } = this.hit(e);
      if (inside) {
        const h = this.ray.intersectObjects(this.insetPlates.flatMap((p) => [p.face, p.rim]))[0];
        const plate = h ? h.object.userData.plate : 0;
        return { inside, plate, plane: h && { x: this.insetPlates[plate].group.position.x, y: 0 } };
      }
      const h = this.ray.intersectObject(this.scene, true).find((q) => q.object !== this.haze && !this.beamMats.includes(q.object.material));
      const plate = h?.object.userData.plate ?? 0;
      return { inside, plate, plane: { x: plate ? RING_X[plate] : 0, y: AXIS } };
    };
    el.addEventListener('pointerdown', (e) => {
      if (e.button) return;
      const f = find(e);
      if (f.inside) this.controls.enabled = false;
      if (!f.plate) return;
      this.controls.enabled = false;
      drag = { ...f, a: this.plateAngle(e, f.plane), y: e.clientY };
      el.setPointerCapture(e.pointerId);
      this.cb.onTurnStart(f.plate);
    }, true);
    el.addEventListener('pointermove', (e) => {
      if (!drag) {
        if (e.pointerType === 'mouse' && !e.buttons) el.style.cursor = find(e).plate ? 'grab' : '';
        return;
      }
      el.style.cursor = 'grabbing';
      const a = this.plateAngle(e, drag.plane);
      let d = a === null || drag.a === null ? (drag.y - e.clientY) * 0.01 : a - drag.a;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      drag.a = a;
      drag.y = e.clientY;
      this.cb.onTurn(drag.plate, d * (e.shiftKey ? 0.05 : 1));
    });
    const up = () => {
      if (drag) this.cb.onTurnEnd(drag.plate);
      drag = null;
      this.controls.enabled = true;
      el.style.cursor = '';
    };
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    // the enlarged view does not zoom the bench behind it
    el.addEventListener('wheel', (e) => { if (this.hit(e).inside) { e.stopImmediatePropagation(); e.preventDefault(); } }, { capture: true, passive: false });
  }

  render() {
    const r = this.renderer;
    r.setViewport(0, 0, this.w, this.h);
    r.setScissorTest(false);
    r.clear();
    r.render(this.scene, this.camera);
    const q = this.insetRect;
    if (q) {
      const y = this.h - q.y - q.h;
      r.setViewport(q.x, y, q.w, q.h);
      r.setScissor(q.x, y, q.w, q.h);
      r.setScissorTest(true);
      r.clear();
      r.render(this.inset, this.insetCam);
      r.setScissorTest(false);
    }
  }
}
