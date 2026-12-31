// Things that are not CAD parts: the example chip with its tile grid, the lens axis line, the cables, and the small stitched-picture inset.
import * as THREE from 'three';
export const TILE = { w: 2.14, h: 1.43, nx: 3, ny: 5, overlap: 0.2, chip: 5 }; // 80D behind the 10x, mm
const PX = TILE.w * (1 - TILE.overlap), PY = TILE.h * (1 - TILE.overlap), N = TILE.nx * TILE.ny, cl = (x) => Math.min(1, Math.max(0, x));
export const TILES = Array.from({ length: N }, (_, i) => { const r = Math.floor(i / TILE.nx), c = r % 2 ? TILE.nx - 1 - (i % TILE.nx) : i % TILE.nx; return [(c - (TILE.nx - 1) / 2) * PX, ((TILE.ny - 1) / 2 - r) * PY]; });
/** progress 0..1 over the whole run -> tile index, where the lens looks on the chip, stack progress inside the tile */
export function scanAt(u) {
  const f = cl(u) * N, i = Math.min(N - 1, Math.floor(f)), v = cl(f - i), a = TILES[Math.max(0, i - 1)], b = TILES[i], m = cl(v / 0.3), e = m * m * (3 - 2 * m), end = u >= 1;
  return { i, x: a[0] + (b[0] - a[0]) * e, y: a[1] + (b[1] - a[1]) * e, stack: end ? 1 : cl((v - 0.32) / 0.62) };
}
let art = null;
function chipArt() { // invented layout, only to have something to stitch
  if (art) return art; const S = 1100, mk = () => { const c = document.createElement('canvas'); c.width = c.height = S; return c; }, a = mk(), g = a.getContext('2d'), mm = S / 5.6; let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  g.fillStyle = '#23262b'; g.fillRect(0, 0, S, S); g.translate(S / 2, S / 2); g.scale(mm, mm); g.fillStyle = '#5b4d78'; g.fillRect(-2.5, -2.5, 5, 5);
  g.fillStyle = '#d5b45c'; for (let i = 0; i < 22; i++) for (const y of [-2.38, 2.2]) g.fillRect(-2.32 + i * 0.212, y, 0.14, 0.18);
  g.strokeStyle = '#9fd0d8'; g.lineWidth = 0.022; for (let i = 0; i < 8; i++) { const y = -1.7 + i * 0.17; g.beginPath(); g.moveTo(-2.45, y); g.lineTo(-0.9 + i * 0.07, y); g.lineTo(-0.5 + i * 0.07, y + 0.8); g.lineTo(2.45, y + 0.8); g.stroke(); }
  for (let k = 0; k < 4; k++) { const x = -1.7 + k * 1.12; g.beginPath(); for (let t = 0; t < 60; t++) { const r = 0.06 + t * 0.0062, q = t * 0.6; g[t ? 'lineTo' : 'moveTo'](x + r * Math.cos(q), 1.15 + r * Math.sin(q)); } g.stroke(); }
  g.fillStyle = '#c7a255'; for (let i = 0; i < 26; i++) g.fillRect(-2 + rnd() * 3.8, -0.3 + rnd() * 0.7, 0.05 + rnd() * 0.22, 0.05 + rnd() * 0.1);
  g.fillStyle = '#3b5f8c'; for (let i = 0; i < 6; i++) g.fillRect(-2.1 + i * 0.72, 1.68, 0.5, 0.3);
  const blur = [14, 6].map((b) => { const c = mk(), h = c.getContext('2d'); h.filter = `blur(${b}px)`; h.drawImage(a, 0, 0); return c; }); return (art = { a, blur, S, mm });
}
export function drawInset(cv, u) {
  const A = chipArt(), dpr = Math.min(2, devicePixelRatio), w = cv.clientWidth, h = cv.clientHeight; if (!w) return null; if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const s = scanAt(u), g = cv.getContext('2d'), W = cv.width, H = cv.height, spanX = 5.9, k = W / spanX, X = (x) => W / 2 + x * k, Y = (y) => H / 2 - y * k; g.fillStyle = '#0c0e11'; g.fillRect(0, 0, W, H);
  const tile = (img, i, frac = 1, from = 0) => { const [x, y] = TILES[i], t = TILE.h; const y1 = y + t / 2 - t * from, hh = t * (frac - from); if (hh <= 0) return; g.drawImage(img, A.S / 2 + (x - TILE.w / 2) * A.mm, A.S / 2 - y1 * A.mm, TILE.w * A.mm, hh * A.mm, X(x - TILE.w / 2), Y(y1), TILE.w * k, hh * k); };
  for (let i = 0; i < s.i; i++) tile(A.a, i); if (s.stack > 0) { tile(A.blur[0], s.i); tile(A.blur[1], s.i, Math.min(1, s.stack + 0.25)); tile(A.a, s.i, s.stack); }
  g.strokeStyle = 'rgba(255,255,255,.28)'; g.lineWidth = dpr * 0.7; for (const [x, y] of TILES) g.strokeRect(X(x - TILE.w / 2), Y(y + TILE.h / 2), TILE.w * k, TILE.h * k);
  g.strokeStyle = '#fff'; g.lineWidth = dpr * 1.6; g.strokeRect(X(s.x - TILE.w / 2), Y(s.y + TILE.h / 2), TILE.w * k, TILE.h * k); return s;
}
/** example chip lying on the sample, with the tile outlines and the path; add to the link that carries the sample */
export function chip3d(at) {
  const g = new THREE.Group(), A = chipArt(), t = new THREE.CanvasTexture(A.a); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; const rep = 5 / 5.6; t.repeat.set(rep, rep); t.offset.set((1 - rep) / 2, (1 - rep) / 2);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(5, 5), new THREE.MeshStandardMaterial({ map: t, roughness: 0.35, metalness: 0.3 })); m.position.z = 0.02; g.add(m);
  const body = new THREE.Mesh(new THREE.BoxGeometry(5, 5, 0.5), new THREE.MeshStandardMaterial({ color: 0x4a4458, roughness: 0.4, metalness: 0.4 })); body.position.z = -0.25; g.add(body);
  const rects = TILES.map(([x, y]) => { const o = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => new THREE.Vector3(x + (a * TILE.w) / 2, y + (b * TILE.h) / 2, 0.06))), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 })); g.add(o); return o; });
  const path = new THREE.Line(new THREE.BufferGeometry().setFromPoints(TILES.map(([x, y]) => new THREE.Vector3(x, y, 0.08))), new THREE.LineBasicMaterial({ color: 0xffd257 })); g.add(path);
  g.position.set(...at); g.matrixAutoUpdate = false; const home = new THREE.Matrix4().makeRotationZ(Math.PI).setPosition(...at); // turned so that the inset reads the way the operator in front sees it
  return { group: g, pose(link, u) { g.matrix.copy(home); if (link) g.matrix.premultiply(link); g.matrixWorldNeedsUpdate = true; const s = scanAt(u); rects.forEach((o, i) => { o.visible = i <= s.i; }); path.geometry.setDrawRange(0, s.i + 1); } };
}
/** round cable through world points; rebuilt only when an end moves */
export function cable(color, radius) {
  const m = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ color, roughness: 0.6 })); m.castShadow = true; let key = '';
  return { mesh: m, set(pts, grow = 1) { m.visible = grow > 0.01; const k = pts.map((p) => p.toArray().map((x) => x.toFixed(2))).join() + radius; if (k !== key) { key = k; m.geometry.dispose(); m.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, false, 'centripetal'), 90, radius, 10); } m.geometry.setDrawRange(0, Math.floor(90 * Math.min(1, grow)) * 60); } };
}
