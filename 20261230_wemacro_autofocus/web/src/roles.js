// The only file that knows part ids and groups: which motion a part follows, which setup it belongs to, how it is named on screen.
import * as THREE from 'three';
import M from 'model-data';
import { cable, chip3d, drawInset, scanAt } from './extras.js';
const T = (x, y, z) => new THREE.Matrix4().makeTranslation(x, y, z);
const rig = (re) => (p) => p.src === 'rig' && (re.test(p.group) || re.test(p.id)), made = (re) => (p) => p.src === 'printed' && (re.test(p.group) || re.test(p.id));
export const or = (...f) => (p) => f.some((x) => x(p)), and = (...f) => (p) => f.every((x) => x(p)), not = (f) => (p) => !f(p);
const only = (c) => (p) => p.src === 'rig' && p.setup === c;
/** what is shown. v: manual or motorized stand; b: controllers of the motorized one, four boards or one. key: manual, motor (four boards) or one */
export const VER = { v: 'manual', b: 'four', get key() { return this.v === 'motor' && this.b === 'one' && M.one ? 'one' : this.v; }, set key(k) { this.v = k === 'manual' ? k : 'motor'; if (k !== 'manual') this.b = k === 'one' ? 'one' : 'four'; } };
const MS = M.motor, ONE = M.one, AWAY = { motor: new Set(MS?.replaces ?? []) }; // parts that a version leaves out, by id
AWAY.one = new Set([...AWAY.motor].filter((i) => !ONE?.back.includes(i)).concat(ONE?.replaces ?? []));
/** in this version at all */
export const present = (p) => VER.v === 'motor' ? !AWAY[VER.key].has(p.id) && (p.src !== 'one' || VER.key === 'one') : p.src !== 'motor' && p.src !== 'one';
const RIG = M.rig?.motion?.home ?? {}, MO = { ...M.motions?.motions, ...MS?.motions }, ms = (re) => (p) => p.src === 'motor' && re.test(p.id), ids = (re) => (p) => p.src === 'printed' && re.test(p.id), grp = (g, n) => (p) => p.src === 'printed' && p.group === g && (n == null || p.step === n);
const ctl = (re) => (p) => (p.src === 'printed' || p.src === 'one') && re.test(p.id); // controller boxes, whichever is shown
// selectors used by the story
const either = (re) => (p) => p.src !== 'rig' && re.test(p.id.replace(/^ms_/, '')); // the same part, whichever version is shown
export const S = {
  stand: rig(/^stand$/), slider: rig(/^slider_old$/), sliderScrew: rig(/^slider_mount_screw$/), module: (p) => p.src === 'rig' && p.group === 'module' && p.id.startsWith('qsfp'), camera: rig(/^camera$/), ten: only('10x'), mpe: only('mpe'),
  tenLens: rig(/^objective_10x$|^ring_light$/), rail: rig(/^rail_/), box0: rig(/^electronics$/),
  nuts: ids(/^stage_nut/), adapterPlate: ids(/^adapter_plate$/), washers: ids(/^adapter_washer/), adapterScrews: ids(/^adapter_screw/), stage: grp('stage'), stageScrews: ids(/^stage_screw/),
  clampPlate: ids(/^clamp_[xy]$/), motor: ids(/^motor_[xy]$/), motorScrews: ids(/^motor_[xy]_screw/), pinion: ids(/^pinion_[xy]$/), setscrew: ids(/^pinion_[xy]_setscrew/),
  jaw: ids(/^jaw_[xy]$/), spacer: ids(/^spacer_[xy]$/), jawNuts: ids(/^jaw_[xy]_nut/), jawScrews: ids(/^jaw_[xy]_screw/), gear: ids(/^gear_[xy]$/), gearNut: ids(/^gear_[xy]_nut/), gearScrew: ids(/^gear_[xy]_screw/),
  shim: ids(/^switch_shim/), sw: ids(/^switch_[xy]$/), swNuts: ids(/^switch_[xy]_nut/), swScrews: ids(/^switch_[xy]_screw/),
  box: ctl(/^(controller|one)_box$/), boxInserts: ids(/^lid_insert/), powerSwitch: ctl(/^(one_)?power_switch$/), switchCover: ctl(/^(switch|one)_cover$/), switchCoverScrews: ctl(/^(switch|one)_cover_screw/), oneBoard: ctl(/^one_board$/), oneScrews: ctl(/^one_board_screw/), onePlugs: ctl(/^one_plugs$/), oneFuse: ctl(/^one_fuse$/), boxWasher: ids(/^controller_washer/), boxScrew: ids(/^controller_screw/), tic: ids(/^tic_\d$/), ticScrews: ids(/^tic_\d_screw/), caps: ids(/^cap_\d$/), msCaps: ms(/^ms_cap_\d$/), msTape: ms(/^ms_cheek_film/), msFilm: ms(/^ms_cheek_film$/), tray: either(/^pi_box$/), trayScrews: either(/^lid_screw/), piNuts: either(/^pi_cover_nut/), pi: either(/^pi_board$/), piScrews: either(/^pi_screw/), piCover: either(/^pi_cover$/), piCoverScrews: either(/^pi_cover_screw/),
  swIn: ids(/^switch_in_[xy]$/), swInScrews: ids(/^switch_in_[xy]_screw/), swInNuts: ids(/^switch_in_[xy]_nut/), carrier: ids(/^carrier_/), mod: ids(/^module_/), stop: ids(/^front_stop_\w+?fp$/), stopScrews: ids(/^front_stop_.*_screw/), stopNuts: ids(/^front_stop_.*_nut/), sampleSet: ids(/^sample_plate_setscrew/), tableSet: ids(/^turntable_setscrew/),
  tenLens2: (p) => only('10x')(p) && !/^carriage_clamp/.test(p.id), tenClampScrew: rig(/^carriage_clamp_2_screw$/), tenClamps: rig(/^carriage_clamp_\d(_knob)?$/), sample: ids(/^sample_plate$/), sampleNuts: ids(/^sample_plate_lock_nut/), pinionNut: ids(/^pinion_[xy]_nut/), tableLock: ids(/^turntable_lock_nut/), sampleScrews: ids(/^sample_plate_screw/), flatLoad: (p) => p.src === 'printed' && p.follows === 'slide_flat', flat: grp('flat'),
  base: ids(/^stand_base$/), baseScrews: ids(/^stand_base_screw/), rocker: ids(/^tilt_rocker$/), tiltPin: ids(/^tilt_pin/), tiltHw: ids(/^tilt_(washer|nut|pin)/), tiltScrews: ids(/^tilt_screw/), detent: ids(/^detent/), table: ids(/^turntable($|_nut)/), tableScrew: ids(/^turntable_screw/),
  rim: ids(/^rim_clamp_\d$|^rim_clamp_nut/), rimScrews: ids(/^rim_clamp_screw/), load: (p) => p.src === 'printed' && p.follows === 'slide', stand2: (p) => p.src === 'printed' && p.group === 'stand' || p.src === 'motor' && p.group === 'motor_stand', drive: (p) => /^drive_/.test(p.group),
  msNuts: ms(/^ms_lock_nut/), msTiltPinion: ms(/^ms_tilt_pinion$/), msTiltPinionSet: ms(/^ms_tilt_pinion_setscrew/), msTiltMotor: ms(/^ms_tilt_motor$/), msTiltMotorScrews: ms(/^ms_tilt_motor_screw/), msTiltSwitchNuts: ms(/^ms_tilt_switch_nut/), msTiltSwitch: ms(/^ms_tilt_switch$/), msTiltSwitchScrews: ms(/^ms_tilt_switch_screw/), msBase: ms(/^ms_base$/), msBaseScrews: ms(/^ms_base_screw/),
  msPlate: ms(/^ms_tilt_plate$/), msSector: ms(/^ms_sector$/), msSectorNuts: ms(/^ms_sector_nut/), msSectorScrews: ms(/^ms_sector_screw/), msTableUnder: ms(/^ms_table_(spring|washer|collar|nut)/), msBolt: ms(/^ms_table_bolt$/), msTop: ms(/^ms_table(_lock_nut|_bolt)?$/), msFriction: ms(/^ms_friction_(disc|spring|pad|nut|pad_film)$/), msFrWasher: ms(/^ms_friction_disc$/), msFrSpring: ms(/^ms_friction_spring$/), msFrPad: ms(/^ms_friction_pad(_film)?$/), msFrNut: ms(/^ms_friction_nut$/), msFrSet: ms(/^ms_friction_setscrew$/), msTurnPinion: ms(/^ms_turn_pinion$/), msTurnPinionSet: ms(/^ms_turn_pinion_setscrew/), msTurnMotor: ms(/^ms_turn_motor$/), msTurnMotorScrews: ms(/^ms_turn_motor_screw/), msTurnSwitch: ms(/^ms_turn_switch$/), msTurnSwitchNuts: ms(/^ms_turn_switch_nut/), msTurnSwitchScrews: ms(/^ms_turn_switch_screw/),
  msLockWashers: ms(/^ms_lock_(washer|spring)/), msLockScrews: ms(/^ms_lock_screw/), msTable: ms(/^ms_table$/), msTableLock: ms(/^ms_table_lock_nut$/), msTiltPinionNut: ms(/^ms_tilt_pinion_nut/), msTurnPinionNut: ms(/^ms_turn_pinion_nut/), msTableSet: ms(/^ms_table_setscrew$/), msBox: ms(/^ms_driver_box$/), msTic: ms(/^tic_\d$/), msTicScrews: ms(/^tic_\d_screw/), msCover: ms(/^ms_(base|tilt_switch|lock|friction)/), msStand: (p) => p.src === 'motor' && p.group === 'motor_stand',
};
/** box around parts in the home assembly, mm, straight from the packed model */
export const around = (sel) => { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const p of M.parts) if (sel(p)) { const m = M.meshes[p.mesh], R = p.rot ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]], q = p.pos ?? [0, 0, 0]; for (let c = 0; c < 8; c++) { const v = [0, 1, 2].map((i) => (c >> i & 1 ? m.hi[i] : m.lo[i])); R.forEach((r, i) => { const x = r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + q[i]; lo[i] = Math.min(lo[i], x); hi[i] = Math.max(hi[i], x); }); } } return { lo, hi }; };
/** sizes of the stage and its drive that cameras, cables and texts go by: half table width, underside, table top, box of each drive, travel to the switches */
const PM = M.params, STB = around(S.adapterPlate).hi[2];
export const GEO = { half: PM.stage.size.v / 2, bottom: STB, top: STB + PM.stage.top_h.v, dy: around((p) => p.src === 'printed' && p.group === 'drive_y'), dx: around((p) => p.src === 'printed' && p.group === 'drive_x'), trip: PM.switch.trip_at.v, params: PM };
const mpeAt = M.parts.find((p) => p.id === 'mpe_body')?.pos ?? [0, 0, 0], clip = (n, v) => Math.min(MO[n]?.range[1] ?? 12.5, Math.max(MO[n]?.range[0] ?? -12.5, v)), PV = MO.tilt?.point ?? [0, 0, 120], FL = MO.slide_flat?.point ?? [0, 0, 67], RZ = M.rig?.motion?.range_dz?.v ?? [-56, 44], cz = (z) => Math.min(RZ[1], Math.max(RZ[0], z));
export const BODY = M.rig?.poses?.photographed?.rail_body_dz?.v ?? M.rig?.poses?.photographed?.rail_body_dz ?? 0; // how much higher the rail sits in its pillar clamps today than with the new stage
export const CHIP = (M.flat_top ?? FL[2]) + 0.5; // top of the example chip
export const PIVOT = PV, FLAT = FL, RAIL = RZ, LENS = mpeAt, STOPS = MO.tilt?.stops ?? [0, 35, 45, 55], RANGE = (n) => MO[n]?.range ?? [0, 1];
/** stage and rail position that puts the subject on the lens axis and in focus */
export const focus = (cfg, mag = '2x', body = 0) => cfg === 'mpe' ? { X: clip('x', mpeAt[0] - PV[0]), Y: clip('y', mpeAt[1] - PV[1]), Z: cz(PV[2] - (RIG['mpe_' + mag]?.focus_z_at_dz0 ?? 159.5)) } : { X: 0, Y: 0, Z: cz(FL[2] - body - (RIG['10x']?.focus_z_at_dz0 ?? 76)) };
// owned parts are listed by the thing he owns, not by every screw; hover still names the single part
const OWN = [[/^osfp/, ''], [/^qsfp/, 'Opened QSFP28 module'], [/^ring_?light/, 'Ring light on its holder'], [/^objective_10x/, 'Mitutoyo 10x objective'], [/^mpe_/, 'Canon MP-E 65 mm lens'], [/^camera_(?!mount$)/, 'Canon EOS 80D']];
const OWNG = { stand: 'WeMacro vertical stand', rail_fixed: 'WeMacro focus rail', rail_moving: 'WeMacro focus rail', tube_optics: 'Raynox tube lens with clamps', slider_old: 'WeMacro 4-way slider', electronics: 'WeMacro focus rail' };
const listed = (bom) => ['printed', 'bought', 'fasteners'].flatMap((g) => (bom?.[g] ?? []).map((b) => { const name = b.name.replace(/[;:] .*$/, '').replace(/, about [\d.]+ m used$/, ''); return { ...b, name, kind: g === 'printed' ? 'printed' : 'bought', key: name }; }));
const LIST = listed(M.bom), MORE = listed(MS?.bom), SOLO = listed(ONE?.bom), rowOf = (stem) => LIST.find((b) => b.part === stem) ?? SOLO.find((b) => b.part === stem) ?? MORE.find((b) => b.part === stem || (stem === 'motor_nema14' && /NEMA 14/.test(b.name)) || (/^spring_friction_/.test(stem) && /^Compression spring/.test(b.name) && b.name.includes(`${stem.slice(16)} friction`)) || (/^ptfe_/.test(stem) && /^PTFE/.test(b.name))), STAGE = LIST.find((b) => /XY stage/.test(b.name))?.name;
export const role = (r) => {
  const own = r.src === 'rig', k = own ? (OWN.find(([re]) => re.test(r.id))?.[1] ?? OWNG[r.group] ?? r.name) : r.group === 'stage' && STAGE ? STAGE : rowOf(r.stem)?.name ?? (/^module_/.test(r.id) ? r.id.includes('osfp') ? 'Opened OSFP module' : 'Opened QSFP module' : r.name);
  return { link: r.follows ?? (own && r.group === 'rail_fixed' ? 'rail_body' : null), key: k, label: r.name, never: !!r.optional || (own && r.id.startsWith('osfp')), kind: own ? 'existing' : r.kind, one: own || /^module_|_film/.test(r.id) || r.group === 'stage' };
};
const KEY = { x: 'X', y: 'Y', tilt: 'tilt', turn: 'turn', slide: 'slide', slide_flat: 'flat' };
/** world motion of every named link: own motion first, then the parent chain, as listed with the CAD */
export function links(s) {
  const L = { rail: T(0, 0, s.Z + s.body), rail_body: T(0, 0, s.body) }, get = (n) => {
    if (!n) return null; if (L[n]) return L[n]; const m = MO[n]; if (!m) return null; const v = m.driver ? s[KEY[m.driver]] * m.deg_per_mm : s[KEY[n]] ?? 0, a = new THREE.Vector3(...m.axis);
    const o = m.type === 'linear' ? T(...a.clone().multiplyScalar(v)) : T(...m.point).multiply(new THREE.Matrix4().makeRotationAxis(a, (v * Math.PI) / 180)).multiply(T(...m.point.map((x) => -x))), up = get(m.parent);
    return (L[n] = up ? o.premultiply(up) : o);
  };
  for (const n in MO) get(n); return L;
}
/** c: today, 10x or mpe. mag: which of the two modeled MP-E extensions is shown */
export function inConfig(p, c, mag = '2x') {
  if (p.never) return false; if (/^mpe_.*_[25]x$/.test(p.id) && !p.id.endsWith(mag)) return false;
  if (c === 'today') return p.src === 'rig' && p.setup !== 'mpe';
  if (p.src !== 'rig' && !present(p)) return false;
  return !(p.src === 'rig' && /^(slider_old|module)$/.test(p.group)) && (p.setup === 'both' || p.setup == null || p.setup === c);
}
export const BOM = (parts, c, mag) => { const m = new Map(); for (const p of parts) if (!p.never && !p.pose || p.pose === 'reclamped') if (!c || inConfig(p, c, mag)) { const e = m.get(p.key) ?? { key: p.key, name: p.key, kind: p.kind, qty: 0 }; e.qty = p.one ? 1 : e.qty + (p.qty ?? 1); m.set(p.key, e); } return [...m.values()]; };
const v3 = (a) => new THREE.Vector3(...a);
/** the shopping and printing list as written with the CAD, plus what he owns */
function motorList(parts) { // the manual list, minus what the motorized stand replaces, plus what it adds
  const add = new Map(), n = (p, d) => add.set(p.key, (add.get(p.key) ?? 0) + d * (p.qty ?? 1)); for (const p of parts) if (p.src === 'motor' || p.src === 'one') { if (present(p)) n(p, 1); } else if (p.src !== 'rig' && !present(p)) n(p, -1);
  const one = VER.key === 'one', T = M.plate_totals, new_ = one ? [...MORE, ...SOLO] : MORE; // cables and the fuse are in no picture, so they are counted here
  if (one) { for (const b of SOLO) if (!b.part) add.set(b.key, b.qty); for (const b of LIST) if (/Micro-B cable/.test(b.name)) add.set(b.key, -b.qty); } else for (const b of MORE) if (!b.part && /cable/.test(b.name)) add.set(b.key, b.qty);
  const pla = (b) => /^PLA/.test(b.name) ? { ...b, name: b.name.replace(/[\d.]+ kg/, (x) => `${(parseFloat(x) + (T[VER.key].g - T.manual.g) / 1000).toFixed(2)} kg`) } : b;
  const own = LIST.map((b) => ({ ...pla(b), qty: b.qty + (add.get(b.key) ?? 0) })), extra = new_.filter((b) => !LIST.some((x) => x.key === b.key) && add.get(b.key) > 0);
  return [...own, ...extra].filter((b) => b.qty > 0);
}
export const shopping = (parts) => VER.v === 'motor' ? motorList(parts) : LIST;
export const fullList = (parts, c, mag) => { const LIST = shopping(parts), seen = BOM(parts, c, mag); return [...(LIST.length ? LIST.map((b) => ({ ...b, away: parts.some((p) => p.key === b.key) && !seen.some((x) => x.key === b.key), tip: b.usd_each ? `${b.usd_each.toFixed(2)} USD each` : b.gbp_each ? `${b.gbp_each.toFixed(2)} GBP each` : b.eur_each ? `${b.eur_each.toFixed(2)} EUR each` : b.cad_each ? `${b.cad_each.toFixed(2)} CAD each` : '' })) : seen.filter((x) => x.kind !== 'existing')), ...seen.filter((x) => x.kind === 'existing')]; };
export function extras(scene, parts) {
  let u = 0; const H = GEO.half, low = GEO.bottom, top = GEO.top, chip = chip3d([FL[0], FL[1], CHIP]), exit = (id, i = 0) => { const e = M.parts.find((p) => p.id === id)?.cable_exit?.[i]; return e && { p: v3(e.pos), d: v3(e.dir) }; };
  const four = [0, 1, 2, 3, 4].map((i) => exit('controller_box', i)), my = exit('motor_y'), mx = exit('motor_x'), sy = exit('switch_y'), sx = exit('switch_x'), iy = exit('switch_in_y'), ix = exit('switch_in_x');
  const W = Array.from({ length: 8 }, (_, i) => cable([0x4a525c, 0x4a525c, 0x6d5a4a, 0x6d5a4a, 0x3c6fa8, 0x3c6fa8, 0x6d5a4a, 0x6d5a4a][i], i < 2 ? 2 : i < 4 || i > 5 ? 1.1 : 1.6)); scene.add(chip.group, ...W.map((w) => w.mesh));
  const at = (id, like) => { const f = (i) => M.parts.find((p) => p.id === i), a = f(like), b = f(id), m = (p) => new THREE.Matrix4().set(...p.rot[0], p.pos[0], ...p.rot[1], p.pos[1], ...p.rot[2], p.pos[2], 0, 0, 0, 1); if (!a?.cable_exit || !b) return null; const k = m(b).multiply(m(a).invert()), e = a.cable_exit[0]; return { p: v3(e.pos).applyMatrix4(k), d: v3(e.dir).transformDirection(k) }; }; // same bought part, so its cable leaves at the same place
  const mt = at('ms_tilt_motor', 'motor_y'), ts = at('ms_tilt_switch', 'switch_y'), bx = [0, 1, 2, 3, 4].map((i) => exit('ms_driver_box', i)), [swing, side] = MS?.leads ?? [], TIE = MS?.ties ?? [], tz = TIE[1] ?? [0, 0, 0], by = (x, y, z) => [tz[0] + x, tz[1] + y, tz[2] + z];
  const bo = [0, 1, 2, 3, 4, 5, 6].map((i) => exit('one_box', i)), solo = () => VER.key === 'one' && bo[0]; // one board: turn, stage X, stage Y, tilt, switches, USB, 24 V
  const Q = [0x3b434d, 0x3b434d, 0x4a525c, 0x6d5a4a, 0x6d5a4a, 0x3c6fa8, 0x3c6fa8, 0x8a8f96, 0x2a2f36].map((c, i) => cable(c, [(swing?.diameter ?? 4) / 2, (swing?.diameter ?? 4) / 2, 2, (side?.diameter ?? 2) / 2, 1.1, 1.6, 1.6, 1.8, 1.9][i])); scene.add(...Q.map((w) => w.mesh));
  const swingAt = (tilt) => { const F = swing.frames_at_stage_home, i = Math.min(F.length - 2, Math.max(0, F.findIndex((f) => f.tilt >= tilt) - 1)), a = F[i], b = F[i + 1], u = (tilt - a.tilt) / (b.tilt - a.tilt); return a.points.map((p, j) => v3(p).lerp(v3(b.points[j]), u)); };
  const axis = new THREE.Line(new THREE.BufferGeometry().setFromPoints([v3([0, 0, 0]), v3([0, 0, 1])]), new THREE.LineBasicMaterial({ color: 0xffd257 })); scene.add(axis);
  const mv = (e, m) => (m ? { p: e.p.clone().applyMatrix4(m), d: e.d } : e), out = (e, l) => e.p.clone().addScaledVector(e.d, l);
  return { cables: [...W, ...Q],
    update(s) {
      u = s.scan ?? 0; const L = links(s); chip.group.visible = !!s.chip; if (s.chip) chip.pose(L.x, u);
      axis.visible = !!s.axis; if (s.axis) { axis.position.set(mpeAt[0], mpeAt[1], PV[2]); axis.scale.z = 60; }
      Q.forEach((w) => { w.mesh.visible = false; }); const g2 = s.wire2 ?? 0;
      if (g2 > 0.01 && bx[0] && VER.v === 'motor') {
        const t = (x, y, z) => v3([x, y, z]), on = (p) => v3(p).applyMatrix4(L.x), o1 = solo(), b1 = o1 ? bo[0] : bx[1], b2 = o1 ? bo[3] : bx[2], b0 = o1 ? bo[4] : bx[0], down = (e, z) => (o1 ? [t(e.p.x + 22, e.p.y - 6, e.p.z + z)] : []); // the one box is lower: down beside it first
        if (!s.flatOnly) {
          const e = mv(mt, L.x), c = mv(ts, L.x), tie = on(TIE[1]);
          Q[0].set(swingAt(s.tilt).map((p) => p.applyMatrix4(L.x)), g2);
          Q[1].set([on(swing.frames_at_stage_home[0].points.at(-1)), tie, on(by(-7.5, -8, -3)), t(5 - H, -H - 15 + s.Y * 0.6, top - 4), t(-H - 29, -H - 13, top - 6), t(-83, -10, top - 5), ...down(b1, 14), out(b1, 9), b1.p], g2);
          Q[2].set([e.p, out(e, 7), t(-H - 29 + s.X * 0.6, -H - 9 + s.Y * 0.7, top + 6), t(-80, -34 + s.Y * 0.3, top - 3), ...down(b2, 16), out(b2, 9), b2.p], g2);
          Q[3].set(side.points.map((p) => v3(p).applyMatrix4(L.tilt)), g2);
          Q[4].set([c.p, out(c, 8), on([24, -30, top + 9]), on(TIE[0]), on(by(13.5, -1.8, 0)), on(by(0, -2.8, 0)), on(by(-7.5, -8.5, -5)), t(5 - H, -H - 18 + s.Y * 0.6, top - 6), t(-H - 31, -H - 16, top - 8), t(-85, 10, top - 6), ...down(b0, 14), out(b0, 7), b0.p], g2);
        }
      }
      const on = s.wire > 0.01 && !(s.bench > 0.5) && four[0] && my; W.forEach((w) => { w.mesh.visible = false; }); if (!on) return;
      const o1 = solo(), box = o1 ? [bo[2], bo[4], bo[1]] : four;
      const a = mv(mx, L.y), b = mv(sx, L.y), g = s.wire, yo = GEO.dy.hi[1], over = low + GEO.params.stage.axis_h_low.v + GEO.params.stage.block_c.v[1] + 5, xo = GEO.dx.hi[0], t = (x, y, z) => v3([x, y, z]);
      W[0].set([my.p, out(my, 6), t(12, H + 29, over + 3), t(-14, H + 29, over), t(-H - 10, H + 24, low + 4), out(box[0], 14), box[0].p], g);
      W[1].set([a.p, out(a, 16), t(48, -H - 29 + s.Y * 0.5, top - 6), t(0, -H - 39 + s.Y * 0.4, low + 14), t(-H - 15, -H - 29, low + 8), t(-H - 27, -30, low + 10), out(box[2], 9), box[2].p], g);
      W[2].set([sy.p, out(sy, 10), t(-40, yo - 19, 4), t(-H - 17, 90, 8), out(box[1], 14), box[1].p], g);
      W[3].set([b.p, out(b, 12), t(xo - 4, 50 + s.Y, 14), t(xo - 59, 100, 3), t(70, yo + 9, 2), t(-30, yo + 17, 2), t(-H - 17, 100, 10), t(-H - 25, 40, low + 10), box[1].p.clone().setZ(box[1].p.z + 2)], g);
      if (iy) W[6].set([iy.p, out(iy, 6), t(-46, 100, 6), out(box[1], 16), box[1].p], g);
      if (ix) { const c = mv(ix, L.y); W[7].set([c.p, out(c, 6), t(118, 62 + s.Y, 10), t(84, 112, 2), t(40, yo + 7, 2), t(-32, yo + 11, 2), t(-H - 15, 98, 9), box[1].p], g); }
      const motor = VER.v === 'motor', port = [0, 1, 2, 3, 4].map((i) => exit(motor && !o1 ? 'ms_pi_board' : 'pi_board', i)), usb = (w, a, b, r) => a && b && w.set([a.p, out(a, 14 + r), t(a.p.x - 26 - r, b.p.y - 6, (2 * a.p.z + b.p.z) / 3), t(a.p.x - 20 - r, b.p.y - 34 - r, b.p.z - 5), t(b.p.x - 2, b.p.y - 38 - r, b.p.z), out(b, 16), b.p], g);
      if (o1) { const c = bo[5], d = port[2]; W[4].set([c.p, out(c, 34), t(c.p.x - 8, c.p.y - 52, (c.p.z + d.p.z) / 2), out(d, 30), d.p], g); } else { usb(W[4], box[3], port[0], 6); usb(W[5], box[4], port[2], 0); } if (motor && !o1) { usb(Q[5], bx[3], port[1], 9); usb(Q[6], bx[4], port[3], 3); }
      if (port[4]) Q[7].set([port[4].p, out(port[4], 24), t(-205, 74, 10), t(-250, 100, -22), t(-310, 118, -27)], g);
      const pb = M.parts.find((p) => p.id === 'controller_box'); // 24 V lead: into the round hole beside the power switch, at (-38.4, 34.3, 7.5) in the box
      if (o1) { const e = bo[6]; Q[8].set([out(e, -4), out(e, 26), t(e.p.x - 26, e.p.y + 62, -20), t(-190, 215, -27), t(-300, 240, -27)], g); } else if (pb && M.parts.some((p) => p.id === 'power_switch')) { const h = v3([-38.4, 34.3, 7.5]), d = v3([-1, 0, 0]), k = new THREE.Matrix4().set(...pb.rot[0], pb.pos[0], ...pb.rot[1], pb.pos[1], ...pb.rot[2], pb.pos[2], 0, 0, 0, 1); d.transformDirection(k); h.applyMatrix4(k); const e = { p: h, d }; Q[8].set([out(e, -4), out(e, 26), t(h.x - 26, h.y + 62, -20), t(-190, 215, -27), t(-300, 240, -27)], g); }
    },
    inset(cv, a, b) { const t = drawInset(cv, u); if (!t) return; a.textContent = `${t.i + 1} of 15`; b.textContent = `${Math.round(t.stack * 100)} %`; },
  };
}
/** extra lift in the exploded view, mm: every layer clears the one below it (a part's own explode vector only covers its assembly step) */
const LIFT = { 6: 180, 7: 180, 8: 250, 9: 180, 10: 300 };
export const lift = (p) => p.src === 'motor' ? (p.group === 'motor_stand' ? LIFT[p.step] : 0) : p.src === 'rig' ? (p.link === 'rail' && p.setup !== 'both' ? (p.setup === 'mpe' ? 410 : 340) - (p.group === 'camera' ? 120 : 0) : 0) : p.group === 'stage' || /^stage_screw/.test(p.id) ? 50 : /^drive_/.test(p.group) ? 160 : p.group === 'flat' ? 190 : p.group === 'stand' ? { 6: 180, 7: 225, 8: 300, 9: 350 }[p.step] ?? 200 : 0;
/** smallest gap between the MP-E lens and the module with its carrier, mm; the lens is taken as round */
export function gapMeter(parts) {
  const cloudOf = (P) => P.flatMap((p) => { const a = p.mesh.geometry.attributes.position, o = []; for (let i = 0; i < a.count; i++) o.push(new THREE.Vector3().fromBufferAttribute(a, i).applyMatrix4(p.base)); return o; }), R = (v) => Math.hypot(v.x - mpeAt[0], v.y - mpeAt[1]);
  const lens = Object.fromEntries(['2x', '5x'].map((m) => {
    const W = cloudOf(parts.filter((p) => [`mpe_barrel_${m}`, `mpe_ring_${m}`, 'mpe_body'].includes(p.id))), z = Math.min(...W.map((v) => v.z)), pr = new Float32Array(260);
    for (const v of W) { const k = Math.floor(v.z - z); if (k < 260) pr[k] = Math.max(pr[k], R(v)); } for (let k = 1; k < 260; k++) pr[k] = Math.max(pr[k], pr[k - 1]); return [m, { z, pr }];
  }));
  const cloud = cloudOf(parts.filter((p) => S.load(p) && !p.never)), t = new THREE.Vector3();
  return (s, mag) => { const m = links(s).slide, l = lens[mag], z = l.z + s.Z + s.body; let g = 1e9; for (const v of cloud) { t.copy(v).applyMatrix4(m); const r = R(t), k = t.z - z; g = Math.min(g, k >= 0 ? r - l.pr[Math.min(259, Math.floor(k))] : Math.hypot(k, Math.max(0, r - l.pr[1]))); } return g; };
}
/** everything that moves as one piece together with the given part, as listed with the CAD */
export const carried = (id) => { const s = new Set((MS?.carried ?? []).find((x) => x.ids[0] === id)?.ids); return (p) => p.src === 'motor' && s.has(p.id); };
export const slant = MS?.carried.find((x) => x.ids[0] === 'ms_tilt_plate')?.move ?? [0, 0, 60];
 /** the turntable goes on with its bolt: both turn as one, and the small gear, already in mesh, is turned along. t: 1 clear of the nut, 0 seated */
export const screwOn = (p, bolt, t, pre) => { const s = bolt.screw, clear = s.len + 12, up = t < 0.7 ? (s.engage * t) / 0.7 : s.engage + (clear - s.engage) * ((t - 0.7) / 0.3) ** 2, a = (2 * Math.PI * Math.min(up, s.engage)) / s.pitch, g = MO.ms_turn_pinion;
  return S.msTop(p) ? { up, a, at: MO.turn.point, axis: MO.turn.axis } : p.link === 'ms_turn_pinion' ? { up: 0, a: t === 1 ? ((a * g.deg_per_mm) % (2 * Math.PI)) * pre : a * g.deg_per_mm, at: g.point, axis: g.axis } : null; };
export const RATIO = { tilt: Math.abs(MO.ms_tilt_pinion?.deg_per_mm ?? 0), turn: Math.abs(MO.ms_turn_pinion?.deg_per_mm ?? 0) };
/** the poses the motor control refuses, in its own table: strictly inside every range of a row */
export const blocked = (s, mag) => { if (VER.v !== 'motor') return null; const t = ((s.turn % 360) + 360) % 360, m = parseFloat(mag), inside = (r, v) => !r || ((r[0] == null || v > r[0]) && (r[1] == null || v < r[1]));
  const hits = MS.forbidden.filter((r) => inside(r.tilt, s.tilt) && (inside(r.turn, t) || inside(r.turn, t - 360)) && inside(r.slide, s.slide) && inside(r.magnification, m)); return hits.length ? (hits.some((r) => /lens/.test(r.why)) ? 'lens' : 'stand') : null; };
export const has = (sel) => M.parts.some((p) => sel(p));
export { scanAt };
