"""Checks for the motorized tilt and turn stand, on the exported STL files.
Usage: uv run python scripts/check_motor_stand.py parts|sizes|seats|friction|lean|collars|turning|home|sweep|limits|optics|mesh|leads|hold|threads|keys|order|load|rig|cables|travel|light_option|table_rows|base_shift ...
table_rows is slow. In parts, several at the same time, then table_rows joins them: table_poses:osfp:10,15,20 and so on for both carriers and every tilt."""
import hashlib
import json
import math
import sys

import cad_motor_stand as cm
import check_assembly as ca
import manifold3d as mf
import numpy as np
import trimesh
from cad_build import CAR, FLAT, Z_AX, Z_TOP
from cad_common import ROOT, P, R, T
from cad_pose import chain

STAND = cm.STAND
BASE_INTENDED = ca.intended


def intended(a, b):
    """Overlaps that are real in the motorized stand, on top of the ones in check_assembly."""
    p, s = {a, b}, f"{a} {b}"
    if "ms_" in s:
        if any(p == {f"ms_{m}_pinion_setscrew", f"ms_{m}_motor"} for m in ("tilt", "turn")) or ("ms_table_setscrew" in p and "carrier" in s):
            return True                                      # presses on the shaft flat; on the carrier
        if p in ({"ms_tilt_motor", "ms_tilt_pinion"}, {"ms_turn_motor", "ms_turn_pinion"}):
            return True                                      # tight on the shaft
        if any(p == {f"ms_{m}_motor", f"ms_{m}_motor_screw_{i}"} for m in ("tilt", "turn") for i in range(1, 5)):
            return True                                      # thread in the motor
        if p in ({"ms_table_bolt", "ms_table_nut"}, {"ms_table_nut", "ms_table_collar"}):
            return True                                      # thread; nut pressed into its collar
        if p in ({"ms_tilt_switch", "ms_tilt_plate"}, {"ms_turn_switch", "ms_table"}, {"ms_tilt_switch", "ms_sector"}):
            return True                                      # lever pressed; see "home" for the lever only test
        if "ms_base_screw" in s and "stage_top" in s:
            return True
        if "ms_driver_box" in p and s.count("tic_") and "screw" in s:
            return True
        if "ms_pi_box" in p and "ms_pi_screw" in s:
            return True
        if "ms_lid_screw" in s and "lid_insert" in s:
            return True
    if "insert" in s and "screw" not in s:                   # an insert may only sit in its own plastic
        return ("lid_insert" in s and ("controller_box" in s or "driver_box" in s))
    return BASE_INTENDED(a, b)


ca.intended = intended
clashes, posed, report, solid, TOL = ca.clashes, ca.posed, ca.report, ca.solid, ca.TOL


def load(kind="osfp", stage=True):
    """The motorized stand, plus the XY machine it stands on. kind: which module and carrier."""
    ms = json.loads((ROOT / "cad/manifest_motor_stand.json").read_text())
    mo = json.loads((ROOT / "cad/motions_motor_stand.json").read_text())
    man = json.loads((ROOT / "cad/manifest_printed.json").read_text())
    hide = set(mo["replaces_ids"])
    items = [i for i in man if stage and i["setup"] == "both" and i["id"] not in hide and not i.get("optional")] + ms
    if kind == "qsfp":
        items = [i for i in items if "osfp" not in i["id"]]
        for i in man:
            if "qsfp" in i["id"]:
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
                m = CAR @ np.linalg.inv(FLAT) @ m
                items.append({**i, "pos": m[:3, 3].tolist(), "rot": m[:3, :3].tolist(), "follows": "slide"})
    return items, mo["motions"], mo


def level(items, mo):
    """Split the ids by what carries them: slide, turn, tilt, x or fixed."""
    out = {"slide": [], "turn": [], "tilt": [], "fixed": []}
    for i in items:
        f = i["follows"]
        chainup = []
        while f:
            chainup.append(f)
            f = mo[f]["parent"]
        k = next((q for q in ("slide", "turn", "tilt") if q in chainup), "fixed")
        out[k].append(i["id"])
    return out


def parts():
    bad = 0
    for n in cm.PRINTED:
        m = trimesh.load(ROOT / f"cad/motor_stand/{n}.stl")
        d = m.extents
        pts, fi = trimesh.sample.sample_surface(m, 1500, seed=1)
        nrm = m.face_normals[fi]
        t, ri = ca.wall(m, pts - nrm * 1e-3, -nrm)
        ts = np.sort(t[(np.abs(nrm[ri][:, 2]) < 0.2) & (t > 0.02)])
        dn = (m.face_normals[:, 2] < -0.72) & (m.triangles_center[:, 2] > 0.05)
        ok = m.is_watertight and m.body_count == 1 and max(d[:2]) < 178 and d[2] < 178 and abs(m.bounds[0][2]) < 1e-3 and len(m.faces) < 40000
        bad += not ok
        print(f"{n:16s} {'ok ' if ok else 'BAD'} {d[0]:6.1f} x{d[1]:6.1f} x{d[2]:5.1f}  {m.volume / 1000:6.1f} cm3  {len(m.faces):5d} tri  "
              f"side wall: 0.5% {ts[int(len(ts) * .005)]:.2f}, 2% {ts[int(len(ts) * .02)]:.2f}  down-facing {m.area_faces[dn].sum():5.0f} mm2")
    print("bad parts:", bad)


def home():
    """Every part against every part at tilt 0, 30 and 55; switch levers against switch bodies."""
    it, mo, _ = load()
    for ti in (0, 30, 55):
        report(f"tilt {ti}, all pairs of {len(it)} parts", clashes(posed(it, mo, {"tilt": ti, "turn": 0})))
    sel = [i for i in it if i["id"] in ("ms_tilt_switch", "ms_tilt_plate", "ms_turn_switch", "ms_table", "ms_sector")]
    for ti in (-3, -2.5, -2, -1.5, -1, 0, 2, 5):
        S = posed(sel, mo, {"tilt": ti})
        tip = STAND @ np.array([cm.TSW.tip + 0.3, -cm.Y1 - 3.2, cm.TSW.z, 1])
        pr = mf.Manifold.cube((0.4, 1.0, 30), True).translate((tip[0], tip[1], tip[2] + 15)) ^ S["ms_tilt_plate"]
        print(f"tilt {ti:+.1f}: plate {pr.bounding_box()[2] - tip[2]:.2f} above the switch's hole line at the lever tip (switches at {P.switch.op} +/-0.8), against its body {body_gap(S['ms_tilt_plate'], 'ms_tilt_switch', S):.2f} mm away")
    for tu in (-26, -23, -20, -15, -11, -9, -7, -5, -3, 0, 45, 180):
        S = posed(sel, mo, {"turn": tu})
        tip = cm.PT @ np.array([cm.RSW.tip + 0.3, cm.RSW.y + 3.2, cm.RSW.z, 1])
        pr = mf.Manifold.cube((1.0, 0.4, 30), True).translate((tip[0], tip[1], tip[2] + 15)) ^ S["ms_table"]
        h = pr.bounding_box()[2] - tip[2]
        print(f"turn {tu:+4d}: table {h:.2f} above the switch's hole line at the lever tip, switches at {P.switch.op} +/-0.8")


def body_gap(other, sw, S):
    """Distance to the switch body: the lever is only in the middle 4 of the 6.4 mm width."""
    s = S[sw]
    b = s.bounding_box()
    k = 0                                                    # the width of both switches lies along project X
    size = [400, 400, 400]
    size[k] = 1.1
    o = [-200.0, -200.0, -200.0]
    o[k] = b[k]
    return (s ^ mf.Manifold.cube(size).translate(o)).min_gap(other, 30)


XYC = [(0, 0), (12.5, 12.5), (-12.5, 12.5), (12.5, -12.5), (-12.5, -12.5)]


def sweep():
    """Tilt x turn x slide x stage position. The moving stand against everything fixed, and turning parts against tilting parts."""
    for kind, sl in (("osfp", (-37, 0, 15, 37)), ("qsfp", (-30, 0, 30))):
        it, mo, _ = load(kind)
        L = level(it, mo)
        skip = {frozenset(q) for q in (("ms_sector", "ms_tilt_pinion"), ("ms_table", "ms_turn_pinion"))}   # see "mesh"
        for s in sl:
            for ti in (-3, 0, 15, 30, 45, 55, 58):
                bad, n = {}, 0
                for tu in range(0, 360, 15):
                    for x, y in (XYC if tu % 45 == 0 else XYC[:1]):
                        S = posed(it, mo, {"x": x, "y": y, "tilt": ti, "turn": tu, "slide": s})
                        pr = [(a, b) for a in L["slide"] + L["turn"] for b in L["tilt"] + L["fixed"]]
                        if tu == 0:
                            pr += [(a, b) for a in L["tilt"] for b in L["fixed"]]
                        n += 1
                        for v, a, b in clashes(S, [q for q in pr if frozenset(q) not in skip]):
                            bad.setdefault((a, b), {})[tu] = max(v, bad.get((a, b), {}).get(tu, 0))
                txt = "; ".join(f"{a} / {b} at turn {sorted(d)} max {max(d.values()):.0f} mm3" for (a, b), d in list(bad.items())[:5])
                print(f"{kind} slide {s:+d} tilt {ti}: {n} poses " + ("clear" if not bad else txt), flush=True)


def limits():
    """Free slide each way with 1 mm to everything fixed on the stage and to the tilting parts, stage at mid travel."""
    for kind, top in (("osfp", 37), ("qsfp", 30)):
        it, mo, _ = load(kind)
        L = level(it, mo)
        near = [i for i in it if i["id"] in L["fixed"] and i["id"].startswith(("ms_", "stage_", "gear_", "motor_", "clamp_", "switch_"))]
        car = [i for i in it if i["id"] in L["slide"]]
        fx = posed(near, mo, {})
        for ti in (30, 40, 45, 50, 55):
            row = []
            for tu in range(0, 360, 30):
                lim = []
                for sg in (-1, 1):
                    best = None
                    for v in [*range(0, top, 3), top]:
                        S = posed(car, mo, {"tilt": ti, "turn": tu, "slide": sg * v})
                        if any(touch(s, q, 1.0) for s in S.values() for q in fx.values()):
                            break
                        best = v
                    lim.append(best)
                row.append(f"{tu}: {'none' if lim[0] is None or lim[1] is None else f'-{lim[0]}..+{lim[1]}'}")
            print(f"{kind} tilt {ti}  " + "  ".join(row), flush=True)


def touch(a, b, d):
    p, q = a.bounding_box(), b.bounding_box()
    if any(p[k] - d > q[k + 3] or q[k] - d > p[k + 3] for k in range(3)):
        return False
    return a.min_gap(b, d + 1) < d


def optics():
    """Smallest gap between the MP-E barrel and the moving stand at 2x and 5x, barrel axis on the tilt and turn axes."""
    r = P.optics.mpe_barrel_d / 2
    cx, cy, cz = CAR[0, 3], CAR[1, 3], cm.PT[2, 3] + cm.TOP
    for kind, sl in (("osfp", (-37, -18, 0, 15, 37)), ("qsfp", (-30, -15, 0, 15, 30))):
        it, mo, _ = load(kind, stage=False)
        L = level(it, mo)
        mv = [i for i in it if i["id"] in L["slide"] + L["turn"] + L["tilt"] and "screw" not in i["id"] and "nut" not in i["id"]]
        for ti in (30, 45, 55):
            for tu in range(0, 360, 45):
                row = []
                for s in sl:
                    S = posed(mv, mo, {"tilt": ti, "turn": tu, "slide": s})
                    row.append("/".join(f"{min(mf.Manifold.cylinder(74, r, r, 64).translate((cx, cy, cz + P.optics.mpe_wd[k])).min_gap(q, 40) for q in S.values()):.1f}" for k in (2, 5)))
                print(f"{kind} tilt {ti} turn {tu:3d}  gap 2x/5x at slide {sl}: " + "  ".join(row), flush=True)


def mesh():
    """Both gear pairs at several phases: overlap, free play."""
    it, mo, _ = load()
    for g, q, ax, r, vals in (("ms_sector", "ms_tilt_pinion", "tilt", 60, (-3, 0, 0.7, 13.3, 30, 41.1, 55, 58)), ("ms_table", "ms_turn_pinion", "turn", 40, (0, 0.8, 1.9, 77.7, 181.3, 300))):
        sel = [i for i in it if i["id"] in (g, q)]
        for v in vals:
            S = posed(sel, mo, {ax: v})
            c = np.array(S[q].bounding_box())
            lash = []
            for sg in (1, -1):
                lo, hi = 0.0, 4.0
                for _ in range(12):
                    m = (lo + hi) / 2
                    d = {**mo[q], "driver": None}
                    M = chain("a", {"a": {"type": "rotary", "axis": d["axis"], "point": d["point"], "parent": None}}, {"a": sg * m})
                    lo, hi = (lo, m) if (S[q].transform(M[:3, :]) ^ S[g]).volume() > 1e-3 else (m, hi)
                lash.append(lo)
            play = sum(lash) / mo[q]["deg_per_mm"]
            wide = (S[q] ^ S[g].scale((1, 1, 1))).volume()
            print(f"{ax} {v:+6.1f}: overlap {wide:.4f} mm3, gap {S[q].min_gap(S[g], 2):.3f} mm, pinion play {sum(lash):.2f} deg = {abs(play):.3f} deg of {ax} = {abs(play) * math.pi / 180 * 50:.3f} mm at 50 mm from the axis")
        del c


def leads():
    """The swinging bundle at every 5 degrees of tilt and at the stage corners; the bundle moves with the stage top."""
    it, mo, raw = load()
    L = level(it, mo)
    for ti in range(0, 56, 5):
        pts = cm.swing_lead(ti)
        a, b, c = pts[:-2], pts[1:-1], pts[2:]
        u, v, w = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(c - a, axis=1)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        rad = (u * v * w / np.maximum(4 * area, 1e-9)).min()
        worst, who = 40.0, ""
        for x, y in XYC:
            for tu in range(0, 360, 45):
                S = posed(it, mo, {"x": x, "y": y, "tilt": ti, "turn": tu})
                M = chain("x", mo, {"x": x, "y": y}) @ STAND
                q = [mf.Manifold.sphere(cm.LEAD_D / 2, 12).translate(tuple((M @ np.array([*p, 1]))[:3])) for p in pts[2:-2:2]]
                box = np.array([s.bounding_box() for s in q])
                lo, hi = box[:, :3].min(0) - 6, box[:, 3:].max(0) + 6
                for k in (L["fixed"] + L["tilt"] if tu == 0 else L["turn"] + L["slide"]):
                    bb = S[k].bounding_box()
                    if any(bb[d] > hi[d] or bb[d + 3] < lo[d] for d in range(3)):
                        continue
                    g = min(s.min_gap(S[k], 8) for s in q)
                    if g < worst:
                        worst, who = g, f"{k} at x {x} y {y} turn {tu}"
                M2 = chain("tilt", mo, {"x": x, "y": y, "tilt": ti}) @ cm.PT  # the switch lead that is fixed along the tilting plate
                q2 = []
                for a, b in zip(cm.SW_LEAD, cm.SW_LEAD[1:]):
                    q2 += [mf.Manifold.sphere(1.25, 10).translate(tuple((M2 @ np.array([*(np.array(a) + (np.array(b) - a) * w), 1]))[:3])) for w in (0, 0.33, 0.67)]
                own = ("ms_turn_switch", "ms_turn_motor", "ms_turn_pinion")      # it ends on the switch and lies on the motor
                for k in (L["fixed"] + [q for q in L["tilt"] if not q.startswith(own)] if tu == 0 else L["turn"] + L["slide"]):
                    g = min((s.min_gap(S[k], 3) for s in q2 if touch(s, S[k], 2.9)), default=3)
                    if g < (0.05 if k in L["tilt"] else 0.5):
                        print(f"   switch lead {g:.2f} from {k} at tilt {ti} x {x} y {y} turn {tu}")
        ends = np.linalg.norm(pts[-1] - pts[0])
        print(f"tilt {ti:2d}: ends {ends:.1f} apart, slack {cm.LEAD_L - ends:.1f}, tightest bend radius {rad:.1f}, nearest {worst:.1f} mm ({who})", flush=True)


def hold():
    """Push 0.5 mm along each axis, both ways: motors, switches, table and tilt plate must meet something rigid. A spring in the way counts as held by that spring."""
    it, mo, _ = load()
    S = posed(it, mo, {})
    fast = lambda k: "screw" in k or "nut" in k or "washer" in k or "spring" in k
    grp = {"ms_table": ["ms_table", "ms_table_lock_nut", "ms_table_setscrew", "ms_table_bolt", "ms_table_nut", "ms_table_collar"], "ms_tilt_plate": ["ms_tilt_plate", "ms_sector"], "ms_sector": ["ms_sector"], "ms_turn_motor": ["ms_turn_motor"],
           "ms_tilt_motor": ["ms_tilt_motor"], "ms_tilt_switch": ["ms_tilt_switch"], "ms_turn_switch": ["ms_turn_switch"], "ms_base": ["ms_base"]}
    old = ca.intended
    bad = 0
    for k, own in grp.items():
        rest = [q for q in S if q not in own and "pinion" not in q and "module" not in q and "osfp" not in q and not (k in ("ms_tilt_switch",) and q in ("ms_tilt_plate", "ms_sector")) and not (k == "ms_turn_switch" and q == "ms_table")
                and not (k == "ms_table" and q == "ms_turn_switch") and not (k == "ms_tilt_plate" and q == "ms_tilt_switch")]
        if k == "ms_tilt_plate":                             # what is bolted to the plate moves with it
            rest = [q for q in rest if next(i for i in it if i["id"] == q)["follows"] in ("x", None, "y")]
        res = []
        for ax in range(3):
            for sg in (1, -1):
                d = np.zeros(3)
                d[ax] = 0.5 * sg
                hit = []
                for q in rest:
                    for o in own:
                        m = S[o].translate(tuple(d))
                        A, B = m.bounding_box(), S[q].bounding_box()
                        if any(A[c] > B[c + 3] or B[c] > A[c + 3] for c in range(3)):
                            continue
                        if (m ^ S[q]).volume() - (S[o] ^ S[q]).volume() > TOL:
                            hit.append(q)
                scr = next((np.array(i["rot"])[:, 2] for i in it if i["id"] == f"{k}_screw_1"), None)
                if not hit and scr is not None and scr @ d < -0.4:
                    hit = ["its own screws"]                 # away from the face it is screwed to
                bad += not hit
                res.append(f"{'xyz'[ax]}{'+' if sg > 0 else '-'} {hit[0] if hit else 'FREE'}")
        print(f"{k:15s} " + ", ".join(res), flush=True)
    ca.intended = old
    assert fast
    print("free directions:", bad)
    ca.hold()


# Real sizes, not taken from the drawing: width or diameter, height or length. ISO 4762 heads, ISO 10642 M3 (6.72 at the sharp edge, rim 6.0 or less, 1.86 high), ISO 4014 M5 head,
# ISO 4032 and DIN 985 nuts, ISO 7089 washers, ISO 4026 set screws, spring Spec D11500, all nominal largest.
STD = {"screw_m2x": (3.8, 2.0), "screw_m2.5x": (4.5, 2.5), "screw_m3x": (5.5, 3.0), "screw_m4x": (7.0, 4.0), "nut_m2": (4.0, 1.6), "nut_m3": (5.5, 2.4), "nut_m3_nyloc": (5.5, 4.0), "nut_m4": (7.0, 3.2), "nut_m4_nyloc": (7.0, 5.0), "nut_m5_nyloc": (8.0, 5.0),
       "washer_m4": (9.0, 0.8), "washer_m5": (10.0, 1.0), "bolt_m5x25_hex": (8.0, 3.5), "screw_m3x12_flat": (6.0, 1.86), "setscrew_m3x": (3.0, None), "setscrew_m4x": (4.0, None), "spring_friction_turn": (6.93, None), "spring_friction_tilt": (8.4, None), "ptfe": (0.09, None), "cap_100u": (8.0, None), "insert_m3": (None, None)}


def sizes():
    """Every fastener and spring drawn at least as large as the real one; true flat head in its countersink; bolt head under the carriers."""
    it, mo, _ = load()
    bad = 0
    for f in sorted({i["file"] for i in it if i["group"].startswith("motor_stand") and i["kind"] == "bought"}):
        n = f.split("/")[-1][:-4]
        if n.startswith(("motor_", "switch_", "tic_", "module_", "pi4")):
            continue
        k = max((q for q in STD if n.startswith(q)), key=len, default=None)
        if k is None:
            bad += 1
            print(f"{n}: no standard size listed  BAD")
            continue
        w, h = STD[k]
        m = solid(f)
        b = m.bounding_box()
        dw = min(b[3] - b[0], b[4] - b[1])
        core = {"2": 2, "3": 3, "4": 4, "5": 5}.get(n.split("_m")[1][0], 0) if "_m" in n else 0
        core = 2.5 if "m2.5" in n else core
        dh = b[5] - b[2]
        if h and n.startswith(("screw", "bolt")):            # head height: down to where only the shank is left
            z = b[5]
            while m.slice(z - 0.02).area() > math.pi * (core / 2 + 0.06)**2 and z > b[2]:
                z -= 0.02
            dh = b[5] - z
        ok = (w is None or dw >= w - 0.06) and (h is None or dh >= h - 0.1)
        bad += not ok
        print(f"{n:22s} drawn {dw:.2f} wide {dh:.2f} high, real {w} x {h} {'ok' if ok else 'BAD'}")
    S = posed(it, mo, {})
    for i in it:
        if "m3x12_flat" in i["file"]:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
            c = mf.Manifold.cylinder(1.86, 1.5, 3.36, 48).transform((m @ T(0, 0, -1.86))[:3, :])
            v = (c ^ S["ms_sector"]).volume()
            bad += v > 0.02
            print(f"{i['id']}: sharp edged head 6.72 x 1.86 in the sector, overlap {v:.3f} mm3")
    head = S["ms_table_bolt"].bounding_box()[5]
    g = min((q.bounding_box()[2] - head for k, q in S.items() if k.startswith("carrier")), default=9)
    bad += g < 0.5
    print(f"M5 bolt head {g:.2f} mm below the carrier")
    print("bad sizes:", bad)


def seats():
    """Everything that is tightened or lies on something really touches it: move each part 0.1 mm toward its seat and look for new overlap."""
    it, mo, _ = load()
    S = posed(it, mo, {})
    I = {i["id"]: i for i in it}
    up, side = np.array([0, 0, 1.0]), cm.STAND[:3, 1]
    jobs = [(["ms_table"], -up, ["ms_tilt_plate"]), (["ms_sector"], -side, ["ms_tilt_plate"]), (["ms_tilt_plate", "ms_sector"], -side, ["ms_cheek_film"]), (["ms_cheek_film"], -side, ["ms_base"]), (["ms_friction_pad"], -side, ["ms_sector"]), (["ms_base"], -up, None),
            (["ms_friction_spring"], -side, ["ms_friction_pad"]), (["ms_friction_spring"], side, ["ms_friction_disc"]), (["ms_friction_disc"], side, ["ms_friction_setscrew"]), (["ms_friction_nut"], side, ["ms_base"]),
            (["ms_table_washer"], up, ["ms_tilt_plate"]), (["ms_table_spring"], up, ["ms_table_washer"]), (["ms_table_spring"], -up, ["ms_table_collar"]), (["ms_table_bolt"], -up, ["ms_table"])]
    jobs += [([f"ms_pi_cover_nut_{n}"], up, ["ms_pi_box"]) for n in (1, 2, 3)] + [([q], np.array(I[q]["rot"])[:, 2] * s, [on]) for q, s, on in (("ms_tilt_pinion_nut", 1, "ms_tilt_pinion"), ("ms_turn_pinion_nut", 1, "ms_turn_pinion"), ("ms_table_lock_nut", 1, "ms_table"))]
    for k, i in I.items():
        if k in ("ms_tilt_pinion_nut", "ms_turn_pinion_nut", "ms_table_lock_nut") or k.startswith("ms_pi_cover_nut"):
            continue
        if k.startswith(("ms_", "tic_3", "tic_4")) and "setscrew" not in k and "insert" not in k and ("screw" in k or "nut" in k or "lock_washer" in k) and k not in ("ms_friction_nut",):
            jobs.append(([k], -np.array(i["rot"])[:, 2] * (-1 if "nut" in k else 1), None))
    bad = 0
    for own, d, on in jobs:
        best = 0, ""
        for a in own:
            for b in on or [q for q in S if q not in own]:
                for sg in (1, -1) if "nut" in a and on is None else (1,):     # a nut may be drawn either way round
                    v = (S[a].translate(tuple(0.1 * sg * d)) ^ S[b]).volume() - (S[a] ^ S[b]).volume()
                    best = max(best, (v, b))
        ok = best[0] > 0.02
        bad += not ok
        if not ok or on:
            print(f"{own[0]:22s} {'on ' + best[1] if ok else 'touches nothing  BAD'}")
    print(f"{len(jobs)} seats, {bad} open")


def friction():
    """Both friction springs: length for the wanted friction over the assumed range of the coefficient, what is left after creep against gravity, the travel there is, and the maker's shortest length."""
    fr, bad = cm.FR, 0
    for a, reff, wmax in (("tilt", 2 * fr.r_tilt, cm.FU.nut - 1.6 - cm.FU.body), ("turn", fr.r_turn, fr.spring_turn_free)):
        g = {k: getattr(fr, f"spring_{a}_{k}") for k in ("free", "rate", "min", "len")}
        want, grav = getattr(fr, f"{a}_nmm"), GRAV[a]
        for mu in getattr(fr, f"mu_{a}"):
            F = want / mu / reff
            ln = g["free"] - F / g["rate"]
            left = want * (1 - fr.creep * g["rate"] / F)
            ok = g["min"] - 0.05 <= ln <= wmax and left >= fr.margin * grav
            bad += not ok
            print(f"{a}: coefficient {mu}: spring force {F:.1f} N, spring {ln:.1f} mm long (possible {g['min']} to {wmax:.1f}), friction {want} N mm, after {fr.creep} mm of creep {left:.0f}, gravity {grav}: {left / grav:.2f} times  {'ok' if ok else 'BAD'}")
        mu = 0.1 if a == "tilt" else 0.3
        ln = g["free"] - want / mu / reff / g["rate"]
        bad += abs(ln - g["len"]) > 0.15
        print(f"{a}: drawn spring length {g['len']}, calculated {ln:.2f} at {mu}; 1 mm of screw changes the friction by {g['rate'] * mu * reff:.0f} N mm")
    print("bad:", bad)


GRAV = {"tilt": 102, "turn": 42}                             # largest gravity moments from "load", N mm


def collars():
    """Room on both motor shafts for a collar with a captured M3 nut in place of the tapped plastic: a ring of 8.6 mm radius on the motor side of the teeth."""
    it, mo, _ = load()
    for q, g, ax in (("ms_tilt_pinion", "ms_sector", "tilt"), ("ms_turn_pinion", "ms_table", "turn")):
        i = next(v for v in it if v["id"] == q)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
        best = 0
        for ln in np.arange(1, 14, 0.25):
            c = (mf.Manifold.cylinder(ln, 8.6, 8.6, 64) - mf.Manifold.cylinder(ln + 2, 2.6, 2.6, 32).translate((0, 0, -1)))
            ok = True
            for v in ((-3, 0, 30, 55, 58) if ax == "tilt" else range(0, 360, 45)):
                S = posed(it, mo, {ax: v})
                w = c.transform((chain("tilt", mo, {}) @ m)[:3, :])
                ok = ok and all(not touch(w, s, 0.4) for k, s in S.items() if not k.startswith(q) and k != q.replace("pinion", "motor"))
            if not ok:
                break
            best = ln
        print(f"{q}: a collar of 8.6 mm radius of {cm.HUB} mm is built, up to {best} mm fits beside the {g[3:]}, 0.4 mm clear all round {'ok' if best >= cm.HUB else 'TOO SHORT for a captured M3 nut'}")


MATE = {"ms_pi_screw": "ms_pi_box", "ms_pi_cover_screw": "ms_pi_cover_nut", "ms_base_screw": "stage_top", "ms_tilt_motor_screw": "ms_tilt_motor", "ms_turn_motor_screw": "ms_turn_motor", "ms_tilt_switch_screw": "ms_tilt_switch_nut", "ms_turn_switch_screw": "ms_turn_switch_nut",
        "ms_sector_screw": "ms_sector_nut", "ms_lock_screw": "ms_lock_nut", "ms_table_bolt": "ms_table_nut", "ms_friction_setscrew": "ms_friction_nut", "ms_table_setscrew": "ms_table_lock_nut", "ms_lid_screw": "lid_insert", "tic_3_screw": "ms_driver_box",
        "tic_4_screw": "ms_driver_box", "ms_tilt_pinion_setscrew": "ms_tilt_pinion_nut", "ms_turn_pinion_setscrew": "ms_turn_pinion_nut"}
NEED = {"ms_base_screw": 4.0, "ms_tilt_motor_screw": 2.0, "ms_turn_motor_screw": 3.0}


def threads():
    """Length of screw inside its nut or tapped hole; tip against the hole bottom; screw axis against hole axis."""
    it, mo, _ = load()
    S = posed(it, mo, {})
    I = {i["id"]: i for i in it}
    bad = 0
    for k in [q for q in S if ("screw" in q or "bolt" in q) and ("ms_" in q or q.startswith(("tic_3", "tic_4")))]:
        stem, num = k.rsplit("_", 1) if k[-1].isdigit() and k[-2] == "_" else (k, "")
        mate = MATE[stem]
        mate = mate if mate in S else f"{mate}_{num}"
        ax = np.array(I[k]["rot"])[:, 2]
        Rk = trimesh.geometry.align_vectors(ax, [0, 0, 1])[:3]
        a, b = S[k].transform(Rk), S[mate].transform(Rk)
        d = {"screw_m2": 2, "screw_m3": 3, "screw_m4": 4, "setscrew_m4": 4, "screw_m5": 5, "bolt_m5": 5, "setscrew": 3}
        dia = 2.5 if "m2.5" in I[k]["file"] else next(v for s, v in d.items() if s in I[k]["file"])
        A = np.array(a.bounding_box())
        c = (A[:2] + A[3:5]) / 2
        # slices: a thin ring just outside the thread core must be solid in the mate
        z, n = np.arange(A[2] + 0.1, A[5], 0.2), 0
        for h in z:
            sl = mf.Manifold.cylinder(0.05, dia / 2 + 0.35, dia / 2 + 0.35, 24).translate((*c, h)) - mf.Manifold.cylinder(1, dia / 2 + 0.05, dia / 2 + 0.05, 24).translate((*c, h - 0.3))
            tip = mf.Manifold.cylinder(0.05, dia / 2 * 0.5, dia / 2 * 0.5, 12).translate((*c, h)) if "setscrew" in k else mf.Manifold.cylinder(0.05, dia / 2 * 0.98, dia / 2 * 0.98, 24).translate((*c, h))
            inside = (tip ^ a).volume() > 0.5 * tip.volume() or "setscrew" in k
            n += inside and (sl ^ b).volume() > 0.8 * sl.volume()
        eng = n * 0.2
        need = NEED.get(stem, {2: 1.6, 3: 2.2, 4: 3.2, 5: 4.0, 2.5: 2.0}[dia])
        if stem.startswith("tic"):
            need = 2.0
        bad += eng < need - 0.25
        print(f"{k:28s} {I[k]['file'].split('/')[-1][:-4]:20s} in {mate:22s} {eng:.1f} mm, needs {need}{'' if eng >= need - 0.25 else '  SHORT'}")
    print("short:", bad)


GT, GU = list(range(10, 56, 5)), list(range(0, 360, 15))
GS, GM = [-37, -27, -18, -9, 0, 9, 18, 27, 37], [2, 3, 4, 5]
LENS_GAP, PART_GAP = 3.0, 1.0
OFF = cm.Q.base.offset_y
BELOW = Z_TOP + 14.0                                         # what turns can only meet the base, the stage and its drives when part of it is lower than this; above the table the tilting parts and the lens are checked separately


def lead_spheres(ti, x=0, y=0):
    """Both cable runs as balls: the swinging bundle and the switch lead on the tilting plate."""
    mo = json.loads((ROOT / "cad/motions_motor_stand.json").read_text())["motions"]
    M = chain("x", mo, {"x": x, "y": y}) @ STAND
    M2 = chain("tilt", mo, {"x": x, "y": y, "tilt": ti}) @ cm.PT
    p = [(M @ np.array([*q, 1]))[:3] for q in cm.swing_lead(ti)[2:-2:2]]
    q = [(M2 @ np.array([*(np.array(a) + (np.array(b) - a) * w), 1]))[:3] for a, b in zip(cm.SW_LEAD, cm.SW_LEAD[1:]) for w in (0, 0.33, 0.67)]
    return [mf.Manifold.sphere(cm.LEAD_D / 2, 12).translate(tuple(v)) for v in p] + [mf.Manifold.sphere(1.25, 10).translate(tuple(v)) for v in q]


def stage_side(fix, d):
    """The fixed parts that are not the stand, moved by -d along project Y: the same as the base bolted d further toward +Y with the lens still over the tilt axis."""
    own = {i["id"] for i in fix if i["group"] == "motor_stand"}
    return lambda S: {k: q if k in own else q.translate((0, -d, 0)) for k, q in S.items()}


def shapes():
    """Fingerprint of everything the list of refused poses depends on."""
    h = hashlib.sha256(repr((GT, GU, GS, GM, LENS_GAP, PART_GAP, OFF, P.optics, cm.SW_LEAD, cm.LEAD_L)).encode())
    for q in ("manifest_motor_stand", "motions_motor_stand", "manifest_printed"):
        t = (ROOT / f"cad/{q}.json").read_text()
        h.update(t.encode())
    for f in sorted({i["file"] for k in ("osfp", "qsfp") for i in load(k)[0]}):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def table_poses(kind, *tilts):
    """Refused poses and lens gaps of one carrier at the given tilts, kept in logs/table_poses for table_rows."""
    r, top = P.optics.mpe_barrel_d / 2, {"osfp": 37, "qsfp": 30}[kind]
    cx, cy, cz = CAR[0, 3], CAR[1, 3], cm.PT[2, 3] + cm.TOP
    mark = shapes()
    it, mo, _ = load(kind)
    L = level(it, mo)
    big = [i for i in it if not any(w in i["id"] for w in ("nut", "washer", "spring", "collar"))]   # the friction collar runs between the cheeks, 0.8 clear
    tur = [i for i in big if i["id"] in L["turn"] + L["slide"]]
    til = [i for i in big if i["id"] in L["tilt"]]
    fix = [i for i in big if i["id"] in L["fixed"]]
    for ti in [int(t) for t in tilts]:
        out = []                                             # turn, slide, magnification, lens gap, "lens", "base" or ""
        lens = {m: mf.Manifold.cylinder(74, r, r, 64).translate((cx, cy, cz + P.optics.mpe_wd[m])) for m in GM}
        St = posed(til, mo, {"tilt": ti})
        lead = lead_spheres(ti)
        base = {m: min(q.min_gap(lens[m], 40) for q in [*St.values(), *lead]) for m in GM}
        F = {xy: stage_side(fix, OFF)(posed(fix, mo, {"x": xy[0], "y": xy[1]})) for xy in XYC}
        for s in GS:
            s2 = max(-top, min(top, s))
            for tu in GU:
                S0 = posed(tur, mo, {"tilt": ti, "turn": tu, "slide": s2})
                bad = any(touch(a, b, PART_GAP) for a in S0.values() for b in lead)
                low = min(q.bounding_box()[2] for q in S0.values()) < BELOW or bad
                for xy in XYC if low and not bad else ():
                    S = S0 if xy == (0, 0) else posed(tur, mo, {"tilt": ti, "turn": tu, "slide": s2, "x": xy[0], "y": xy[1]})
                    for a in S.values():
                        bad = bad or any(touch(a, q, PART_GAP) for q in F[xy].values())
                    if bad:
                        break
                for m in GM:
                    g = min(base[m], *(q.min_gap(lens[m], 40) for q in S0.values()))
                    out.append((tu, s, m, g, "lens" if g < LENS_GAP else "base" if bad else ""))
        d = ROOT / "logs/table_poses"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{kind}_{ti}.json").write_text(json.dumps({"shapes": mark, "poses": out}))
        print(kind, "tilt", ti, "done,", sum(bool(q[4]) for q in out), "refused", flush=True)


def table_rows():
    """Forbidden poses: both carriers, tilt x turn x slide x magnification. Prints the rows for config/motor_stand.yaml and the smallest gaps left. Uses the parts table_poses has made for these very shapes and makes the missing ones."""
    hit, gaps, mark = {}, {}, shapes()                       # (tilt, turn, slide, mag) -> "lens" or "base"
    for kind in ("osfp", "qsfp"):
        for ti in GT:
            f = ROOT / f"logs/table_poses/{kind}_{ti}.json"
            if not f.exists() or json.loads(f.read_text())["shapes"] != mark:
                table_poses(kind, ti)
            for tu, s, m, g, why in json.loads(f.read_text())["poses"]:
                k = (ti, tu, s, m)
                gaps[k] = min(g, gaps.get(k, 99))
                if why and hit.get(k) != "lens":
                    hit[k] = why
    rows = cover(hit)
    n = len(GT) * len(GU) * len(GS) * len(GM)
    free = {k: g for k, g in gaps.items() if not any(within(q, k) for q in rows)}
    print(f"{len(hit)} of {n} sampled poses refused by the shapes, {n - len(free)} by the {len(rows)} rows")
    for lo, hi in ((10, 30), (35, 45), (50, 55)):
        print(f"smallest lens gap over the allowed samples, tilt {lo} to {hi}: {min(g for k, g in free.items() if lo <= k[0] <= hi):.1f}")
    print(f"made for a base offset of {OFF} mm along project Y")
    f = lambda v: "null" if v is None else f"{v:g}"
    why = {"lens": "module or carrier end meets the lens", "base": "carrier meets the stand base, stage or its motor"}
    out = ['  - {tilt: [55, null], why: "beyond the checked range"}']
    for q in rows:
        out.append("  - {" + ", ".join(f"{k}: [{f(q[k][0])}, {f(q[k][1])}]" for k in ("tilt", "turn", "slide", "magnification") if k in q) + f', why: "{why[q["why"]]}"}}')
    y = ROOT / "config/motor_stand.yaml"                     # the list is the last part of the file; it always goes in together with the offset it was made for
    t = y.read_text()
    head, basis = t[:t.index("forbidden_basis:")], t[t.index("forbidden_basis:"):t.index("\nforbidden:\n")]
    head = "".join(v for v in head.splitlines(True) if not v.startswith("forbidden_base_offset_y:"))
    y.write_text(head + f'forbidden_base_offset_y: {{v: {OFF:g}, basis: "the base offset this list was made for, mm; written by table_rows together with the list"}}\n' + basis + "\nforbidden:\n" + "\n".join(out) + "\n")
    print("\n".join(out))


def base_shift():
    """Which base offsets the list in config/motor_stand.yaml covers: every allowed sample again with the base moved in its slots. Reports clearance under 1 mm and real contact."""
    rows, lim = cm.RAW["forbidden"], P.stand.slot_y
    off = [d for d in np.arange(-lim, lim + 0.1, 1.0)]
    near, touchs = {d: [] for d in off}, {d: [] for d in off}
    for kind, top in (("osfp", 37), ("qsfp", 30)):
        it, mo, _ = load(kind)
        L = level(it, mo)
        big = [i for i in it if not any(w in i["id"] for w in ("nut", "washer", "spring", "collar"))]   # the friction collar runs between the cheeks, 0.8 clear
        tur, fix = [i for i in big if i["id"] in L["turn"] + L["slide"]], [i for i in big if i["id"] in L["fixed"] and i["group"] != "motor_stand"]
        F = {xy: [q for q in posed(fix, mo, {"x": xy[0], "y": xy[1]}).values()] for xy in XYC}
        for ti in GT:
            for s in GS:
                s2 = max(-top, min(top, s))
                for tu in GU:
                    if all(any(within(q, (ti, tu, s, m)) for q in rows) for m in GM):
                        continue                             # refused at every magnification
                    S0 = posed(tur, mo, {"tilt": ti, "turn": tu, "slide": s2})
                    if min(q.bounding_box()[2] for q in S0.values()) > BELOW:
                        continue
                    key = (kind, ti, tu, s2)
                    for xy in XYC:
                        S = posed(tur, mo, {"tilt": ti, "turn": tu, "slide": s2, "x": xy[0], "y": xy[1]})
                        for a in S.values():
                            A = a.bounding_box()
                            for q in F[xy]:
                                B = q.bounding_box()
                                if any(A[k] - m > B[k + 3] or B[k] - m > A[k + 3] for k, m in ((0, 1), (1, 1 + lim), (2, 1))):
                                    continue
                                for d in off:
                                    b = a.translate((0, float(d), 0))
                                    if key not in touchs[d] and touch(b, q, PART_GAP):
                                        near[d].append(key)
                                        if (b ^ q).volume() > 0.05:
                                            touchs[d].append(key)
        print(kind, "done", flush=True)
    for d in off:
        print(f"base offset {d:+.0f} mm: {len(set(near[d]))} allowed poses with under 1 mm, {len(set(touchs[d]))} with contact {sorted(set(touchs[d]))[:2]}", flush=True)


def within(q, k):
    for name, v in zip(("tilt", "turn", "slide", "magnification"), k):
        lo, hi = q.get(name, (None, None))
        if name == "turn" and name in q:
            if not 0 < (v - lo) % 360 < hi - lo:
                return False
        elif not ((lo is None or v > lo) and (hi is None or v < hi)):
            return False
    return True


def cover(hit):
    """Few boxes, largest first, whose inside holds only refused samples and whose ends are the next sample outside."""
    nt, nu, ns, nm = len(GT), len(GU), len(GS), len(GM)
    H = np.zeros((nt, 2 * nu, ns, nm), bool)                 # turn doubled, so that intervals may cross 360
    for t, u, sl, m in hit:
        for w in (0, nu):
            H[GT.index(t), GU.index(u) + w, GS.index(sl), GM.index(m)] = True
    cand = []
    for t in range(nt - 1):                                  # inside: samples after t
        for u in range(nu):
            for w in range(2, nu + 1):                       # inside: u + 1 .. u + w - 1
                if not H[-1, u + 1:u + w].any((1, 2)).all():
                    break
                for a in range(-1, ns):
                    for b in range(a + 2, ns + 1):           # inside: a + 1 .. b - 1
                        for m in range(-1, nm - 1):
                            if H[t + 1:, u + 1:u + w, a + 1:b, m + 1:].all():
                                cand.append((t, u, w, a, b, m))
    full = {why: {(GT.index(t), GU.index(u), GS.index(sl), GM.index(m)) for (t, u, sl, m), v in hit.items() if v == why} for why in ("lens", "base")}
    cells = lambda c: {(i, j % nu, k, q) for i in range(c[0] + 1, nt) for j in range(c[1] + 1, c[1] + c[2]) for k in range(c[3] + 1, c[4]) for q in range(c[5] + 1, nm)}
    size = lambda c: (nt - 1 - c[0]) * (c[2] - 1) * (c[4] - c[3] - 1) * (nm - 1 - c[5])
    cand = [(c, cells(c)) for c in sorted(set(cand), key=size, reverse=True)[:60000]]
    out, done = [], set()
    for why, todo in full.items():
        todo = todo - done
        while todo:
            c, inn = max(cand, key=lambda v: len(v[1] & todo))
            assert inn & todo, "a refused pose is not covered"
            todo -= inn
            done |= inn
            t, u, w, a, b, m = c
            lo = GU[u] - 360 if GU[u] + 15 * w > 360 else GU[u]
            q = {"tilt": (GT[t], None), "turn": (lo, lo + 15 * w), "slide": (GS[a] if a >= 0 else None, GS[b] if b < ns else None),
                 "magnification": (GM[m] if m >= 0 else None, None), "why": why}
            q = {k: v for k, v in q.items() if v != (None, None)}
            for p in out:                                    # two rows that only meet at one turn angle become one
                if {**p, "turn": 0} == {**q, "turn": 0} and (p["turn"][1] == q["turn"][0] or q["turn"][1] == p["turn"][0]):
                    p["turn"] = (min(p["turn"][0], q["turn"][0]), max(p["turn"][1], q["turn"][1]))
                    break
            else:
                out.append(q)
    return out


def travel():
    """What rides on the stage top (base, motors, switch, cables) against everything that does not, at 9 stage positions out to the hard ends, tilt 0, 30 and 55."""
    it, mo, _ = load()
    def rides(i):
        f = i["follows"]
        while f and f != "x":
            f = mo[f]["parent"]
        return f == "x"
    mine, rest = [i for i in it if rides(i) and (i["id"].startswith("ms_") or "osfp" in i["id"])], [i for i in it if not rides(i)]
    worst, who = 20.0, ""
    for x in (-12.5, 0, 12.5):
        for y in (-12.5, 0, 12.5):
            A = posed(mine, mo, {"x": x, "y": y})
            B = posed(rest, mo, {"x": x, "y": y})
            for ti in (0, 30, 55):
                A = posed(mine, mo, {"x": x, "y": y, "tilt": ti}) | {f"cable {n}": q for n, q in enumerate(lead_spheres(ti, x, y))}
                for a, p in A.items():
                    if ti and a.startswith(("ms_base", "ms_tilt_motor", "ms_tilt_switch", "stage")):
                        continue
                    if a.startswith("stage"):
                        continue
                    for b, q in B.items():
                        if touch(p, q, worst):
                            worst, who = p.min_gap(q, worst + 1), f"{a} from {b} at x {x} y {y} tilt {ti}"
    print(f"nearest {worst:.2f} mm: {who}")


def light_option():
    """Study only, not part of the design: how tall a small light could stand on the turntable, beside the module. Block 6 deep, 24 wide, outer face at radius 40."""
    it, mo, _ = load()
    r = P.optics.mpe_barrel_d / 2
    cx, cy, cz = CAR[0, 3], CAR[1, 3], cm.PT[2, 3] + cm.TOP
    top = cm.TOP - cm.GAP                                    # tilt axis height in the table frame
    fix = [i for i in it if i["follows"] in ("tilt", "x", "ms_turn_pinion", "ms_tilt_pinion")]
    for m in (2, 3, 4, 5):
        lens = mf.Manifold.cylinder(74, r, r, 64).translate((cx, cy, cz + P.optics.mpe_wd[m]))
        row = []
        for lim in (30, 45, 55):
            h = 0
            for h2 in range(1, 61):
                b = mf.Manifold.cube((24, 6, 4 + h2)).translate((-12, 34, top - 4)).transform(cm.TT[:3, :])
                ok = all(b.transform(chain("turn", mo, {"tilt": ti, "turn": tu})[:3, :]).min_gap(lens, 9) >= LENS_GAP for ti in range(0, lim + 1, 5) for tu in range(0, 360, 15))
                if not ok:
                    break
                h = h2
            row.append(f"tilt to {lim}: {h}{' or more' if h == 60 else ''}")
        print(f"{m}x, light may reach this many mm above the board top, all turn angles, {LENS_GAP} mm from the lens: " + ", ".join(row), flush=True)
    b = mf.Manifold.cube((24, 6, top + 10 - 9)).translate((-12, 34, 9)).transform(cm.TT[:3, :])
    near = 20.0, ""
    for ti in range(0, 56, 5):
        S = posed(fix, mo, {"tilt": ti})
        for tu in range(0, 360, 15):
            c = b.transform(chain("turn", mo, {"tilt": ti, "turn": tu})[:3, :])
            for k, q in S.items():
                if touch(c, q, near[0]):
                    near = c.min_gap(q, 21), f"{k} at tilt {ti} turn {tu}"
    print(f"block from 9 above the table bottom up to 10 above the board: nearest other part {near[0]:.1f} mm, {near[1]}")


def rig():
    """The moving stand, its motors and cables against the photographed macro stand (cad/manifest_rig.json), lens and camera excepted (see optics)."""
    it, mo, _ = load()
    raw = [i for i in json.loads((ROOT / "cad/manifest_rig.json").read_text()) if i.get("group") in ("stand", "rail_fixed") and "cable" not in i["id"]]
    F = {}
    for i in raw:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
        F[i["id"]] = solid(i["file"]).transform(m[:3, :])
    mine = [i for i in it if i["group"].startswith("motor_stand") or "osfp" in i["id"]]
    for sl in (-37, 0, 37):
        worst, who = 60.0, ""
        for ti in (0, 15, 30, 45, 55):
            for tu in range(0, 360, 30):
                for x, y in XYC:
                    S = posed(mine, mo, {"x": x, "y": y, "tilt": ti, "turn": tu, "slide": sl})
                    S.update({f"cable {n}": q for n, q in enumerate(lead_spheres(ti, x, y))})
                    for a, p in S.items():
                        for b, q in F.items():
                            if touch(p, q, worst) and not ("driver_box" in a or "tic" in a or "lid" in a):
                                worst, who = p.min_gap(q, worst + 1), f"{a} from {b} at tilt {ti} turn {tu} x {x} y {y}"
        print(f"slide {sl:+d}: nearest {worst:.1f} mm, {who}", flush=True)
    S = posed([i for i in mine if i["group"] == "motor_stand_controller"], mo, {})
    print("controller:", min((p.min_gap(q, 60), a, b) for a, p in S.items() for b, q in F.items()))


def cables():
    """Room for the plugs of the controller stack, both versions: USB A plugs 45 long behind the Pi, USB-C 30 and Micro-B 35 long beside the boxes. Against the photographed rig, the machine and the moving module."""
    import cad_drive as dr
    F = {}
    for i in json.loads((ROOT / "cad/manifest_rig.json").read_text()):
        if i.get("group") in ("stand", "rail_fixed") and "cable" not in i["id"]:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
            F["rig " + i["id"]] = solid(i["file"]).transform(m[:3, :])
    for name, (it, mo) in {"manual": ca.items_for("mpe"), "motor": load()[:2]}.items():
        pre = "ms_" if name == "motor" else ""
        plugs = {}
        for i in it:
            for n, c in enumerate(i.get("cable_exit", [])):
                if i["id"] == pre + "pi_board" or (i["id"] in ("controller_box", "ms_driver_box") and n >= 3):
                    d = 45 if n < 4 and "pi" in i["id"] else 30 if "pi" in i["id"] else 35
                    w = (16, 8) if "pi" in i["id"] and n < 4 else (12, 8)
                    plugs[f"{i['id']} plug {n + 1}"] = mf.Manifold.cube((w[0], w[1], d)).translate((-w[0] / 2, -w[1] / 2, 1)).transform((T(*c["pos"]) @ cm.zto(c["dir"], 90 if d != 45 else 0))[:3, :])
        assert len(plugs) == (9 if name == "motor" else 7), list(plugs)
        L = [i for i in it if not i["id"].startswith((pre + "pi_", "tic_"))]
        near = (40.0, "")
        for x, y in XYC:
            for sl in (-37, 0, 37):
                for ti in (0, 30, 55):
                    for tu in range(0, 360, 45) if ti or sl else (0,):
                        S = posed(L, mo, {"x": x, "y": y, "slide": sl, "tilt": ti, "turn": tu}) | F
                        for a, p in plugs.items():
                            for b, q in S.items():
                                if not (a.startswith(b)) and touch(p, q, near[0]):
                                    near = p.min_gap(q, near[0] + 1), f"{a} from {b} at x {x} y {y} slide {sl} tilt {ti} turn {tu}"
        print(f"{name}: nearest {near[0]:.1f} mm, {near[1]}", flush=True)
    assert dr


def seq():
    it, mo, raw = load()
    return it, mo, raw["sequence"]


def world(e, k, done, bench):
    """What is already there when k goes on: its own bench group, or the machine."""
    if not e["bench"]:
        return done
    base = ("ms_base", "ms_lock_nut", "ms_friction", "ms_cheek_film", "ms_tilt_switch", "ms_tilt_motor", "ms_tilt_pinion")
    g = base if k.startswith(base) and k != "ms_tilt_plate" else ("ms_tilt_plate", "ms_sector", "ms_turn_", "ms_table_nut", "ms_table_spring", "ms_table_washer", "ms_table_collar", "ms_table")
    host = "ms_base" if g is base else "ms_tilt_plate"
    if k == "ms_table_bolt":
        return {"ms_table", "ms_table_lock_nut"}
    if k.startswith("ms_turn_pinion"):
        host = "ms_turn_motor"
        return {host} | {q for q in bench if q.startswith("ms_turn_pinion")}
    if k.startswith("ms_tilt_pinion") and not e["carry"]:
        return {"ms_tilt_motor"} | {q for q in bench if q.startswith("ms_tilt_pinion")}
    return {host} | {q for q in bench if q.startswith(g)}


def order():
    old, ca.TOL = ca.TOL, 0.02
    order_()
    ca.TOL = old


def order_():
    """Move every part along its assembly path in 0.25 mm steps near its seat, 1 mm further out, against what is already in place."""
    it, mo, sq = seq()
    mine = {q for e in sq for q in e["ids"]}
    done, bench, bad = {i["id"] for i in it if i["id"] not in mine}, set(), 0
    for e in sq:
        d, S0 = np.array(e["move"]), posed(it, mo, e.get("pose", {}))
        rest = (world(e, e["ids"][0], done, bench)) - set(e["ids"])
        far, hit = float(np.linalg.norm(d)), {}
        if "ms_friction_spring" in e["ids"]:                 # goes in squeezed to 13.5 mm, its outer end first
            i = next(q for q in it if q["id"] == "ms_friction_spring")
            m = np.column_stack([np.array(i["rot"]), i["pos"]])
            f = 13.5 / cm.FR.spring_tilt_len
            S0["ms_friction_spring"] = solid(i["file"]).scale((1, 1, f)).translate((0, 0, 13.5 / f - 13.5)).transform(m)
        for at in [*np.arange(0, min(8, far), 0.25), *np.arange(8, far, 1.0), far]:   # fine steps near the seat, 0.02 mm3 counts
            S = {q: S0[q].translate(tuple(d * at / far)) for q in e["ids"]}
            S.update({q: S0[q] for q in rest})
            for v, a, b in clashes(S, [(a, b) for a in e["ids"] for b in rest]):
                if v > hit.get((a, b), (0,))[0]:
                    hit[(a, b)] = (v, round(float(at), 2))
        bad += bool(hit)
        print(f"{e['n']:2d} {e['text'][:88]:88s} {'clear' if not hit else ''}", flush=True)
        for (a, b), (v, at) in list(hit.items())[:8]:
            print(f"      {a} hits {b}: {v} mm3 at {at} mm out")
        (bench if e["bench"] else done).update(e["ids"])
    print("steps with a clash:", bad)


def keys():
    """A straight hex key, 50 mm long, on every socket screw when it is tightened."""
    it, mo, sq = seq()
    af = {"setscrew_m4": 2.0, "m2x": 1.5, "m2.5": 2.0, "m3x12_flat": 2.0, "setscrew": 1.5, "m3": 2.5, "m4": 3.0, "m5": 3.0}
    I = {i["id"]: i for i in it}
    mine = {q for e in sq for q in e["ids"]}
    done, bench, bad, n = {i["id"] for i in it if i["id"] not in mine}, set(), 0, 0
    for e in sq:
        (bench if e["bench"] else done).update(e["ids"])
        for k in [q for q in e["ids"] if "screw" in q and not (e["carry"])]:
            S = posed(it, mo, e.get("pose", {}))
            w = next(v for s, v in af.items() if s in I[k]["file"])
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = I[k]["rot"], I[k]["pos"]
            top = 0.05 if "setscrew" in I[k]["file"] or "flat" in I[k]["file"] else {"m2x": 2.0, "m2.": 2.5, "m3x": 3.0, "m4x": 4.0}[I[k]["file"].split("screw_")[1][:3]] + 0.05
            key = mf.Manifold.cylinder(50, w * 0.58, w * 0.58, 16).transform((m @ T(0, 0, top))[:3, :])
            near = [q for q in world(e, k, done, bench) | set(e["ids"]) if q != k]
            hit = [(round((key ^ S[q]).volume(), 1), q) for q in near if (key ^ S[q]).volume() > TOL]
            n += 1
            bad += bool(hit)
            if hit:
                print(f"step {e['n']} {k}: key blocked by {hit[:3]}")
    S = posed(it, mo, {"tilt": 0})                           # screws he uses later, stand complete
    for k in ("ms_lock_screw_1", "ms_lock_screw_2", "ms_friction_setscrew", "ms_table_setscrew", "ms_tilt_switch_screw_1", "ms_tilt_switch_screw_2"):
        free = []
        for ti in range(0, 56, 5):
            S = posed(it, mo, {"tilt": ti})
            M = chain(I[k]["follows"], mo, {"tilt": ti})
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = I[k]["rot"], I[k]["pos"]
            top = {"ms_lock": 4.05, "ms_tabl": 0.05, "ms_fric": 0.05, "ms_tilt": 2.05}[k[:7]]
            w = {"ms_lock": 3.0, "ms_tabl": 1.5, "ms_fric": 2.0, "ms_tilt": 1.5}[k[:7]]
            key = mf.Manifold.cylinder(50, w * 0.58, w * 0.58, 16).transform((M @ m @ T(0, 0, top))[:3, :])
            if not any((key ^ s).volume() > TOL for q, s in S.items() if q != k):
                free.append(ti)
        print(f"complete stand, {k}: key free at tilt {free}")
    row = {}                                                 # 2 mm key in the turn friction collar, any direction, table turned to bring a hole there
    for ti in range(0, 56, 5):
        S = posed(it, mo, {"tilt": ti})
        for ph in range(0, 360, 10):
            m = chain("tilt", mo, {"tilt": ti}) @ cm.PT @ T(0, 0, cm.Z_COL - 3.4) @ R((0, 0, 1), ph) @ T(5.0, 0, 0) @ cm.zto((1, 0, 0))
            key = mf.Manifold.cylinder(50, 1.16, 1.16, 16).transform(m[:3, :])
            if not any((key ^ s).volume() > TOL for q, s in S.items() if q not in ("ms_table_collar", "ms_table_nut")):
                row.setdefault(ti, []).append(ph)
    print("turn friction collar, free key directions in degrees from the low end:", row or "NONE")
    bad += not row
    print(f"{n} screws, {bad} without key room")


def masses(kind):
    it, mo, _ = load(kind)
    rho = json.loads((ROOT / "cad/motor_stand/slicer.json").read_text())["g_per_cm3"]
    S, mass, cen = posed(it, mo, {}), {}, {}
    for i in it:
        k = i["id"]
        if i["group"] != "motor_stand" and kind not in k:
            continue
        g = 200.0 if k == "ms_tilt_motor" else 140.0 if k == "ms_turn_motor" else 20.0 if k.startswith("module") and "board" in k else 80.0 if k.startswith("module") else 1.6 if k.endswith("_switch") else None
        q = S[k].to_mesh()
        mass[k] = g if g is not None else S[k].volume() / 1000 * (rho if i["kind"] == "printed" else 7.85)
        cen[k] = trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts).center_mass
    return it, mo, mass, cen


def lean():
    """Does the tilting plate stay flat on the far cheek? The weight sits beside the plate and tips it; the pad holds it. The center of pressure must stay inside the surface where plate and cheek touch.
    On top of the weight: the friction of pad and cheek, 14 mm apart, may push the center any way by 14 x coefficient; the weight may be carried at the sector side, 7 mm further out."""
    from scipy.spatial import ConvexHull
    inv = np.linalg.inv(cm.STAND)
    X = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]], float)
    face = lambda s, y: s.transform(inv[:3, :]).transform(X).slice(-y)
    fr, pad, cases, high = cm.FR, np.array(cm.PADP), [], 0.0
    for kind, sl in (("osfp", (-37, -18, 0, 18, 37)), ("qsfp", (-30, -15, 0, 15, 30))):
        it, mo, mass, cen = masses(kind)
        L = level(it, mo)
        film = posed([i for i in it if i["id"] == "ms_cheek_film"], mo, {})["ms_cheek_film"]
        fb = film.transform(inv[:3, :]).bounding_box()
        for ti in range(0, 56, 5):
            pl = posed([i for i in it if i["id"] == "ms_tilt_plate"], mo, {"tilt": ti})["ms_tilt_plate"]
            z = np.vstack([np.asarray(p) for p in (face(film, (fb[1] + fb[4]) / 2) ^ face(pl, -6.9)).to_polygons()])
            high = max(high, np.ptp(z[:, 1]))
            eq = ConvexHull(z).equations
            for tu in range(0, 360, 15):
                for s in sl:
                    M = W = 0.0
                    for k in ("slide", "turn", "tilt"):
                        f = inv @ chain(k, mo, {"tilt": ti, "turn": tu, "slide": s})
                        for q in L[k]:
                            if q in mass:
                                w = mass[q] * 9.81e-3
                                W, M = W + w, M - w * (f @ np.array([*cen[q], 1]))[1]
                    cases.append((eq, M, W, f"{kind} tilt {ti} turn {tu} slide {s}"))
    room = lambda eq, m, N, mu: -(eq[:, :2] @ (pad + np.array([0, m / N])) + eq[:, 2]).max() - 14 * mu
    out, bad = {}, 0
    for name, mus, layers in (("with the PTFE tape", fr.mu_tilt, 2), ("without tape, PLA on PLA", fr.mu_bare, 0)):
        for mu in mus:
            N = fr.tilt_nmm / mu / (2 * fr.r_tilt) - fr.creep * fr.spring_tilt_rate
            r = [min(room(eq, m, N, mu) for m in (M, M + 7 * W)) for eq, M, W, _ in cases]
            k = int(np.argmin(r))
            out[(layers, mu)] = n = sum(q < 0 for q in r)
            print(f"{name}, coefficient {mu}: pad {N:.1f} N after creep, {n} of {len(r)} poses lean, smallest reserve {r[k]:.1f} mm to the edge of the contact ({cases[k][3]}, side moment {cases[k][1]:.0f} N mm)")
    for d in (-fr.gap_error, 0, fr.gap_error):               # the pad follows the plate and the spring is set afterwards, so the force does not depend on the gap
        for name, play in (("with tape", 2 * fr.side_gap - fr.film + d), ("without tape", 2 * fr.side_gap + d)):
            a = play / high
            bad += play < 0.1
            print(f"gap printed {d:+.1f}: {name} play {play:.2f} mm{'' if play >= 0.1 else ' BAD, binds'}; if pushed over by hand the plate leans {math.degrees(a):.2f} deg at most, {a * 30:.2f} mm sideways at the tilt axis; pushed flat to the other cheek it moves {play:.2f} mm")
    ln = [fr.spring_tilt_free - fr.tilt_nmm / mu / (2 * fr.r_tilt) / fr.spring_tilt_rate for mu in fr.mu_tilt]
    room_ = cm.FU.nut - 1.6 - cm.FU.body
    print(f"spring at the wanted friction {min(ln):.1f} to {max(ln):.1f} long; room {room_ - fr.gap_error:.1f} to {room_ + fr.gap_error:.1f} over the printing error")
    bad += max(ln) > room_ - fr.gap_error + 0.05
    n = sum(n for (layers, _), n in out.items() if layers)
    bad += n
    print(f"poses that lean with the tape: {n} {'ok' if not bad else 'BAD'}")


def turning():
    """What turns on the stand, over every angle: the table and all that turns with it as bodies of revolution at every tilt; both pinions as bodies of revolution; the real switch bodies against the real table, plate and sector.
    1 mm to everything that does not turn with it, except where parts are meant to touch or run in each other."""
    it, mo, _ = load()
    L = level(it, mo)
    S0 = posed(it, mo, {})
    body0, _ = ca.split_switch()
    I = {i["id"]: np.column_stack([np.array(i["rot"]), i["pos"]]) for i in it}
    bad = 0

    def say(name, g, who, need):
        nonlocal bad
        ok = g >= need
        bad += not ok
        print(f"{name}: {'more than 3 mm' if not who else f'{-g:.2f} mm3 inside {who}' if g < 0 else f'{g:.2f} mm, {who}'}{'' if ok else f'  BAD, wants {need}'}", flush=True)
    tn = mo["turn"]
    under = lambda z: mf.Manifold.cube((400, 400, 400)).translate((-200, -200, z - 400))
    zc, zt = S0["ms_table_collar"].bounding_box()[2], S0["ms_table"].bounding_box()[2]
    E = {"collar, lock nut and bolt end under the plate": ca.envelope([S0["ms_table_collar"], S0["ms_table_nut"], S0["ms_table_bolt"] ^ under(zc)], tn["axis"], tn["point"], 0.2),
         "table teeth": ca.envelope([S0["ms_table"] ^ under(zt + 4.0)], tn["axis"], tn["point"], 0.2)}
    res = {k: (3.0, "") for k in E}
    for ti in np.arange(-3, 58.01, 1.0):
        M = chain("tilt", mo, {"tilt": ti})[:3, :]
        for k, e in E.items():
            skip = ("ms_turn_pinion",) if "collar" in k else ("ms_tilt_plate", "ms_turn_pinion", "ms_turn_switch", "ms_turn_motor")
            o = {q: S0[q] for q in L["fixed"] if q != "ms_tilt_switch"} | {"ms_tilt_switch body": body0.transform(I["ms_tilt_switch"])} | {q: S0[q].transform(M) for q in L["tilt"] if not q.startswith(skip)}
            g, who = ca.near(e.transform(M), o)
            if g < res[k][0]:
                res[k] = g, f"{who} at tilt {ti:.0f}"
    for k, (g, who) in res.items():
        say(f"{k}, every angle, tilt -3 to 58", g, who, 1.0)
    for q, g, ax in (("ms_tilt_pinion", "ms_sector", "tilt"), ("ms_turn_pinion", "ms_table", "turn")):
        ends = [S0[k] for k in S0 if k.startswith(q)]
        e, nut = ca.envelope(ends, mo[q]["axis"], mo[q]["point"], 0.2), ca.envelope([S0[q + "_nut"], S0[q + "_setscrew"]], mo[q]["axis"], mo[q]["point"], 0.2)
        r = (3.0, "")
        for ti in np.arange(-3, 58.01, 1.0) if ax == "tilt" else (0,):
            M = chain("tilt", mo, {"tilt": ti})[:3, :]
            o = {k: (S0[k].transform(M) if k in L["tilt"] else S0[k]) for k in L["fixed"] + L["tilt"] if not k.startswith(q) and k not in (g, q.replace("pinion", "motor"))}
            h, who = ca.near(e, o)
            r = min(r, (h, f"{who} at tilt {ti:.0f}" if who else ""))
        say(f"{q}, every angle", *r, 1.0)
        say(f"{q}, its nut and set screw to the tips of the {g[3:]}", *ca.near(nut, {g: ca.envelope([S0[g]], mo[ax]["axis"], mo[ax]["point"], 0.2)}), 0.3)
    # the table presses the lever of the turn switch 0.8 past its switching point: 0.3 to the body is meant
    for sw, ax, others, vals in (("ms_tilt_switch", "tilt", ("ms_tilt_plate", "ms_sector", *(f"ms_sector_nut_{n}" for n in (1, 2, 3, 4))), np.arange(-3, 58.01, 0.5)),
                                 ("ms_turn_switch", "turn", ("ms_table", "ms_table_collar", "ms_table_nut", "ms_table_spring", "ms_table_washer", "ms_table_bolt"), np.arange(0, 360, 1.0))):
        b, r = body0.transform(I[sw]), (3.0, "")
        for v in vals:
            M = chain(ax, mo, {ax: v})[:3, :]
            g, who = ca.near(b, {k: S0[k].transform(M) for k in others})
            r = min(r, (g, f"{who} at {ax} {v:.0f}" if who else ""))
        say(f"{sw} body", *r, 0.3)
    m = 0.0
    for g, q, ax, vals in (("ms_sector", "ms_tilt_pinion", "tilt", np.arange(-3, 58.01, 0.11)), ("ms_table", "ms_turn_pinion", "turn", np.arange(0, 360, 0.53))):
        sel = [i for i in it if i["id"].startswith(q) or i["id"] == g]
        for v in vals:
            S = posed(sel, mo, {ax: v})
            m = max([m] + [(S[k] ^ S[g]).volume() for k in S if k != g])
    bad += m > 0.02
    print(f"teeth, nut and set screw of both pinions in their gears, every 1.2 and 2.7 deg of the motor: largest overlap {m:.4f} mm3 {'ok' if m <= 0.02 else 'BAD'}")
    print("bad:", bad)


def load_():
    """Moving mass, gravity moments on both axes, motor margins, stage load. Densities: see the notes printed."""
    it, mo, _ = load()
    sl = ROOT / "cad/motor_stand/slicer.json"
    rho = json.loads(sl.read_text())["g_per_cm3"] if sl.exists() else 0.9
    print(f"printed parts at {rho} g per cm3 of CAD volume ({'slicer weight' if sl.exists() else 'estimate'}); steel 7.85; module taken as 100 g, the most a source gives")
    mass, cen = {}, {}
    S = posed(it, mo, {})
    for i in it:
        k = i["id"]
        if i["group"] != "motor_stand" and "osfp" not in k:
            continue
        s, m = S[k], trimesh.Trimesh(S[k].to_mesh().vert_properties[:, :3], S[k].to_mesh().tri_verts)
        v = s.volume() / 1000
        g = {"ms_tilt_motor": 200.0, "ms_turn_motor": 140.0, "module_osfp": 80.0, "module_osfp_board": 20.0, "ms_tilt_switch": 1.6, "ms_turn_switch": 1.6}.get(k)
        mass[k] = g if g is not None else v * (rho if i["kind"] == "printed" else 7.85)
        cen[k] = m.center_mass
    L = level(it, mo)
    tot = lambda ks: sum(mass.get(k, 0) for k in ks)
    print(f"on the turn axis {tot(L['slide'] + L['turn']):.0f} g, on the tilt axis {tot(L['slide'] + L['turn'] + L['tilt']):.0f} g, whole stand on the stage top {sum(mass.values()):.0f} g")
    qt = cm.Q.control
    worst = {"tilt": (0, ""), "turn": (0, "")}
    c0 = np.array([0, P.stand.offset_y, Z_AX])
    near = {"tilt": 0, "turn": 0}                            # same with the slide within 18
    for s in (-37, -18, 0, 18, 37):
        for tu in range(0, 360, 30):
            for ti in range(0, 56, 5):
                pose = {"tilt": ti, "turn": tu, "slide": s}
                f = {n: chain(n, mo, pose) for n in ("slide", "turn", "tilt")}
                com = {k: (f[n] @ np.array([*cen[k], 1]))[:3] for n in f for k in L[n] if k in mass}
                M = sum(np.cross(com[k] - c0, [0, 0, -mass[k] / 1000 * 9.81]) for k in com)
                mt = abs(M[0])
                n = f["tilt"][:3, :3] @ np.array([0, 0, 1.0])
                Mr = sum(np.cross(com[k] - c0, [0, 0, -mass[k] / 1000 * 9.81]) for k in com if k in L["slide"] + L["turn"])
                mr = abs(Mr @ n)
                for a, v in (("tilt", mt), ("turn", mr)):
                    near[a] = max(near[a], v if abs(s) <= 18 else 0)
                    if v > worst[a][0]:
                        worst[a] = (v, f"tilt {ti} turn {tu} slide {s}")
    for a, mot in (("tilt", cm.TM), ("turn", cm.RM)):
        r = qt[a].gear_ratio
        v = worst[a][0]
        full = mot.holding_nm * 1000 * r * qt[a].current_ma / qt[a].rated_ma / math.sqrt(2)   # the rating has both phases on; the Tic gives each coil 71 % of the limit at a full step (Pololu guide 0J71)
        fr = cm.FR[f"{a}_nmm"]
        k = 0.45 * full / (v + fr)
        ok = k >= 1.5 and fr > v and abs(GRAV[a] - v) < 2
        print(f"{a}: largest gravity moment {v:.0f} N mm ({worst[a][1]}; {near[a]:.0f} with the slide within 18); friction {fr}; motor at {qt[a].current_ma} of {qt[a].rated_ma} mA through the gears {full:.0f}; "
              f"half of it at 0.9 gear efficiency {0.45 * full:.0f} against {v + fr:.0f} needed to move: factor {k:.2f} {'ok' if ok else 'BAD'}")
    t = cm.TM.holding_nm * 1000 * qt.tilt.current_ma / qt.tilt.rated_ma / math.sqrt(2) * qt.tilt.gear_ratio   # motor pushing the tilt into its end stop until it stalls; no loss counted
    fb, ft = t / cm.TL.bolt_r, t / cm.RS
    print(f"end stop of the tilt: motor at {qt.tilt.current_ma} mA gives at most {t:.0f} N mm on the tilt axis. One M4 screw then takes {fb:.0f} N from the slot end: {fb / 4 / 6:.2f} MPa on the 6 thick sector alone. "
          f"Tooth force {ft:.0f} N, bending {ft / (6 * cm.G.module_tilt * 0.30):.1f} MPa at the pinion tooth root (Lewis, form factor 0.30, 6 wide, one tooth) against about 30 MPa assumed for printed PLA")
    man, mmo = ca.items_for("mpe")
    man_ids = [i for i in man if i["group"] == "stand"]
    SS = posed(man_ids, mmo, {})
    old = sum({"module_osfp": 80.0, "module_osfp_board": 20.0}.get(i["id"], SS[i["id"]].volume() / 1000 * (rho if i["kind"] == "printed" else 7.85)) for i in man_ids)
    print(f"manual stand on the stage top {old:.0f} g; added moving mass {sum(mass.values()) - old:.0f} g; stage rating 14.3 kgf (140 N), seller's drawing of the SEMY100-AC, listing https://www.amazon.com/dp/B07QW1KT3S opened 2026-12-30; moment rating not given")
    com = sum(mass[k] * cen[k] for k in mass) / sum(mass.values())
    print(f"center of mass at tilt 0: X {com[0]:+.1f} Y {com[1]:+.1f} mm from the 10x axis, {com[2] - Z_TOP:.0f} mm above the stage top; moment on the stage {np.linalg.norm(com[:2]) * sum(mass.values()) * 9.81e-6:.3f} N m")
    a = 1.0e-3
    print(f"extra force to accelerate the added mass at 1 mm/s2: {(sum(mass.values()) - old) / 1000 * a * 1000:.2f} mN; friction of the crossed rollers with load: not published")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["parts"]:
        print("==", k, flush=True)
        k, *a = k.split(":")                                 # table_poses:osfp:45,50
        globals()["load_" if k == "load" else k](*(q for v in a for q in v.split(",")))
    assert R
