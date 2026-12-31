"""Geometry checks on the exported STL files. Usage: uv run python scripts/check_assembly.py parts|travel|turning|stand|limits|mesh|optics|rig|shifted|order|keys|nuts|hold
Each check is separate and short; output goes to the screen, redirect to logs/."""
import json
import math
import sys
from itertools import combinations

import manifold3d as mf
import numpy as np
import trimesh

from cad_build import CAR, FLAT, PRINTED, Z_AX, Z_TOP
from cad_common import P, ROOT, T
from cad_drive import HUB_BORE
from cad_pose import chain, load, place

TOL = 0.3       # mm3, below this an overlap is triangle noise
CACHE = {}


def solid(file):
    if file not in CACHE:
        m = trimesh.load(ROOT / file, process=False)
        m.merge_vertices(digits_vertex=4)
        s = mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
        assert s.status() == mf.Error.NoError and s.volume() > 0, file
        CACHE[file] = s
    return CACHE[file]


def posed(items, mo, val):
    M = place(items, mo, val)
    return {i["id"]: solid(i["file"]).transform(M[i["id"]][:3, :]) for i in items}


def intended(a, b):
    """Overlaps that are real: a thread in its nut, insert or tapped hole, an insert in plastic, a press fit, a loaded spring or detent."""
    p, s = {a, b}, f"{a} {b}"
    fast = lambda k: "screw" in k  # noqa: E731
    if a.startswith("stage_") and b.startswith("stage_") and not fast(s) and "nut" not in s:
        return True                                         # vendor geometry against itself
    if "gear_" in s and "switch" in s:                      # lever pressed by the gear; "turning" checks that it is only the lever
        return any(p == {f"gear_{q}", f"{k}_{q}"} for q in "xy" for k in ("switch", "switch_in"))
    if fast(s) and ("nut" in s or "insert" in s):
        return True
    for k, partner in (("motor_y_screw", "motor_y"), ("motor_x_screw", "motor_x"), ("sample_plate_screw", "stage_top"), ("stand_base_screw", "stage_top"), ("tic_", "controller_box"), ("pi_screw", "pi_box"), ("switch_cover_screw", "controller_box"),
                       ("adapter_screw", "rig:base_plate"), ("controller_screw", "rig:base_plate")):
        if partner in p and any(q.startswith(k) and fast(q) for q in p):
            return True
    if "insert" in s and not fast(s):                       # an insert may only sit in its own plastic
        return "lid_insert" in s and ("controller_box" in s or "driver_box" in s)
    if any(p == {f"pinion_{q}_setscrew", f"motor_{q}"} for q in "xy"):
        return True                                         # drawn on the flat of the shaft, which the motor drawing leaves out
    if p in ({"motor_y", "pinion_y"}, {"motor_x", "pinion_x"}):
        return True                                         # press fit on the shaft
    if "setscrew" in s and "carrier" in s:
        return True                                         # tip pressed on the dovetail
    if "carrier" in s and "module" in s:
        return True                                         # spring leaf preload, see "stand"
    if "detent" in s:
        return True
    return False


def clashes(S, pairs=None):
    out = []
    bb = {k: np.array(v.bounding_box()) for k, v in S.items()}
    for a, b in pairs or combinations(S, 2):
        A, B = bb[a], bb[b]
        if (A[:3] >= B[3:]).any() or (B[:3] >= A[3:]).any() or intended(a, b):
            continue
        v = (S[a] ^ S[b]).volume()
        if v > TOL:
            out.append((round(v, 2), a, b))
    return out


def report(title, found):
    print(f"{title}: {'clear' if not found else ''}", flush=True)
    for r in sorted(found, reverse=True):
        print("   overlap mm3", *r)


def items_for(setup, swap=False):
    """Parts of one setup. swap: put the other module and its carrier in the same rails."""
    it, mo = load()
    keep = [i for i in it if i["setup"] in ("both", setup) and not i.get("optional")]
    if swap:
        out, new = ("osfp", "qsfp") if setup == "mpe" else ("qsfp", "osfp")
        keep = [i for i in keep if out not in i["id"]]
        src, dst = (FLAT, CAR) if setup == "mpe" else (CAR, FLAT)
        for i in it:
            if new in i["id"]:
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
                m = dst @ np.linalg.inv(src) @ m
                keep.append({**i, "pos": m[:3, 3].tolist(), "rot": m[:3, :3].tolist(), "follows": "slide" if setup == "mpe" else "slide_flat"})
    return keep, mo


def wall(m, o, d):
    """Distance from each start point to the next surface along d."""
    a, e1, e2 = m.triangles[:, 0], m.triangles[:, 1] - m.triangles[:, 0], m.triangles[:, 2] - m.triangles[:, 0]
    out = np.full(len(o), np.nan)
    for i, (p, v) in enumerate(zip(o, d)):
        h = np.cross(v, e2)
        det = (e1 * h).sum(1)
        with np.errstate(all="ignore"):
            f = 1 / det
            q = p - a
            u = f * (q * h).sum(1)
            c = np.cross(q, e1)
            w = f * (c @ v)
            t = f * (e2 * c).sum(1)
            hit = (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-6)
        if hit.any():
            out[i] = t[hit].min()
    k = np.where(np.isfinite(out))[0]
    return out[k], k


def parts():
    bad = 0
    for n in PRINTED:
        m = trimesh.load(ROOT / f"cad/printed/{n}.stl")
        d = m.extents
        pts, fi = trimesh.sample.sample_surface(m, 2000, seed=1)
        nrm = m.face_normals[fi]
        t, ri = wall(m, pts - nrm * 1e-3, -nrm)
        ts = np.sort(t[(np.abs(nrm[ri][:, 2]) < 0.2) & (t > 0.02)])
        dn = (m.face_normals[:, 2] < -0.72) & (m.triangles_center[:, 2] > 0.05)
        ok = m.is_watertight and m.body_count == 1 and max(d[:2]) < 178 and d[2] < 178 and abs(m.bounds[0][2]) < 1e-3
        bad += not ok
        print(f"{n:16s} {'ok ' if ok else 'BAD'} {d[0]:6.1f} x{d[1]:6.1f} x{d[2]:5.1f}  {m.volume / 1000:6.1f} cm3  {len(m.faces):5d} tri  "
              f"side wall: 0.5% {ts[int(len(ts) * .005)]:.2f}, 2% {ts[int(len(ts) * .02)]:.2f}  down-facing {m.area_faces[dn].sum():5.0f} mm2")
    print("bad parts:", bad)


GRID = [(x, y) for x in (-12.5, 0, 12.5) for y in (-12.5, 0, 12.5)]


def worst(it, mo, poses):
    agg = {}
    for p in poses:
        for v, a, b in clashes(posed(it, mo, p)):
            agg[(a, b)] = max(agg.get((a, b), (0, 0)), (v, str(p)))
    return [(v, *k, p) for k, (v, p) in agg.items()]


def travel():
    """All parts against all parts, stage at center, edges and corners."""
    for setup in ("10x", "mpe"):
        it, mo = items_for(setup)
        report(f"{setup}, 9 stage positions, all pairs of {len(it)} parts", worst(it, mo, [{"x": x, "y": y} for x, y in GRID]))
    for swap, name, sl in ((False, "QSFP-DD", (-30, 30)), (True, "OSFP", (-37, 0, 37))):
        it, mo = items_for("10x", swap)
        report(f"10x, {name}, slide {sl}, 4 corners", worst(it, mo, [{"x": x, "y": y, "slide_flat": s} for s in sl for x in (-12.5, 12.5) for y in (-12.5, 12.5)]))


def envelope(sols, axis, point, step=0.25, bore=0.0):
    """The space the parts need when they turn once around: largest radius along the axis, turned into a body. It holds for every angle, so no angle can be missed."""
    Rk = trimesh.geometry.align_vectors(axis, [0, 0, 1])
    L = Rk @ T(*(-np.asarray(point, float)))
    back = np.linalg.inv(L)[:3, :]
    out = mf.Manifold()
    for q in sols:
        m = q.transform(L[:3, :])
        b = m.bounding_box()
        f = np.unique(np.round(np.asarray(m.to_mesh().vert_properties)[:, 2], 3))            # flat faces: cut just before and after each, so that no step is smeared over a whole interval
        zs = np.concatenate([np.arange(b[2] + 1e-3, b[5] - 1e-3, step), f - 2e-3, f + 2e-3, [b[5] - 1e-3]])
        zs = np.unique(zs[(zs > b[2] + 5e-4) & (zs < b[5] - 5e-4)])
        r = []
        for z in zs:
            pts = [np.asarray(c) for c in m.slice(float(z)).to_polygons()]
            r.append(max((np.hypot(c[:, 0], c[:, 1]).max() for c in pts if len(c)), default=0))
        for z0, z1, r0, r1 in zip(zs, zs[1:], r, r[1:]):
            if max(r0, r1) > 0:
                k = max(r0, r1) / math.cos(math.pi / 96)     # polygon outside the circle
                out += mf.Manifold.cylinder(float(z1 - z0) + 2e-3, k, k, 96).translate((0, 0, float(z0) - 1e-3))
    if bore:
        out -= mf.Manifold.cylinder(400, bore, bore, 64).translate((0, 0, -200))
    return out.transform(back)


def near(a, others, reach=3.0):
    """Smallest gap from a to any of the others, with its name; negative means overlap in mm3."""
    A, best = np.array(a.bounding_box()), (reach, "")
    for k, q in others.items():
        B = np.array(q.bounding_box())
        if (A[:3] - best[0] > B[3:]).any() or (B[:3] - best[0] > A[3:]).any():
            continue
        v = (a ^ q).volume()
        g = -v if v > 0.02 else a.min_gap(q, reach)
        if g < best[0]:
            best = (g, k)
    return best


def split_switch():
    """Switch body and lever as two solids, in the frame of the switch."""
    lip = P.switch.body[1]                                  # local y above this is lever
    cut = mf.Manifold.cube((60, 60 + lip, 60)).translate((-30, -60, -30))
    s = solid("cad/bought/switch_ss5gl.stl")
    return s ^ cut, s - cut


def turning():
    """Everything that turns with a knob or a motor of the XY drive. First as bodies of revolution every 0.25 mm of travel, valid for every angle, switches at both ends of their slots.
    Then the real shapes every 5 deg of knob (0.0069 mm), and the teeth every degree over a full turn. The lever may meet the flat face of the gear, nothing else may touch."""
    body0, lever0 = split_switch()
    disc = mf.Manifold.cube((80, 80, 20)).translate((-40, -40, -11.95))                       # the gear disc is 8 thick
    slack, bad = 1.5, 0
    for setup in ("10x", "mpe"):
        it, mo = items_for(setup)
        for ax in "yx":
            g, q = f"gear_{ax}", f"pinion_{ax}"
            rot = [i["id"] for i in it if i["follows"] in (g, q)]
            sw = [f"switch_{ax}", f"switch_in_{ax}"]
            S0, M0 = posed(it, mo, {}), place(it, mo, {})
            along = np.abs(np.array(mo[g]["axis"]))
            hub = (solid("cad/printed/knob_gear.stl") - disc).transform(M0[g][:3, :])
            E = {"ears, screw and nut": envelope([hub, S0[g + "_screw"], S0[g + "_nut"]], mo[g]["axis"], mo[g]["point"], bore=HUB_BORE / 2), "gear teeth": envelope([S0[g]], mo[g]["axis"], mo[g]["point"], bore=HUB_BORE / 2)}
            pin = envelope([S0[k] for k in rot if k.startswith("pinion")], mo[q]["axis"], mo[q]["point"])
            pin_nut = envelope([S0[q + "_nut"], S0[q + "_setscrew"]], mo[q]["axis"], mo[q]["point"])
            other = [i for i in it if i["id"] not in rot and i["id"] not in sw]
            res = {k: (3.0, "") for k in (*E, "pinion", "pinion nut and set screw to the gear")}
            for v in np.append(np.arange(-12.5, 12.5, 0.25), 12.5):
                S = posed(other, mo, {ax: v})
                M = place(it, mo, {ax: v})
                for w in sw:
                    for d in (-slack, 0, slack):            # switch and its screws anywhere in the slots
                        t = tuple(along * d)
                        S[f"{w} body {d:+}"] = body0.transform(M[w][:3, :]).translate(t)
                        S[f"{w} lever {d:+}"] = lever0.transform(M[w][:3, :]).translate(t)
                        for n in (1, 2):
                            S[f"{w} screw {n} {d:+}"] = S[f"{w}_screw_{n}"].translate(t)
                mv = chain(ax, mo, {ax: v})[:3, :]
                up = chain(mo[q]["parent"], mo, {ax: v})[:3, :] if mo[q]["parent"] else np.eye(4)[:3, :]
                for k, e in E.items():
                    o = {a: b for a, b in S.items() if not a.startswith("stage_knob_" + ax) and not (k == "gear teeth" and (" lever" in a or (a.startswith(sw[0] + " ") or a.startswith(sw[1] + " ")) and "+0" not in a))}
                    res[k] = min(res[k], near(e.transform(mv), o))
                res["pinion"] = min(res["pinion"], near(pin.transform(up), {a: b for a, b in S.items() if a != "motor_" + ax}))
                res["pinion nut and set screw to the gear"] = min(res["pinion nut and set screw to the gear"], near(pin_nut.transform(up), {g: E["gear teeth"].transform(mv)}))
            for k, (d, who) in res.items():
                ok = d >= (1.0 if k.startswith("ears") else 0.09)
                bad += not ok
                print(f"{setup} {ax}, every angle: {k}: {'more than 3 mm' if not who else f'{d:.2f} mm3 inside {who}' if d < 0 else f'{d:.2f} mm from {who}'}{'' if ok else '  BAD'}", flush=True)
            pairs = [(a, i["id"]) for a in rot for i in other] + [(a, b) for a in rot for b in rot if a.startswith("gear") and b.startswith("pinion")]
            seen = {}
            fine = np.append(np.arange(-12.5, 12.5, 0.0069), 12.5) if setup == "10x" else np.arange(-12.5, 12.5, 0.0573)
            teeth = [i for i in it if i["id"] in (g, q)]
            for v in fine:
                M = place(it, mo, {ax: v})
                S = {i["id"]: solid(i["file"]).transform(M[i["id"]][:3, :]) for i in it}
                h = (solid("cad/printed/knob_gear.stl") - disc).transform(M[g][:3, :])
                found = clashes(S, pairs)
                for w in sw:
                    b, lv = body0.transform(M[w][:3, :]), lever0.transform(M[w][:3, :])
                    found += [((S[a] ^ b).volume(), a, w + " body") for a in rot] + [((S[a] ^ lv).volume(), a, w + " lever") for a in rot if a != g] + [((h ^ lv).volume(), g + " hub", w + " lever")]
                for vol, a, b in found:
                    if vol > 0.02:
                        o = seen.setdefault((a, b), [0, v, v])
                        o[0], o[2] = max(o[0], vol), v
            tooth = max((lambda S: (S[g] ^ S[q]).volume())(posed(teeth, mo, {ax: d / 720})) for d in range(360))
            bad += len(seen) + (tooth > 0.02)
            print(f"{setup} {ax}, {len(fine)} positions, {len(rot)} turning parts: {'clear' if not seen else 'BAD'}; teeth over one turn, every degree: largest overlap {tooth:.4f} mm3", flush=True)
            for (a, b), (vol, v0, v1) in seen.items():
                print(f"   {a} / {b}: up to {vol:.2f} mm3, first at {v0:+.2f}, last at {v1:+.2f}", flush=True)
    print("bad:", bad)


def stand():
    """Tilt, turn and slide at every stop, stage at center and corners."""
    for swap, name in ((False, "OSFP"), (True, "QSFP-DD")):
        it, mo = items_for("mpe", swap)
        mv = [i["id"] for i in it if i["follows"] in ("tilt", "turn", "slide")]
        fx = [i["id"] for i in it if i["id"] not in mv]
        report(f"{name} carrier in its rails, home", clashes(posed(it, mo, {}), list(combinations(mv, 2))))
        for sl in ((-37, 0, 37) if not swap else (-30, 0, 30)):
            for ti in P.stand.tilts:
                bad = {}
                for tu in range(0, 360, 45):
                    for x, y in ((0, 0), (12.5, 12.5), (-12.5, 12.5), (12.5, -12.5)):
                        for v, a, b in clashes(posed(it, mo, {"x": x, "y": y, "tilt": ti, "turn": tu, "slide": sl}), [(a, b) for a in mv for b in fx]):
                            q = bad.setdefault(tu, {})
                            q[(a, b)] = max(v, q.get((a, b), 0))
                print(f"{name} slide {sl:+d} tilt {ti}: " + ("clear at all 8 turns" if not bad else "; ".join(f"turn {k}: {list(v.items())[:3]}" for k, v in bad.items())), flush=True)


def mesh():
    """Gear and pinion at several phases and both ends of the travel."""
    it, mo = load()
    for ax in "yx":
        sel = [i for i in it if i["id"] in (f"gear_{ax}", f"pinion_{ax}")]
        for v in (-12.5, 0.0, 0.0021, 0.0042, 12.5):
            S = posed(sel, mo, {ax: v})
            g, q = S[f"gear_{ax}"], S[f"pinion_{ax}"]
            lash = []
            for sgn in (1, -1):                             # turn the pinion until it touches
                lo, hi = 0.0, 3.0
                for _ in range(14):
                    m = (lo + hi) / 2
                    r = chain("jog", {"jog": {"type": "rotary", "axis": mo[f"pinion_{ax}"]["axis"], "point": (np.array(mo[f"pinion_{ax}"]["point"])).tolist(), "parent": None}}, {"jog": sgn * m})
                    lo, hi = (lo, m) if (q.transform(r[:3, :]) ^ g).volume() > 1e-3 else (m, hi)
                lash.append(lo)
            bg, bq = g.bounding_box(), q.bounding_box()
            k = 0 if ax == "x" else 1
            tooth_end = bg[k + 3]
            inside = bq[k] <= tooth_end - 8 and tooth_end <= bq[k + 3]
            print(f"{ax} at {v:+.4f}: overlap {(g ^ q).volume():.4f} mm3, gap {g.min_gap(q, 2):.3f} mm, pinion free play {sum(lash):.2f} deg "
                  f"= {sum(lash) / 360 / P.drive.gear_ratio * P.drive.pitch_mm_per_turn * 1000:.2f} um of stage travel, full 8 mm in mesh: {inside}")


def limits():
    """Largest slide each way that keeps 1 mm to the stand base and stage, per tilt and turn, stage at mid travel."""
    for swap, name, top in ((False, "OSFP", 37), (True, "QSFP-DD", 30)):
        it, mo = items_for("mpe", swap)
        mv = [i for i in it if i["follows"] == "slide"]
        fx = list(posed([i for i in it if i["id"].startswith(("stand_base", "stage_top", "tilt_screw"))], mo, {}).values())
        for ti in (45, 55):
            row = []
            for tu in (0, 45, 90, 135, 180):
                lim = []
                for sg in (-1, 1):
                    v = 0
                    while v < top and all(s.min_gap(q, 3) > 1 for q in fx for s in posed(mv, mo, {"tilt": ti, "turn": tu, "slide": sg * min(top, v + 3)}).values()):
                        v = min(top, v + 3)
                    lim.append(sg * v)
                row.append(f"turn {tu}: {lim[0]} to +{lim[1]}")
            print(f"{name} tilt {ti}  slide range  " + ", ".join(row), flush=True)


def optics():
    """MP-E barrel over the tilted stand; barrel axis on the target, front face at the working distance."""
    r = P.optics.mpe_barrel_d / 2
    cx, cy = CAR[0, 3], CAR[1, 3]
    for swap, name in ((False, "OSFP"), (True, "QSFP-DD")):
        it, mo = items_for("mpe", swap)
        mv = [i for i in it if i["follows"] in ("tilt", "turn", "slide")]
        for ti in (35, 45, 55):
            for tu in (0, 45, 90, 135, 180):
                row = []
                for sl in ((-37, -18, 0, 18, 37) if not swap else (-30, -15, 0, 15, 30)):
                    M = [s for k, s in posed(mv, mo, {"tilt": ti, "turn": tu, "slide": sl}).items() if k.startswith(("carrier", "module", "front_stop", "turntable", "tilt_rocker")) and "screw" not in k]
                    row.append([min(mf.Manifold.cylinder(74, r, r, 64).translate((cx, cy, Z_AX + w)).min_gap(q, 40) for q in M) for w in P.optics.mpe_wd.values()])
                print(f"{name:8s} tilt {ti} turn {tu:3d}  gap 2x 3x 4x 5x at slide - to +: " + "  ".join(f"[{' '.join(f'{v:4.1f}' for v in q)}]" for q in row), flush=True)


def rig():
    """Everything against the stand, rail end plate, brackets, feet, ring light and lens of cad/manifest_rig.json."""
    from yaml import safe_load
    R = [i for i in json.loads((ROOT / "cad/manifest_rig.json").read_text()) if i.get("group") not in ("slider_old", "module") and "cable" not in i["id"]]
    key = safe_load((ROOT / "config/rig.yaml").read_text())["motion"]
    dzr, home = key["range_dz"]["v"], key["home"]
    for mag, h in home.items():
        if mag == "today":
            continue
        setup = "10x" if mag == "10x" else "mpe"
        it, mo = items_for(setup)
        foc = Z_TOP + 15 if setup == "10x" else Z_AX
        dz = foc - h["focus_z_at_dz0"]
        print(f"{mag}: subject at {foc:.1f}, needs carriage dz {dz:+.1f}, rail allows {dzr}" + ("" if dzr[0] <= dz <= dzr[1] else "  OUT OF RANGE"))
        other = {"mpe_2x": "_5x", "mpe_5x": "_2x"}.get(mag, "~")
        fixed = {}
        for i in R:
            if other in i["id"] or i.get("setup", "both") not in ("both", setup):
                continue
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
            if i.get("follows"):
                m = T(0, 0, dz) @ m
            try:
                fixed["rig:" + i["id"]] = solid(i["file"]).transform(m[:3, :])
            except AssertionError:
                print("   not a closed solid, skipped:", i["id"])
        poses = [{"x": x, "y": y} for x, y in GRID]
        if setup == "mpe":
            poses = [{**p, "tilt": t, "turn": u} for p in poses[::2] for t, u in ((0, 0), (45, 45), (55, 45), (55, 90))]
        agg = {}
        for p in poses:
            S = posed(it, mo, p)
            for v, a, b in clashes({**S, **fixed}, [(a, b) for a in S for b in fixed]):
                agg[(a, b)] = max(agg.get((a, b), 0), v)
        report(f"   {len(poses)} poses", [(v, *k) for k, v in agg.items()])
        near, S = {}, posed(it, mo, {"y": -12.5})
        for a in S:
            for b in fixed:
                A, B = np.array(S[a].bounding_box()), np.array(fixed[b].bounding_box())
                if "screw" in a or (A[:3] - 5 >= B[3:]).any() or (B[:3] - 5 >= A[3:]).any():
                    continue
                near[(a, b)] = S[a].min_gap(fixed[b], 8)
        print("   nearest, stage at y -12.5:", ", ".join(f"{a}/{b[4:]} {g:.1f}" for (a, b), g in sorted(near.items(), key=lambda q: q[1])[:12]))


def shifted():
    """Stand moved to both ends of its slots, with the stage at the matching end of its travel, against machine and rig; MP-E at 2x and 5x follows the stand."""
    R = [i for i in json.loads((ROOT / "cad/manifest_rig.json").read_text()) if i.get("group") in ("stand", "rail_fixed") and "cable" not in i["id"]]
    it, mo = items_for("mpe")
    st = [i["id"] for i in it if i["group"] == "stand"]
    fixed = {}
    for i in R:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
        fixed["rig:" + i["id"]] = solid(i["file"]).transform(m[:3, :])
    for off in (-P.stand.slot_y, P.stand.slot_y):
        agg = {}
        for x in (-12.5, 12.5):
            for y in (-12.5, 12.5):
                for ti, tu in ((0, 0), (0, 90), (55, 45), (55, 90), (55, 315)):
                    S = posed(it, mo, {"x": x, "y": y, "tilt": ti, "turn": tu})
                    S = {k: (s.translate((0, off, 0)) if k in st and not k.startswith("stand_base_screw") else s) for k, s in S.items()}
                    S.update(fixed)
                    rest = [k for k in S if k not in st]
                    for v, a, b in clashes(S, [(a, b) for a in st for b in rest]) + clashes(S, [("stand_base", f"stand_base_screw_{n}") for n in range(1, 5)]):
                        agg[(a, b)] = max(v, agg.get((a, b), 0))
        report(f"stand slid {off:+} mm in its slots, 20 poses", [(v, *k) for k, v in agg.items()])


def order():
    """Walk the assembly sequence of motions.json: every part is moved along its path in 3 mm steps against everything already in place."""
    it, mo = load()
    seq = json.loads((ROOT / "cad/motions.json").read_text())["sequence"]
    pos = {i["id"]: i for i in it}
    home = posed(it, mo, {})
    done, bench = {"10x": set(), "mpe": set()}, {"10x": set(), "mpe": set()}
    host = {"stage_nut": "adapter_plate", "motor_y": "clamp_y", "pinion_y": "clamp_y", "jaw_y_nut": "clamp_y", "switch_in_y": "clamp_y", "switch_in_x": "clamp_x", "spacer_y": "clamp_y", "spacer_x": "clamp_x", "front_stop_qsfp": "carrier_qsfp", "module_qsfp": "carrier_qsfp",
            "front_stop_osfp": "carrier_osfp", "module_osfp": "carrier_osfp", "motor_x": "clamp_x", "pinion_x": "clamp_x", "jaw_x_nut": "clamp_x",
            "tic_": "controller_box", "cap_": "controller_box", "lid_insert": "controller_box", "lid_screw": "controller_box", "power_switch": "controller_box", "switch_cover": "controller_box", "pi_": "controller_box", "turntable_nut": "tilt_rocker"}
    for e in seq:
        for su in ("10x", "mpe") if e["setup"] == "both" else (e["setup"],):
            if su == "mpe" and e["setup"] == "both":
                done[su] |= set(e["ids"]) if not e["bench"] else set()
                bench[su] |= set(e["ids"]) if e["bench"] else set()
                continue
            if e["bench"]:
                h = {v for k, v in host.items() if any(q.startswith(k) for q in e["ids"])}
                rest = h | {q for q in bench[su] if q not in e["ids"] and any(q.startswith(k) and v in h for k, v in host.items())}
            else:
                rest = done[su]
            mv, d = [q for q in e["ids"]], np.array(e["move"])
            n = int(np.linalg.norm(d) / 3)
            home = posed(it, mo, e.get("pose", {}))
            bad = {}
            for k in range(1, n + 1):
                off = d * k / n
                S = {q: home[q].translate(off) for q in mv}
                S.update({q: home[q] for q in rest if q not in mv})
                for v, a, b in clashes(S, [(a, b) for a in mv for b in rest if b not in mv]):
                    if v > bad.get((a, b), (0,))[0]:
                        bad[(a, b)] = (v, round(k / n * np.linalg.norm(d), 1))
            print(f"{e['n']:2d} {e['text'][:70]:70s} {'clear' if not bad else ''}")
            for (a, b), (v, at) in list(bad.items())[:5]:
                print(f"      {a} hits {b}: {v} mm3 at {at} mm out")
            (bench if e["bench"] else done)[su] |= set(mv)
    assert pos


def hold():
    """Push every module and a 20 x 62 board 0.5 mm along each axis, both ways: each push must run into a rigid feature. The spring wall is cut away first."""
    from cad_stand import BT, CAR_MID, CARRIER, FIX_Y, JX, JAW_L
    from cad_build import BOARD_L
    it, mo = load()
    S = posed(it, mo, {})
    bad = 0
    # board: jaws and rear stop as assembled, a plain 1 mm board between them
    board = mf.Manifold.cube((BOARD_L - 0.1, 19.9, 0.99)).translate((JX + JAW_L / 2 - BOARD_L + 0.05, FIX_Y - 19.95, P.tray.under_board - 1.0 + 0.0))
    board = board.transform(FLAT[:3, :])
    cases = [("QSFP-DD", FLAT, S["module_qsfpdd"] + S["module_qsfpdd_board"], ["carrier_qsfp", "front_stop_qsfp"], "qsfp"),
             ("OSFP", CAR, S["module_osfp"] + S["module_osfp_board"], ["carrier_osfp", "front_stop_osfp"], "osfp"),
             ("bare board", FLAT, board, ["carrier_board", "board_jaw", "board_stop"], None)]
    for name, F, mod, ids, kind in cases:
        fix = {i: S[i] for i in ids}
        if kind:
            q, a = P[kind], P[kind].pads[0]
            x0 = a + 2 - CAR_MID[kind]
            leaf = mf.Manifold.cube((P.leaf.l + 1.1, 6, 20)).translate((x0 - 0.01, -q.width / 2 - 3.5, 0)).transform(F[:3, :])
            leaf = leaf - mf.Manifold.cube((60, 6, P.tray.under_board - q.board_top)).translate((x0 - 1, -q.width / 2 - 3.5, 0)).transform(F[:3, :])
            fix[ids[0]] = fix[ids[0]] - leaf
        rest = sum((mod ^ s).volume() for s in fix.values())
        for k, ax in enumerate(("along", "across", "up")):
            for sg in (1, -1):
                d = F[:3, k] * 0.5 * sg
                m = mod.translate(d)
                hit = {i: round((m ^ s).volume() - (mod ^ s).volume(), 2) for i, s in fix.items()}
                hit = {i: v for i, v in hit.items() if v > TOL}
                bad += not hit
                print(f"{name:10s} {ax:6s} {0.5 * sg:+.1f}: {'stopped by ' + str(hit) if hit else 'FREE'}")
        print(f"{name:10s} overlap at rest {rest:.2f} mm3")
    print("free directions:", bad)
    it10, _ = items_for("10x")                              # optional carriers in the 10x rails, slide ends and stage corners
    fx = [i for i in it10 if i["follows"] != "slide_flat"]
    opt = {"board": [i for i in it if i["id"].startswith(("carrier_board", "board_"))], "chip": [i for i in it if i["id"] == "carrier_chip"]}
    for n, mv in opt.items():
        agg = {}
        for sl in (-30, 0, 30):
            for x, y in ((-12.5, -12.5), (12.5, 12.5), (-12.5, 12.5), (12.5, -12.5)):
                for v, a, b in clashes(posed(fx + mv, mo, {"x": x, "y": y, "slide_flat": sl}), [(a["id"], b["id"]) for a in mv for b in fx]):
                    agg[(a, b)] = max(v, agg.get((a, b), 0))
        report(f"{n} carrier in the 10x rails", [(v, *k) for k, v in agg.items()] + clashes(posed(mv, mo, {})))
    for n in range(1, 5):                                   # nuts under the stage: loose in the seat, 1.05 lower than drawn
        a, u = S["adapter_plate"], S[f"stage_nut_{n}"].translate((0, 0, -1.04))
        c = np.array([it_["pos"][:2] for it_ in it if it_["id"] == f"stage_nut_{n}"][0])
        out = -np.sign(c) / np.sqrt(2) * 1.0
        z = S[f"stage_screw_{n}"].bounding_box()[2]
        print(f"stage nut {n}: loose overlap {(a ^ u).volume():.2f}, pushed 1 mm back to its opening {(a ^ u.translate((*out, 0))).volume():.1f} mm3 blocked, "
              f"screw end {u.bounding_box()[5] - z:.2f} below the top of the loose nut")


def nuts():
    """Captured nuts and lid posts: the nut bears on plastic when its set screw is tightened, thread engaged, plastic behind it, and a 1.5 mm key gets to the screw with everything in place."""
    from cad_common import R, zto
    bad = 0
    for su, nut, host, screw, free in (("10x", "sample_plate_lock_nut_1", "sample_plate", "sample_plate_setscrew_1", None), ("10x", "sample_plate_lock_nut_2", "sample_plate", "sample_plate_setscrew_2", None),
                                       ("mpe", "turntable_lock_nut", "turntable", "turntable_setscrew", None), ("10x", "pinion_y_nut", "pinion_y", "pinion_y_setscrew", "y"), ("10x", "pinion_x_nut", "pinion_x", "pinion_x_setscrew", "x")):
        it, mo = items_for(su)
        I, S = {i["id"]: i for i in it}, posed(it, mo, {})
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = I[screw]["rot"], I[screw]["pos"]
        out = m[:3, 2]                                       # from the carrier or shaft toward the key
        seat = (S[nut].translate(tuple(0.1 * out)) ^ S[host]).volume()
        inv = np.linalg.inv(m)
        n, s = (S[q].transform(inv[:3, :]).bounding_box() for q in (nut, screw))
        eng = min(n[5], s[5]) - max(n[2], s[2])
        clash = (S[nut] ^ S[host]).volume()
        behind = min((mf.Manifold.cylinder(5, 0.2, 0.2, 8).translate((2.35 * np.cos(q), 2.35 * np.sin(q), n[5])).transform(m[:3, :]) ^ S[host]).volume() for q in np.arange(0, 6.2, np.pi / 4)) / mf.Manifold.cylinder(1, 0.2, 0.2, 8).volume()
        ang = []
        for a in range(0, 360, 10) if free else (0,):        # turning the motor swings the screw round
            p = {free: a / 360 * P.drive.pitch_mm_per_turn / P.drive.gear_ratio} if free else {}
            Q = posed(it, mo, p)
            M = chain(I[screw]["follows"], mo, p) @ m
            key = mf.Manifold.cylinder(50, 0.87, 0.87, 16).transform((M @ T(0, 0, 0.05))[:3, :])
            if not any((key ^ v).volume() > TOL for k, v in Q.items() if k != screw):
                ang.append(a)
        ok = seat > 0.5 and clash < 0.02 and eng > 2.2 and ang and behind >= 1.6
        bad += not ok
        print(f"{nut}: seats on plastic {seat > 0.5}, at least {behind:.1f} mm behind it, overlap {clash:.3f} mm3, thread engaged {eng:.1f}, key free " + (f"at {len(ang)} of 36 motor angles, e.g. {ang[:6]}" if free else str(bool(ang))) + ("" if ok else "  BAD"))
    it, mo = items_for("10x")
    S = posed(it, mo, {})
    I = {i["id"]: i for i in it}
    for n in (1, 2, 3):
        x, y, z = I[f"lid_insert_{n}"]["pos"]
        ring = mf.Manifold.cylinder(5.7, 2.3 + 1.8, 2.3 + 1.8, 48) - mf.Manifold.cylinder(6, 2.1, 2.1, 48)
        ring = ring.translate((x, y, z - 0.05))
        deep = mf.Manifold.cylinder(1.0, 2.0, 2.0, 24).translate((x, y, z - 1.05))
        full, blocked = (ring ^ S["controller_box"]).volume() / ring.volume(), (deep ^ S["controller_box"]).volume()
        ok = full > 0.985 and blocked < 0.05
        bad += not ok
        print(f"lid post {n}: {100 * full:.1f} percent solid within 1.8 mm of the insert, hole 1 mm deeper than it {blocked < 0.05}{'' if ok else '  BAD'}")
    print("bad:", bad)
    assert R and zto


def keys():
    """Room for a straight hex key, 50 mm long, on every socket screw at the moment it is tightened; switch lever against switch body."""
    it, mo = load()
    seq = json.loads((ROOT / "cad/motions.json").read_text())["sequence"]
    af = {"m2x": 1.5, "m2.5": 2.0, "m3x10_button": 2.0, "m3": 2.5, "m4": 3.0, "m5": 3.0, "quarter": 4.77}
    file = {i["id"]: i["file"] for i in it}
    bad = n = 0
    for su in ("10x", "mpe"):
        done, bench = set(), set()
        for e in seq:
            if e["setup"] not in ("both", su):
                continue
            (bench if e["bench"] else done).update(e["ids"])
            for q in [q for q in e["ids"] if "screw" in q and "setscrew" not in q and not (e["carry"] and not e["bench"])]:
                k = next((v for k, v in af.items() if k in file[q]), None)
                assert k, file[q]
                near = e["ids"] if e["bench"] else done
                host = {"switch_in_y": "clamp_y", "switch_in_x": "clamp_x", "front_stop_qsfp": "carrier_qsfp", "front_stop_osfp": "carrier_osfp", "motor_y": "clamp_y", "motor_x": "clamp_x", "tic": "controller_box", "lid": "pi_box", "pi_cover": "pi_cover", "switch_cover": "switch_cover", "pi_screw": "pi_board"}.get(q.split("_screw")[0].rstrip("_12")) if e["bench"] else None
                near = [a for a in {*near, *([host] if host else [])} if a != q]
                worst = []
                for turn in range(0, 360, 30) if q.startswith("gear_") else (0,):
                    ax = q[5]
                    S = posed(it, mo, {**e.get("pose", {}), **({ax: turn / 720} if q.startswith("gear_") else {})})
                    b = np.array(S[q].bounding_box())
                    a = int(np.argmax(b[3:] - b[:3]))
                    mid, w = (b[:3] + b[3:]) / 2, []
                    m = trimesh.Trimesh(S[q].to_mesh().vert_properties[:, :3], S[q].to_mesh().tri_verts, process=False)
                    if q.startswith("gear_"):
                        ob = m.principal_inertia_vectors
                        d = min(ob, key=lambda v: np.ptp(m.vertices @ v) * -1)
                    else:
                        d = np.eye(3)[a]
                    t = m.vertices @ d
                    r = np.linalg.norm(m.vertices - np.outer(t, d) - (mid - d * (mid @ d)), axis=1)
                    if r[t > t.max() - 1].max() < r[t < t.min() + 1].max():
                        d, t = -d, -t
                    R = trimesh.geometry.align_vectors([0, 0, 1], d)
                    R[:3, 3] = mid - d * (mid @ d) + d * (t.max() + 0.05)
                    key = mf.Manifold.cylinder(50, k * 0.58, k * 0.58, 16).transform(R[:3, :])
                    w = [(round((key ^ S[o]).volume(), 1), o) for o in near if (key ^ S[o]).volume() > TOL]
                    worst.append((len(w), turn, w))
                n += 1
                best = min(worst, key=lambda v: v[0])
                bad += best[0] > 0
                if best[0]:
                    print(f"{su} step {e['n']} {q}: key blocked by {best[2][:3]}")
                elif q.startswith("gear_"):
                    print(f"{su} {q}: key free at {sum(v[0] == 0 for v in worst)} of 12 knob angles")
    print(f"{n} screws, {bad} without key room")
    it, mo = items_for("10x")
    for ax in "yx":
        S = posed(it, mo, {ax: 12.5})
        g, s = S[f"gear_{ax}"], S[f"switch_{ax}"]
        o, z = np.array((g ^ s).bounding_box()), np.array(s.bounding_box())
        below = s ^ mf.Manifold.cube((400, 400, 1.1)).translate((-100, -100, z[2]))
        S2 = posed(it, mo, {ax: -12.5})
        g2, s2 = S2[f"gear_{ax}"], S2[f"switch_in_{ax}"]
        z2 = np.array(s2.bounding_box())
        rest = s2 ^ mf.Manifold.cube((400, 400, 1.1)).translate((-100, -100, z2[2]))
        S3 = posed(it, mo, {ax: -13.0})
        print(f"switch_in_{ax} at -12.5: overlap with the lever {(g2 ^ s2).volume():.1f} mm3; switch body to gear {rest.min_gap(g2, 20):.2f} mm; gear to motor plate {g2.min_gap(S2[f'clamp_{ax}'], 20):.2f} mm; "
              f"at -13.0 gear against clamp {(S3[f'gear_{ax}'] ^ S3[f'clamp_{ax}']).volume():.1f} mm3")
        print(f"switch_{ax} at +12.5: overlap {(g ^ s).volume():.1f} mm3, only in the 4 mm lever width {o[5] - o[2]:.1f}; switch body to gear {below.min_gap(g, 20):.2f} mm")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["parts"]:
        globals()[k]()
