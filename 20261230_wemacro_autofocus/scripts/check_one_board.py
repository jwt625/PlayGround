"""Checks for the choice with one controller board (cad_one_board.py), on the exported STL files, for the SKR Pico and for our own board.
Usage: uv run python scripts/check_one_board.py [parts fit order tools travel rig ...]   (without a name: all but travel; travel takes a carrier and tilts, e.g. travel:osfp:0,10,20)"""
import json
import sys

import cad_drive as dr
import cad_one_board as co
import check_assembly as ca
import check_motor_stand as cs
import manifold3d as mf
import numpy as np
import trimesh
from cad_common import ROOT, T, zto

BD, PG, BO = co.BD, co.PG, co.BO
bad = []
TILTS = (0, *cs.GT)


def say(name, ok, note=""):
    print("ok  " if ok else "FAIL", name, note, flush=True)
    if not ok:
        bad.append(name)


def cube(x0, x1, y0, y1, z0, z1, m):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0)).transform(m[:3, :])


def group(kind="skr"):
    """Placed solids of the one-board controller with the Pi tray on it."""
    d = json.loads((ROOT / "cad/manifest_one_board.json").read_text())
    man = json.loads((ROOT / "cad/manifest_printed.json").read_text())
    it = [i for i in man if (i["group"] == "controller" and i["id"] not in d["replaces_ids"])] + d["parts"]
    out = {}
    for i in it:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
        out[i["id"]] = ca.solid(i["file"].replace("_skr.", f"_{kind}.")).transform(m[:3, :])
    return out


def real(a, b):
    """Overlaps that are real: threads, inserts, plug in its socket."""
    s = f"{a} {b}"
    return cs.intended(a, b) or {a, b} == {"one_board", "one_plugs"} or ("one_board_screw" in s and "one_box" in s) or ("one_cover_screw" in s and "one_box" in s) or ("lid_insert" in s and "one_box" in s)


def hits(S, pairs):
    out = []
    for a, b in pairs:
        if not real(a, b):
            v = (S[a] ^ S[b]).volume()
            if v > 0.02:
                out.append((round(v, 2), a, b))
    return out


def parts():
    for n in co.PRINTED:
        m = trimesh.load(ROOT / f"cad/one_board/{n}.stl")
        d = m.extents
        pts, fi = trimesh.sample.sample_surface(m, 1500, seed=1)
        nrm = m.face_normals[fi]
        t, ri = ca.wall(m, pts - nrm * 1e-3, -nrm)
        ts = np.sort(t[(np.abs(nrm[ri][:, 2]) < 0.2) & (t > 0.02)])
        dn = (m.face_normals[:, 2] < -0.72) & (m.triangles_center[:, 2] > 0.05)
        say(n, m.is_watertight and m.body_count == 1 and max(d[:2]) < 174 and abs(m.bounds[0][2]) < 1e-3, f"{d.round(1)}, side wall 1 % {ts[int(len(ts) * .01)]:.2f}, facing down {m.area_faces[dn].sum():.0f} mm2")


def fit():
    for kind in ("skr", "own"):
        S = group(kind)
        ids = list(S)
        h = hits(S, [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]])
        say(f"{kind}: every pair of {len(ids)} parts", not h, str(h[:6]))
        host = ("one_box", "one_cover", "pi_box", "lid_insert_1", "lid_insert_2", "one_power_switch", "one_fuse")
        for k in ("one_board", "one_plugs"):
            g = sorted((round(S[k].min_gap(S[q], 40), 1), q) for q in host if not (k == "one_board" and q == "one_box"))
            say(f"{kind}: room around {k}", g[0][0] > (0.5 if k == "one_plugs" else 2.0), str(g[:4]))
        # wires behind every plug: a block as wide as the plug and as long as a wire bend
        t, e = BD.t, BD.over_edge + PG.mated[1] - PG.mated[0]
        for x, n, s in co.lying(kind):
            hw, y = 2.5 * (n - 1) / 2 + 0.9, BD.size[1] + e if s > 0 else -e
            q = cube(x - hw, x + hw, *sorted((y, y + s * PG.bend)), t + 1.2, t + PG.height, co.BM)
            h = [(round((q ^ S[b]).volume(), 1), b) for b in host if (q ^ S[b]).volume() > 0.05]
            if h:
                say(f"{kind}: wire bend at x {x}", False, str(h))
        if kind == "skr":
            x, y = BD.turn_skr
            q = cube(x - 4, x + 4, y - 1.9, y + 1.9, t + PG.standing, t + PG.standing + PG.bend, co.BM)
            say("skr: wire bend over the standing plug", not any((q ^ S[b]).volume() > 0.05 for b in host))
        # pins and post
        low = S["one_board"].min_gap(cube(co.PX, co.BX, BO.y0, co.BY, 0, co.BW, co.B), 9)
        say(f"{kind}: solder pins above the floor", low >= 1.0, f"{low:.2f}")
    # 24 V wires in front of the terminal, 10 long, 2.5 thick; free path of a USB-C plug
    S = group()
    for y in (BD.power_y - 2.5, BD.power_y + 2.5):
        q = cube(86.1, 96.0, y - 1.3, y + 1.3, BD.t + 2, BD.t + 4.6, co.BM)
        say("24 V wire room", not any((q ^ S[b]).volume() > 0.05 for b in S if b != "one_board"), f"y {y}")


def order():
    """Every part along its way in, in 0.5 mm steps, against what is already there."""
    steps = [("box", ["one_box"], [(0, 0, 40)], ()), ("inserts", ["lid_insert_1", "lid_insert_2"], [(0, 0, 40)], ()), ("hand switch from above", ["one_power_switch"], [(0, 0, 40)], ()), ("fuse holder from the front", ["one_fuse"], [(-45, 0, 0)], ()),
             ("board from above", ["one_board"], [(0, 0, 60)], ()), ("board screws", [f"one_board_screw_{i}" for i in range(1, 5)], [(0, 0, 60)], ()), ("cover of the switch end", ["one_cover"], [(0, 0, 40)], ()),
             ("its screws", ["one_cover_screw_1", "one_cover_screw_2"], [(0, 0, 40)], ()), ("Pi tray: set down 3 mm toward the stage, then push it under the noses", ["pi_box"], [(0, 3, 0), (0, 3, 40)], ()), ("two long side screws", ["lid_screw_1", "lid_screw_2"], [(0, 0, 40)], ())]
    done = ["controller_washer", "controller_screw"]
    for kind in ("skr", "own"):
        S0, there = group(kind), list(done)
        nut = cube(co.PX, co.PX + 3.6, BO.fuse_yz[0] - 10, BO.fuse_yz[0] + 10, 0, co.RIM, co.B) - mf.Manifold.cylinder(20, 6.6, 6.6, 48, True).transform((co.B @ T(co.PX, *BO.fuse_yz) @ zto((1, 0, 0)))[:3, :])
        S0["one_fuse"] = S0["one_fuse"] - nut                # its nut goes on from inside
        for name, ids, way, _ in steps:
            use = [q for q in there if name != "box"]
            worst, p0 = {}, np.zeros(3)
            for w in way:
                p1 = np.array(w, float)
                for u in np.linspace(0, 1, max(2, int(np.linalg.norm(p1 - p0) / 0.5))):
                    d = co.B[:3, :3] @ (p0 + (p1 - p0) * u)
                    S = {q: S0[q].translate(tuple(d)) for q in ids} | {q: S0[q] for q in use}
                    for v, a, b in hits(S, [(a, b) for a in ids for b in use]):
                        worst[(a, b)] = max(v, worst.get((a, b), 0))
                p0 = p1
            say(f"{kind}: {name}", not worst, str(list(worst.items())[:4]) if worst else "")
            there += ids
    # held: lifting the tray 0.6 at its outer edge has to meet both noses
    S = group()
    m = co.B @ T(0, 34.6, co.RIM) @ cs.R((1, 0, 0), -0.6 / 80 * 57.3) @ np.linalg.inv(co.B @ T(0, 34.6, co.RIM))
    say("noses hold the outer edge of the tray", all((S["pi_box"].transform(m[:3, :]) ^ S["one_box"] ^ cube(a, b, -48, -40, 20, 40, co.B)).volume() > 0.05 for a, b in BO.hooks))


def tools():
    """Straight keys with everything in place that is there at that moment; thread in the plastic."""
    S = group()
    d = json.loads((ROOT / "cad/manifest_one_board.json").read_text())
    I = {i["id"]: i for i in d["parts"] + json.loads((ROOT / "cad/manifest_printed.json").read_text())}
    for k, w, h, late in [*((f"one_board_screw_{i}", 2.0, 2.5, ("pi_", "lid_screw", "one_cover")) for i in range(1, 5)), *((f"one_cover_screw_{i}", 2.0, 2.5, ("pi_", "lid_screw")) for i in (1, 2)), *((f"lid_screw_{i}", 2.5, 3.0, ("pi_board", "pi_cover", "pi_screw")) for i in (1, 2)), ("controller_screw", 4.76, 6.35, ("pi_", "one_cover", "lid_screw"))]:
        q = mf.Manifold.cylinder(60, w * 0.58, w * 0.58, 16).translate((*I[k]["pos"][:2], I[k]["pos"][2] + h + 0.05))
        h = [b for b, s in S.items() if b != k and not b.startswith(late) and (q ^ s).volume() > 0.05]
        say(f"key for {k}", not h, str(h) if h else "")
        if k.startswith("one_"):
            c = np.array(I[k]["pos"])
            n = sum(((r := mf.Manifold.cylinder(0.05, 1.6, 1.6, 24).translate((c[0], c[1], z)) - mf.Manifold.cylinder(1, 1.3, 1.3, 24).translate((c[0], c[1], z - 0.3))) ^ S["one_box"]).volume() > 0.8 * r.volume() for z in np.arange(c[2] - 6 + 0.1, c[2], 0.2))
            say(f"thread of {k}", n * 0.2 >= 2.0, f"{n * 0.2:.1f} mm in the box")


def rig():
    """Against the photographed macro stand, and the plugs of USB and power against the machine."""
    F = {}
    for i in json.loads((ROOT / "cad/manifest_rig.json").read_text()):
        if i.get("group") in ("stand", "rail_fixed") and "cable" not in i["id"]:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
            F["rig " + i["id"]] = ca.solid(i["file"]).transform(m[:3, :])
    S = group()
    h = [(round((a ^ b).volume(), 1), n, k) for n, a in S.items() for k, b in F.items() if n != "controller_screw" and (a ^ b).volume() > 0.05]
    say("nothing inside the macro stand", not h, str(h))
    near = sorted((round(a.min_gap(b, 30), 1), n, k) for n, a in S.items() if not n.startswith("controller") for k, b in F.items() if k != "rig base_plate")
    print("     nearest:", near[:3])
    man = {i["id"]: i for i in json.loads((ROOT / "cad/manifest_printed.json").read_text())}
    P = {f"Pi plug {n}": mf.Manifold.cube((w, d, 45 if n < 4 else 30)).translate((-w / 2, -d / 2, 1)).transform((T(*c["pos"]) @ zto(c["dir"], 0 if n < 4 else 90))[:3, :]) for n, c in enumerate(man["pi_board"]["cable_exit"]) for w, d in [(16, 8) if n < 4 else (12, 8)]}
    P["USB-C plug"] = cube(86.2, 126, BD.usb_y - 6.2, BD.usb_y + 6.2, BD.t + 1.6 - 3.3, BD.t + 1.6 + 3.3, co.BM)   # shell 12.35 x 6.5 at most, USB Type-C specification
    it, mo, _ = cs.load()
    gone = set(json.loads((ROOT / "cad/manifest_one_board.json").read_text())["replaces_ids"])
    mach = cs.posed([i for i in it if i["id"] not in gone], mo, {}) | F | S
    for k, q in P.items():
        own = "pi_board" if k.startswith("Pi") else "one_board"
        g = min((round(q.min_gap(s, 40), 1), b) for b, s in mach.items() if b != own)
        say(f"room for {k}", g[0] > 0.3, str(g))
    a = [(round(P[x].min_gap(P["USB-C plug"], 60), 1), x) for x in P if x != "USB-C plug"]
    print("     USB-C plug to the plugs of the Pi:", min(a))


def travel(kind="osfp", *tilts):
    """Everything of the box and the Pi against all that moves: whole stage travel, turn every 15, nine slide positions, with no regard to the refused poses."""
    S = {k: v for k, v in group().items() if "screw" not in k and "nut" not in k and "insert" not in k}
    it, mo, _ = cs.load(kind)
    L = cs.level(it, mo)
    mv = [i for i in it if i["group"] != "motor_stand_controller" and i["id"] not in L["fixed"] and not any(w in i["id"] for w in ("nut", "washer", "spring", "collar"))]
    st = [i for i in it if i["id"] in L["fixed"] and i["group"] != "motor_stand_controller" and not i["id"].startswith(("controller", "pi_", "lid_", "power", "switch_cover", "tic", "cap"))]
    whole = mf.Manifold.batch_boolean(list(S.values()), mf.OpType.Add)
    top, near = {"osfp": 37, "qsfp": 30}[kind], (99.0, "")
    for xy in cs.XYC:
        for k, q in cs.posed(st, mo, {"x": xy[0], "y": xy[1]}).items():
            if cs.touch(q, whole, near[0]):
                near = (q.min_gap(whole, near[0] + 1), f"{k} at {xy}")
    say(f"stage, drives and base, 5 stage positions ({len(st)} parts)", near[0] > 1.0, f"nearest {near[0]:.1f} {near[1]}")
    for ti in [int(t) for t in tilts] or TILTS:
        near, n = (99.0, ""), 0
        for s in cs.GS:
            s2 = max(-top, min(top, s))
            for tu in cs.GU:
                for xy in cs.XYC:
                    n += 1
                    for k, q in cs.posed(mv, mo, {"tilt": ti, "turn": tu, "slide": s2, "x": xy[0], "y": xy[1]}).items():
                        if cs.touch(q, whole, near[0]):
                            near = (q.min_gap(whole, near[0] + 1), f"{k} at slide {s2} turn {tu} stage {xy}")
        say(f"{kind} tilt {ti}: {n} poses", near[0] > 1.0, f"nearest {near[0]:.1f} {near[1]}")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["parts", "fit", "order", "tools", "rig"]:
        print("==", k, flush=True)
        k, *a = k.split(":")
        globals()[k](*(q for v in a for q in v.split(",")))
    assert dr
    print("failed:", bad)
    sys.exit(1 if bad else 0)
