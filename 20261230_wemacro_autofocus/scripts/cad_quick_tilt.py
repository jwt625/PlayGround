"""Quick manual tilt mount for an opened QSFP or OSFP on the 4-way slider: one base and one carrier that takes both, only M3 x 12, M3 x 16 and M3 nuts.
Base frame: origin at the middle of the slider's top plate, z = 0 on its rubber, low end of the tilt toward +X. The board surface lies on the tilt axis.
Usage: uv run python scripts/cad_quick_tilt.py [settings project.3mf]   (writes cad/quick_tilt, checks it, with a project also the print plate)"""
import json
import math
import sys
import zipfile
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from build123d import Align, Axis, Part, Plane, Pos, Rot, Text, export_step, export_stl, extrude

import cad_stand as cs
import plate_3mf as pl
from cad_common import P, box, cylx, cyly, prism_y, shcs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cad/quick_tilt"
PLATE_AT = np.array([-15.5, -5.0, 91.0])   # middle of the top plate on the rubber, in the frame of the rig, config/rig.yaml
PLATE = (50.0, 50.0)          # slider top plate, Wentao: "50x50 sounds about right"; 47 x 48 in the photos
RUBBER_Z = 91.0               # above the stand's base plate, photo, +/-2
H, AX = 45.0, 22.0            # tilt axis above the rubber, and toward +X from the plate's middle
POCKET = (54.0, 54.0)         # takes plates of 46 to 53; the screws take up the rest
WALL, SKIRT, CAP = 8.0, 9.0, 5.0
EAR0, EAR1, CHK0, CHK1 = 15.0, 25.0, 25.2, 30.2
A, B = 22.0, 33.0             # radii of the angle holes
HOLES = {0: A, 15: A, 30: A, 45: A, 55: B}
UB = P.tray.under_board
ZQ = 3.1                      # floor of the QSFP channel above the carrier underside; the OSFP floor is at 5.6
MID = cs.CAR_MID.osfp         # distance from the hard stops to the tilt axis, both modules
SINK = {"osfp": 0.0, "qsfp": round(UB - ZQ - P.qsfp.board_top, 3)}    # board surface below the tilt axis
X0, Y0 = POCKET[0] / 2 + WALL, POCKET[1] / 2 + WALL


def base():
    p = box(-X0, X0, -Y0, Y0, -SKIRT, CAP) - box(-POCKET[0] / 2, POCKET[0] / 2, -POCKET[1] / 2, POCKET[1] / 2, -SKIRT - 1, 0)
    for s in (-1, 1):
        a, b = sorted((s * CHK0, s * CHK1))
        edge = [(X0 + 22.5, CAP + 22.5), (X0 + 22.5, H + 5)]          # 45 degrees, prints without support
        top = [(AX + 9 * math.cos(math.radians(t)), H + 9 * math.sin(math.radians(t))) for t in range(30, 151, 15)]
        p += prism_y([(-20, CAP - 0.01), (X0, CAP - 0.01), *edge, *top], a, b)
        a, b = sorted((s * (CHK1 - 0.01), s * Y0))                     # foot rib outside
        p += box(-20, X0, a, b, CAP - 0.01, CAP + 6)
        p -= cyly(1.7, -Y0 - 1, Y0 + 1, AX, H)
    for t, r in HOLES.items():
        c, q = math.cos(math.radians(t)), math.sin(math.radians(t))
        p -= cyly(1.65, CHK0 - 1, Y0 + 1, AX + r * c, H - r * q)
        k = r + 6.6
        x, z = (AX + k * c, H - k * q) if t != 55 else (AX + 11.5, H - 27.0)
        f = Plane(origin=(x, CHK1, z), x_dir=(-1, 0, 0), z_dir=(0, 1, 0))
        p -= extrude(f * Text(str(t), font_size=5, align=(Align.CENTER, Align.CENTER)), amount=-0.5)
    zc = -5.0
    for u in (-14, 14):                                                # screws that hold the slider's plate, nuts pushed in from below
        p -= cylx(1.7, -X0 - 1, -POCKET[0] / 2 + 1, u, zc) + box(-X0 + 3.0, -X0 + 5.8, u - 2.9, u + 2.9, -SKIRT - 1, zc + 3.3)
        p -= cyly(1.7, -Y0 - 1, -POCKET[1] / 2 + 1, u, zc) + box(u - 2.9, u + 2.9, -Y0 + 3.0, -Y0 + 5.8, -SKIRT - 1, zc + 3.3)
    return p


def carrier():
    """OSFP carrier of the module stand with a channel for a QSFP in its floor and two ears. The rear, with the hard stops, points to +X here, so the module rests against its stop when tilted."""
    q, X, zb = P.qsfp, (lambda v: v - MID), UB - P.osfp.board_top
    p = cs.carrier("osfp")
    p -= box(X(0), X(69.6), -q.width / 2 - 0.2, q.width / 2 + 0.2, ZQ, zb + 0.5)                          # QSFP channel, the OSFP rests on both sides of it
    p -= box(X(q.body_l - 0.4), X(80), -q.front_w / 2 - 0.3, q.front_w / 2 + 0.3, ZQ - q.step - 0.2, 20)     # its wide front sits lower
    p -= box(X(-6), X(0), -8.3, 8.3, ZQ, zb + 1.2)                                                       # card edge and rear lip of the QSFP
    for k in (-1, 1):                                                                                    # hard stop of the QSFP, beside its rear lip and below its board
        a, b = sorted((k * (q.lip_w / 2 + 0.25), k * 8.4))
        p += box(X(-2.6), X(0), a, b, ZQ - 0.5, ZQ + q.board_top - 1.0 - 0.35)
    p = Rot(0, 0, 180) * p
    for s in (-1, 1):
        a, b = sorted((s * EAR0, s * EAR1))
        e = box(-8, 37, a, b, 0, UB + 4.5) + cyly(8, a, b, 0, UB)
        e -= cyly(1.7, min(s * 14, s * 26), max(s * 14, s * 26), 0, UB)
        a, b = sorted((s * 20.0, s * 22.8))
        e -= box(-2.9, 2.9, a, b, UB - 3.3, UB + 20)                   # nut from above
        p += e
    for r in (A, B):
        p -= cyly(1.65, 17.0, 26, r, UB)
    return p


def solid(m):
    return mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))


def swing(m, t):
    """Carrier or module at tilt t in the base frame."""
    c, s = math.cos(math.radians(t)), math.sin(math.radians(t))
    return m.translate((0, 0, -UB)).transform(np.array([[c, 0, s, AX], [0, 1, 0, 0], [-s, 0, c, H]], float))


def module(kind):
    """Outline of the module on its carrier, from the drawings: shell with the wide front."""
    q, mid = P[kind], MID
    zb = UB - q.board_top - SINK[kind]
    b = box(-(q.body_l - mid), mid, -q.width / 2, q.width / 2, zb, zb + q.board_top)
    b += box(mid - 0.01, mid + q.rear, -q.lip_w / 2, q.lip_w / 2, zb, zb + q.lip_t) + box(mid - 0.01, mid + q.rear, -8.2, 8.2, zb + q.board_top - 1, zb + q.board_top)    # rear lip and card edge
    long = {"qsfp": 78.3, "osfp": 107.0}[kind] - q.rear
    return b + box(mid - long, mid - q.body_l, -q.front_w / 2, q.front_w / 2, zb - q.step, zb + q.height)


def view(parts):
    """Everything the page draws: file, name, matrix at tilt 0, whether it tilts, and where it comes from in the exploded view."""
    rows = []

    def put(file, name, R, pos, moves, away, kind="bought", on=None):
        rows.append({"file": file, "name": name, "rot": np.asarray(R, float).round(6).tolist(), "pos": [round(float(v), 3) for v in pos], "moves": moves, "away": away, "kind": kind, **({"on": on} if on else {})})

    I, back = np.eye(3), np.diag([-1.0, -1.0, 1.0])
    ax = lambda d: {"+y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]], "-y": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "-x": [[0, 0, -1], [0, 1, 0], [1, 0, 0]]}[d]    # turns z onto d
    put("cad/quick_tilt/tilt_base.stl", "Tilt base", I, (0, 0, 0), False, [0, 0, 0], "printed")
    man = {i["id"]: i for i in json.loads((ROOT / "cad/manifest_printed.json").read_text())}
    put("cad/quick_tilt/tilt_carrier.stl", "Carrier", I, (AX, 0, H - UB), True, [0, 0, 55], "printed")
    for k, mod in (("qsfp", ("module_qsfpdd", "module_qsfpdd_board")), ("osfp", ("module_osfp", "module_osfp_board"))):
        c = man[f"carrier_{k}"]
        for m in mod:                                                  # as it sits in the carrier of the module stand, turned with the carrier
            Rc, q = np.array(c["rot"]).reshape(3, 3), man[m]
            rel = Rc.T @ np.array(q["rot"]).reshape(3, 3)
            at = Rc.T @ (np.array(q["pos"]) - c["pos"]) + [cs.CAR_MID[k] - MID, 0, -SINK[k]]
            put(q["file"], f"{k.upper()} module", back @ rel, back @ at + (AX, 0, H - UB), True, [0, 0, 100], "existing", k)
    for s, d in ((1, "+y"), (-1, "-y")):
        put("cad/quick_tilt/screw_m3x12.stl", "M3 x 12, pivot", ax(d), (AX, s * CHK1, H), False, [0, s * 45, 0])
        put("cad/bought/nut_m3.stl", "M3 nut", ax(d), (AX, s * 20.2 if s > 0 else -20.2, H), True, [0, 0, 75])
    rows.append({**rows[-4], "name": "M3 x 12, angle pin", "pin": True, "away": [0, 60, 0], "pos": [AX, CHK1, H]})
    zc = -5.0
    for u in (-14, 14):
        put("cad/bought/screw_m3x16.stl", "M3 x 16, holds the slider plate", ax("-x"), (-PLATE[0] / 2 - 16, u, zc), False, [-45, 0, 0])
        put("cad/bought/nut_m3.stl", "M3 nut", ax("-x"), (-X0 + 5.6, u, zc), False, [0, 0, -40])
        put("cad/bought/screw_m3x16.stl", "M3 x 16, holds the slider plate", ax("-y"), (u, -PLATE[1] / 2 - 16, zc), False, [0, -45, 0])
        put("cad/bought/nut_m3.stl", "M3 nut", ax("-y"), (u, -Y0 + 5.6, zc), False, [0, 0, -40])
    return {"parts": rows, "axis": [AX, 0, H], "holes": {str(t): q for t, q in HOLES.items()}, "at": PLATE_AT.tolist(), "axis_z": RUBBER_Z + H}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {"tilt_base": base(), "tilt_carrier": carrier(), "module_qsfp": module("qsfp"), "module_osfp": module("osfp")}
    M = {}
    for n, p in parts.items():
        assert len(p.solids()) == 1, (n, [round(q.volume) for q in p.solids()])
        p = p if isinstance(p, Part) else Part(p.wrapped)
        if n.startswith("tilt"):
            export_step(p, str(OUT / f"{n}.step"))
        export_stl(p, str(OUT / f"{n}.stl"), tolerance=0.04, angular_tolerance=0.25)
        m = trimesh.load(OUT / f"{n}.stl", process=False)
        m.merge_vertices(digits_vertex=4)
        m.update_faces(m.nondegenerate_faces())
        m.export(OUT / f"{n}.stl")
        M[n] = solid(m)
        print(f"{n:18s} {m.extents.round(1)} {m.volume / 1000:.1f} cm3 watertight {m.is_watertight}")
    ok = True
    rig = json.loads((ROOT / "cad/manifest_rig.json").read_text())
    rig = rig if isinstance(rig, list) else rig["parts"]
    slider = {}                                                        # the real shapes of the 4-way slider, moved into the base frame; plate and rubber are checked above
    for q in rig:
        if q["group"] == "slider_old" and q["id"] not in ("slider_rubber",) and "scale" not in q["id"]:
            m = trimesh.load(ROOT / q["file"], force="mesh")
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = np.array(q["rot"]).reshape(3, 3), np.array(q["pos"]) - PLATE_AT
            slider[q["id"]] = solid(m.apply_transform(T))
    out = {}
    plate = mf.Manifold.cube((PLATE[0], PLATE[1], 10)).translate((-PLATE[0] / 2, -PLATE[1] / 2, -10))
    print("base against the slider plate, overlap mm3:", round((M["tilt_base"] ^ plate).volume(), 2))
    low = {n: (round((q ^ M["tilt_base"]).volume(), 1), round(q.min_gap(M["tilt_base"], 40), 1)) for n, q in slider.items()}
    print("base against the slider's parts, overlap mm3 and gap:", {n: v for n, v in low.items() if v[1] < 6})
    ok &= all(v[0] < 0.05 for n, v in low.items() if n != "slider_top")
    for k in ("qsfp", "osfp"):
        print(k, "module in carrier, overlap mm3:", [(round(q.volume(), 1), np.round(q.bounding_box(), 1).tolist()) for q in (M[f"module_{k}"] ^ M["tilt_carrier"]).decompose() if q.volume() > 0.01])
        near = []
        for t in range(0, 61, 5):
            c, m = swing(M["tilt_carrier"], t), swing(M[f"module_{k}"], t)
            v = (c ^ M["tilt_base"]).volume() + (m ^ M["tilt_base"]).volume()
            g = min(q.min_gap(o, 60) for q in (c, m) for o in (plate, *slider.values()))
            gm = m.min_gap(M["tilt_base"], 60)
            lens = {}
            for mag, wd in {1: 101, **P.optics.mpe_wd}.items():
                barrel = mf.Manifold.cylinder(80, P.optics.mpe_barrel_d / 2, P.optics.mpe_barrel_d / 2, 96).translate((AX, 0, H + wd))
                lens[mag] = round(min(q.min_gap(barrel, 90) for q in (c, m, M["tilt_base"])), 1)
            out.setdefault(k, {})[t] = {str(a): b for a, b in lens.items()}
            near.append((t, round(v, 2), round(g, 1), round(gm, 1), lens))
            if t <= 55 and (v > 0.05 or g < 2):
                ok = False
        for r in near:
            print(k, "tilt %d  overlap with base %.2f mm3  gap to slider %.1f  module to base %.1f  lens gap by magnification %s" % r)
        for t, r in HOLES.items():                                     # the pin has to pass through both holes
            c, q = math.cos(math.radians(t)), math.sin(math.radians(t))
            pin = mf.Manifold.cylinder(13, 1.5, 1.5, 32).rotate((90, 0, 0)).translate((AX + r * c, 31, H - r * q))
            hit = (pin ^ M["tilt_base"]).volume() + (pin ^ swing(M["tilt_carrier"], t)).volume()
            ok &= hit < 0.05
            print(k, "pin at", t, "blocked mm3", round(hit, 3))
    export_stl(shcs(3, 12), str(OUT / "screw_m3x12.stl"), tolerance=0.03, angular_tolerance=0.2)
    (OUT / "view.json").write_text(json.dumps(view(parts)))
    (OUT / "lens_gap.json").write_text(json.dumps(out))
    print("tilt axis above the stand's base plate", RUBBER_Z + H, "| checks", "passed" if ok else "FAILED")
    if len(sys.argv) > 1:
        class Here:
            def __truediv__(self, q):
                return OUT / Path(q).name
        pl.ROOT = Here()
        for n in ("tilt_base", "tilt_carrier"):
            m = trimesh.load(OUT / f"{n}.stl")
            m.apply_translation((0, 0, -m.bounds[0][2]))
            (OUT / "print").mkdir(exist_ok=True)
            m.export(OUT / f"print/{n}.stl")
        pl.ROOT = type("R", (), {"__truediv__": lambda self, q: OUT / "print" / Path(q).name})()
        f = OUT / "quick_tilt_plate.3mf"
        pl.write(Path(sys.argv[1]).expanduser(), f, [("tilt_base", 4, 4, 0), ("tilt_carrier", 4, 80, 0)])
        with zipfile.ZipFile(f) as z:
            d = {i: z.read(i) for i in z.namelist()}
        k = b'<metadata key="name" value="tilt_base"/><metadata key="extruder"'
        assert d["Metadata/model_settings.config"].count(k) == 1       # support under the pocket ceiling of the base only
        d["Metadata/model_settings.config"] = d["Metadata/model_settings.config"].replace(k, b'<metadata key="name" value="tilt_base"/><metadata key="enable_support" value="1"/><metadata key="support_type" value="normal(auto)"/><metadata key="support_on_build_plate_only" value="1"/><metadata key="extruder"')
        with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
            for i, b in d.items():
                z.writestr(i, b)
        m, g = pl.sliced(f)
        print(f"plate: {m:.0f} min, {g:.1f} g with support")
        (OUT / "slicer.json").write_text(json.dumps({"minutes": round(m), "g": round(g, 1)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
