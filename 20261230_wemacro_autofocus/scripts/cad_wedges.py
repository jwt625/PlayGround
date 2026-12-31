"""Loose wedges for the 4-way slider: one piece each, no screws. An opened OSFP or QSFP lies in the corner of a tilted seat and stays there by its weight.
The module is turned 45 degrees in the tilted seat, so 55 degrees gives the isometric view (exactly 54.7). The bottom is flat: put it on the slider plate and turn it by hand to any angle.
Frame: origin at the middle of the plate, z = 0 on its rubber. Usage: uv run python scripts/cad_wedges.py <settings project.3mf>"""
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh

import plate_3mf as pl
from cad_common import P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cad/wedges"
TILTS = {"wedge_55": 54.7, "wedge_45": 45.0, "wedge_30": 30.0}
CLEAR = 1.0                   # the module's low end above the base disc; sets the height of each wedge
S_MID, Y_MID = 38.0, 10.0     # that point: from the module's stop, from its lower side
FLOOR, R_BASE, CHAMFER = 2.0, 32.0, 3.0     # flat disc on the slider plate (about 50 x 50, Wentao), as thick as the 2x objective cover; chamfer where the upright meets it
PLATE_AT = np.array([-15.5, -5.0, 91.0])
P_ALL = ("osfp", "qsfp")
SET = {"wall_loops": "2", "sparse_infill_density": "8%", "enable_support": "0"}
# seat, each: s along the module from its stop toward the front, y across from the lower side, top above the module's underside
SEAT = [(0, 47.6, 0, 25, 0), (47, 69.4, 20.6, 25, 0), (47, 69.4, -3, 20, -2.2), (-3, 47.6, -3, 0, 5), (-3, 0.0, -3, 2.1, 2.0), (-3, 0.0, 21.4, 25, 2.0), (-3, 0.1, 2, 21.5, -0.6)]


@lru_cache
def height(tilt):
    """Lowest place for the point under the lens (module's underside) above the rubber."""
    height0 = 100.0
    F = axes(tilt)
    o = np.array([0, 0, height0]) - S_MID * F[:, 0] - Y_MID * F[:, 1]
    low = min(min(solid(k, F, o).bounding_box()[2] for k in P_ALL) - CLEAR, min((F @ (x, y, z) + o)[2] for s0, s1, y0, y1, z in SEAT for x in (s0, s1) for y in (y0, y1)))
    return math.ceil((height0 - low + FLOOR) * 2) / 2


def frame(tilt):
    """Columns s, y, normal of the seat, and the place of its corner."""
    F = axes(tilt)
    return F, np.array([0, 0, height(tilt)]) - S_MID * F[:, 0] - Y_MID * F[:, 1]


def axes(tilt):
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    u, v, n = np.array([c, 0, s]), np.array([0, 1.0, 0]), np.array([-s, 0, c])
    a, b = (u + v) / math.sqrt(2), (u - v) / math.sqrt(2)
    return np.column_stack([a, b, n])


def wedge(tilt):
    F, o = frame(tilt)
    body, foot = mf.Manifold.cylinder(FLOOR, R_BASE, R_BASE, 96), mf.Manifold()
    for s0, s1, y0, y1, z in SEAT:
        top = np.array([F @ (s, y, z) + o for s in (s0, s1) for y in (y0, y1)])
        low = top.copy()
        low[:, 2] = 0
        body += mf.Manifold.hull_points(np.vstack([top, low]))         # solid straight down to the bed: nothing hangs over
        wide = mf.CrossSection.hull_points(top[:, :2]).offset(CHAMFER, mf.JoinType.Miter).to_polygons()[0]
        foot += mf.Manifold.hull_points(np.vstack([np.column_stack([wide, np.full(len(wide), FLOOR)]), np.column_stack([top[:, :2], np.full(4, FLOOR + CHAMFER)])]))
    foot -= mf.Manifold.hull_points(np.array([F @ (s, y, z) + o for s in (-40, 120) for y in (0, 25) for z in (-0.6, 40)]))     # keeps out of the seat
    return body + (foot ^ mf.Manifold.cylinder(FLOOR + CHAMFER, R_BASE, R_BASE, 96))


def module(kind, tilt):
    """Shell, wide front, rear lip and card edge from the drawings, lying in the seat."""
    return solid(kind, *frame(tilt))


def solid(kind, F, o):
    q, w = P[kind], P[kind].width
    long, half = {"qsfp": 78.3, "osfp": 107.0}[kind] - q.rear, {"qsfp": 8.2, "osfp": 9.0}[kind]
    b = [(0.02, q.body_l, 0.02, w, 0.02, q.board_top), (q.body_l, long, (w - q.front_w) / 2, (w + q.front_w) / 2, -q.step, q.height),
         (-q.rear, 0.03, w / 2 - q.lip_w / 2, w / 2 + q.lip_w / 2, 0.02, q.lip_t), (-q.rear, 0.03, w / 2 - half, w / 2 + half, q.board_top - 1, q.board_top)]
    out = mf.Manifold()
    for x0, x1, y0, y1, z0, z1 in b:
        out += mf.Manifold.hull_points(np.array([F @ (x, y, z) + o for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]))
    return out


def tm(m):
    g = m.to_mesh()
    return trimesh.Trimesh(g.vert_properties[:, :3], g.tri_verts)


def view():
    """What the page draws: the wedges and the modules lying in them."""
    man = {i["id"]: i for i in json.loads((ROOT / "cad/manifest_printed.json").read_text())}
    rows, point = [], {}
    for n, t in TILTS.items():
        F, o = frame(t)
        rows.append({"file": f"cad/wedges/{n}.stl", "name": f"Wedge {round(t)}\u00b0", "rot": np.eye(3).tolist(), "pos": [0, 0, 0], "kind": "printed", "wedge": n})
        R = np.column_stack([F[:, 0], -F[:, 1], F[:, 2]])
        for k, mod in (("qsfp", ("module_qsfpdd", "module_qsfpdd_board")), ("osfp", ("module_osfp", "module_osfp_board"))):
            Rc = np.array(man[f"carrier_{k}"]["rot"]).reshape(3, 3)
            point.setdefault(n, {})[k] = (np.array([0, 0, height(t)]) + F[:, 2] * P[k].board_top).round(3).tolist()    # board surface under the lens
            for m in mod:
                rows.append({"file": man[m]["file"], "name": f"{k.upper()} module", "rot": (R @ Rc.T @ np.array(man[m]["rot"]).reshape(3, 3)).round(6).tolist(),
                             "pos": (F @ (0, P[k].width / 2, P[k].board_top) + o).round(3).tolist(), "kind": "existing", "wedge": n, "on": k})
    return {"parts": rows, "point": point, "at": PLATE_AT.tolist(), "tilts": {n: round(t) for n, t in TILTS.items()}}


def main():
    (OUT / "print").mkdir(parents=True, exist_ok=True)
    rig = json.loads((ROOT / "cad/manifest_rig.json").read_text())
    slider = {}
    for q in rig if isinstance(rig, list) else rig["parts"]:
        if q["group"] == "slider_old" and q["id"] != "slider_rubber" and "scale" not in q["id"]:
            m = trimesh.load(ROOT / q["file"], force="mesh")
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = np.array(q["rot"]).reshape(3, 3), np.array(q["pos"]) - PLATE_AT
            m.apply_transform(T)
            slider[q["id"]] = mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
    ok, gaps, size = True, {}, {}
    for n, t in TILTS.items():
        w = wedge(t)
        m = tm(w)
        assert m.is_watertight and len(w.decompose()) == 1, n
        m.export(OUT / f"{n}.stl")
        g = m.copy()
        g.apply_translation((-m.bounds[0][0], -m.bounds[0][1], 0))
        g.export(OUT / f"print/{n}.stl")
        size[n] = m.extents.round(1).tolist()
        cog = m.center_mass
        print(n, "size", size[n], "point under the lens at", height(t), f"volume {m.volume / 1000:.0f} cm3")
        F, _ = frame(t)
        for k in ("osfp", "qsfp"):
            d = module(k, t)
            tm(d).export(OUT / f"{k}_{n}.stl")
            hit = (d ^ w).volume()
            for v in (d ^ w).decompose() if hit > 0.05 else ():       # where, in seat coordinates
                print("    touches at s, y, z", ((np.asarray(v.to_mesh().vert_properties)[:, :3] - frame(t)[1]) @ F).min(0).round(1), ((np.asarray(v.to_mesh().vert_properties)[:, :3] - frame(t)[1]) @ F).max(0).round(1))
            near = {a: min(min(x.rotate((0, 0, r)).min_gap(q, 60) for q in slider.values()) for r in range(0, 360, 15)) for a, x in (("module", d), ("wedge", w))}
            lens = {}
            for mag, wd in {1: 101, **P.optics.mpe_wd}.items():
                c = np.array([0, 0, height(t)]) + F[:, 2] * P[k].board_top   # focus on the board there
                b = mf.Manifold.cylinder(80, P.optics.mpe_barrel_d / 2, P.optics.mpe_barrel_d / 2, 96).translate((c[0], c[1], c[2] + wd))
                lens[mag] = round(min(d.min_gap(b, 90), w.min_gap(b, 90)), 1)
            gaps.setdefault(n, {})[k] = lens
            both = (tm(d).center_mass * 90 + cog * 25) / 115             # g, rough
            ok &= hit < 0.05 and near["module"] > 3 and near["wedge"] > 0.4 and math.hypot(*both[:2]) < 18
            print(f"  {k}: overlap {hit:.2f} mm3, gap to slider at any turn: module {near['module']:.1f}, wedge {near['wedge']:.1f}; weight {math.hypot(*both[:2]):.0f} mm off the middle; lens gap {lens}")
    print("checks", "passed" if ok else "FAILED")
    (OUT / "gaps.json").write_text(json.dumps(gaps))
    (OUT / "view.json").write_text(json.dumps(view()))
    pl.SET = SET
    pl.ROOT = type("R", (), {"__truediv__": lambda self, q: OUT / "print" / Path(q).name})()
    res = {}
    for name, l in {**{n: [n] for n in TILTS}, "wedges_all": list(TILTS)}.items():
        n, f = l[0], OUT / f"{name}.3mf"
        pl.write(Path(sys.argv[1]).expanduser(), f, [(n, (180 - size[n][0]) / 2, (180 - size[n][1]) / 2, 0)] if len(l) == 1 else [(n, 5 + 88 * (i % 2), 5 + 88 * (i // 2), 0) for i, n in enumerate(l)])
        mi, gr = pl.sliced(f)
        res[name] = {"minutes": round(mi), "g": round(gr, 1)}
        print(name, f"{mi:.0f} min {gr:.0f} g", flush=True)
    (OUT / "slicer.json").write_text(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
