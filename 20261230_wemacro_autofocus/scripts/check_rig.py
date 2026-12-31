"""Overlaps in the rig model, and between the lenses on the rail and the new stage in every pose used.
uv run python scripts/check_rig.py   (needs cad/manifest_rig.json; the second part also cad/manifest_printed.json and cad/motions.json)"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parent.parent
RIG = json.loads((ROOT / "cad/manifest_rig.json").read_text())
CFG = yaml.safe_load((ROOT / "config/rig.yaml").read_text())
cache = {}


def load(f):
    if f not in cache:
        cache[f] = trimesh.load(ROOT / f)
    return cache[f]


def mesh(p, extra=np.eye(4)):
    m = load(p["file"]).copy()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = p["rot"], p["pos"]
    m.apply_transform(extra @ T)
    return m


def overlap(a, b):
    """shared volume in mm3, nan if it could not be computed"""
    if np.any(a.bounds[0] > b.bounds[1]) or np.any(b.bounds[0] > a.bounds[1]):
        return 0.0
    try:
        return abs(trimesh.boolean.intersection([a, b], engine="manifold", check_volume=False).volume)
    except Exception:
        return float("nan")


def pairs(sel, tol=0.5):
    ms = [(p["id"], mesh(p)) for p in sel]
    return [(a[0], b[0], round(float(v), 1)) for a, b in combinations(ms, 2) if not (v := overlap(a[1], b[1])) <= tol]


def shift(v):
    T = np.eye(4)
    T[:3, 3] = v
    return T


def pick(setup, var, slider):
    """parts on show; var = None or an MP-E length. slider adds the 4-way slider with the QSFP28"""
    ok = (None, var, "qsfp28") if slider else (None, var)
    return [p for p in RIG if p["setup"] in ("both", setup) and p.get("pose") in (None, "reclamped") and p.get("variant") in ok and (slider or p["group"] not in ("slider_old", "module"))]


def main():
    print("open meshes:", sorted({p["id"] for p in RIG if not load(p["file"]).is_watertight}))
    print("10x with the 4-way slider:", pairs(pick("10x", None, True)))
    for k in ("mpe_2x", "mpe_5x"):
        print(k, pairs(pick("mpe", k, False)))
    lo, hi = CFG["motion"]["range_dz"]["v"]
    for setup, var in (("10x", None), ("mpe", "mpe_2x"), ("mpe", "mpe_5x")):
        sel = pick(setup, var, False)
        fix = [(p["id"], mesh(p)) for p in sel if not p["follows"]]
        for dz in (lo, hi):
            mv = [(p["id"], mesh(p, shift((0, 0, dz)))) for p in sel if p["follows"]]
            print(setup, var, "carriage at", dz, [(a, b, round(v, 1)) for a, m in mv for b, n in fix if not (v := overlap(m, n)) <= 0.5])
    f = ROOT / "cad/manifest_printed.json"
    if not f.exists():
        return
    new = json.loads(f.read_text())
    M = json.loads((ROOT / "cad/motions.json").read_text())["motions"]
    home = CFG["motion"]["home"]
    ty, ax = M["tilt"]["point"][1], CFG["mpe"]["axis_y"]["v"]
    print("tilt axis", M["tilt"]["point"], "; MP-E axis Y", ax, "; stand moved in this check by", round(ax - ty, 1))

    def pose(name, q):
        T = np.eye(4)
        while name:
            m, v = M[name], q.get(name, 0)
            T = (shift(np.array(m["axis"]) * v) if m["type"] == "linear" else trimesh.transformations.rotation_matrix(math.radians(v), m["axis"], m["point"])) @ T
            name = m.get("parent")
        return T

    for lens, setup in (("10x", "10x"), ("mpe_2x", "mpe"), ("mpe_5x", "mpe")):
        T = M["slide_flat"]["point"][2] if setup == "10x" else M["tilt"]["point"][2]
        dz0 = T - home[lens]["focus_z_at_dz0"]
        sel = pick(setup, lens if setup == "mpe" else None, False)
        for ddz in (-10, 0, 10):
            dz, hits, gap = dz0 + ddz, {}, 1e9
            rail = [(p["id"], mesh(p, shift((0, 0, dz)) if p["follows"] else np.eye(4))) for p in sel]
            for tilt in M["tilt"]["stops"] if setup == "mpe" else [0]:
                for sx, sy in ((-12.5, -12.5), (12.5, 12.5), (-12.5, 12.5), (12.5, -12.5)):
                    for p in new:
                        if p.get("setup") not in ("both", setup, None) or (tilt and p["group"] != "stand"):
                            continue
                        X = pose(p.get("follows"), dict(tilt=tilt, x=sx, y=sy))
                        if p["group"] == "stand":
                            X = shift((0, ax - ty, 0)) @ X
                        n = mesh(p, X)
                        for a, m in rail:
                            if a == "base_plate" and "_screw" in p["id"]:      # threads in tapped holes
                                continue
                            v = overlap(m, n)
                            if not v <= 0.5:
                                hits[(a, p["id"])] = max(hits.get((a, p["id"]), (0, 0)), (round(float(v), 1), tilt))
                            if a.startswith(("mpe_barrel", "objective_10x", "ring_light")):
                                gap = min(gap, m.bounds[0][2] - n.bounds[1][2])
            print(lens, "dz", dz, "inside range", lo <= dz <= hi, "overlaps (mm3, tilt)", hits, "smallest height gap under the lens", round(gap, 1))


if __name__ == "__main__":
    main()
