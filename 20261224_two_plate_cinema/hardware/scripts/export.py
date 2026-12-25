"""Exports from the CAD: STEP, GLB, motion table, section drawings and STL input for the renders."""

import json
import struct
import sys
from math import cos, radians, sin
from pathlib import Path

import numpy as np
import trimesh
from build123d import Compound, Plane, Polyline, Rot, export_step, make_face
from drive import A_CAM, A_HMOTOR, A_LMOTOR, A_MMOTOR, A_RING, lifts, parts, rest

OUT = Path(__file__).resolve().parent.parent / "out"
WEB = OUT.parent.parent / "web/data/clockwork"
COLOR = {
    "fused silica": "#7fd4ff", "window glass": "#5f8fa8", "titanium": "#a9a296", "440C steel": "#d9dde3", "silicon nitride": "#4a4a52",
    "NdFeB magnet": "#c04a4a", "brass": "#c9a24a", "steel": "#8f98a3", "bearing steel": "#b9c2cc", "aluminium": "#5a6675",
    "hardened steel": "#aab4bf", "bronze": "#a8743d", "polymer": "#d8d3c4", "motor": "#3a4048", "spring steel": "#9fb0a0", "acrylic": "#6d86a0",
}


def solids(shape):
    if isinstance(shape, (list, tuple)):
        return [x for s in shape for x in solids(s)]
    return list(shape.solids())


def mesh(shape, tol=0.02, ang=0.35):
    vs, fs, n = [], [], 0
    for s in solids(shape):
        v, f = s.tessellate(tol, ang)
        vs += [(p.X, p.Y, p.Z) for p in v]
        fs += [(a + n, b + n, c + n) for a, b, c in f]
        n = len(vs)
    return np.array(vs), np.array(fs)


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def linear(h):
    return tuple(((c / 255) / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4) for c in rgb(h))


def glb():
    """GLB written directly: positions as floats, normals as bytes, 16-bit indices where they fit. Group nodes carry the motion, units mm, z along the beam."""
    blob, views, accessors, meshes, nodes, materials, mat_index = bytearray(), [], [], [], [], [], {}

    def add(data, target, comp, kind, count, stride=None, **extra):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target) | ({"byteStride": stride} if stride else {}))
        blob.extend(data)
        accessors.append(dict(bufferView=len(views) - 1, componentType=comp, type=kind, count=count) | extra)
        return len(accessors) - 1

    def material(m):
        if m not in mat_index:
            glass = m in ("fused silica", "window glass", "acrylic")
            a = {"fused silica": 0.55, "window glass": 0.35, "acrylic": 0.12}.get(m, 1.0)
            metal = 0.0 if glass or m in ("polymer", "motor", "silicon nitride") else 0.75
            materials.append(dict(name=m, alphaMode="BLEND" if a < 1 else "OPAQUE", pbrMetallicRoughness=dict(
                baseColorFactor=[*(round(c, 4) for c in linear(COLOR[m])), a], metallicFactor=metal, roughnessFactor=0.1 if glass else 0.42)))
            mat_index[m] = len(materials) - 1
        return mat_index[m]

    groups, tris = {}, 0
    for p in parts():
        base = p.name.rstrip("0123456789").strip()         # equal parts share one mesh so that the file stays small
        v, f = mesh(p.shape, *((0.08, 0.9) if "spring" in p.name else (0.05, 0.6) if "ball" in p.name.lower() else (0.03, 0.22)))
        vv, ff, _ = groups.setdefault(p.group, {}).setdefault(base, ([], [], p.material))
        ff.append(f + sum(len(x) for x in vv))
        vv.append(v)
    root = dict(name="clock", matrix=[1e-3, 0, 0, 0, 0, 0, -1e-3, 0, 0, 1e-3, 0, 0, 0, 0, 0, 1], children=[])
    nodes.append(root)
    for g, items in groups.items():
        node = dict(name=g, children=[])
        nodes.append(node)
        root["children"].append(len(nodes) - 1)
        for base, (vv, ff, m) in items.items():
            t = trimesh.Trimesh(np.vstack(vv), np.vstack(ff), process=False)
            v = t.vertices.astype("<f4")
            n = np.zeros((len(v), 4), "i1")
            n[:, :3] = np.round(t.vertex_normals * 127)
            i = t.faces.astype("<u2" if len(v) < 65536 else "<u4")
            tris += len(i)
            prim = dict(material=material(m), indices=add(i.tobytes(), 34963, 5123 if i.dtype.itemsize == 2 else 5125, "SCALAR", i.size), attributes=dict(
                POSITION=add(v.tobytes(), 34962, 5126, "VEC3", len(v), min=v.min(0).tolist(), max=v.max(0).tolist()),
                NORMAL=add(n.tobytes(), 34962, 5120, "VEC3", len(v), stride=4, normalized=True)))
            meshes.append(dict(name=base, primitives=[prim]))
            nodes.append(dict(name=base, mesh=len(meshes) - 1))
            node["children"].append(len(nodes) - 1)
    ext = ["KHR_mesh_quantization"]
    blob.extend(b"\0" * (-len(blob) % 4))
    js = json.dumps(dict(asset=dict(version="2.0", generator="glass clock drive export"), extensionsUsed=ext, extensionsRequired=ext, scene=0, scenes=[dict(nodes=[0])],
                         nodes=nodes, meshes=meshes, materials=materials, accessors=accessors, bufferViews=views, buffers=[dict(byteLength=len(blob))]), separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    for d in (OUT, WEB):
        (d / "clock_drive.glb").write_bytes(out)
    print("glb", len(out), "triangles", tris)


def motion():
    rows = [[c, *(round(x, 4) for x in lifts(c))] for c in range(0, 81, 2)]
    pivot = lambda r, a: [round(r * cos(radians(a)), 4), round(r * sin(radians(a)), 4)]
    b = json.loads((OUT / "budget.json").read_text())       # written by budget.py
    lim, tot = b["limits_for_correlation_0.9"], b["total_sideways_um_rms"]["ordinary ground grooves, 1 um"]
    text = json.dumps(dict(
        note="Heights in mm for each cam angle in degrees. Turn hour groups about the beam by 30 degrees per hour and minute groups by 6 degrees per minute, only while lifted.",
        columns=["cam_deg", "hour_elevator_and_carrier", "minute_elevator_and_carrier", "hour_cell", "minute_cell"], rows=rows,
        rest_deg=0, minute_lifted_deg=40, both_lifted_deg=80, pinion_ratio=-6, lift_pinion_turns_per_cam_turn=9,
        pivots_mm={"hour pinion": pivot(A_RING, A_HMOTOR), "minute pinion": pivot(A_RING, A_MMOTOR), "lift pinion": pivot(A_CAM, A_LMOTOR)},
        spring_mm={"Hour spring": [-4.5, 4.2], "Minute spring": [round(rest()[1]["ez"] + 2.5, 3), 20.5]},
        time_s=dict(lift=0.15, minute_turn=0.10, hour_turn=0.25),
        budget=dict(limit_um=lim["sideways_um_both_plates_opposite_ways"], limit_mrad=lim["rotation_mrad_both_plates_opposite_ways"],
                    hour_um=round(tot["hour"], 1), minute_um=round(tot["minute"], 1), rotation_mrad=round(b["seat_errors"]["hour"]["1.0 um per ball seat"]["rotation_rms_mrad"], 2)),
        explode_mm=json.loads((OUT.parent / "explode.json").read_text())))
    for d in (OUT, WEB):
        (d / "motion.json").write_text(text)


def step():
    comp = []
    for p in parts():
        c = Compound(children=[s for s in solids(p.shape)])
        c.label = p.name
        comp.append(c)
    export_step(Compound(children=comp, label="Glass clock drive"), OUT / "clock_drive.step")
    print("step", (OUT / "clock_drive.step").stat().st_size)


def outline(wire, f):
    """Closed outline as points; edges are chained end to end whatever their own direction."""
    segs = []
    for e in wire.edges():
        n = 2 if e.geom_type.name == "LINE" else 48
        segs.append([f(e.position_at(i / (n - 1))) for i in range(n)])
    pts = segs.pop(0)
    near = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    while segs:
        i, flip = min(((i, k) for i in range(len(segs)) for k in (0, 1)), key=lambda t: near(pts[-1], segs[t[0]][-t[1]]))
        q = segs.pop(i)
        pts += (q[::-1] if flip else q)[1:]
    return pts


def section(angle, ps):
    """Cut faces in the half plane at the given angle, as lists of closed outlines in (radius, z)."""
    half = Rot(0, 0, angle) * (Plane.XZ * make_face(Polyline((0, -60), (60, -60), (60, 50), (0, 50), close=True)))
    res = []
    c, s = cos(radians(angle)), sin(radians(angle))
    for p in ps:
        for body in solids(p.shape):
            b = body.bounding_box()
            cut = body.intersect(half)
            if cut is None:
                continue
            for f in (cut if isinstance(cut, (list, tuple)) else [cut]):
                for g in f.faces():
                    loops = []
                    for w in [g.outer_wire(), *g.inner_wires()]:
                        loops.append(outline(w, lambda v: (v.X * c + v.Y * s, v.Z)))
                    res.append((p.name, p.material, loops))
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    what = sys.argv[1:] or ["glb", "motion", "step"]
    for w in what:
        dict(glb=glb, motion=motion, step=step)[w]()
