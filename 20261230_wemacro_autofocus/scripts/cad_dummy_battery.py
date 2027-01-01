"""Dummy LP-E6N for the 80D: a printed block with one bent metal strip each for + and -, wires soldered on, fed from a bench supply.
A strip drops into its slot from the label side; its foot is caught between the end wall and a rib of the lid.
Outer shape and slots from a public CAD model of the LP-E6 (38.5 x 57 x 20.5), compared with photos of his battery. T and C stay empty.
Frame: x across, y = 0 at the contact end, z = 0 at the label side. Seen from the label side with the contacts up: - at x = -1.25, + at x = +1.25.
Usage: uv run python scripts/cad_dummy_battery.py <settings project.3mf>"""
import base64
import json
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh

import plate_3mf as pl

OUT = Path(__file__).resolve().parents[1] / "cad/dummy_battery"
SHRINK = 0.3                  # smaller than the battery all around; the length stays, for the latch and the contacts
L, PITCH = 56.8, 2.5
CHAN, WALL_END, DEEP = 1.7, 5.0, 3.6     # slot for a strip: width (0.8 wall between + and -), length, depth from the label side
LID = 4.5
T, Z0, Z1 = 0.25, 1.5, 3.5                # strip: thickness, and its 2 mm of width between these heights
FOOT = 6.0                               # length of the foot, the wire is soldered to its outer half
BLADE = 0.6                              # camera contact, NOT measured: the real slot is 0.6 wide in the CAD model
LID_SCREW = [(0.0, 27.0), (0.0, 46.5)]
HOLE, HEAD = 4.2, 6.2                    # his heat-set inserts; M3 socket head
EXIT = (5.5, 8.3)                        # z of the wire holes
BOW, PRESS = 0.8, 0.5                    # spring bow of a strip, and how far the blade pushes it: still touches when the block sits 0.3 to one side
NOTCH = (-2.6, 2.6, 50.75, 55.8, -1, 3.2)   # pocket for the latch, as on the battery (4.75 square, 3 deep)
SET = {"wall_loops": "3", "sparse_infill_density": "25%", "enable_support": "0", "brim_type": "outer_only", "brim_width": "4"}


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def outline(inset):
    """Cross section in x, z."""
    a = np.radians(np.linspace(0, 90, 24))
    arc = [(9.5 + 9.75 * np.cos(t), 11.5 + 9.0 * np.sin(t)) for t in a]
    pts = [(-17.75, 0), (19.25, 0), (19.25, 11.5), *arc[1:], *[(-x, z) for x, z in arc[::-1]], (-19.25, 11.5), (-19.25, 5.0), (-17.75, 3.35)]
    return mf.CrossSection([pts]).offset(-inset, mf.JoinType.Miter)


def prism(section, y0, y1):
    return section.extrude(y1 - y0).rotate((90, 0, 0)).translate((0, y1, 0))


def rod(x, y, z0, z1, d):
    return mf.Manifold.cylinder(z1 - z0, d / 2, d / 2, 48).translate((x, y, z0))


def post(x, y, top, w=8.4):
    """Screw post from the back wall; its far side slopes at 45 degrees, so it prints standing without support."""
    h = 19.0 - top
    return mf.Manifold.hull(box(x - w / 2, x + w / 2, y - w / 2, y + w / 2, top, 19.0) + box(x - w / 2, x + w / 2, y + w / 2, min(y + w / 2 + h, 54.5), 18.5, 19.0))


def body():
    b = prism(outline(SHRINK), 0, L)
    for y0, y1 in ((17.5, 25.0), (37.0, 48.5)):                     # gaps between the edge tabs
        b -= box(16.15, 20, y0 - 0.15, y1 + 0.15, -1, 2.4) + box(-20, -16.15, y0 - 0.15, y1 + 0.15, -1, 2.4)
    for y0, y1 in ((-1, 35.5), (37.0, 55.0)):                       # grooves above the tabs
        b -= mf.Manifold.hull(box(16.15, 20, y0, y1, 2.1, 4.55) + box(18.9, 20, y0, y1, 2.1, 6.15)) + mf.Manifold.hull(box(-20, -16.15, y0, y1, 2.1, 3.6) + box(-20, -19.05, y0, y1, 2.1, 5.15))
    b -= box(-15.55, -12.35, -1, 15.65, -1, 1.65) + box(13.15, 16.15, -1, 15.65, -1, 1.65)       # two long grooves of the label side, from the photo
    for x in (6.05, 10.6):
        b -= box(x - 1.5, x + 1.5, -1, 8.2, -1, 1.2) + box(x - 1.5, x + 1.5, -1, 1.2, -1, 4.0)   # room for the camera's T and C springs
    hollow = prism(outline(2.2), 10.0, 53.6) ^ box(-13.2, 13.2, 10.0, 53.6, -1, 18.3)
    b -= hollow
    for (x, y), top in [(p, LID) for p in LID_SCREW]:
        b += post(x, y, top) ^ prism(outline(1.0), 9.0, 54.5)
    b -= box(-13.2, 13.2, 10.0, 53.6, -1, LID)
    for p in LID_SCREW:
        b -= rod(*p, LID - 0.5, LID + 9.0, HOLE)
    b -= box(-4.0, 4.0, 6.3, 10.1, -1, 1.5)                        # seat of the lid's tongue
    b -= box(-9, 9, 53.5, 55.2, -1, LID - 2.4)                      # seat of the lid at the far end
    for s in (-1, 1):
        x = s * PITCH / 2
        b -= box(x - CHAN / 2, x + CHAN / 2, -1, WALL_END, -1, DEEP)
        b -= box(min(s * 1.3, s * 2.1), max(s * 1.3, s * 2.1), WALL_END - 0.1, 10.1, -1, DEEP)   # way for the strip, along the outer wall
        b -= mf.Manifold.hull(box(x - CHAN / 2, x + CHAN / 2, 0.8, 0.9, -1, DEEP) + box(x - 1.05, x + 1.05, -1, 0, -1, DEEP))
    for x in (-8.8, 8.8):
        b -= box(x - 2.0, x + 2.0, 53.0, 58, *EXIT)                 # room for one wire or both
    b -= box(6.5, 20, L - 2.0, 58, EXIT[0], EXIT[1] + 1.0) + box(-20, -6.5, L - 2.0, 58, EXIT[0], EXIT[1] + 1.0)    # groove to the side; the middle stays full length for the latch
    b -= box(*NOTCH)
    return b


def lid():
    c = 0.2
    d = box(-13.2 + c, 13.2 - c, 10.0 + c, 53.6 - c, SHRINK, LID - 0.05)
    d += box(-4.0 + c, 4.0 - c, 6.3 + c, 11, SHRINK, 1.4) + box(-9 + c, 9 - c, 53, 55.2 - c, SHRINK, LID - 2.5)
    d -= box(-15.55, -12.35, -1, 15.65, -1, 1.65)
    d -= box(*NOTCH)
    for x, y in LID_SCREW:
        d -= rod(x, y, -1, 8, 3.4) + rod(x, y, -1, 3.3, HEAD)
    d -= box(-12.0, 12.0, 9.9, 17.0, 1.4, 8)                        # room for the feet, the solder and the wires
    for k in (-1, 1):
        d += box(min(k * 1.2, k * 4.6), max(k * 1.2, k * 4.6), 10.0 + T + 0.15, 12.2, 1.2, LID - 0.05)      # rib behind each foot
    return d


def strip_path(s, press=0.0):
    """Middle line of a strip in x, y. The bow reaches past the blade's side; press = how far the blade pushes it back."""
    out = PITCH / 2 + CHAN / 2 - T / 2
    y = np.linspace(0.6, 4.6, 21)
    bow = (BOW - press) * np.sin(np.pi * (y - 0.6) / 4.0) ** 2
    return [(s * (out - b), v) for b, v in zip(bow, y, strict=True)] + [(s * out, 10.0 + T / 2), (s * (out + FOOT), 10.0 + T / 2)]


def strip(s, press=0.0):
    m = mf.Manifold()
    p = strip_path(s, press)
    for a, b in zip(p[:-1], p[1:], strict=True):
        m += mf.Manifold.hull(rod(*a, Z0, Z1, T) + rod(*b, Z0, Z1, T))
    return m


def tm(m):
    q = m.to_mesh()
    return trimesh.Trimesh(np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts), process=True)


def main():
    (OUT / "print").mkdir(parents=True, exist_ok=True)
    b, d = body(), lid()
    st = [strip(-1), strip(1)]
    pin = [box(k * PITCH / 2 - BLADE / 2, k * PITCH / 2 + BLADE / 2, 0.2, 4.4, Z0, Z1) for k in (-1, 1)]
    blob = [box(min(k * 5.2, k * 8.2), max(k * 5.2, k * 8.2), 10.3, 12.3, 1.5, 3.9) for k in (-1, 1)]
    ok = {"body one piece": len(b.decompose()) == 1, "lid one piece": len(d.decompose()) == 1, "lid and body apart": (b ^ d).volume() < 0.01,
          "inside the battery's outline": (b - prism(outline(0.25), -0.01, 57)).volume() < 0.01,
          "strips free of body and lid": all((t ^ q).volume() < 0.01 for t in st for q in (b, d)),
          "strips can drop in from the label side": all((t.translate((0, 0, -h)) ^ b).volume() < 0.01 for t in st for h in (1, 2, 3, 4)),
          "room for solder and wire": all((t ^ q).volume() < 0.01 for t in blob for q in (b, d)),
          "strip touches the blade": all((t ^ q).volume() > 0.01 for t, q in zip(st, pin, strict=True)),
          "pressed strip clears the blade": all((strip(k, PRESS + 0.02) ^ q).volume() < 0.01 for k, q in zip((-1, 1), pin, strict=True)),
          "strip held by wall and rib": all((t.translate((0, v, 0)) ^ q).volume() > 0.01 for t in st for v, q in ((-0.3, b), (0.3, d)))}
    print("gap between the strips", round(st[0].min_gap(st[1], 9), 2), "flat length of a strip %.1f" % sum(np.hypot(*np.subtract(u, v)) for u, v in zip(strip_path(1)[:-1], strip_path(1)[1:], strict=True)))
    ok["still touches, 0.3 to one side"] = all((st[i] ^ pin[i].translate((-k * 0.3, 0, 0))).volume() > 0.01 for i, k in enumerate((-1, 1)))
    ok["room to press, 0.3 to the other side"] = all((strip(k, BOW) ^ pin[i].translate((k * 0.29, 0, 0))).volume() < 0.01 for i, k in enumerate((-1, 1)))
    ok["latch pocket open, edge behind it solid"] = all((box(-2.37, 2.37, 50.95, 55.7, 0, 3) ^ q).volume() < 0.01 for q in (b, d)) and abs((box(-2.4, 2.4, 55.85, L, 0.4, 5) - b).volume()) < 0.01
    ok["end face full length in the middle"] = abs((box(-6, 6, 55.9, L, 0.4, 18) - b).volume()) < 0.01
    wire = [box(x - 0.85, x + 0.85, 40, 58, EXIT[0] + 0.3, EXIT[1] - 0.3) for x in (-9.7, -7.9, 7.9, 9.7)]     # 22 AWG, 1.7 outside, both through one hole
    ok["wire ways open"] = all((w ^ q).volume() < 0.01 for w in wire for q in (b, d))
    cavity_end = box(-3, 3, 53.6, L - 2.0, EXIT[0] + 0.1, EXIT[1])
    ok["end wall 1.2 solid"] = abs((cavity_end - b).volume()) < 0.01
    slot = [box(s * PITCH / 2 - CHAN / 2, s * PITCH / 2 + CHAN / 2, 0, WALL_END, 0, DEEP) for s in (-1, 1)]
    ok["both slots empty"] = all((b ^ s).volume() < 0.01 for s in slot)
    print(json.dumps(ok, indent=1), "wall between the slots", round(slot[0].min_gap(slot[1], 5), 2), "lid gap", round(b.min_gap(d, 5), 2))
    web = {"T": T, "Z0": Z0, "Z1": Z1, "LID": LID, "BLADE": BLADE, "screws": LID_SCREW, "free": [[float(v) for v in q] for q in strip_path(1)], "pressed": [[float(v) for v in q] for q in strip_path(1, PRESS)]}
    for n, m in (("body", b), ("lid", d)):
        web[n] = base64.b64encode(tm(m).triangles.astype("<f4").tobytes()).decode()
    (OUT.parents[1] / "web/dummy/parts.json").write_text(json.dumps(web))
    size = {}
    for n, m, turn in (("body", b, (-90, 0, 0)), ("lid", d, (0, 0, 0))):    # body stands on its far end, contacts up; lid lies on its outer side
        t = tm(m)
        assert t.is_watertight, n
        t.export(OUT / f"{n}.stl")
        q = tm(m.rotate(turn))
        q.apply_translation(-q.bounds[0])
        q.export(OUT / f"print/{n}.stl")
        size[n] = q.extents.round(1).tolist()
    test = b.trim_by_plane((0, -1, 0), -9.0)                       # fit piece: contact end only
    q = tm(test.rotate((-90, 0, 0)))
    q.apply_translation(-q.bounds[0])
    q.export(OUT / "print/fit_end.stl")
    size["fit_end"] = q.extents.round(1).tolist()
    print(size)
    pl.SET = SET
    pl.ROOT = type("R", (), {"__truediv__": lambda self, p: OUT / "print" / Path(p).name})()
    for name, parts in (("dummy_battery", [("body", 50, 70, 0), ("lid", 105, 60, 0)]), ("fit_end", [("fit_end", 70, 75, 0)])):
        pl.write(Path(sys.argv[1]), OUT / f"{name}.3mf", parts)
        print(name, "%.0f min %.0f g" % pl.sliced(OUT / f"{name}.3mf"), flush=True)
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
