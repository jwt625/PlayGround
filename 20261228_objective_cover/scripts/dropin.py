"""Ring light adapter with three latch slots, and the lens cover that slides in under the nose and up into them.
Writes cad/ringlight_adapter_slots.* and cad/cover_drop_in.*, and checks the path for interference. Frame as in cad.py.
`dropin.py x2` or `x4` writes only that stiffer cover, cad/cover_drop_in_x2.* or _x4.*"""
import sys

import numpy as np
from build123d import Align, Box, Cylinder, Face, Pos, Rot, Solid, Wire, export_step, export_stl

from adapter import A
from adapter import adapter as plain_adapter
from cad import O, P, ROOT, objective, rev, sector

D = P["dropin"]
ANG = [180, 60, 300]  # spine leg first; the opening faces 0 deg
FRONT = A["z"][1]


def use(variant):
    """Switch to a cover variant from params.yaml (thicker legs and floor, same latch and slots)."""
    if variant:
        D.update(P["dropin_variants"][variant])


def radial_prism(pts):
    """Prism along the radius at 0 deg from a (width, z) outline."""
    w = Wire.make_polygon([(20, y, z) for y, z in pts], close=True)
    return Solid.extrude(Face(w), (12, 0, 0))


def slot_wall():
    """Outer wall of a slot (r, z), front face inward. The groove face is placed so the seated leg stays bent by `preload`."""
    r, rg, m = D["slot_r"][1], D["slot_groove_r"], D["slot_mouth"]
    zg = D["leg_r"][1] - D["preload"] + D["bump_z"][2] - r
    return [(r + m, FRONT), (r, FRONT - m), (r, zg), (rg, zg - (rg - r)), (rg, D["slot_z"])]


def adapter_slots():
    b = plain_adapter()
    w, ri = slot_wall(), D["slot_r"][0]
    rg = w[-1][0]
    prof = [(w[0][0] + 1, FRONT + 1), *w, ((ri + rg) / 2, D["slot_z"] - (rg - ri) / 2), (ri, D["slot_z"]), (ri, FRONT - 0.4), (ri - 0.4, FRONT), (ri - 0.4, FRONT + 1)]
    ring = rev(prof)
    h = D["tongue_half_deg"] + np.degrees(D["slot_side_clear"] / D["leg_r"][1])
    for a in ANG:
        b -= ring & sector(40, 30, 60, a - h, a + h, n=16)
        c = D["slot_side_chamfer"]
        mouth = rev([(ri, FRONT - c), (D["slot_r"][1], FRONT - c), (D["slot_r"][1], FRONT + 1), (ri, FRONT + 1)])
        for q in (1, -1):  # 45 deg along each side of the slot
            b -= mouth & (Rot(0, 0, a + q * h) * radial_prism([(-q * 2, FRONT - c), (0, FRONT - c), (q * (c + 1), FRONT + 1), (-q * 2, FRONT + 1)]))
    return b


def cover():
    (l0, l1), zf, zb = D["leg_r"], D["floor_z"], D["floor_z"] + D["floor_t"]
    rc, w = D["cup_r"], D["cup_wall"]
    body = rev([(0, zb), (l1 - 0.8, zb), (l1, zb - 0.8), (l1, zf), (0, zf)])
    body += rev([(rc, zf + 0.2), (rc, D["front_rim_z"]), (rc + w, D["front_rim_z"]), (rc + w, zf + 0.2)])
    body += rev([(rc, zf + 0.2), (rc, D["cradle_z"]), (rc + w, D["cradle_z"]), (rc + w, zf + 0.2)]) & sector(30, 40, 70, 180 - D["cradle_half"], 180 + D["cradle_half"])
    c0, c1, foot = D["bump_z"]
    lb, l0 = D.get("leg_in", l0), D.get("tongue_in", l0)  # inner faces below the holder and in the slot
    out, root = D.get("lean", 0), D.get("root_r")  # legs printed leaning outward by `lean` at the latch; rounded inner corner at the floor
    foot_in = [(lb - 1.2, zf), (lb, zf - 1.2)] if not root else [(lb - root * (1 - np.sin(a)), zf - root * (1 - np.cos(a))) for a in np.linspace(0, np.pi / 2, 9)]

    def ln(pts):
        return [(float(r + out * (zf - z) / (zf - (c0 + c1) / 2)) if z < zf else r, float(z)) for r, z in pts]

    leg = [(l0, FRONT), (l1, FRONT), (l1, zf), (l1, zf + 0.2), (foot_in[0][0], zf + 0.2), *foot_in] + ([(lb, FRONT + l0 - lb)] if lb < l0 else [])
    tongue = [(l0, FRONT + 1), (l1, FRONT + 1), (l1, foot), (D["bump_r"], c1), (D["bump_r"], c0), (D["tip_r"], D["tip_z"]), (l0 + 0.4, D["tip_z"]), (l0, D["tip_z"] + 0.8)]
    ring, tip = rev(ln(leg)), rev(ln(tongue))
    ribs = [rev(ln([(l1 - 0.2, z + 0.8), (l1 + 0.6, z), (l1 - 0.2, z - 0.8)])) for z in (52.0, 54.6, 57.2, 59.8)]
    for a in ANG:
        s = sector(40, 30, 70, a - D["leg_half_deg"], a + D["leg_half_deg"], n=16)
        body += ring & s
        w0, w1, zt, zk = D["tip_half_w"], l1 * np.sin(np.radians(D["tongue_half_deg"])) + 0.1, D["tip_z"], D["tip_taper_z"]
        taper = Rot(0, 0, a) * radial_prism([(-w0, zt), (w0, zt), (w1, zk), (w1, 55), (-w1, 55), (-w1, zk)])
        body += tip & sector(40, 30, 70, a - D["tongue_half_deg"], a + D["tongue_half_deg"], n=16) & taper
        for r in ribs:
            body += r & sector(40, 30, 70, a - 10, a + 10, n=16)
    n = D.get("dots", 0)
    for i in range(n):  # tells the variants apart
        body -= Pos((i - (n - 1) / 2) * 6, 0, zb - 0.4) * Cylinder(1.5, 1, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return body


def half_cover():
    return cover() & Pos(0, 0, 55) * Box(80, 40, 60, align=(Align.CENTER, Align.MIN, Align.CENTER))


def path_check(cv, ad):
    """Overlap volume of the rigid cover with objective and adapter along the path. Only the bumps may overlap, while they climb."""
    ob = objective("new")
    drop = D["drop"]
    print("  off center or turned while the legs enter (x mm, yaw deg, down mm: overlap with holder mm3)")
    for x, yaw in ((0.5, 0), (-0.5, 0), (0, 2), (0, -2), (0.5, 1)):
        row = []
        for s in (6, 5, 4.2):
            i = (Pos(x, 0, s) * Rot(0, 0, yaw) * cv) & ad
            sol = [] if i is None else i.solids()
            row.append(sum(q.volume for q in sol))
            for q in sol:  # a bump meets the outer wall; anything else is a leg on the side of its slot
                r0 = min(np.hypot(v.X, v.Y) for v in q.vertices())
                if q.volume > 1e-3 and r0 < D["slot_r"][1] - 0.3:
                    print(f"    side contact: x {x} yaw {yaw} down {s}, from r {r0:.2f}, {q.volume:.3f} mm3")
        print(f"    x {x:+.1f} yaw {yaw:+d}: ", *(f"down {s}: {v:.3f}" for s, v in zip((6, 5, 4.2), row)))
    d = 0.5 * np.array([np.sin(np.radians(60))])[0]
    print(f"  tongue to slot side {D['slot_side_clear']:.2f} mm, needed for 0.5 mm off center {d:.2f} mm")
    for tag, poses in (("side entry", [(-x, drop) for x in (48, 40, 32, 24, 16, 8, 4, 0)]), ("up", [(0, s) for s in (6, 4.5, 3, 2, 1, 0.5, 0)])):
        for x, s in poses:
            c = Pos(x, 0, s) * cv
            v = []
            for o in (ob, ad):
                i = c & o
                v.append(0.0 if i is None else sum(q.volume for q in i.solids()))
            print(f"  {tag} x {x:.0f} down {s:.1f}: overlap objective {v[0]:.3f} adapter {v[1]:.3f} mm3")


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else None
    use(variant)
    out = ROOT / "cad"
    zb = D["floor_z"] + D["floor_t"]
    cv, ad = cover(), adapter_slots()
    for name, s, z in [(f"cover_drop_in_{variant}", cv, zb)] if variant else [("ringlight_adapter_slots", ad, FRONT), ("cover_drop_in", cv, zb)]:
        s = Pos(0, 0, z) * Rot(180, 0, 0) * s
        export_step(s, str(out / f"{name}.step"))
        export_stl(s, str(out / f"{name}.stl"), tolerance=0.01, angular_tolerance=0.08)
        bb = s.bounding_box()
        print(f"{name}: solids {len(s.solids())} valid {s.is_valid} {s.volume/1000:.2f} cm3 {s.volume/1000*1.24:.1f} g  {bb.size.X:.2f} x {bb.size.Y:.2f} x {bb.size.Z:.2f} zmin {bb.min.Z:.3f}")
    print(f"lowest point during entry {zb + D['drop']:.1f}, nose {O['new']['length']}, sample {O['new']['length'] + O['working_distance']}")
    path_check(cv, ad)
