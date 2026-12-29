"""Ring light adapter: stiff snap fingers on the objective's grip ring inside a rigid sleeve with three countersunk screw holes.
Writes cad/ringlight_adapter.* (front face on the bed) and a stand-in ring light."""
import math

from build123d import Align, Box, Cone, Cylinder, Pos, Rot, export_step, export_stl

from cad import R_CUP, R_IN, RB, ROOT, O, P, rev

A, L = P["adapter"], P["ringlight"]


def lip():
    lr = A["lip_r"]
    zc = O["ring_z"][0] + (lr - RB) + A["lip_preload"]
    top = zc - A["lip_land"] - (R_IN - lr) / math.tan(math.radians(A["lip_leadin_deg"]))
    return [(R_IN, top), (lr, zc - A["lip_land"]), (lr, zc), (R_IN, zc + R_IN - lr)], top


def adapter():
    (z0, z1), ro = A["z"], A["outer_d"] / 2
    ri, rf = ro - A["sleeve_wall"], R_IN + A["finger_t"]
    pts, top = lip()
    assert top >= z0 - 0.3, top
    zs = O["ring_z"][1] + A["seat_gap"]  # front edge of the grip ring rests on a matching 45 deg cone
    zr = A["root_z"]
    seat = [(R_IN, zs - (R_IN - RB)), (R_CUP, zs - (R_CUP - RB))]
    c, w = 0.8, ri - rf
    b = rev([(rf, top), *pts, *seat, (R_CUP, z1 - 1.0), (R_CUP + 1.0, z1), (ro - c, z1), (ro, z1 - c), (ro, z0 + c), (ro - c, z0), (ri, z0),
             (ri, zr + 0.4 - w / 2), (ri - w / 2, zr + 0.4), (rf, zr + 0.4 - w / 2)])
    n = A["fingers"]
    for i in range(n):
        a = Rot(0, 0, 360 / n * (i + 0.5))
        h = zr - A["slot_w"] / 2
        b -= a * Pos((R_CUP + rf) / 2, 0, z0 - 5) * Box(rf - R_CUP + 1.2, A["slot_w"], h - z0 + 5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        b -= a * Pos((R_CUP + rf) / 2, 0, h) * Cylinder(A["slot_w"] / 2, rf - R_CUP + 1.2, rotation=(0, 90, 0))
    d, hd = A["csk_d"], A["hole_d"]
    for i in range(L["screws"]):
        a = Rot(0, 0, 360 / L["screws"] * i) * Pos(ro, 0, A["screw_z"]) * Rot(0, -90, 0)  # local z points at the axis
        dep = (d - hd) / 2
        b -= a * Pos(0, 0, -0.5) * Cone(d / 2 + 0.5, hd / 2, dep + 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        b -= a * Cylinder(hd / 2, A["hole_depth"], align=(Align.CENTER, Align.CENTER, Align.MIN))
    return b


def ringlight():
    """Stand-in: only the user's three sizes and the screw layout are real."""
    h, ro, ri = L["height"], L["outer_d"] / 2, L["bore_d"] / 2
    z0 = A["z"][0]
    b = rev([(ri, z0), (ro - 7, z0), (ro - 7, z0 + 13), (ro, z0 + 16), (ro, z0 + h - 1), (ro - 1, z0 + h), (ri + 2, z0 + h), (ri, z0 + h - 3)])
    tip = A["outer_d"] / 2 - A["hole_depth"] + 0.1
    for i in range(3):
        a = Rot(0, 0, 120 * i)
        b += a * Pos(tip, 0, A["screw_z"]) * Cylinder(1.5, 34, rotation=(0, 90, 0), align=(Align.CENTER, Align.CENTER, Align.MIN))
        b += a * Pos(tip + 34, 0, A["screw_z"]) * Cylinder(3.5, 7, rotation=(0, 90, 0), align=(Align.CENTER, Align.CENTER, Align.MIN))
    return b


if __name__ == "__main__":
    out = ROOT / "cad"
    for name, s in {"ringlight_adapter": adapter(), "ringlight_standin": ringlight()}.items():
        s = Pos(0, 0, A["z"][1]) * Rot(180, 0, 0) * s
        export_step(s, str(out / f"{name}.step"))
        export_stl(s, str(out / f"{name}.stl"), tolerance=0.01, angular_tolerance=0.08)
        bb = s.bounding_box()
        print(f"{name}: solids {len(s.solids())} valid {s.is_valid} {s.volume/1000:.2f} cm3 {s.volume/1000*1.24:.1f} g  {bb.size.X:.2f} x {bb.size.Y:.2f} x {bb.size.Z:.2f} zmin {bb.min.Z:.3f}")
