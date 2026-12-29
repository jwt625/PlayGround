"""Build the objective and both covers as solids. Writes cad/*.step and cad/*.stl.
z = distance from the mounting shoulder (positive toward the sample). Covers are exported for printing, floor on the bed."""
import math
from pathlib import Path

import yaml
from build123d import (
    Align,
    Axis,
    Box,
    BuildLine,
    BuildPart,
    BuildSketch,
    Cylinder,
    Face,
    Plane,
    Polyline,
    Pos,
    Rot,
    Solid,
    Wire,
    export_step,
    export_stl,
    extrude,
    make_face,
    revolve,
)

ROOT = Path(__file__).resolve().parents[1]
P = yaml.safe_load((ROOT / "config/params.yaml").read_text())
O, C, S, A, PR = P["objective"], P["cover"], P["side"], P["axial"], P["print"]
RB, RR = O["body_d"] / 2, O["ring_d"] / 2
R_CUP, R_IN = RB + PR["body_clear"], RR + PR["ring_clear"]


def rev(pts, angle=360):
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.Z, revolution_arc=angle)
    return b.part


def sector(r, z0, z1, a0, a1, n=48):
    """Wedge prism between angles a0..a1 (deg)."""
    pts = [(0, 0)] + [(r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    w = Wire.make_polygon([(x, y, z0) for x, y in pts], close=True)
    return Solid.extrude(Face(w), (0, 0, z1 - z0))


def ring_profile(ver="new"):
    z0, z1 = O["old"]["ring_z"] if ver == "old" else O["ring_z"]
    c = O["ring_chamfer"]
    return [(RB, z0), (RR, z0 + c), (RR, z1 - c), (RB, z1)]


def outer_profile(ver="new"):
    """(r, z) polyline of the objective's outside, mount to nose."""
    p = [(RB - O["rear_chamfer"], 0), (RB, O["rear_chamfer"]), *ring_profile(ver)]
    if ver == "new":
        n = O["new"]
        fr = n["face_d"] / 2
        p += [(RB, n["length"] - (RB - fr)), (fr, n["length"])]
    else:
        n = O["old"]
        zs = n["length"] - n["nose_len"]
        p += [(RB, zs - 0.4), (RB - 0.4, zs), (n["nose_d"] / 2, zs), (n["nose_d"] / 2, n["length"] - 0.5), (n["nose_face_d"] / 2, n["length"])]
    return p


def objective(ver="new"):
    tr, (rl, rd) = O["thread_d"] / 2, O["thread_relief"]
    tl, pitch = O["thread_len"], 25.4 / 36
    prof = outer_profile(ver)
    pts = [(0, -tl), (tr - 1.0, -tl), (tr - 0.4, -tl + 0.3)]
    z = -tl + 0.3
    while z + pitch < -rl:  # thread crests as rings
        pts += [(tr, z + pitch * 0.4), (tr, z + pitch * 0.6), (tr - 0.43, z + pitch)]
        z += pitch
    pts += [(rd / 2, -rl), (rd / 2, 0), *prof]
    front = prof[-1][1]
    rb = O["new"]["bore_d"] / 2 if ver == "new" else O["old"]["nose_face_d"] / 2 - 1
    rec = O["new"]["lens_recess"]
    pts += [(rb, front), (rb, front - rec - 1.2)]  # recessed convex front lens
    rs = 45.0
    pts += [(rb * k / 8, front - rec + (math.sqrt(rs**2 - (rb * k / 8) ** 2) - rs) * 1.0) for k in range(7, -1, -1)]
    body = rev(pts)
    ch, dp = O["groove_chord"], O["groove_depth"]
    rg = ((ch / 2) ** 2 + dp**2) / (2 * dp)
    z0, z1 = O["old"]["ring_z"] if ver == "old" else O["ring_z"]
    for i in range(O["ring_grooves"]):
        a = 360 / O["ring_grooves"] * i
        cut = Cylinder(rg, z1 - z0 - 0.02, align=(Align.CENTER, Align.CENTER, Align.MIN))
        body -= Rot(0, 0, a) * Pos(RR - dp + rg, 0, z0 + 0.01) * cut
    return body


def seat_z(r):  # the 45 deg nose chamfer of the current model
    n = O["new"]
    return n["length"] - (RB - n["face_d"] / 2) + (RB - r)


def lip_pts(r_wall):
    """Lip section (r, z), top first; the catch face lies along the ring's rear 45 deg edge."""
    lr = C["lip_r"]
    z_catch = O["ring_z"][0] + (lr - RB) + C["lip_preload"]
    lead = (r_wall - lr) / math.tan(math.radians(C["lip_leadin_deg"]))
    z_top = z_catch - C["lip_land"] - lead
    return [(r_wall, z_top), (lr, z_catch - C["lip_land"]), (lr, z_catch), (r_wall, z_catch + (r_wall - lr))], z_top


def cup_inner():
    """Inside of the nose cup, from the axis outward."""
    ri = O["new"]["face_d"] / 2 + 0.1
    return [(0, C["floor_z"]), (ri, C["floor_z"]), (ri, seat_z(ri)), (C["seat_r"], seat_z(C["seat_r"])), (R_CUP, seat_z(C["seat_r"]))]


def side_cover():
    ro = R_IN + S["wall"]
    _, z_top = lip_pts(R_IN)
    zb = C["floor_z"] + C["floor_t"]
    rim = S["rim_z"]
    body = rev([(0, zb), (ro - 0.8, zb), (ro, zb - 0.8), (ro, z_top), (R_IN, z_top), (R_IN, rim), (R_CUP, rim + 0.0), *cup_inner()[::-1]])
    # side opening: one flat 45 deg cut from the rim up to the full wrap (prints without support), then straight up
    x0, x1 = ro * math.cos(math.radians(S["spine_half"])), ro * math.cos(math.radians(S["wrap_half"]))
    zk = rim - (x0 - x1)
    with BuildPart() as cut:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline((x0, rim), (x1, zk), (x1, z_top - 1), (-ro - 5, z_top - 1), (-ro - 5, rim), close=True)
            make_face()
        extrude(amount=ro + 5, both=True)
    body -= cut.part
    lip, _ = lip_pts(R_IN)
    la0, la1 = S["lip_arc"]
    ring = rev([*lip, (R_IN + 0.4, lip[-1][1]), (R_IN + 0.4, lip[0][1])])
    for sgn in (1, -1):
        body += ring & sector(ro, z_top - 1, lip[-1][1] + 1, *sorted((sgn * la0, sgn * la1)), n=24)
    # lead-in: bevel the inside of the arm tips so the barrel pushes them apart
    yi = math.sqrt(R_IN**2 - x1**2)
    for sgn in (1, -1):
        body -= Pos(x1, sgn * yi, zk + 1) * Rot(0, 0, 45) * Box(1.5, 1.5, 40, align=(Align.CENTER, Align.CENTER, Align.MAX))
    # thumb ribs on the back
    rib = None
    for k in range(5):
        z = 44 - 3.2 * k
        q = rev([(ro - 0.3, z + 1.1), (ro + 0.8, z), (ro - 0.3, z - 1.1)]) & sector(ro + 3, z - 2, z + 2, -26, 26, n=16)
        rib = q if rib is None else rib + q
    return body + rib


def axial_cover():
    ro = R_IN + A["wall"]
    lip, z_top = lip_pts(R_IN)
    zb = C["floor_z"] + C["floor_t"]
    zr = A["root_z"]
    roc = R_CUP + A["cup_wall"] + 0.6
    body = rev([(0, zb), (roc - 0.8, zb), (roc, zb - 0.8), (roc, zr + 4), (ro, zr + 2), (ro, z_top), *lip, (R_IN, zr - 1), (R_CUP, zr + 1), *cup_inner()[::-1]])
    n = A["fingers"]
    for i in range(n):
        slot = Box(8, A["slot_w"], zr - z_top + 1, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tip = Cylinder(A["slot_w"] / 2, 8, rotation=(0, 90, 0))
        body -= Rot(0, 0, 360 / n * (i + 0.5)) * Pos(ro, 0, z_top - 1) * slot
        body -= Rot(0, 0, 360 / n * (i + 0.5)) * Pos(ro, 0, zr) * tip
    # grip ribs on the closed cup, 45 deg flanks so they print clean
    for k in range(3):
        z = 60.0 - 2.8 * k
        body += rev([(roc - 0.3, z + 1.0), (roc + 0.7, z), (roc - 0.3, z - 1.0)])
    return body


def main():
    out = ROOT / "cad"
    zb = C["floor_z"] + C["floor_t"]
    flip = lambda s: Rot(180, 0, 0) * s
    parts = {
        "objective_378-803-3": objective("new"),
        "objective_378-803-2": objective("old"),
        "cover_side_click": Pos(0, 0, zb) * flip(side_cover()),
        "cover_slide_on": Pos(0, 0, zb) * flip(axial_cover()),
    }
    for name, s in parts.items():
        export_step(s, str(out / f"{name}.step"))
        export_stl(s, str(out / f"{name}.stl"), tolerance=0.01, angular_tolerance=0.08)
        bb = s.bounding_box()
        print(f"{name}: solids {len(s.solids())} valid {s.is_valid} vol {s.volume/1000:.2f} cm3 "
              f"mass(PLA) {s.volume/1000*P['material']['density']:.1f} g size {bb.size.X:.2f} x {bb.size.Y:.2f} x {bb.size.Z:.2f} zmin {bb.min.Z:.3f}")


if __name__ == "__main__":
    main()
