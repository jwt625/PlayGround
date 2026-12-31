"""Small pieces to print before the real parts, cut out of the real shapes, one plate for each version. Only the plates with pins (gear_jig_*) are new shapes: they hold the gears at their real distance.
The plate "stage" comes first: it proves the knob bore and the grip on the micrometer block on the real stage, before a clamp or gear is printed.
Usage: uv run python scripts/test_pieces.py [settings project.3mf]
       uv run python scripts/test_pieces.py measure      (what to measure on the real stage, and which setting it goes into)"""
import math
import sys
from pathlib import Path

import trimesh
from build123d import Part, Pos, Rot, export_step, export_stl

import cad_drive as dr
import cad_motor_stand as cm
import cad_stand as st
import plate_3mf as pl
from cad_common import ROOT, box, cyl

OUT = ROOT / "cad/test_pieces"
HOLES = (4.0, 4.1, 4.2, 4.3)


def insert_post():
    """The lid post of the controller box four times, with its insert hole in four sizes. Grooves in the wall count the sizes: one = 4.0."""
    x, y = dr.LID_HOLES[2]
    top, w = dr.BW + dr.BZ, 2 * dr.POST + 1.0
    post = (dr.box_body() + cyl(2.5, top - 8, top, x, y)) & box(x - w / 2, x + w / 2, -dr.BW, y + dr.POST, top - 11, top)
    out = Part()
    for i, d in enumerate(HOLES):
        q = post - cyl(d / 2, top - 7.2, top + 1, x, y)
        for k in range(i + 1):
            q -= box(x - 3.2 + 1.8 * k, x - 2.4 + 1.8 * k, -dr.BW - 1, -dr.BW + 0.6, top - 12, top + 1)
        out += Pos((w - 0.01) * i, 0, 0) * q
    return out


def lock_nut_slot():
    """The corner of the turntable that holds the M3 lock nut and the set screw of the carrier."""
    return st.turntable() & box(st.SET_U - 7, st.SET_U + 7, 11, 40, -1, 40)


def short_pinion():
    """Motor end of the XY pinion: nut pocket, set screw hole, shaft hole and teeth."""
    return dr.pinion() & box(-20, 20, -20, 20, 0, 14)


def short_gear():
    """Tooth ring and bore of the knob gear, without its clamp hub."""
    return dr.gear() & box(-30, 30, -30, 30, 0, 6)


SLICE = (dr.GRIP[1] - 8.0, dr.GRIP[1] + 4.0)               # around the outer clamp screw and the lip


def knob_ring():
    """Clamp end of the knob gear: real bore, slit, screw and nut. Goes on the real knob before a gear is printed."""
    w, top = dr.D.gear_w, dr.D.hub_l
    return dr.gear() & (cyl(dr.HUB_BORE / 2 + dr.D.hub_wall, w + 0.01, top) + box(4, 30, -10, 10, w + 0.01, top))


def block_seat():
    """Slice of the motor clamp around the micrometer block: floor, fixed wall, lip and one nut pocket."""
    f = lambda c: c - dr.C.floor_c  # noqa: E731
    return dr.clamp() & box(*SLICE, -dr.C.wall_b - 4.2, dr.C.slab_b, 0, f(dr.C.wall_top))


def block_jaw():
    """The matching slice of the clamp jaw, one screw."""
    return dr.jaw() & box(SLICE[0] - dr.GRIP[0], 40, -1, 40, -1, 40)


PIN = 0.1                                                    # a pin is this much smaller than its hole, in radius


def gear_jig_xy():
    """Two pins at the real distance of motor and knob."""
    r = dr.HUB_BORE / 2 - PIN
    p = box(-7, dr.CD + 10, -10, 10, 0, 3) + cyl(dr.D.pinion_bore / 2 + 0.05 - PIN, 0, 15)
    return p + cyl(r, 0, 9, dr.CD) - cyl(r - 2.4, -1, 10, dr.CD)


def tilt_piece():
    """Teeth of the sector and one end of its arc slot, with two of its flat head screws."""
    return cm.sector() & box(-60, -9, 22, 70, -1, 7)


def web_piece():
    """The part of the tilting plate behind that piece, with its two M3 nut pockets. Same way up as the real print."""
    p = cm.rocker() & box(-60, -9, -7.01, 1.0, cm.TOP - 70, cm.TOP - 22)
    return Rot(180, 0, 0) * p


def cheek_piece():
    """Both cheeks of the base around the lower lock screw, with its lock nut pocket and the real gap."""
    return cm.base() & box(-15, 5, -cm.Y1 - 7, cm.Y1 + 7, 0, 27.5)


def table_piece():
    """Strip of the turntable from the bolt hole to the teeth."""
    return cm.table() & box(-6, 50, -11, 11, 0, cm.TB.thick)


def gear_jig_stand():
    """Pins at the real distances: tilt pinion under the arc slot, turn pinion beside the table center. The pinions go on upside down, teeth to the plate."""
    c = lambda r, x, y, h: cyl(r, 0, h, x, y)
    p = box(-20, 20, -8, 28, 0, 3) + box(-8, 57, -25, -7.99, 0, 3)
    p += c(2.55 - PIN, 0, 0, 16)
    for a in (-13, 13):                                      # the two lock screws of the tilt, 48 from the axis
        r = cm.TL.bolt_r
        p += c(2.1 - PIN, r * math.sin(math.radians(a)), cm.CDT - r * math.cos(math.radians(a)), 10)
    p += c(2.8 - PIN, 0, -17, 9) + c(2.55 - PIN, cm.CDR, -17, 14)
    return p


VERSIONS = {
    "stage": {"knob_ring": knob_ring, "block_seat": block_seat, "block_jaw": block_jaw, "block_spacer": dr.block_spacer},
    "manual": {"insert_post": insert_post, "lock_nut_slot": lock_nut_slot, "short_pinion": short_pinion, "short_gear": short_gear, "gear_jig_xy": gear_jig_xy},
    "motor": {"tilt_piece": tilt_piece, "web_piece": web_piece, "cheek_piece": cheek_piece, "tilt_pinion": lambda: cm.pinion(cm.G.module_tilt, cm.G.z_pinion_tilt, 16.2),
              "table_piece": table_piece, "turn_pinion": lambda: cm.pinion(cm.G.module, cm.G.z_pinion), "gear_jig_stand": gear_jig_stand}}


PLATES = {
    "stage": [("knob_ring", 4, 4, 0), ("block_seat", 44, 4, 0), ("block_jaw", 60, 4, 0), ("block_spacer", 72, 4, 0)],
    "manual": [("insert_post", 4, 4, 0), ("lock_nut_slot", 46, 4, 0), ("short_pinion", 64, 4, 0), ("short_gear", 4, 30, 0), ("gear_jig_xy", 54, 30, 0)],
    "motor": [("tilt_piece", 4, 4, 0), ("web_piece", 4, 50, 0), ("cheek_piece", 60, 4, 0), ("table_piece", 4, 64, 0), ("gear_jig_stand", 84, 4, 0), ("tilt_pinion", 60, 60, 0), ("turn_pinion", 80, 60, 0)]}


# What to measure with a caliper on the real stage, and the setting in config/params.yaml, section stage. "Table edge" is the edge of the fixed bottom plate; both scales at 12.5 (middle of the travel).
MEASURE = [
    ("knob_d", "Diameter of the knurled part of the knob, over the peaks, in three places", "largest value"),
    ("block_b", "Width of the black block that holds the micrometer, side to side, on both axes", "half of the width; if the two blocks differ by more than 0.2, build spacer and jaw once for each"),
    ("block_a", "Along the micrometer: table edge to the near face of the block, and table edge to its outer face, where the silver sleeve comes out", "50 plus each value"),
    ("block_c", "Height of the block, underside to top. Is its underside flush with the underside of the stage?", "[-17, height - 17] if flush"),
    ("axis_h_low", "Stage upside up on a flat plate: plate to the lowest point of the silver sleeve, lower axis", "value plus half the sleeve diameter; should be 17"),
    ("axis_h_up", "The same for the upper axis", "value plus half the sleeve diameter; should be 37"),
    ("sleeve_d", "Diameter of the fixed silver sleeve with the long scale", "value"),
    ("thimble", "Diameter of the smooth turning part in front of the knurl; table edge to its front edge", "[50 + distance, diameter]"),
    ("knob_a", "Table edge to the start of the knurl and to its outer end, without the small push button", "50 plus each value"),
    ("button", "Table edge to the end of the push button; diameter of the button", "[50 + distance, diameter]"),
    ("travel_half", "Scale reading at both ends of the travel, both axes, travel locks loose", "half of the difference; should be 12.5"),
    ("rail_screw_h", "How far the screw heads on the four sides stand out past the 100 mm plates", "largest value; above 2.5 raise drive.motor_rear_min by the difference"),
    ("lock", "The two small travel lock knobs: how far they stand out from the table edge, diameter, height above the stage underside", "third value diameter, fourth 50 plus the distance"),
    ("mount_pitch", "Distance between the four holes in the bottom plate; wind the lower axis fully in and out: can a 3 mm hex key reach all four from above?", "value; should be 90"),
    ("mount_land", "Bottom plate, the four mounting holes: from the underside up to the seat of the screw head", "value; should be 1.2, the M4 x 12 screws depend on it"),
    ("drive.pitch_mm_per_turn", "Turn the knob ten full turns and read the scale before and after", "difference divided by ten; should be 0.5"),
]


def measure():
    for k, what, how in MEASURE:
        sec, _, name = k.rpartition(".")
        print(f"{what}.\n    setting {sec or 'stage'}.{name}: {how}. Used now: {dr.P[sec or 'stage'][name]}")


def main():
    if sys.argv[1:] == ["measure"]:
        return measure()
    for v, parts in VERSIONS.items():
        d = OUT / v
        d.mkdir(parents=True, exist_ok=True)
        for n, f in parts.items():
            p = f()
            assert len(p.solids()) == 1, (n, [round(q.volume) for q in p.solids()])
            b = p.bounding_box()
            p = Pos(-(b.min.X + b.max.X) / 2, -(b.min.Y + b.max.Y) / 2, -b.min.Z) * p
            p = p if isinstance(p, Part) else Part(p.wrapped)
            export_step(p, str(d / f"{n}.step"))
            export_stl(p, str(d / f"{n}.stl"), tolerance=0.04, angular_tolerance=0.25)
            m = trimesh.load(d / f"{n}.stl", process=False)
            m.merge_vertices(digits_vertex=4)
            m.update_faces(m.nondegenerate_faces())
            m.export(d / f"{n}.stl")
            print(f"{v:7s} {n:16s} {m.extents.round(1)} {m.volume / 1000:.1f} cm3 watertight {m.is_watertight}")
        if len(sys.argv) > 1:
            class Here:
                def __truediv__(self, q, d=d):
                    return d / Path(q).name
            pl.ROOT = Here()
            pl.write(Path(sys.argv[1]).expanduser(), OUT / f"test_plate_{v}.3mf", PLATES[v])


if __name__ == "__main__":
    main()
