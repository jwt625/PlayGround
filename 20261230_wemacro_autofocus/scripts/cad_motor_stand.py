"""Motorized tilt and turn stand: second version beside the manual one. Writes only cad/motor_stand/, cad/manifest_motor_stand.json,
cad/motions_motor_stand.json and cad/bom_motor_stand.json. Imports the manual design, never changes it.
Usage: uv run python scripts/cad_motor_stand.py [settings project.3mf, then the print plates are written too]"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cad_build as cb
import cad_drive as dr
import cad_stand as st
import numpy as np
import trimesh
import yaml
from build123d import Compound, Part, export_step, export_stl
from cad_common import (
    MIN,
    NS,
    ROOT,
    Cone,
    P,
    Pos,
    R,
    Rot,
    T,
    about,
    box,
    cyl,
    cylx,
    cyly,
    gear_pts,
    hexagon,
    prism,
    prism_x,
    prism_y,
    shcs,
    slot,
    zto,
)

RAW = yaml.safe_load((ROOT / "config/motor_stand.yaml").read_text())
Q = NS({k: NS({n: (e["v"] if "v" in e else NS({a: b["v"] for a, b in e.items()})) for n, e in sec.items()}) for k, sec in RAW.items() if isinstance(sec, dict) and "v" not in sec})
OUT = ROOT / "cad/motor_stand"
S, G, TL, TB, TM, RM, SW = P.stand, Q.gears, Q.tilt, Q.table, Q.tilt_motor, Q.turn_motor, P.switch
H, TOP, GAP = S.axis_h, st.TOP - st.GAP, 0.0                 # the turntable rests on the tilting plate, no gap
HARD = Q.control.tilt.hard_stops_deg
GAPS = Q.friction.side_gap                                   # bare gap on each side of the tilting plate
Y0 = S.rocker_t / 2 + GAPS                             # inner and outer face of the cheeks
Y1 = Y0 + S.cheek_t
YM = Y1 + 4.4                                                # tilt motor face; the extra leaves room for a collar on the pinion
FILM = Q.friction.film                                       # PTFE film on the -y cheek and on the pad tip
LEAN = GAPS - FILM - 0.01                                     # the friction pad pushes the tilting plate against the far cheek: base drawn shifted by this
CDT = G.module_tilt * (G.z_sector + G.z_pinion_tilt) / 2 + G.center_extra_tilt
CDR = G.module * (G.z_table + G.z_pinion) / 2 + G.center_extra
RS, RTIP = G.module_tilt * G.z_sector / 2, G.module_tilt * (G.z_sector / 2 + 1)
ARC = 60.0                                                   # outer radius of the tilting plate's web and of the plain part of the sector


def pol(r, a):
    """Point at angle a from straight down, positive toward +x, in the stand frame."""
    return r * math.sin(math.radians(a)), H - r * math.cos(math.radians(a))


PX, PZ = pol(CDT, TL.pinion_angle)                           # tilt motor axis
PADP = pol(Q.friction.pad_r, Q.friction.pad_angle)          # tilt friction pad
BOLT = [pol(TL.bolt_r, a) for a in TL.bolt_angles]
FACE = -14.0                                                 # turn motor face below the tilt plate top; the shaft then ends 1.7 below the carriers
TSW = NS(tip=-32.0)                                          # tilt home switch on the -y cheek: lever tip under the plate, behind the axis
TSW["hinge"] = TSW.tip + 18.2
TSW["z"] = H - (TOP + st.PLATE_T) / math.cos(math.radians(1.5)) + TSW.tip * math.tan(math.radians(1.5)) - SW.op   # hole line
RSW = NS(tip=0.0, y=18.8, z=GAP - 8.0)                     # turn home switch, tilt plate frame; the table underside presses it 0.8 past its switching point
RSW["hinge"] = RSW.tip + 18.2
FR = Q.friction
CEIL, POCKET, WEBX = -6.2, -23.5, 7.2                        # pocket below the plate for the turn friction: washer, spring, collar with lock nut
COL_H, COL_R = 3.6, 6.0
SEAT = 3.0                                                   # turntable floor under the head of the M5 hex bolt
Z_COL = CEIL - 1.0 - FR.spring_turn_len                      # top of the collar
# friction unit in the cheek, distances from the inner cheek face outward: pad tip, pad body, spring, disc, set screw, nut, wall
FU = NS(tip=1.6, body=5.6, washer=5.6 + FR.spring_tilt_len)
FU["screw"], FU["nut"], FU["end"] = FU.washer + 1.6, 26.8, 32.4
HIGH = [(-36.0, H - 28.8), (-15.0, H - 27.7)]                 # the cheek that carries the tilting plate reaches up to 26 below the axis, 0.6 below the plate at both hard stops: the higher it touches, the less the plate can lean
_h = Q.base.screw_pitch / 2                                  # stage M4 holes at project (45,-45) (45,45) (-45,45) and (-25,0) of the inner grid; the tilt motor covers the fourth corner
BASE_HOLES = [(-_h - S.offset_y, -_h), (_h - S.offset_y, -_h), (_h - S.offset_y, _h), (-S.offset_y, 25.0)]
BSEAT = Q.base.screw_seat
BX0, BX1 = BASE_HOLES[0][0] - S.slot_y - 6.2, BASE_HOLES[1][0] + S.slot_y + 4.2          # base ends: 2.2 of plastic past the rear screw heads; at the low end 1.9 past the slot, and only the seat is left there
BSTEP = BASE_HOLES[1][0] + 7.7                               # from here on the low end is only as high as the screw seat: a long carrier passes at 50 degrees of tilt
BYE = _h + 5.7                                               # and its sides, 1.7: closest to the motor of the upper micrometer
TIES, SADDLE = [(-61.0, -26.0), (-61.0, -3.5)], 2.0        # cable ties at the rear edge; the leads lie on a raised saddle between the holes of each tie, so they pass over the edge and beside the motor seat
REAR = -65.2                                                 # rear edge of the base between the screws


def arc_slot(r, a0, a1, w):
    """Arc slot outline in (x, depth below the axis)."""
    n = 48
    ang = [math.radians(a0 + (a1 - a0) * i / n) for i in range(n + 1)]
    f = lambda q: [(q * math.sin(a), q * math.cos(a)) for a in ang]
    return f(r + w) + f(r - w)[::-1], [(r * math.sin(a), r * math.cos(a)) for a in (ang[0], ang[-1])]


SLOT = (TL.bolt_angles[0] + HARD[0], TL.bolt_angles[1] + HARD[1])
SCREWS = [(36.5, -37), (36.5, -20), (36.5, 20), (40.0, 36)]   # sector to web, outside the track of the friction pad


def sector():
    """Toothed sector, printed flat. Local x = stand x, y = depth below the tilt axis, z from its inner face toward the motor."""
    t = 6.0
    a0, a1, a2 = -56.5, 24.5, 56.0                           # toothed from a0 to a1, plain rim to a2
    rim = lambda r, b, e, n: [(r * math.sin(math.radians(b + (e - b) * i / n)), r * math.cos(math.radians(b + (e - b) * i / n))) for i in range(n + 1)]
    ring = rim(RTIP + 1, a0, a1, 40) + rim(61.3, a1, a2, 20) + [(42.0, 24.3), (-42.0, 24.3)]
    off = 90 - TL.pinion_angle                               # a tooth points at the pinion at tilt 0
    p = Rot(0, 0, off) * prism(gear_pts(G.z_sector, G.module_tilt, G.pressure_angle, G.thin), 0, t) + cyl(50, 0, t)
    p &= prism(ring, 0, t) + box(-20, 20, 25, 40, 0, t)                                          # the sums keep build123d in solids
    o, ends = arc_slot(TL.bolt_r, *SLOT, 2.1)
    p -= prism(o, -1, t + 1)
    for x, y in ends:
        p -= cyl(2.1, -1, t + 1, x, y)
    for r, a in SCREWS:
        x, y = r * math.sin(math.radians(a)), r * math.cos(math.radians(a))
        p -= cyl(1.7, -1, t + 1, x, y) + Pos(x, y, t - 1.9) * Cone(1.6, 3.6, 2.0, align=MIN)            # ISO 10642 head: 6.72 at the sharp edge, 1.86 high
    p -= box(-WEBX, WEBX, 20, TOP - POCKET, -1, t + 1) + box(6.6, 10.8, 20, TOP + 10.6, -1, t + 1)   # turn friction pocket, switch lead
    return p


def rocker():
    """Tilt plate, web and turn motor block, in the tilt plate frame (z = 0 on top, x = low end, y = stand y). Printed upside down."""
    n = -1.0
    p = cyl(st.PLATE_R, -st.PLATE_T, 0)
    dz = lambda d: TOP - d
    xe = 44.0
    d = math.asin(xe / ARC)
    arc = [(ARC * math.sin(-d + 2 * d * i / 60), dz(ARC * math.cos(-d + 2 * d * i / 60))) for i in range(61)]
    outline = [(-st.PLATE_R + 0.5, -0.5), (-xe, -8.0), *arc, (xe, -8.0), (st.PLATE_R - 0.5, -0.5)]
    p += prism_y(outline, -S.rocker_t / 2, 1.0)
    p += prism_y([(-26, -0.5), (-26, dz(24.2)), (26, dz(24.2)), (26, -0.5)], 0.9, 7.0)
    p += box(-18.2, 18.2, -66.0, -30.2, FACE, 0) + box(-18.2, 18.2, -31, -20, -st.PLATE_T, 0)     # turn motor block
    p += prism_x([(-30.3, -st.PLATE_T + 0.1), (-30.3, FACE), (-24.8, -st.PLATE_T + 0.1)], -18.2, -13.2)
    p += prism_x([(-30.3, -st.PLATE_T + 0.1), (-30.3, FACE), (-24.8, -st.PLATE_T + 0.1)], 13.2, 18.2)
    p += box(-34.5, -18.0, -22.5, -10.0, -st.PLATE_T, 0)                                          # tab that presses the tilt home switch
    p += box(-0.5, 17.2, RSW.y + 6.8, RSW.y + 10.6, RSW.z - 4.5, 0)                               # lug for the turn switch
    # cuts
    o, ends = arc_slot(TL.bolt_r, *SLOT, 2.5)
    p -= prism_y([(x, dz(y)) for x, y in o], n - 9, 9)
    for x, y in ends:
        p -= cyly(2.5, -9, 9, x, dz(y))
    for r, a in SCREWS:                                                                           # M3 nuts from the far side
        x, z = r * math.sin(math.radians(a)), dz(r * math.cos(math.radians(a)))
        p -= cyly(1.7, -9, 9, x, z) + Pos(x, -S.rocker_t / 2 - 0.01, z) * Rot(-90, 0, 0) * hexagon(5.6, 0, 4.4)
    p -= cyl(2.6, -24, 1) + box(-WEBX, WEBX, -9, 9, POCKET, CEIL)
    p -= cyl(11.3, FACE - 1, 1, 0, -CDR)                                                          # motor boss and pinion
    p -= cyly(1.4, -70, -CDR - 8, 0, FACE + 2.4 + SETZ)                                     # key to the set screw of the pinion
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * RM.hole_pitch / 2, -CDR + sy * RM.hole_pitch / 2
            p -= cyl(1.7, FACE - 1, 1, x, y) + cyl(3.0, FACE + 5.0, 1, x, y)
    p -= cyly(2.0, -9, 9, 8.7, -7.7)                                                            # lead of the turn switch crosses the web here
    p -= box(RSW.tip - 1.9, RSW.hinge + 0.4, RSW.y - 0.2, RSW.y + 6.6, -20, 1)                    # switch window
    for hx in SW.hole_x:
        x = RSW.hinge - hx
        p -= cyly(1.2, 20, 35, x, RSW.z - 1) + cyly(1.2, 20, 35, x, RSW.z + 1) + box(x - 1.2, x + 1.2, 20, 35, RSW.z - 1, RSW.z + 1)
        p -= cyly(2.4, RSW.y + 10.6, 45, x, RSW.z)                                                 # way in for the screw head
        p -= box(x - 2.5, x + 2.5, 16.8, 19, -9, -4.6)                                             # nut
    return p


def table():
    """Turntable with 80 teeth. Same top as the manual one, so the same carriers fit."""
    p = prism(gear_pts(G.z_table, G.module, G.pressure_angle, G.thin), 0, TB.thick) + cyl(st.RAIL_R, 0, st.DISC_T)
    p += cyl(st.RAIL_R, st.DISC_T - 0.01, st.DISC_T + st.RAIL_H) & box(-17, 17, -30, 30, 0, 40)
    p += st.lock_boss()
    p -= st.rail_cut(st.DISC_T, 80)
    p -= cyl(2.8, -1, st.DISC_T + 1) + hexagon(8.2, SEAT, st.DISC_T + 1)                         # M5 hex bolt turns with the table; head 3.5 high ends 1.5 below the carriers
    p -= st.lock_nut_cut(st.SET_U, st.DISC_T + st.SET_Z, st.DISC_T + st.RAIL_H + 1)
    az = math.degrees(math.atan2(RSW.y + 3.2, RSW.tip)) - TB.notch_start                              # notch starts here
    prof = [(az, 0), (az + 8.0, TB.notch_depth), (az + TB.notch_deg - 8.0, TB.notch_depth), (az + TB.notch_deg, 0)]
    for i in range(40):                                                                           # notch with ramps, cut in thin wedges
        a = az + TB.notch_deg * (i + 0.5) / 40
        h = float(np.interp(a, [q[0] for q in prof], [q[1] for q in prof]))
        w = 0.62 * TB.notch_deg / 40
        r0, r1 = TB.notch_r - 2.9, TB.notch_r + 2.9
        c = lambda r, b: (r * math.cos(math.radians(b)), r * math.sin(math.radians(b)))
        p -= prism([c(r0, a - w), c(r1, a - w), c(r1, a + w), c(r0, a + w)], -0.5, h)
    return p


PIN_L, HUB, HUB_R, SETZ = 14.8, 9.1, 8.6, 5.7               # collar on the motor side of the teeth, holds an M3 nut; set screw 8.1 from the motor face, past the latest start of the shaft flat


def pinion(m, z, length=PIN_L):
    """Teeth beside a collar. Local z = 0 at the motor end, tooth gap on local +x."""
    p = Rot(0, 0, 180 / z) * prism(gear_pts(z, m, G.pressure_angle, G.thin), HUB - 0.01, length) + cyl(HUB_R, 0, HUB)
    p -= cyl(2.55, -1, length + 1)
    return p - dr.shaft_nut_cut(SETZ)


def friction_pad():
    """Pushed against the sector by a spring. Printed standing, tip up: z = 0 at the spring end."""
    return cyl(4.5, 0, FU.body - FU.tip) + cyl(FR.pad_tip_r, FU.body - FU.tip - 0.01, FU.body + LEAN + GAPS - FILM)


def friction_disc():
    """Between the set screw and the spring: the 4 mm screw would pass through a washer."""
    return cyl(4.5, 0, 1.6)


def friction_collar():
    """Seat of the spring, with the M5 lock nut standing 2.3 out of it for an 8 mm wrench on the bench. Six open notches for a 2 mm key, only for small changes later. z = 0 on the spring side."""
    p = cyl(COL_R, 0, COL_H) - cyl(2.7, -1, COL_H + 1) - hexagon(8.1, 0.9, COL_H + 1)
    for k in range(6):
        p -= Rot(0, 0, 60 * k) * box(3.5, 9, -1.15, 1.15, 1.3, COL_H + 1)
    return p


def base():
    """Base plate, two cheeks, tilt motor seat. Origin under the tilt axis on the stage top."""
    p = prism([(BX0, -BYE), (BX1, -BYE), (BX1, BYE), (BX1 - 23, BYE), (BX1 - 29, 45), (-40, 45), (-40, YM), (REAR, YM), (REAR, -32), (BX0, -39)], 0, 6)
    lock = [(*BOLT[0], 5.3), (*BOLT[1], 5.8)]
    foot = [(-40, 5.5, 0.3), (6, 5.5, 0.3)]
    hx = [TSW.hinge - q for q in SW.hole_x]
    right = st.hull(lock + foot + [(*PADP, 5.9)])
    left = st.hull(lock + foot + [(x, TSW.z - 0.5, 4.6) for x in hx] + [(x, z, 2.0) for x, z in HIGH])
    p += prism_y(left, -Y1, -Y0) + prism_y(right, Y0, Y1)
    h = TM.size / 2
    p += box(PX - h - 1.6, PX + h, Y0, YM, 0, PZ + h + 0.5)                                       # motor face, on the +y cheek
    p += prism_y([(PX - h - 1.6, 0), (-65, 0), (-65, 6), (PX - h - 1.6, 14)], Y0, YM)
    e = Y0 + FU.end
    x, z = PADP
    p += cyly(5.9, Y1 - 1, e, x, z) + prism_x([(Y1 - 0.1, 5.9), (e - (z - 6.2) + 5.9, 5.9), (e, z - 6.2), (e, z - 2), (Y1 - 0.1, z - 2)], x - 5.6, x + 5.6)   # friction unit
    p -= cyly(4.7, Y0 - 1, Y0 + FU.nut + 3.5, x, z) + cyly(2.2, 0, e + 1, x, z)
    p -= box(x - 3.6, x + 3.6, Y0 + FU.nut, Y0 + FU.nut + 3.5, z - 4.1, z + 10)                       # M4 nut from above
    for x in (-12.0, 2.0):                                                                        # ribs on the outside
        for s in (-1, 1):
            p += prism_x([(s * (Y1 - 0.1), 5.9), (s * (Y1 + 6), 5.9), (s * (Y1 - 0.1), 33)], x - 1.5, x + 1.5)
    p -= box(-56, 11, -Y0, Y0, 3.0, 7)                                                            # room under the sector teeth, now 18
    p -= box(PX - h - 0.6, PX + h + 0.6, YM, 53, -1, 7)                                           # tilt motor
    p -= box(-45, 12, -53, -29.5, -1, 7)                                                          # turn motor swings here
    p -= box(11, BX1 + 1, -20, 20, -1, 7)                                                              # low end of a carrier
    for s in (-1, 1):
        p -= prism([(23.0, s * 19.9), (BX1 + 1, s * (BX1 - 2.4)), (BX1 + 1, s * 19.9)][::s], -1, 7)
    for i, (x, z) in enumerate(BOLT):
        p -= cyly(2.1, -30, 30, x, z) + Pos(x, -Y1 - 0.01, z) * Rot(-90, 0, 0) * Rot(0, 0, 30) * hexagon(7.1, 0, 5.3)
    p -= cyly(11.3, 0, YM + 1, PX, PZ)                                                            # motor boss and pinion
    p -= cyl(1.4, PZ + 8, PZ + h + 2, PX, YM - 2.4 - SETZ)                                   # key to the set screw of the pinion
    for sx, sz in MOT_HOLES:
        x, z = PX + sx * TM.hole_pitch / 2, PZ + sz * TM.hole_pitch / 2
        p -= cyly(1.45, 0, YM + 1, x, z) + cyly(2.5, 0, YM - 4.0, x, z)
        p -= cyly(2.4, -47, 0, x, z)                                                              # key path from the far side
    for x in hx:                                                                                  # home switch, M2 nuts from the inside
        p -= cyly(1.2, -Y1 - 1, -Y0 + 1, x, TSW.z - 1) + cyly(1.2, -Y1 - 1, -Y0 + 1, x, TSW.z + 1) + box(x - 1.2, x + 1.2, -Y1 - 1, -Y0 + 1, TSW.z - 1, TSW.z + 1)
        p -= box(x - 2.05, x + 2.05, -Y0 - 4.0, -Y0 + 1, TSW.z - 3.2, TSW.z + 3.2)
    for x, y in BASE_HOLES:
        p -= slot(4.5, 2 * S.slot_y, -1, 7, x, y, "x") + slot(8.0, 2 * S.slot_y, BSEAT, 9 if y == 25.0 else 7, x, y, "x")
    p -= box(BSTEP, BX1 + 1, -60, 60, BSEAT, 7)
    p -= box(-18.9, -8, 21, 29.1, 9, H - 28)                                                          # way in for the screw beside the friction unit
    for x, y in TIES:
        p += box(x - 1.0, x + 4, y - 2.4, y + 2.4, 5.9, 6 + SADDLE)
        p -= box(x - 1.0, x + 1.0, y - 4.5, y - 2.5, -1, 9) + box(x - 1.0, x + 1.0, y + 2.5, y + 4.5, -1, 9)
    return p


def cheek_film():
    """PTFE tape on the inner face of the -y cheek, which carries the tilting plate; stand frame, as a mesh. The other cheek stays bare.
    Inside the edges of the cheek and of the arc of the plate, open at the screws and the switch nuts."""
    import manifold3d as mf
    hx = [TSW.hinge - q for q in SW.hole_x]
    disc = lambda r, x, z: mf.CrossSection.circle(r, 96).translate((x, z))
    c = mf.CrossSection([[(float(x), float(z)) for x, z in st.hull([(*BOLT[0], 4.3), (*BOLT[1], 4.8), (-39.0, 7.5, 0.3), (5.0, 7.5, 0.3)] + [(x, TSW.z - 0.5, 3.6) for x in hx] + [(x, z, 1.0) for x, z in HIGH])]])
    c = (c ^ disc(59.0, 0, H)) - disc(3.0, *BOLT[0]) - disc(3.0, *BOLT[1])
    for x in hx:
        c -= mf.CrossSection.square((5.2, 7.6)).translate((x - 2.6, TSW.z - 3.8))
    for sx, sz in MOT_HOLES:                                 # key holes for the motor screws
        c -= disc(3.4, PX + sx * TM.hole_pitch / 2, PZ + sz * TM.hole_pitch / 2)
    c = mf.CrossSection.compose([q for q in c.decompose() if q.area() > 20]) if len(c.decompose()) > 1 else c
    y0 = -Y0                                                 # profile (x, z) extruded along y
    q = mf.Manifold.extrude(c, FILM).transform(np.array([[1, 0, 0, 0], [0, 0, -1, y0 + FILM], [0, 1, 0, 0]], float)).to_mesh()
    return trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts)


MOT_HOLES = [(-1, 1), (1, 1), (1, -1)]                       # three of four: the key path to the fourth is blocked by a base screw


def driver_box():
    """Second controller box, stacked on the first one in place of its lid. The same lid goes on top; three long screws hold all of it."""
    bx, by, bz, bw = dr.BX, dr.BY, dr.BZ, dr.BW
    p = dr.box_body(switch=False)
    p -= box(-50, 200, by + bw, 100, -1, 60)
    for x, y in dr.LID_HOLES:
        p += cyl(2.6, 0, bw + bz, x, y)
    p &= box(-bw, bx + bw, -bw, by + bw, 0, bw + bz)
    for x, y in dr.LID_HOLES:
        p -= cyl(1.7, -1, 60, x, y)
    return p


# ---------------------------------------------------------------- bought parts not in the manual version
def nema14():
    h, L = RM.size / 2, RM.length
    p = box(-h, h, -h, h, -L, 0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p -= Pos(sx * h, sy * h, -L - 1) * cb.R45(3.4, L + 2)
            p -= cyl(1.5, -4.0, 1, sx * RM.hole_pitch / 2, sy * RM.hole_pitch / 2)
    p += cyl(11, -0.01, 2) + cyl(2.5, 0, RM.shaft_l) - box(-3, 3, 2.0, 3, RM.shaft_l - 16.5, RM.shaft_l + 1)
    return p + box(-5, 5, h - 0.01, h + 1.5, -L + 2, -L + 6)


PRINTED = {"ms_base": base, "ms_tilt_plate": rocker, "ms_sector": sector, "ms_table": table, "ms_pinion": lambda: pinion(G.module, G.z_pinion), "ms_pinion_tilt": lambda: pinion(G.module_tilt, G.z_pinion_tilt, 16.2), "ms_friction_pad": friction_pad, "ms_friction_disc": friction_disc, "ms_friction_collar": friction_collar, "ms_driver_box": driver_box}
BOUGHT = {"motor_nema14": nema14, "screw_m3x35": lambda: shcs(3, 35), "screw_m3x12_flat": lambda: csk3(12),
          "nut_m4_nyloc": lambda: hexagon(7, 0, 5) - cyl(2, -1, 6), "bolt_m5x25_hex": lambda: hexagon(8, 0, 3.5) + cyl(2.5, -25, 0.01), "washer_m5": lambda: cyl(5, 0, 1.0) - cyl(2.65, -1, 2), "setscrew_m4x16": lambda: cyl(2, -16, 0) - hexagon(2, -2.5, 1),
          "spring_friction_turn": lambda: coil(FR.spring_turn_len, FR.spring_turn_od, 0.63), "spring_friction_tilt": lambda: coil(FR.spring_tilt_len, FR.spring_tilt_od, 0.9, 8),
          "ptfe_cheek": cheek_film, "ptfe_pad": lambda: cyl(FR.pad_tip_r, 0, FILM)}


def csk3(length):
    """ISO 10642 M3, largest head: cone 6.72 at the sharp edge and 1.86 high, the rim itself 6.0; key 2."""
    return Pos(0, 0, -1.86) * Cone(1.5, 3.0, 1.5, align=MIN) + cyl(3.0, -0.37, 0) + cyl(1.5, -length, -1.8) - hexagon(2.0, -1.0, 1)


def coil(length, od, w, n=6):
    """Friction spring at its working length, drawn as rings."""
    p, r = Part(), od / 2
    for i in range(n):
        z = (length - w) * i / (n - 1)
        p += cyl(r, z, z + w) - cyl(r - w, z - 1, z + 1.5)
    for i in range(n - 1):                                   # short bars stand in for the slope of the wire
        z = (length - w) * i / (n - 1)
        p += Rot(0, 0, 180 * i) * box(r - w + 0.02, r - 0.06, -0.3, 0.3, z + w / 2, z + (length - w) / (n - 1) + w / 2)
    return p


def ring(di, do, t):
    return cyl(do / 2, 0, t) - cyl(di / 2, -1, t + 1)


# ---------------------------------------------------------------- assembly
STAND, UPZ = cb.STAND, np.array([0, 0, 1.0])
SB = STAND @ T(0, LEAN, 0)                                   # base and what is bolted to it
PT = STAND @ T(0, 0, H - TOP)
TT = PT @ T(0, 0, GAP)
ITEMS, GROUP = [], ["motor_stand"]


def add(pid, part, m, look, follows, step, explode, name, axis_local=None):
    """axis_local: a fastener explodes along its own axis, head side, by |explode|."""
    d = "cad/motor_stand" if part in PRINTED or part in BOUGHT else "cad/printed" if part in cb.PRINTED else "cad/bought"
    if axis_local is not None:
        explode = m[:3, :3] @ np.array(axis_local, float) * explode
    col, metal, rough = cb.METAL[look]
    ITEMS.append({"id": pid, "name": name, "file": f"{d}/{part}.stl", "kind": "printed" if part in PRINTED or part in cb.PRINTED else "bought", "color": col, "metal": metal, "rough": rough,
                  "pos": [round(float(v), 4) for v in m[:3, 3]], "rot": [[round(float(v), 6) for v in r] for r in m[:3, :3]], "group": GROUP[0], "qty": 1, "follows": follows,
                  "setup": "mpe", "step": step, "explode": [round(float(v), 3) for v in explode]})


UP, DOWN = (0, 0, 1), (0, 0, -1)
REUSED_CONTROLLER = "controller_"


def assembly():
    up = lambda d: (0, 0, d)
    side = STAND[:3, 1]                                      # stand +y in project coordinates
    add("ms_base", "ms_base", SB, "black", "x", 6, up(60), "Stand base with tilt motor seat")
    for i, (x, y) in enumerate(BASE_HOLES, 1):
        add(f"ms_base_screw_{i}", "screw_m4x8", STAND @ T(x, y, BSEAT), "steel", "x", 6, 90, "M4 x 8 screw", UP)
    # tilt drive
    mrot = SB @ T(PX, YM, PZ) @ cb.basis((1, 0, 0), (0, -1, 0), (0, 0, 0)) @ R(UP, 90)          # lead outlet toward the pillar side
    add("ms_tilt_motor", "motor_nema11", mrot, "plastic", "x", 7, side * 80, "NEMA 11 motor, tilt")
    for i, (sx, sz) in enumerate(MOT_HOLES, 1):
        add(f"ms_tilt_motor_screw_{i}", "screw_m2.5x6", SB @ T(PX + sx * TM.hole_pitch / 2, YM - 4.0, PZ + sz * TM.hole_pitch / 2) @ zto((0, -1, 0)), "steel", "x", 7, 60, "M2.5 x 6 screw", UP)
    a = math.radians(TL.pinion_angle)
    gx = np.array([-math.sin(a), 0, math.cos(a)])                                                 # from the pinion to the tilt axis
    pm = SB @ T(PX, YM - 2.4, PZ) @ cb.basis(gx, (0, -1, 0), (0, 0, 0))
    add("ms_tilt_pinion", "ms_pinion_tilt", pm, "print", "ms_tilt_pinion", 7, side * 60, "Pinion, tilt")
    add("ms_tilt_pinion_setscrew", "setscrew_m3x6", pm @ T(8.0, 0, SETZ) @ zto((1, 0, 0)), "steel", "ms_tilt_pinion", 7, 25, "M3 x 6 set screw", UP)
    add("ms_tilt_pinion_nut", "nut_m3", pm @ T(dr.NUT_X[1] - 2.41, 0, SETZ) @ zto((1, 0, 0)), "steel", "ms_tilt_pinion", 7, side * 75, "M3 nut")
    # home switch, tilt
    sm = SB @ T(TSW.hinge, -Y1 - SW.body[2], TSW.z - SW.hole_y) @ cb.basis((-1, 0, 0), (0, 1, 0), (0, 0, 0))
    add("ms_tilt_switch", "switch_ss5gl", sm, "plastic", "x", 7, side * -40, "Home switch, tilt")
    for i, hx in enumerate(SW.hole_x, 1):
        o = SB @ T(TSW.hinge - hx, -Y1 - SW.body[2], TSW.z)
        add(f"ms_tilt_switch_screw_{i}", "screw_m2x12", o @ zto((0, -1, 0)), "steel", "x", 7, 60, "M2 x 12 screw", UP)
        add(f"ms_tilt_switch_nut_{i}", "nut_m2", SB @ T(TSW.hinge - hx, -Y0 - 2.4, TSW.z) @ zto((0, -1, 0), 30), "steel", "x", 7, 25, "M2 nut", DOWN)
    x, z = PADP
    O = SB @ T(x, Y0, z)
    add("ms_friction_nut", "nut_m4", O @ T(0, FU.nut + 0.28, 0) @ zto((0, 1, 0), 90), "steel", "x", 7, up(30), "M4 nut")
    add("ms_friction_disc", "ms_friction_disc", O @ T(0, FU.washer, 0) @ zto((0, 1, 0)), "print", "x", 7, side * -30, "Friction disc, tilt")
    add("ms_friction_spring", "spring_friction_tilt", O @ T(0, FU.body, 0) @ zto((0, 1, 0)), "steel", "x", 7, side * -40, "Friction spring, tilt")
    add("ms_friction_pad", "ms_friction_pad", O @ T(0, FU.body, 0) @ zto((0, -1, 0)), "print", "x", 7, side * -50, "Friction pad, tilt")
    add("ms_friction_setscrew", "setscrew_m4x16", O @ T(0, FU.screw + 16, 0) @ zto((0, 1, 0)), "steel", "x", 7, 40, "M4 x 16 set screw, tilt friction", UP)
    add("ms_friction_pad_film", "ptfe_pad", O @ T(0, -LEAN - GAPS + FILM, 0) @ zto((0, -1, 0)), "plastic", "x", 7, side * -58, "PTFE tape on the friction pad")
    add("ms_cheek_film", "ptfe_cheek", SB, "plastic", "x", 7, side * 12, "PTFE tape on the cheek that carries the plate")
    # tilt plate with sector
    RK = PT @ R((1, 0, 0), 180)
    add("ms_tilt_plate", "ms_tilt_plate", RK, "black", "tilt", 8, up(90), "Tilting plate with turn motor block")
    sec = PT @ T(0, 1.0, TOP) @ cb.basis((1, 0, 0), (0, 1, 0), (0, 0, 0))
    add("ms_sector", "ms_sector", sec, "print", "tilt", 8, up(90) + side * 40, "Toothed sector, 156 teeth per turn")
    for i, (r, b) in enumerate(SCREWS, 1):
        x, z = r * math.sin(math.radians(b)), TOP - r * math.cos(math.radians(b))
        add(f"ms_sector_screw_{i}", "screw_m3x12_flat", PT @ T(x, 6.885, z) @ zto((0, 1, 0)), "steel", "tilt", 8, 80, "M3 x 12 flat head screw", UP)
        add(f"ms_sector_nut_{i}", "nut_m3", PT @ T(x, -5.05, z) @ zto((0, 1, 0), 0), "steel", "tilt", 8, 22, "M3 nut", DOWN)
    # turn motor
    mm = PT @ T(0, -CDR, FACE) @ R(UP, 90)
    add("ms_turn_motor", "motor_nema14", mm, "plastic", "tilt", 8, up(40), "NEMA 14 motor, turn")
    ITEMS[-1]["explode"] = [0, 0, -70.0]
    n = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            n += 1
            add(f"ms_turn_motor_screw_{n}", "screw_m3x8", PT @ T(sx * RM.hole_pitch / 2, -CDR + sy * RM.hole_pitch / 2, FACE + 5.0), "steel", "tilt", 8, 60, "M3 x 8 screw", UP)
    tp = PT @ T(0, -CDR, FACE + 2.4) @ R(UP, 90)
    add("ms_turn_pinion", "ms_pinion", tp, "print", "ms_turn_pinion", 8, up(45), "Pinion, turn")
    add("ms_turn_pinion_setscrew", "setscrew_m3x6", tp @ T(8.0, 0, SETZ) @ zto((1, 0, 0)), "steel", "ms_turn_pinion", 8, 25, "M3 x 6 set screw", UP)
    add("ms_turn_pinion_nut", "nut_m3", tp @ T(dr.NUT_X[1] - 2.41, 0, SETZ) @ zto((1, 0, 0)), "steel", "ms_turn_pinion", 8, up(32), "M3 nut")
    # home switch, turn
    rs = PT @ T(RSW.hinge, RSW.y, RSW.z - SW.hole_y) @ cb.basis((-1, 0, 0), (0, 1, 0), (0, 0, 0))
    add("ms_turn_switch", "switch_ss5gl", rs, "plastic", "tilt", 8, up(-35), "Home switch, turn")
    for i, hx in enumerate(SW.hole_x, 1):
        x = RSW.hinge - hx
        add(f"ms_turn_switch_screw_{i}", "screw_m2x12", PT @ T(x, RSW.y + 10.6, RSW.z) @ zto((0, 1, 0)), "steel", "tilt", 8, 40, "M2 x 12 screw", UP)
        add(f"ms_turn_switch_nut_{i}", "nut_m2", PT @ T(x, RSW.y - 1.65, RSW.z) @ zto((0, 1, 0), 0), "steel", "tilt", 8, 25, "M2 nut", DOWN)
    # guides of the tilt, also the lock by hand
    for i, (x, z) in enumerate(BOLT, 1):
        F = SB @ T(x, Y1, z) @ zto((0, 1, 0))
        add(f"ms_lock_washer_{i}", "washer_m4", F, "steel", "x", 9, 35, "M4 washer", UP)
        add(f"ms_lock_screw_{i}", "screw_m4x35", F @ T(0, 0, 0.8), "steel", "x", 9, 75, "M4 x 35 screw, tilt guide and lock", UP)
        add(f"ms_lock_nut_{i}", "nut_m4_nyloc", SB @ T(x, -Y1 + 5.2, z) @ zto((0, -1, 0), 30), "steel", "x", 9, 35, "M4 lock nut", UP)
    # table
    CO = TT @ T(0, 0, Z_COL) @ R((1, 0, 0), 180)
    add("ms_table_washer", "washer_m5", TT @ T(0, 0, CEIL - 1.0), "steel", "turn", 8, side * 40, "M5 washer")
    add("ms_table_spring", "spring_friction_turn", TT @ T(0, 0, Z_COL), "steel", "turn", 8, side * 48, "Friction spring, turn")
    add("ms_table_collar", "ms_friction_collar", CO, "print", "turn", 8, side * 56, "Friction collar, turn")
    add("ms_table_nut", "nut_m5_nyloc", CO @ T(0, 0, 0.95) @ R(UP, 0), "steel", "turn", 8, side * 64, "M5 lock nut")
    add("ms_table", "ms_table", TT, "black", "turn", 10, up(60), "Turntable, 80 teeth")
    add("ms_table_bolt", "bolt_m5x25_hex", TT @ T(0, 0, SEAT), "steel", "turn", 10, 90, "M5 x 25 hex bolt", UP)
    add("ms_table_lock_nut", "nut_m3_nyloc", TT @ T(st.SET_U, st.NUT_Y[1] - 4.02, st.DISC_T + st.SET_Z) @ zto((0, 1, 0), 90), "steel", "turn", 10, up(85), "M3 lock nut")
    add("ms_table_setscrew", "setscrew_m3x8", TT @ T(st.SET_U, 24.25, st.DISC_T + st.SET_Z) @ zto((0, 1, 0)), "steel", "turn", 10, 40, "M3 x 8 set screw", UP)
    # reused from the manual version, same place
    man = json.loads((ROOT / "cad/manifest_printed.json").read_text())
    keep = [i for i in man if i["setup"] == "mpe" and ("osfp" in i["id"])]
    for i in keep:
        ITEMS.append({**i, "step": 11})
    # second pair of drivers, stacked on the first box
    GROUP[0] = "motor_stand_controller"
    B0 = T(-P.base_plate.hole_x, P.base_plate.hole_y[0], 0) @ cb.basis((0, -1, 0), (0, 0, 1), (0, 0, 0)) @ T(-dr.EAR_X, -dr.EAR_Y, 0)
    B = B0 @ T(0, 0, dr.BW + dr.BZ)
    add("ms_driver_box", "ms_driver_box", B, "print", None, 5, up(80), "Second controller box, on top of the first")
    ITEMS[-1]["cable_exit"] = [{"pos": [round(float(v), 2) for v in (B @ np.array([*q, 1]))[:3]], "dir": [round(float(v), 3) for v in B[:3, :3] @ np.array(w, float)]}
                               for q, w in [((23 + 26 * k, dr.BY + dr.BW, dr.BW + 18), (0, 1, 0)) for k in range(3)] + [((x0 + P.tic.board[0] - 7.6, -dr.BW, dr.BW + 7), (0, -1, 0)) for x0 in dr.BOARD_X]]
    for i, x0 in enumerate(dr.BOARD_X, 3):
        bm = B @ T(x0 + P.tic.board[0], dr.BOARD_Y + P.tic.board[1], dr.BW + 4) @ R(UP, 180)
        add(f"tic_{i}", "tic_t500", bm, "pcb", None, 5, up(110), f"Pololu Tic T500, {'tilt' if i == 3 else 'turn'}")
        for j, (hx, hy) in enumerate(P.tic.holes, 1):
            add(f"tic_{i}_screw_{j}", "screw_m2x6", bm @ T(hx, hy, P.tic.board[2]), "steel", None, 5, 130, "M2 x 6 screw", UP)
        add(f"ms_cap_{i}", "cap_100u", B @ T(dr.CAP_X, dr.CAP_Y[i - 3], dr.BW + 4.0) @ zto((0, 1, 0), 90), "plastic", None, 5, up(110), f"Capacitor 100 uF 50 V, driver {i}")
    cb.ITEMS.clear()                                         # the same Pi tray, one box higher
    cb.GROUP[0] = GROUP[0]
    cb.pi_items(B @ T(0, 0, dr.BW + dr.BZ), "ms_", None, up(70), lambda *a: cb.add(*a[:5], "both", 5, *a[5:]))
    ITEMS.extend(cb.ITEMS)
    for i, (x, y) in enumerate(dr.LID_HOLES, 1):
        add(f"ms_lid_screw_{i}", "screw_m3x35", B @ T(x, y, dr.BW + dr.BZ + 2.4), "steel", None, 5, 180, "M3 x 35 screw", UP)
    for i in ITEMS:
        i["setup"] = "mpe" if i["group"] != "motor_stand_controller" else "both"


HIDE = ["pi_box", "pi_board", "pi_cover", *(f"{k}_{i}" for k, n in (("lid_screw", 3), ("pi_screw", 4), ("pi_cover_nut", 3), ("pi_cover_screw", 3)) for i in range(1, n + 1))]


def replaced():
    man = json.loads((ROOT / "cad/manifest_printed.json").read_text())
    here = {i["id"] for i in ITEMS}
    return HIDE + [i["id"] for i in man if i["setup"] == "mpe" and i["id"] not in here]


# ---------------------------------------------------------------- leads
def lead(p0, d0, p1, d1, length, ratio, n=24):
    """Cubic curve of a given length between two tied ends, leaving along d0 and d1."""
    p0, d0, p1, d1 = (np.array(v, float) for v in (p0, d0, p1, d1))
    d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
    s = np.linspace(0, 1, n + 1)[:, None]

    def curve(k):
        a, b = p0 + d0 * k, p1 + d1 * k * ratio
        return (1 - s)**3 * p0 + 3 * (1 - s)**2 * s * a + 3 * (1 - s) * s**2 * b + s**3 * p1
    lo, hi = 0.0, 4 * length
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if np.linalg.norm(np.diff(curve(m), axis=0), axis=1).sum() < length else (lo, m)
    return curve(lo)


LEAD_L, LEAD_D = 106.0, 4.5
SW_LEAD = [(9, 22, -17), (9.3, 19, -13.5), (9.5, 16, -9), (8.7, 10, -7.7), (8.7, -7, -7.7), (6, -16, -7.6), (0, -22.5, -7.6), (-12, -23, -7.6), (-20.6, -23.8, -7.8), (-20.8, -33, -12), (-20.8, -44, -30)]  # tilt plate frame, 2.5 thick


def swing_lead(tilt):
    """Turn motor and turn switch leads, tied to the motor block and to the base. Stand frame."""
    m = about((0, 0, H), (0, 1, 0), tilt) @ T(0, 0, H - TOP)
    o = np.array([-RM.size / 2 - 1.5, -CDR, FACE - RM.length + 4.0, 1])
    return lead((m @ o)[:3], m[:3, :3] @ np.array([-1.0, 0, 0.0]), (TIES[1][0], TIES[1][1], 6 + SADDLE + LEAD_D / 2), (-0.5, -0.3, 1.0), LEAD_L, 3.0)


def motions():
    man = json.loads((ROOT / "cad/motions.json").read_text())
    mo = {k: v for k, v in man["motions"].items()}
    mo["tilt"] = {**mo["tilt"], "range": Q.control.tilt.soft_limits_deg, "hard_stops": HARD, "stops": None, "what": "continuous, motor driven"}
    mo["turn"] = {**mo["turn"], "range": [0, 360], "stops": None, "continuous": True, "what": "continuous, motor driven, no wire crosses it"}
    r = lambda v: [round(float(x), 4) for x in v]
    mo["ms_tilt_pinion"] = {"type": "rotary", "axis": mo["tilt"]["axis"], "point": r((STAND @ np.array([PX, 0, PZ, 1]))[:3]), "driver": "tilt", "deg_per_mm": -Q.control.tilt.gear_ratio,
                            "note": "deg_per_mm means degrees per degree of tilt", "home": 0, "parent": "x", "setup": "mpe", "what": "tilt motor shaft"}
    mo["ms_turn_pinion"] = {"type": "rotary", "axis": [0, 0, 1], "point": r((PT @ np.array([0, -CDR, 0, 1]))[:3]), "driver": "turn", "deg_per_mm": -Q.control.turn.gear_ratio,
                            "note": "deg_per_mm means degrees per degree of turn", "home": 0, "parent": "tilt", "setup": "mpe", "what": "turn motor shaft"}
    fr = [{"tilt": t, "points": [r((STAND @ np.array([*q, 1]))[:3]) for q in swing_lead(t)]} for t in range(0, 56, 5)]
    return {"units": "mm, deg", "note": "Same rules as motions.json. This version replaces the manual stand; hide the ids in replaces_ids.", "replaces_ids": replaced(), "motions": mo,
            "leads": [{"id": "ms_swing_lead", "what": "turn motor and turn switch leads, one bundle", "diameter": LEAD_D, "length": LEAD_L, "follows": "x", "frames_at_stage_home": fr},
                      {"id": "ms_turn_switch_lead", "what": "turn switch leads, through the web to the turn motor, then tied to its leads", "diameter": 2.5, "follows": "tilt", "points": [r((PT @ np.array([*q, 1]))[:3]) for q in SW_LEAD]}],
            "tie_points": [r((STAND @ np.array([x, y, 6 + SADDLE + LEAD_D / 2 + 0.4, 1]))[:3]) for x, y in TIES], "sequence": sequence()}


def sequence():
    ids = [i["id"] for i in ITEMS]
    pick = lambda *k: [i for i in ids if any(i.startswith(q) for q in k)]
    out = []
    A = lambda *v: STAND[:3, :3] @ np.array(v, float)

    def go(text, ids_, move, bench=False, carry=False, pose=None):
        assert ids_, text
        e = {"n": len(out) + 1, "text": text, "ids": ids_, "move": [round(float(v), 3) for v in move], "setup": "mpe", "bench": bench, "carry": carry}
        if pose:
            e["pose"] = pose
        out.append(e)
    go("First controller box without the Pi tray: set the second box on top", ["ms_driver_box"], (0, 0, 60))
    go("Two more controller boards", pick("tic_"), (0, 0, 45))
    go("Two capacitors between the ribs, leads into the motor power terminals of the two boards, stripe to GND", pick("ms_cap"), (0, 0, 45))
    go("The Raspberry Pi tray on top, three long screws through both boxes", ["ms_pi_box", *pick("ms_lid_screw")], (0, 0, 60))
    go("Two M3 nuts into the tray from the card end", ["ms_pi_cover_nut_1", "ms_pi_cover_nut_2"], (0, 20, 0))
    go("One from the power side", ["ms_pi_cover_nut_3"], (-20, 0, 0))
    go("Raspberry Pi, four M2.5 screws", ["ms_pi_board", *pick("ms_pi_screw")], (0, 0, 60))
    go("Cover, three M3 screws", ["ms_pi_cover", *pick("ms_pi_cover_screw")], (0, 0, 60))
    go("Two M4 lock nuts into their pockets; the switch then covers one of them", pick("ms_lock_nut"), A(0, -40, 0), bench=True)
    go("M3 nut into the collar of the pinion, pinion on the tilt motor, set screw on the flat", ["ms_tilt_pinion", "ms_tilt_pinion_setscrew", "ms_tilt_pinion_nut"], A(0, -40, 0), bench=True)
    go("Tilt motor into its seat, pinion through the hole", ["ms_tilt_motor", "ms_tilt_pinion", "ms_tilt_pinion_setscrew", "ms_tilt_pinion_nut"], A(0, 80, 0), bench=True, carry=True)
    go("Three M2.5 screws, key through the opposite cheek", pick("ms_tilt_motor_screw"), A(0, -70, 0), bench=True)
    go("PTFE tape on the inner face of the cheek that gets the tilt switch, cut to the shape. The other cheek stays bare. Clean, press on, no wrinkles, no heat", ["ms_cheek_film"], A(0, 5, 0), bench=True)
    go("Friction unit of the tilt, all from the inside: the disc", ["ms_friction_disc"], A(0, -19.5, 0), bench=True)
    go("Then the spring, squeezed between two fingers to under 14 mm", ["ms_friction_spring"], A(0, -14.0, 0), bench=True)
    go("Then the pad with a round piece of PTFE tape on its tip. A strip of tape across it holds it until the tilting plate is in", ["ms_friction_pad", "ms_friction_pad_film"], A(0, -7.0, 0), bench=True)
    go("M4 nut into its slot from above, then the set screw from outside. Leave the spring loose for now", ["ms_friction_nut"], (0, 0, 25), bench=True)
    go("Set screw", ["ms_friction_setscrew"], A(0, 40, 0), bench=True)
    go("Two M2 nuts into the cheek from the inside", pick("ms_tilt_switch_nut"), A(0, 8, 0), bench=True)
    go("Tilt home switch, two M2 screws", ["ms_tilt_switch", *pick("ms_tilt_switch_screw")], A(0, -45, 0), bench=True)
    b = ["ms_base", "ms_cheek_film", *pick("ms_lock_nut", "ms_friction", "ms_tilt_switch", "ms_tilt_motor", "ms_tilt_pinion")]
    go("Set the base on the stage", b, (0, 0, 70), carry=True)
    go("Four M4 screws, slots centered", pick("ms_base_screw"), (0, 0, 60))
    go("Sector against the web, slanting up past the switch lug", ["ms_sector"], A(0, 17, -40), bench=True)
    go("Four M3 nuts", pick("ms_sector_nut"), A(0, -22, 0), bench=True)
    go("Four M3 flat head screws", pick("ms_sector_screw"), A(0, 45, 0), bench=True)
    go("Under the plate, from the side: washer, spring and the collar with the M5 lock nut pressed in", ["ms_table_washer", "ms_table_spring", "ms_table_collar", "ms_table_nut"], A(0, -19, 0), bench=True)
    go("The same for the turn motor", ["ms_turn_pinion", "ms_turn_pinion_setscrew", "ms_turn_pinion_nut"], (0, 0, 40), bench=True)
    go("Turn motor from below", ["ms_turn_motor", "ms_turn_pinion", "ms_turn_pinion_setscrew", "ms_turn_pinion_nut"], (0, 0, -60), bench=True, carry=True)
    go("Four M3 screws from above; push the motor away from the table center before tightening, for free running teeth", pick("ms_turn_motor_screw"), (0, 0, 60), bench=True)
    go("Turn home switch from below", ["ms_turn_switch"], (0, 0, -35), bench=True)
    go("Two M2 nuts against the switch", pick("ms_turn_switch_nut"), A(0, 0, -20), bench=True)
    go("Two M2 screws from the side, only snug: the switch is set when the table is on", pick("ms_turn_switch_screw"), A(0, 40, 0), bench=True)
    go("M5 hex bolt into the turntable from above", ["ms_table_bolt"], (0, 0, 40), bench=True)
    go("Turntable on the plate. Hold the lock nut with an 8 mm wrench from the side and turn the table by hand until the friction is right. Then set the turn switch: table turned away from its notch, raise the switch until it clicks, about 0.2 mm more, tighten. Turn the table once around by hand: the switch lets go only in the notch and the table never touches its body", ["ms_table", "ms_table_lock_nut", "ms_table_bolt"], (0, 0, 60), bench=True, carry=True)
    t = ["ms_tilt_plate", *pick("ms_sector", "ms_turn_", "ms_table_washer", "ms_table_spring", "ms_table_collar", "ms_table_nut"), "ms_table", "ms_table_lock_nut", "ms_table_bolt"]
    a = math.radians(-TL.pinion_angle)
    go("Lower the tilting plate between the cheeks, slanting back so that the sector meets the pinion squarely. Turn the pinion a little if the teeth do not drop in", t, A(70 * math.sin(a), 0, 70 * math.cos(a)), carry=True)
    go("Two M4 screws with washers. Only snug: they guide, they do not clamp", pick("ms_lock_washer", "ms_lock_screw"), A(0, 60, 0))
    cs = [i["id"] for i in ITEMS if i["id"].endswith("osfp") or "osfp_" in i["id"]]
    go("Slide the carrier with the module into the rails", cs, (0, 130, 0))
    go("Set screw", ["ms_table_setscrew"], A(0, 25, 0))
    left = set(ids) - {q for e in out for q in e["ids"]}
    assert not left, left
    return out


NAMES = {"screw_m4x8": "Socket head screw M4 x 8", "screw_m2.5x6": "Socket head screw M2.5 x 6", "screw_m2x12": "Socket head screw M2 x 12", "nut_m2": "Hex nut M2",
         "screw_m3x12_flat": "Flat head screw M3 x 12", "nut_m3": "Hex nut M3", "screw_m3x8": "Socket head screw M3 x 8", "washer_m4": "Washer M4", "washer_m5": "Washer M5", "setscrew_m4x16": "Set screw M4 x 16, flat end", "nut_m4": "Hex nut M4",
         "screw_m4x35": "Socket head screw M4 x 35", "nut_m4_nyloc": "Lock nut M4", "nut_m5_nyloc": "Lock nut M5", "bolt_m5x25_hex": "Hex bolt M5 x 25, part thread, ISO 4014",
         "nut_m3_nyloc": "Lock nut M3, DIN 985, 4.0 high", "setscrew_m3x6": "Set screw M3 x 6", "setscrew_m3x8": "Set screw M3 x 8", "screw_m2x6": "Socket head screw M2 x 6", "screw_m3x35": "Socket head screw M3 x 35", "screw_m3x10": "Socket head screw M3 x 10", "screw_m2x5": "Socket head screw M2 x 5"}


def bom():
    n = Counter(i["file"].split("/")[-1][:-4] for i in ITEMS if not i["id"].startswith("ms_pi_"))   # the Pi and its tray only move up
    new = {k: v for k, v in n.items() if k in PRINTED}
    buy = [
        {"name": "NEMA 11 motor 11HS20-0674S, tilt", "qty": 1, "usd_each": 10.76, "url": "https://omc-stepperonline.com/nema-11-bipolar-1-8deg-12ncm-17oz-in-0-67a-6-2v-28x28x51mm-4-wires.html",
         "date": "2026-12-30", "price_basis": "search snippet, same price as the XY motors in bom.json; the shop page refused to open"},
        {"name": "NEMA 14 motor 14HS10-0404S, turn", "qty": 1, "usd_each": None, "gbp_each": 7.21,
         "url": "https://www.stepperonline.co.uk/nema-14-bipolar-1-8deg-14ncm-20oz-in-0-4a-35x35x26mm-4-wires-14hs10-0404s.html", "date": "2026-12-30", "price_basis": "vendor UK page; US price N/A"},
        {"name": "Pololu Tic T500, soldered (3134)", "qty": 2, "usd_each": 34.95, "url": "https://www.pololu.com/product/3134", "date": "2026-12-30", "price_basis": "vendor page"},
        {"name": "Microswitch Omron SS-01GL", "qty": 2, "usd_each": 4.23, "url": "https://www.digikey.com/en/products/detail/omron-electronics-inc-emc-div/SS-01GL/369830", "date": "2026-12-30", "price_basis": "search snippet of the shop page"},
        {"name": "Compression spring Gutekunst D-143H-10, 8.4 x 0.9 x 22 mm, 2.881 N/mm, tilt friction", "qty": 1, "usd_each": None, "eur_each": 4.85, "url": "https://www.federnshop.com/en/products/compression_springs/d-143h-10.html", "date": "2026-12-30", "price_basis": "maker's shop page, 1 piece, without shipping"},
        {"name": "Compression spring Gutekunst D-096, 6.93 x 0.63 x 11.5 mm, 1.834 N/mm, turn friction", "qty": 1, "usd_each": None, "eur_each": 4.72, "url": "https://www.federnshop.com/en/products/compression_springs/d-096.html", "date": "2026-12-30", "price_basis": "maker's shop page, 1 piece, without shipping"},
        {"name": "PTFE film tape 3M 5490, 0.09 mm with adhesive, 25 mm wide, about 0.1 m used: inner face of the cheek with the tilt switch and the tip of the friction pad", "qty": 1, "usd_each": None, "url": None, "date": "2026-12-30", "price_basis": "N/A; data sheet 5490-DS-ENG-BNL. Needed in both places. Instead: any PTFE or UHMW-PE film tape of about 0.1 mm"},
        {"name": "Electrolytic capacitor 100 uF 50 V, Panasonic ECA-1HM101, 8 x 11.5 mm", "qty": 2, "usd_each": None, "cad_each": 0.65, "url": "https://www.digikey.ca/en/products/detail/panasonic-industry/ECA-1HM101/245041", "date": "2026-12-30", "price_basis": "search snippet of the shop page, Canadian dollars"},
        {"name": "USB A to Micro-B cable", "qty": 2, "usd_each": None, "url": None, "date": None, "price_basis": "N/A"}]
    out = {"note": "Only what the motorized stand adds to the manual version. The XY drive, carriers and lid are reused. The manual stand stays complete.",
           "printed": [{"name": next(i["name"] for i in ITEMS if i["file"].endswith(f"/{k}.stl")), "part": k, "qty": v, "file": f"cad/motor_stand/{k}.stl"} for k, v in new.items()],
           "bought": buy, "fasteners": []}
    osfp = Counter(i["file"].split("/")[-1][:-4] for i in ITEMS if "osfp" in i["id"])
    for k, v in NAMES.items():
        if n[k] - osfp[k] > 0:
            out["fasteners"].append({"name": v, "part": k, "qty": n[k] - osfp[k], "usd_each": None, "url": None})
    known = set(NAMES) | set(PRINTED) | {"motor_nema11", "motor_nema14", "switch_ss5gl", "tic_t500", "pi_box", "pi_cover", "pi4", "spring_friction_turn", "spring_friction_tilt", "ptfe_cheek", "ptfe_pad", "cap_100u", "carrier_osfp", "front_stop", "module_osfp", "module_osfp_board"}
    assert not set(n) - known, set(n) - known
    out["priced_total_usd"] = round(sum(b["usd_each"] * b["qty"] for b in buy if b["usd_each"]), 2)
    out["not_in_total"] = ["turn motor (GBP 7.21)", "two springs (EUR 9.57)", "two capacitors (CAD 1.30)", "PTFE tape (N/A)", "two USB cables", "fasteners", "PLA", "wire", "tax and shipping"]
    f = OUT / "slicer.json"
    if f.exists():
        out["print"] = json.loads(f.read_text())
    return out


PLATES = {"plate_1_motor_base": [("ms_base", 4, 4, 0), ("ms_sector", 4, 109, 0), ("ms_driver_box", 121, 4, 1), ("ms_pinion", 121, 114, 0), ("ms_pinion_tilt", 144, 114, 0), ("ms_friction_pad", 121, 138, 0), ("ms_friction_disc", 156, 138, 0),
                                  ("ms_friction_collar", 136, 138, 0)],
          "plate_2_motor_top": [("ms_tilt_plate", 4, 4, 0), ("ms_table", 95, 4, 0)]}


def plates(src):
    """Print plates with the same writer and settings as the manual version, reading from cad/motor_stand."""
    import plate_3mf as pl

    class Here:
        def __truediv__(self, p):
            return ROOT / p.replace("cad/printed", "cad/motor_stand")
    pl.ROOT = Here()
    (OUT / "plates").mkdir(parents=True, exist_ok=True)
    for k, v in PLATES.items():
        pl.write(src, OUT / f"plates/{k}.3mf", v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n, f in {**PRINTED, **BOUGHT, "screw_m2.5x6": lambda: shcs(2.5, 6)}.items():
        p = f()
        if isinstance(p, trimesh.Trimesh):
            p.export(OUT / f"{n}.stl")
            print(f"{n:18s} {p.extents.round(2)} area {p.volume / FILM / 100:.1f} cm2 watertight {p.is_watertight}")
            continue
        if n == "ms_tilt_plate":
            p = Rot(180, 0, 0) * p
        if not isinstance(p, Part):
            p = Part(p.wrapped) if hasattr(p, "wrapped") else Part(Compound(children=list(p)).wrapped)
        if n in PRINTED:
            assert len(p.solids()) == 1, f"{n}: {len(p.solids())} solids {[round(s.volume) for s in p.solids()]}"
            export_step(p, str(OUT / f"{n}.step"))
        g = OUT / f"{n}.stl"
        export_stl(p, str(g), tolerance=0.04 if n in PRINTED else 0.08, angular_tolerance=0.25)
        m = trimesh.load(g, process=False)
        m.merge_vertices(digits_vertex=4)
        m.update_faces(m.nondegenerate_faces())
        m.export(g)
        b = p.bounding_box()
        print(f"{n:18s} {b.size.X:.1f} x {b.size.Y:.1f} x {b.size.Z:.1f} zmin {b.min.Z:.2f} vol {p.volume / 1000:.1f} cm3 watertight {m.is_watertight}")
    BOUGHT["screw_m2.5x6"] = None
    assembly()
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))
    for name, data in (("manifest", ITEMS), ("motions", motions()), ("bom", bom())):
        (ROOT / f"cad/{name}_motor_stand.json").write_text(json.dumps(data, indent=1))
    print(len(ITEMS), "entries; replaces", len(replaced()))


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        plates(Path(sys.argv[1]))
