"""Adapter plate, motor clamp, block spacer, jaw, gear, pinion, switch shim, controller box. Every part is built in its print position (bed at z = 0)."""
import yaml
from cad_common import NS, P, ROOT, Pos, Rot, box, cyl, cylx, cyly, gear_pts, hexagon, math, prism, prism_y, slot

ST, AD, M, D, C, SW, TC = P.stage, P.adapter, P.motor, P.drive, P.clamp, P.switch, P.tic
# places along the micrometer: the gear sits over the outer end of the knob, but not so far in that the motor behind the plate meets the stage
G1 = max(ST.knob_a[1] + D.past_knob, D.motor_rear_min + M.length + C.plate_t + ST.travel_half + 1 + D.gear_w)
D["gear_a"], D["hub_a0"] = [G1 - D.gear_w, G1], G1 - D.hub_l
C["plate_a"] = [D.gear_a[0] - ST.travel_half - 1 - C.plate_t, D.gear_a[0] - ST.travel_half - 1]
D["pinion_a"], C["arm_end_a"] = [C.plate_a[1] + 1, G1 + ST.travel_half + 1.5], G1 + 27
DROP = D.motor_drop
CD = D.module * (D.z_gear + D.z_pinion) / 2 + D.center_extra
MB, MC = -math.sqrt(CD**2 - DROP**2), -DROP  # motor axis in (b, c)
ARM_TOP = C.floor_c + 4.5
SHIM = 3.5
HOLE_A = D.gear_a[1] + SW.trip_at + SW.op  # switch hole line
HOLE_IN = D.gear_a[0] - SW.trip_at - SW.op  # hole line of the switch for the inner end


NUT_W, NUT_Z = 7.15, 3.5  # M4 nut slides in from the window, then drops 0.8 into its seat and cannot slide back


def adapter():
    """Frame = project X, Y; z from the base plate up."""
    t, hx, (y0, y1), ye = AD.t, AD.half_x, AD.y, AD.ear_y1
    p = prism([(-hx, y0), (hx, y0), (hx, ye), (y1, ye), (y1, y1), (-y1, y1), (-y1, ye), (-hx, ye)], 0, t)
    rows = [P.base_plate.hole_y[i] for i in AD.rows]
    for s in (-1, 1):
        x = s * P.base_plate.hole_x
        for y in rows:
            p -= slot(AD.slot_w, 2 * AD.slot_y, -1, t + 1, x, y, "y")
            p -= box(*sorted((x - s * AD.recess_w / 2, s * (hx + 1))), y - AD.slot_y - AD.recess_w / 2, y + AD.slot_y + AD.recess_w / 2, AD.land, t + 1)
    h = ST.mount_pitch / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            p -= cyl(2.25, -1, t + 1, sx * h, sy * h)
            ang = math.degrees(math.atan2(-sy, -sx))              # toward the window corner
            p -= Pos(sx * h, sy * h, 0) * Rot(0, 0, ang) * (box(0, 30, -NUT_W / 2, NUT_W / 2, NUT_Z, 7.0) + hexagon(NUT_W, NUT_Z - 0.8, 7.0))
    p -= box(-27, 27, -27, 27, -1, t + 1)  # saves plastic; the stage rests on the frame around it
    p -= box(-27, 27, -58, -35, -1, t + 1)
    return p


GRIP = (ST.block_a[1] - C.grip_l, ST.block_a[1])            # held length of the micrometer block
JAW_SCREW = (GRIP[1] - 11.2, GRIP[1] - 3.8), ST.block_c[0] - 4.1      # along the axis; height
JAW_C0, JAW_T, PAD = C.floor_c + 0.5, 5.0, 0.85               # lower edge, thickness, height of the pressing strip
JAW_B = ST.block_b + 0.05 + PAD + JAW_T                       # outer face of the jaw
NUT_B = 3.6                                                   # inner face of the jaw's M3 nuts
KNOB_R = max(ST.sleeve_d, ST.thimble[1]) / 2


def clamp():
    """Frame (a, b, c - floor_c): motor bracket and micrometer block grip in one piece. The block width is not in here: block spacer and jaw take it up."""
    f = C.floor_c
    z = lambda c: c - f  # noqa: E731
    a0, a1 = GRIP
    pa0, pa1 = C.plate_a
    half = M.size / 2
    mb0, mb1 = MB - half, MB + half
    w0, w1 = -C.wall_b - 4.2, -C.wall_b
    p = box(a0, pa1, mb0 - 3.6, C.slab_b, 0, z(MC - half - 0.2))         # floor under motor and block
    p -= box(a1 + 6, pa0 - 6, -8, 20, -1, 40)                            # not needed under the knob
    p -= box(pa0 - 7, pa1 + 1, -8, 20, z(ARM_TOP), 40)                   # room for the inner switch
    p += box(pa0 - 10, C.arm_end_a, -20.5, 20.5, 0, z(ARM_TOP))          # arm to the switch
    p += box(pa1 - 0.1, pa1 + 12, mb0 - 3.6, -20.4, 0, z(ARM_TOP))
    p += box(pa0, pa1, mb0 - 3.6, mb1 + 0.2, 0, z(MC + half + 0.2))      # motor face plate
    p += box(a0, pa1, mb0 - 3.6, mb0 - 0.4, 0, z(MC + 2))                # outer wall, stiffens the plate
    # grip on the micrometer block: floor under it, one wall with a spacer on it, a lip on the outer face, a separate jaw on the other side
    p += box(a0, a1 + 4, w0, C.slab_b, 0, z(ST.block_c[0] - 0.1))
    p += box(a0, a1 + 4, w0, w1, 0, z(C.wall_top))
    p += box(a1 + 0.15, a1 + 4, w0, C.slab_b, 0, z(-KNOB_R - 0.7))
    p += box(a1 + 0.15, FIN_A, w0, -KNOB_R - 1.2, 0, z(C.wall_top))      # gusset, ties the wall to the floor in front of the block
    p += box(HOLE_IN - 5, pa1 - 0.2, 3.0, SW_IN_B1 + 0.7, 0, z(ARM_TOP + SW.boss)) # seat of the inner switch
    for a in JAW_SCREW[0]:
        c = z(JAW_SCREW[1])
        p -= cyly(1.7, -6, 20, a, c)
        p -= box(a - 2.85, a + 2.85, NUT_B - 0.2, NUT_B + 2.6, -1, c + 3.2)  # M3 nut slides up from below
    # motor: boss, four M2.5 screws with sunk heads
    p -= cylx(M.boss_d / 2 + 0.2, pa0 - 1, pa1 + 1, MB, z(MC))
    for sb in (-1, 1):
        for sc in (-1, 1):
            y, zz = MB + sb * M.hole_pitch / 2, z(MC) + sc * M.hole_pitch / 2
            p -= cylx(1.45, pa0 - 1, pa1 + 1, y, zz) + cylx(2.5, pa0 + 3.0, pa1 + 1, y, zz)
    # switch: slotted holes, M2 nuts from below
    for hx in SW.hole_x:
        b = SW_B1 - hx
        p -= slot(2.4, 3.0, -1, 20, HOLE_A, b, "x")
        p -= box(HOLE_A - 4.0, HOLE_A + 4.0, b - 2.05, b + 2.05, -1, 1.9)
        b = SW_IN_B1 - hx
        p -= slot(2.4, 3.0, -1, 20, HOLE_IN, b, "x")
        p -= box(HOLE_IN - 4.0, HOLE_IN + 4.0, b - 2.05, b + 2.05, -1, 2.7)
    p -= cyl(2, -1, 20, pa1 + 14, 0) + box(pa1 + 8, pa1 + 20, -9, 9, -1, 20)  # window, tie the switch wires here
    return p


FIN_A = GRIP[1] + 16.0
SW_B1 = 18.3  # hinge end of the switch; the free end of the lever sits near b = 0
SW_IN_B1 = 27.8  # same for the inner switch, further out: the clamp ears of the turning gear hub pass over its body and inner screw head


def jaw():
    """Local: x = a - GRIP[0], y = c - JAW_C0, z = toward the block; outer face on the bed. Tips over its heel and pinches the block low."""
    w, t, y = GRIP[1] - GRIP[0], JAW_T, ST.block_c[0] - JAW_C0
    p = box(0, w, 0, y + 7.0, 0, t)
    p += box(0, w, 0, 2.6, t, JAW_B - C.slab_b - 0.05)                    # heel, against the edge of the clamp floor
    p += box(0, w, y + 0.3, y + 5.3, t, t + PAD)                          # low on the block: little bending in the opposite wall
    for a in JAW_SCREW[0]:
        p -= cyl(1.7, -1, 20, a - GRIP[0], JAW_SCREW[1] - JAW_C0)
    return p


SPACER_T = C.wall_b - ST.block_b - 0.05


def block_spacer():
    """Fills the space between the fixed wall of the clamp and the block, so that the block sits centered whatever its width. Hangs on the wall. Printed standing: local x = b + wall, y = c - block underside, z = a - GRIP[0]."""
    assert 0.9 <= SPACER_T <= 4.0, f"block {2 * ST.block_b} wide: the clamp takes 18.5 to 24.5"
    y1 = C.wall_top - ST.block_c[0]
    return box(0, SPACER_T, 0, y1 + 1.6, 0, C.grip_l) + box(-3.0, 0.01, y1 + 0.05, y1 + 1.6, 0, C.grip_l)


HUB_BORE = ST.knob_d + D.knob_play
SCREW_R = HUB_BORE / 2 + D.screw_off
SEAT, NUT_Y = 2.7, -5.75                                                  # screw head seat and outer nut face, across the slit


def gear():
    """Local z = outer face at 0, hub toward the stage. Tooth on local +x; clamp slit on local +x of the hub."""
    w, top = D.gear_a[1] - D.gear_a[0], D.gear_a[1] - D.hub_a0
    ex = SCREW_R + 2.8
    p = prism(gear_pts(D.z_gear, D.module, D.pressure_angle, D.thin), 0, w)
    p += cyl(HUB_BORE / 2 + D.hub_wall, w - 0.01, top)
    p += box(4, ex, -5.9, 5.9, top - 10, top) + prism_y([(4, top - 5.99 - ex), (4, top - 9.99), (ex, top - 9.99)], -5.9, 5.9)  # short, clears the inner switch
    p -= cyl(HUB_BORE / 2, -1, top + 1)
    p -= box(0, 30, -0.8, 0.8, w + 1.5, top + 1)
    z = top - 6.0
    p -= cyly(1.65, -8, 8, SCREW_R, z)
    p -= cyly(2.95, SEAT, 8, SCREW_R, z) + box(SCREW_R, 30, SEAT, 8, z - 2.95, z + 2.95)
    p -= box(SCREW_R - 3.2, 30, -8, NUT_Y + 2.45, z - 2.8, z + 2.8)       # M3 nut, held from turning
    return p


SCREW_Z, NUT_X = 4.5, (3.5, 6.1)                                          # set screw line from the motor end; pocket of its M3 nut, distance from the shaft axis


def shaft_nut_cut(z=SCREW_Z):
    """Pocket for a plain M3 nut, open toward the motor, plastic outside it. The set screw presses on the shaft flat and pushes the nut outward."""
    x0, x1 = NUT_X
    p = Pos(x0, 0, z) * Rot(0, 90, 0) * hexagon(5.6, 0, x1 - x0)
    return p + box(x0, x1, -2.8, 2.8, -1, z) + cylx(1.65, 0, 14, 0, z)


def pinion():
    """Local z = 0 at the motor end. Tooth gap on local +x, so it meets a gear tooth."""
    n = D.pinion_a[1] - D.pinion_a[0]
    pts = gear_pts(D.z_pinion, D.module, D.pressure_angle, D.thin)
    p = Rot(0, 0, 180 / D.z_pinion) * prism(pts, 0, n)
    p -= cyl(D.pinion_bore / 2 + 0.05, -1, 15.0)
    p -= shaft_nut_cut()                                                 # the body under the teeth is the collar, 9.75 radius at the tooth roots
    return p


def shim():
    """Spacer under the switch, fitted after the gear so the gear can slide on. Local x = a - hole line, y = b - free end."""
    p = box(-6, 5, 0, SW.body[0], 0, SHIM)
    for b in SW.hole_x:
        p -= slot(2.4, 3.0, -1, 5, 0, SW.body[0] - b, "x")
    return p


BX, BY, BZ, BW = 100.0, 38.0, 24.0, 2.4  # inside of the controller box


POST = 4.2                                                                # half width of a lid post: 1.9 of plastic around the insert
LID_HOLES = [(3.4, BY - 3.4), (BX - 3.4, BY - 3.4), (49.9, 3.4)]
EAR_X, EAR_Y = 50.0, BY + BW + 15.0  # center of the ear hole


CAP_X, CAP_Y = 49.9, (10.0, 23.5)                                         # two capacitors, 8 x 11.5, lying on the floor between the two boards


def box_body(switch=True):
    """Two Tic T500, USB plugs through the y = 0 wall. Local origin at the inside corner, floor underside on the bed."""
    p = box(-BW, BX + BW, -BW, BY + BW, 0, BW + BZ)
    p -= box(0, BX, 0, BY, BW, BW + BZ + 1)
    for x in (3.4, BX - 3.4):                                             # lid screw posts
        p += box(x - POST, x + POST, BY - 3.4 - POST, BY + 0.1, BW - 0.1, BW + BZ)
    p += box(49.9 - POST, 49.9 + POST, -0.1, 3.4 + POST, BW - 0.1, BW + BZ)
    for x, y in LID_HOLES:
        p -= cyl(2.1, BW + BZ - 7.2, BW + BZ + 1, x, y)                   # M3 heat-set insert, 4.6 outside, 5.7 long: 4.2 hole, test the size on a scrap print first
    bl, bw, _ = TC.board
    for x0 in BOARD_X:                                                    # board turned half around: USB toward y = 0
        for hx, hy in TC.holes:
            p += cyl(2.6, BW - 0.1, BW + 4, x0 + bl - hx, BOARD_Y + bw - hy)
            p -= cyl(0.8, 1.2, BW + 5, x0 + bl - hx, BOARD_Y + bw - hy)
        u = x0 + bl - sum(TC.usb_x) / 2
        p -= box(u - 6.2, u + 6.2, -BW - 1, 0.01, BW + 2.4, BW + 11.4)
    for s in (-1, 1):                                                     # two ribs hold the capacitors between the boards
        p += box(*sorted((CAP_X + s * 4.15, CAP_X + s * 5.6)), 10.5, 34.0, BW - 0.1, BW + 5.0)
    for k in range(3):                                                    # cable slots, open at the top, closed by the lid
        p -= box(18 + 26 * k, 28 + 26 * k, BY - 0.01, BY + BW + 1, BW + 14, BW + BZ + 1)
    p += box(EAR_X - 13, EAR_X + 13, BY + 0.5, EAR_Y + 12, 0, 6)          # ear to a free 1/4-20 hole of the base plate
    p -= slot(8.0, 6.0, -1, 7, EAR_X, EAR_Y, "x")
    p -= prism([(EAR_X - 14, EAR_Y + 3), (EAR_X - 14, EAR_Y + 13), (EAR_X - 4, EAR_Y + 13)], -1, 7)  # stays clear of the foot screw
    p -= box(EAR_X - 14, EAR_X + 14, BY - 1, BY, BW, 7)
    if switch:                                                            # room for the hand switch of the 24 V supply, at the operator's end
        x0, w = SWITCH_X - 3.0, 2.4
        p += box(x0, -BW + 0.01, -BW, BY + BW, 0, BW + BZ) - box(SWITCH_X, -BW, 0, BY, BW, BW + BZ + 1)
        for x, y in SWITCH_COVER:
            p += box(x - 3.2, x + 3.2, y - 3.2, y + 3.2, BW - 0.1, BW + BZ)
            p -= cyl(1.05, BW + BZ - 8, BW + BZ + 1, x, y)
        p -= cylx(6.25, x0 - 1, SWITCH_X + 1, *SWITCH_YZ) - box(x0 - 2, SWITCH_X + 2, SWITCH_YZ[0] - 0.7, SWITCH_YZ[0] + 0.7, SWITCH_YZ[1] - 7, SWITCH_YZ[1] - 5.6)   # 12.5 hole with its key
        p -= box(x0 - 1, SWITCH_X + 1, SWITCH_YZ[0] - 6.25, SWITCH_YZ[0] + 6.25, SWITCH_YZ[1], BW + BZ + 1)   # open at the top: the switch drops in
        p -= cylx(2.8, x0 - 1, SWITCH_X + 1, 34.3, 7.5)                    # 24 V lead in
        p -= box(-BW - 1, 0.01, 5, 27, BW + 9, BW + 20)                    # wires on to the drivers
        p -= box(SWITCH_X + 5, SWITCH_X + 7, 31.0, 33.0, -1, BW + 1) + box(SWITCH_X + 5, SWITCH_X + 7, 35.6, 37.6, -1, BW + 1)   # tie for the lead
    return p


SWITCH_X, SWITCH_YZ = -35.4, (15.4, 14.4)                   # inner face of the switch panel; switch center
SWITCH_COVER = [(-5.6, 3.2), (-5.6, 34.8)]


def switch_cover():
    """Closes the switch end of the first controller box."""
    p = box(SWITCH_X - 3.0, -BW - 0.2, -BW, BY + BW, 0, 2.0)
    for x, y in SWITCH_COVER:
        p -= cyl(1.45, -1, 5, x, y)
    return p + box(SWITCH_X + 0.3, SWITCH_X + 2.3, 1, BY - 1, 1.99, 4.0)     # lip behind the panel


BOARD_X, BOARD_Y = (4.5, 57.0), 1.6


# ---------------------------------------------------------------- Raspberry Pi 4 on top of the controller box, in place of a lid
PI = NS({k: v["v"] for k, v in yaml.safe_load((ROOT / "config/pi.yaml").read_text())["board"].items()})
PI_AT, PI_UP, PI_T = (14.4, -34.0), 6.5, 1.4                               # lower left corner of the board; height of the posts; board thickness (assumed, not on the drawing)
PI_Z = BW + PI_UP + PI_T                                                   # top face of the board
PI_H = 27.4                                                                # rim; 1 above the USB sockets
PI_Y0, PI_Y1 = -36.6, 25.4                                                              # outer face of the wall on the power side
COVER = [(5.0, -30.0), (5.0, 8.0), (88.0, PI_Y0 - 4.0)]                   # M3 screws of the cover
PI_TIES = [(12.0, PI_Y0 - 4.2), (64.0, PI_Y0 - 4.2), (97.5, PI_Y0 - 4.2)]


def pi_box():
    """Tray for the Pi, same frame as the controller box. Its floor closes the box below with the same three screws. Open at both ends: microSD card at x = 0, USB and network at x = 102."""
    x0, x1, y1, w = -BW, BX + BW, PI_Y1, 2.0                                # the wall toward the stage stands back: a long carrier swings over the edge
    p = box(x0, x1, PI_Y0 - 8.4, BY + BW, 0, BW)
    p += box(x0 + 9, x1, PI_Y0, PI_Y0 + w, 0, PI_H) + box(x0 + 9, x1, y1 - w, y1, 0, PI_H)
    for i, (x, y) in enumerate(COVER):                                     # posts with a nut slot open to the side
        p += cyl(4.6, 0, PI_H, x, y) if i < 2 else box(x - 4.6, x + 4.6, y - 4.4, PI_Y0 + 0.1, 0, PI_H)
        p -= cyl(1.7, PI_H - 11, PI_H + 1, x, y)
        n = box(-2.8, 2.8, 0, 9, PI_H - 6.6, PI_H - 4.0) + Rot(0, 0, 30) * hexagon(5.6, PI_H - 6.6, PI_H - 4.0)
        p -= Pos(x, y, 0) * Rot(0, 0, 90 if i < 2 else 180) * n
    for hx, hy in PI.holes:
        p += cyl(3.0, BW - 0.1, BW + PI_UP, PI_AT[0] + hx, PI_AT[1] + hy)
        p -= cyl(1.05, 1.0, BW + PI_UP + 1, PI_AT[0] + hx, PI_AT[1] + hy)  # M2.5 screw cuts its thread
    for x, y in LID_HOLES:
        p -= cyl(1.7, -1, 5, x, y)
    p -= box(PI_AT[0] + 4, PI_AT[0] + 62, PI_Y0 - 1, PI_Y0 + w + 1, 7.0, PI_H + 1)              # power, HDMI, audio; open at the top, so the board drops in
    for i in range(7):                                                     # air
        p -= slot(2.4, 10, -1, 5, 24 + 9 * i, 17, "y") + slot(2.4, 10, -1, 5, 24 + 9 * i, -18, "y")
        p -= box(22 + 10 * i, 26 + 10 * i, y1 - w - 1, y1 + 1, 8.0, 18.0)
    for x, y in PI_TIES:
        p -= box(x - 3.5, x - 1.5, y - 1.5, y + 1.5, -1, 5) + box(x + 1.5, x + 3.5, y - 1.5, y + 1.5, -1, 5)
    return p


def pi_cover():
    """Lies on the rim. Three screws; the lip keeps it square."""
    x0, x1, y1 = -BW, BX + BW, PI_Y1
    p = box(x0, x1, PI_Y0, y1, 0, 2.0) + box(COVER[2][0] - 4.6, COVER[2][0] + 4.6, COVER[2][1] - 4.4, PI_Y0 + 0.1, 0, 2.0)
    for x, y in COVER:
        p -= cyl(1.7, -1, 5, x, y)
    for i in range(8):
        for y in (-22, -6, 10):
            p -= slot(2.4, 9, -1, 5, 20 + 9 * i, y, "y")
    return p
