"""Sample plate for the 10x, tilting module stand for the MP-E, and the sample carriers that slide in either one.
Every part is built in its print position (bed at z = 0)."""
from cad_common import MIN, NS, P, Cone, Pos, Rot, box, cyl, cylx, cyly, hexagon, math, prism, prism_x, prism_y, slot
from build123d import Sphere

ST, S, TR, LF = P.stage, P.stand, P.tray, P.leaf
RAIL_H, DISC_T = 7.0, 8.0
RAIL_R = 25.8
LEDGE_R, LEDGE_Z = 29.0, 2.5
PLATE_T, PLATE_R = 6.0, 37.0
GAP = 0.2                                                   # turntable to tilt plate
TOP = TR.under_board + DISC_T + GAP                         # tilt plate top, below the tilt axis
BALL_R = 20.0
DOG = [(32.0, 90.0), (32.0, 45.0)]                          # radius, angle from the +u axis of the tilt plate
SET_U, SET_Z = 10.2, 3.6                                    # set screw that locks a carrier


def rail_cut(z0, length, extra=0.0):
    """Space for a carrier: its dovetail section plus clearance. Along x."""
    c = TR.side_clear
    b, t, h = TR.half_bottom + c, TR.half_top + c, TR.taper_h
    pts = [(-b, z0 - extra), (b, z0 - extra), (b, z0 + 0.3), (t, z0 + h + 0.3), (t, z0 + 30), (-t, z0 + 30), (-t, z0 + h + 0.3), (-b, z0 + 0.3)]
    return prism_x(pts, -length / 2, length / 2)


NUT_Y = (18.6, 22.8)                                        # slot for the M3 lock nut (DIN 985, 4.0 high) that takes a carrier set screw; the screw pushes it outward


def lock_nut_cut(u, z, top):
    """Nut drops in from above, flats against the slot sides, solid plastic behind it on the outside. z = set screw height."""
    mid = sum(NUT_Y) / 2
    p = Pos(u, NUT_Y[0], z) * Rot(-90, 0, 0) * Rot(0, 0, 90) * hexagon(5.6, 0, NUT_Y[1] - NUT_Y[0])
    return p + box(u - 2.8, u + 2.8, *NUT_Y, z, top) + cyly(1.65, 14, mid, u, z) + cyly(1.7, mid, 40, u, z)


def lock_boss():
    """Turntable: block that carries the lock nut, 45 degree underside, stays above the rim clamps."""
    return box(SET_U - 5.0, SET_U + 5.0, 16.4, NUT_Y[1] + 2.9, DISC_T - 3.5, DISC_T + RAIL_H) & Pos(0, 0, DISC_T - 3.5) * Cone(RAIL_R, RAIL_R + 10.5, 10.5, align=MIN)


def sample_plate():
    """Local x = along the carrier. Four M4 screws into the stage top."""
    t, h, n = 5.0, ST.top_m4_pitch / 2, 46.0
    p = box(-n, n, -n, n, 0, t)
    p += box(-34, 34, -28, 28, t - 0.01, t + RAIL_H)
    p -= rail_cut(t, 200)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p -= cyl(2.25, -1, t + 1, sx * h, sy * h) + cyl(4.0, 3.5, t + 1, sx * h, sy * h)
    for u in (-SET_U, SET_U):
        p -= lock_nut_cut(u, t + SET_Z, t + RAIL_H + 1)
    p -= box(-12, 12, -12, 12, -1, t + 1)
    return p


def stand_base():
    """Local origin under the tilt axis, x = toward the end that goes down, y = tilt axis direction, z = 0 on the stage top.
    Slots over the stage's corner M4 holes let the whole stand move +/-slot_y to meet the real lens axis."""
    H, bt, h = S.axis_h, S.base_t, ST.top_m4_pitch / 2
    xs = (-h - S.offset_y, h - S.offset_y)                  # stage holes seen from the tilt axis
    e = S.slot_y + 4.0 + 2.2
    x0, x1 = xs[0] - e, xs[1] + e
    p = box(x0, x1, -46, 46, 0, bt)
    pins = [(r * math.sin(math.radians(a)), H - r * math.cos(math.radians(a))) for r, a in
            [(S.slot_r, S.bolt_angles[0]), (S.slot_r, S.bolt_angles[1]), (S.pin_r, S.pin_angle)]]
    y0 = S.rocker_t / 2 + S.side_gap
    y1 = y0 + S.cheek_t
    body = hull([(x, z, 6.2) for x, z in pins] + [(-40, bt - 0.5, 0.3), (6, bt - 0.5, 0.3)])
    for s in (-1, 1):
        a, b = sorted((s * y0, s * y1))
        p += prism_y(body, a, b)
        for x in (-32, -17, -2):                            # ribs on the outside, up to just below the front lock screw
            p += prism_x([(s * (y1 - 0.1), bt - 0.1), (s * (y1 + 9), bt - 0.1), (s * (y1 - 0.1), bt + 27)], x - 1.5, x + 1.5)
    for x, z in pins[:2]:
        p -= cyly(2.2, -30, 30, x, z)
        p -= Pos(x, -y1 - 0.01, z) * Rot(-90, 0, 0) * hexagon(7.1, 0, 3.4)
    p -= cyly(2.05, -30, 30, *pins[2])                      # 4 mm dowel
    for x in xs:
        for y in (-h, h):
            p -= slot(4.5, 2 * S.slot_y, -1, bt + 1, x, y, "x") + slot(8.0, 2 * S.slot_y, 3.5, bt + 1, x, y, "x")
    for sy in (-1, 1):                                      # windows, 4.7 clear of the screw slots at both ends
        p -= box(xs[0] + e + 2.5, xs[1] - e - 2.5, *sorted((sy * 25.5, sy * 33.5)), -1, bt + 1)
    p -= box(x0 + 6, -44, -20, 20, -1, bt + 1) + box(11, x1 + 1, -20, 20, -1, bt + 1)
    p -= prism([(x1 - 9.1, -19.9), (x1 + 1, -30), (x1 + 1, -19.9)], -1, bt + 1) + prism([(x1 - 9.1, 19.9), (x1 + 1, 19.9), (x1 + 1, 30)], -1, bt + 1)  # room for the low end
    return p


def hull(circles, n=24):
    """Convex outline around circles (x, y, r)."""
    from scipy.spatial import ConvexHull
    q = [(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n)) for x, y, r in circles for i in range(n)]
    return [q[i] for i in ConvexHull(q).vertices]


def rocker():
    """Tilt plate with its arc-slotted web, printed upside down: z = depth below the plate top. x = toward the end that goes down, y mirrored."""
    k = S.rocker_t / 2
    D0 = TOP                                                # tilt axis is this far below the bed (z = -TOP)
    p = cyl(PLATE_R, 0, PLATE_T)
    xe = 41.5                                               # web ends here; 45 deg shoulders print without support
    d = math.asin(xe / S.rocker_r)
    arc = [(S.rocker_r * math.sin(-d + 2 * d * i / 60), S.rocker_r * math.cos(-d + 2 * d * i / 60) - D0) for i in range(61)]
    web = prism_y([(-PLATE_R + 0.5, 0.5), (-xe, 5.5), *arc, (xe, 5.5), (PLATE_R - 0.5, 0.5)], -k, k)
    p += web
    a0, a1 = S.bolt_angles[0], S.bolt_angles[1] + S.tilts[-1]
    ang = [math.radians(a0 + (a1 - a0) * i / 40) for i in range(41)]
    w = 2.2
    ro = [((S.slot_r + w) * math.sin(a), (S.slot_r + w) * math.cos(a) - D0) for a in ang]
    ri = [((S.slot_r - w) * math.sin(a), (S.slot_r - w) * math.cos(a) - D0) for a in ang]
    p -= prism_y(ro + ri[::-1], -k - 1, k + 1)
    for a in (ang[0], ang[-1]):
        p -= cyly(w, -k - 1, k + 1, S.slot_r * math.sin(a), S.slot_r * math.cos(a) - D0)
    for t in S.tilts:
        a = math.radians(S.pin_angle + t)
        p -= cyly(2.05, -k - 1, k + 1, S.pin_r * math.sin(a), S.pin_r * math.cos(a) - D0)
    p -= cyl(2.65, -1, 22.8)                                # M5 pivot screw, nyloc nut slid in from the side
    p -= box(-4.1, 4.1, -k - 1, k + 1, NUT5[0], NUT5[1])
    p -= cyl(2.15, -1, 9.8, BALL_R, 0)                      # detent ball and spring
    for r, a in DOG:
        x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
        p -= cyl(1.7, -1, PLATE_T + 1, x, -y) + hexagon(5.6, PLATE_T - 3.0, PLATE_T + 1, x, -y)
    return p


NUT5 = (11.8, 17.0)


def turntable():
    """Local x = along the carrier. Turns on an M5 screw, eight ball notches below, rails for the carriers on top."""
    p = cyl(LEDGE_R, 0, LEDGE_Z) + cyl(RAIL_R, 0, DISC_T)
    rails = cyl(RAIL_R, DISC_T - 0.01, DISC_T + RAIL_H) & box(-17, 17, -30, 30, 0, 40)
    p += rails
    p += lock_boss()
    p -= rail_cut(DISC_T, 80)
    p -= cyl(2.6, -1, DISC_T + 1)
    p -= Pos(0, 0, DISC_T - 3.0) * Cone(2.6, 5.7, 3.1, align=MIN)
    for i in range(8):
        a = math.radians(45 * i)
        p -= Pos(BALL_R * math.cos(a), BALL_R * math.sin(a), -1.35) * Sphere(2.15)
    p -= lock_nut_cut(SET_U, DISC_T + SET_Z, DISC_T + RAIL_H + 1)
    for i in range(24):                                     # finger grips on the rim
        a = math.radians(15 * i + 7.5)
        p -= cyl(1.0, -1, LEDGE_Z + 1, (LEDGE_R + 0.5) * math.cos(a), (LEDGE_R + 0.5) * math.sin(a))
    return p


def dog():
    """Small step clamp that holds the turntable rim. Top face on the bed; local x = toward the turntable center, screw at 0."""
    p = box(-4.5, 5.6, -5, 5, 0, 2.0)
    p += box(-4.5, 2.6, -5, 5, 1.99, 2.0 + LEDGE_Z + GAP - 0.1)
    p -= cyl(1.7, -1, 9)
    return p


def carrier(kind):
    """Tray for an opened module. Local x = distance from the module's hard stop toward its front, minus the tray middle; y across; z = 0 underside."""
    q = P[kind]
    s0, s1 = CARRIER[kind]
    mid = CAR_MID[kind]
    X = lambda s: s - mid  # noqa: E731
    zb = TR.under_board - q.board_top                       # module bottom
    zr = zb - q.step - 0.8                                  # relief under the enlarged front
    hb, ht, th = TR.half_bottom, TR.half_top, TR.taper_h
    hw = q.width / 2
    p = prism_x([(-hb, 0), (hb, 0), (ht, th), (-ht, th)], X(s0), X(s1))
    p += box(X(s0), X(q.body_l - 0.5), -ht, ht, th - 0.01, zb)   # floor ends before the step, which rests against it
    if zr > th:
        p += box(X(s0), X(s1), -ht, ht, th - 0.01, zr)
    p -= box(X(s0) - 1, X(0), -hw - 0.5, hw + 0.5, zb - 0.6, zb + 9)    # clear below the rear lip and the card edge
    top = zb + q.board_top - 0.4                            # side walls end below the board top
    a, b = q.pads
    p += box(X(a), X(b), hw + 0.05, ht, zb - 0.01, top)     # fixed side
    p += box(X(a), X(a + LF.l + 6), -ht, -hw - 0.3, zb - 0.01, top)     # sprung side: backstop, then the leaf is cut free
    xl0, xl1 = X(a + 2), X(a + 2 + LF.l)
    yi = -hw - 0.35                                         # inner face of the leaf
    p -= box(xl0, xl1 + 1.0, yi, yi + 1.4, -1, top + 1)     # gap on the module side, through the floor
    p -= box(xl0, xl1 + 1.0, yi - LF.t - 1.0, yi - LF.t, -1, top + 1)
    p -= box(xl1, xl1 + 1.0, yi - LF.t - 1.0, yi + 1.4, -1, top + 1)
    p += prism([(xl1 - 5, yi - 0.01), (xl1 - 3.2, yi + 0.35 + LF.preload), (xl1 - 1.8, yi + 0.35 + LF.preload), (xl1, yi - 0.01)], zb + 0.4, top)
    for s in (-1, 1):                                       # hard stop posts beside the rear lip, below the board
        y0, y1 = sorted((s * (q.lip_w / 2 + 0.25), s * (hw + 0.6)))
        p += box(X(-2.6), X(0), y0, y1, zb - 0.7, zb + q.board_top - 1.0 - 0.35)
        p += box(X(-2.6), X(0), 0, s * (q.lip_w / 2 + 0.5), zb + q.lip_t + 0.25, zb + q.lip_t + (1.05 if kind == "qsfp" else 1.25)) if s > 0 else \
            box(X(-2.6), X(0), s * (q.lip_w / 2 + 0.5), 0, zb + q.lip_t + 0.25, zb + q.lip_t + (1.05 if kind == "qsfp" else 1.25))  # bridge over the lip, holds the rear down
    r0, r1 = FS[f"{kind}_range"]                            # slots for the front stop, nuts held from below
    fz = max(zr, th)
    for y in (-FS.screw_y, FS.screw_y):
        c = X((r0 + r1) / 2 + FS.screw_x)
        p -= slot(2.4, r1 - r0, -1, fz + 1, c, y, "x") + box(c - (r1 - r0) / 2 - 2.3, c + (r1 - r0) / 2 + 2.3, y - 2.05, y + 2.05, -1, nut_deep(fz))
    for x in (X(s0) + 5, X(r0) - 8):                        # see-through marks for the middle of the board
        p -= cyl(0.75, -1, 20, x, 0)
    return p


CARRIER = NS(qsfp=(-5.0, 77.6), osfp=(-5.0, 104.6))
CAR_MID = NS(qsfp=35.0, osfp=46.0)                          # distance from the hard stop that sits on the turn axis at slide 0
FS = P.front_stop
STOP_SEAT = 2.1


def nut_deep(fz):
    """Depth of the nut slot under the front stop: M2 x 6 on the thick floor, M2 x 5 on the thin one."""
    return fz + STOP_SEAT - (4.3 if fz > 4 else 3.6)


def front_stop():
    """Adjustable stop against the lowest 2 mm of the module's front face. Local x = 0 at the contact face; the middle is cut low for fibers and pull tab."""
    p = box(0, FS.len, -15.5, 15.5, 0, 3.3) - box(-1, FS.len + 1, -5, 5, 1.2, 9)
    for y in (-FS.screw_y, FS.screw_y):
        p -= cyl(1.2, -1, 9, FS.screw_x, y) + cyl(2.1, STOP_SEAT, 9, FS.screw_x, y)
    return p



BT = 5.0          # floor of the board carrier
BX0, BX1, JX = -45.5, 45.5, 17.5   # carrier ends; jaws sit off the middle, the rear stop needs the room
REAR = (-24.0, -56.0)               # rear end of the board from the jaw middle: boards 46 to 78 long
JAW_L = 44.0


FIX_Y, JAW_D = 14.5, 7.5   # fixed board edge; depth of the sliding jaw


def carrier_board():
    """Carrier for a bare board 16 to 23 wide: one fixed jaw, one sliding jaw. The board sits off the middle by 3 to 6.5."""
    hb, ht, th = TR.half_bottom, TR.half_top, TR.taper_h
    p = prism_x([(-hb, 0), (hb, 0), (ht, th), (-ht, th)], BX0 - JX, BX1 - JX)
    p += box(BX0 - JX, BX1 - JX, -ht, ht, th - 0.01, BT)
    z, l2 = TR.under_board, JAW_L / 2
    p += box(-l2, l2, FIX_Y - 0.5, ht, BT - 0.01, z - 1.05)               # ledge under the board edge
    p += prism_x([(FIX_Y + 0.27, BT - 0.01), (ht, BT - 0.01), (ht, z + 0.6), (FIX_Y - 0.16, z + 0.6), (FIX_Y + 0.27, z - 1.0)], -l2, l2)  # leans over the edge, holds the board down
    p += box(l2 - 0.01, l2 + 3, FIX_Y - 2, ht, BT - 0.01, z - 0.1)        # end stop at the board's front corner
    for x in (-14, 14):
        p -= slot(3.4, 7.0, -1, BT + 1, x, -8.75, "y") + slot(5.7, 7.0, -1, 2.7, x, -8.75, "y")
    p -= box(-l2 + 3, l2 - 3, 2, 11, 2.0, BT + 1)                         # room for parts under the board
    m, n = sum(REAR) / 2 - 3.2, REAR[0] - REAR[1]
    for y in STOP_Y:                                                      # rear stop slots, nuts held from below
        p -= slot(2.4, n, -1, BT + 1, m, y, "x") + box(m - n / 2 - 2.3, m + n / 2 + 2.3, y - 2.05, y + 2.05, -1, 2.7)
    return Pos(JX, 0, 0) * p


STOP_Y = (-5.0, 11.5)


def board_stop():
    """Adjustable rear stop of the bare board carrier. Local x = 0 at the contact face, body toward -x; touches only the end face near both corners."""
    p = box(-6.4, 0, -8.5, 15.5, 0, TR.under_board - BT - 0.1) - box(-9, 1, -1.5, 8.5, 2.0, 9)
    for y in STOP_Y:
        p -= cyl(1.2, -1, 9, -3.2, y) + cyl(2.1, 2.0, 9, -3.2, y)
    return p


def jaw_board():
    """Sliding jaw. Local: x along, y = 0 at the board edge, body toward -y, z = 0 on the carrier floor."""
    z, l2 = TR.under_board - BT, JAW_L / 2
    p = prism_x([(-JAW_D, 0), (-0.27, 0), (-0.27, z - 1.0), (0.16, z + 0.6), (-1.4, z + 0.6), (-1.4, z - 0.1), (-JAW_D, z - 0.1)], -l2, l2) + box(-l2, l2, -1, 0.5, 0, z - 1.05)
    p += box(l2 - 0.01, l2 + 3, -JAW_D, 2.0, 0, z - 0.1)
    for x in (-14, 14):
        p -= cyl(1.7, -1, 9, x, -JAW_D / 2) + cyl(2.9, 1.5, 9, x, -JAW_D / 2)
    return p


def carrier_chip():
    """Flat carrier for a bare chip; the pocket takes a 25 mm square of gel film."""
    hb, ht, th = TR.half_bottom, TR.half_top, TR.taper_h
    p = prism_x([(-hb, 0), (hb, 0), (ht, th), (-ht, th)], -30, 30)
    p += box(-30, 30, -ht, ht, th - 0.01, 9.4)
    p -= box(-12.7, 12.7, -12.7, 12.7, 8.8, 12)
    p -= box(-16, 16, -3, 3, 8.8, 12) + box(-3, 3, -17, 17, 8.8, 12)          # finger and tweezer cuts
    return p
