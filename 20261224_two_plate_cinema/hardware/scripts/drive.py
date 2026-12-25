"""Parametric lift, turn and drop drive for the three-plate glass clock. Units mm, beam along z, z = 0 is the relief of the fixed plate.

parts(state) returns every part, already placed, for a given cam angle and hour and minute position. Nothing here has been built.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import acos, asin, cos, degrees, pi, radians, sin, sqrt, tan

from build123d import (
    Align, Axis, Box, Circle, Compound, Cone, Cylinder, Face, Helix, Plane, Polyline, Pos, Rot, Shell, Solid,
    Sphere, Triangle, Vector, Wire, extrude, make_face, sweep,
)

# optics
GAP, PLATE_T = 0.05, 0.5
R_FIXED, R_HOUR, R_MINUTE = 5.0, 8.0, 5.0
# couplings
BALL_D, R_BALL, GROOVE_DEPTH = 1.0, 12.0, 0.45
N_HOUR, N_MINUTE = 12, 60
BALL_ABOVE_GROOVE_APEX = BALL_D / 2 * sqrt(2)
RING_TO_CELL = 0.357          # groove ring top to cell underside when seated
# gears
MODULE, N_RING, N_PINION, N_CAM = 0.3, 132, 22, 198
A_RING = MODULE * (N_RING + N_PINION) / 2 + 0.02
A_CAM = MODULE * (N_CAM - N_PINION) / 2 - 0.02
BACKLASH = 0.05
# lifting
MAGNET_D = 2.0
R_KEY = 14.9                  # drive pins and lift screws
FREE = 0.15                   # carrier to cell clearance when seated
H_UP, M_UP, M_UP2 = 0.55, 0.55, 0.85   # elevator travel
R_HPIN, R_MPIN, TIP = 32.0, 35.0, 1.5
Z_CAM = -15.2
# angles of fixed features
A_HMOTOR, A_MMOTOR, A_LMOTOR = 30, 0, 180
HPIN, MPIN, POST, LEG = (0, 120, 240), (60, 180, 300), (30, 150, 270), (90, 210, 330)
KEYS = (30, 150, 270)
BALLS, MAGNETS = (0, 120, 240), (60, 180, 300)
BOT = (Align.CENTER, Align.CENTER, Align.MIN)


@dataclass
class Part:
    name: str
    group: str
    material: str
    shape: object


def cyl(r, z0, z1):
    return Pos(0, 0, z0) * Cylinder(r, z1 - z0, align=BOT)


def tube(ri, ro, z0, z1):
    return cyl(ro, z0, z1) - cyl(ri, z0 - 1, z1 + 1)


def at(r, a, shape):
    return Rot(0, 0, a) * Pos(r, 0, 0) * shape


def cut(body, tools):
    for t in tools:
        body = body - t
    return body


def hexagon(af, z0, z1):
    r = af / sqrt(3)
    return Pos(0, 0, z0) * extrude(poly([(r * cos(radians(60 * i)), r * sin(radians(60 * i))) for i in range(6)]), z1 - z0)


def join(body, tools):
    for t in tools:
        body = body + t
    return body


def cone(r0, r1, z0, z1):
    return Pos(0, 0, z0) * Cone(r0, r1, z1 - z0, align=BOT)


# ---------------------------------------------------------------- gears
def gear_points(n, m, add, ded, backlash):  # fewer flank points on large gears, chord error about 2 um
    """Involute teeth, 20 degree pressure angle, tooth 0 centred on +x. backlash thins (positive) or widens (negative) the tooth."""
    rp, al = m * n / 2, radians(20)
    rb, ra, rf = rp * cos(al), rp + add, rp - ded
    inv = lambda x: tan(x) - x
    half = pi / (2 * n) - backlash / (2 * rp) + inv(al)
    pts = []
    r0 = max(rb, rf)
    k = 4 if n < 60 else 2
    rs = [r0 + (ra - r0) * i / k for i in range(k + 1)]
    for k in range(n):
        c = 2 * pi * k / n
        flank = [(r, half - inv(acos(min(1, rb / r)))) for r in rs]
        side = ([(rf, flank[0][1])] if rf < r0 - 1e-6 else []) + flank
        for r, a in side:
            pts.append((r * cos(c - a), r * sin(c - a)))
        for r, a in reversed(side):
            pts.append((r * cos(c + a), r * sin(c + a)))
    return pts


def poly(pts):
    return make_face(Polyline(*pts, close=True))


def external_gear(n, z0, z1, phase=0.0):
    f = poly(gear_points(n, MODULE, MODULE, 1.25 * MODULE, BACKLASH / 2))
    return Rot(0, 0, phase) * Pos(0, 0, z0) * extrude(f, z1 - z0)


# ---------------------------------------------------------------- cam
def smooth(x):
    x = min(1.0, max(0.0, x))
    return x - sin(2 * pi * x) / (2 * pi)


def cam_height(track, a):
    """Cam rise at angle a in degrees, three equal lobes. Rest 0, minute lifted 40, both lifted 80."""
    a = (a + 5) % 120 - 5
    if track == "minute":
        if a <= 90:
            return M_UP * smooth((a - 5) / 30) + (M_UP2 - M_UP) * smooth((a - 45) / 30)
        return M_UP2 * (1 - smooth((a - 90) / 25))
    if a <= 90:
        return H_UP * smooth((a - 45) / 30)
    return H_UP * (1 - smooth((a - 90) / 25))


def pin_height(track, a):
    """Follower height: the round tip rides on the cam surface."""
    r = R_MPIN if track == "minute" else R_HPIN
    best = 0.0
    for i in range(-60, 61):
        d = i * 0.02
        s = radians(d) * r
        if abs(s) < TIP:
            best = max(best, cam_height(track, a + d) + sqrt(TIP**2 - s * s) - TIP)
    return best


def cam_track(track, r0, r1, zb, step=2.5):
    n = round(360 / step)
    ang = [i * step for i in range(n)]
    top = [Z_CAM + cam_height(track, a) for a in ang]
    p = lambda r, i, z: Vector(r * cos(radians(ang[i % n])), r * sin(radians(ang[i % n])), z)
    faces = []
    tri = lambda *v: faces.append(Face(Wire.make_polygon(list(v), close=True)))
    for i in range(n):
        j = (i + 1) % n
        a, b, c, d = p(r0, i, top[i]), p(r1, i, top[i]), p(r1, j, top[j]), p(r0, j, top[j])
        tri(a, b, c)
        tri(a, c, d)
        e, f, g, h = p(r0, i, zb), p(r1, i, zb), p(r1, j, zb), p(r0, j, zb)
        tri(e, h, g, f)
        tri(b, f, g, c)
        tri(a, d, h, e)
    return Solid(Shell(faces))


# ---------------------------------------------------------------- hardware
def cap_screw(d, length, head_d, head_h, hex_d):
    """Socket head cap screw, head bottom at z = 0, shank towards +z, head towards -z."""
    s = cyl(d / 2, 0, length) + cyl(head_d / 2, -head_h, 0)
    hexa = extrude(poly([(hex_d / sqrt(3) * cos(radians(60 * i)), hex_d / sqrt(3) * sin(radians(60 * i))) for i in range(6)]), head_h / 2)
    return s - Pos(0, 0, -head_h) * hexa


def flat_screw(d, length, head_d, hex_d):
    """Countersunk screw, flush face at z = 0, shank towards +z."""
    k = (head_d - d) / 2
    s = cyl(d / 2, 0, length) + cone(head_d / 2, d / 2, 0, k)
    hexa = extrude(poly([(hex_d / sqrt(3) * cos(radians(60 * i)), hex_d / sqrt(3) * sin(radians(60 * i))) for i in range(6)]), k * 0.7)
    return s - hexa


def flat_hole(d, head_d, z0, z1):
    k = (head_d - (d - 0.2)) / 2
    return cyl(d / 2, z0, z1) + cone(head_d / 2 + 0.05, (d - 0.2) / 2 + 0.05, 0, k)


def spring(z0, z1, dm=4.0, wire=0.35, turns=5):
    h = z1 - z0 - wire
    path = Helix(h / turns, h, dm / 2)
    s = sweep(Plane(path @ 0, z_dir=path % 0) * Circle(wire / 2, ), path=path)
    return Pos(0, 0, z0 + wire / 2) * s


def bearing_6706(z0):
    """30 x 37 x 4 mm, dimensions from the maker's sheet; races and ball count are representative."""
    rm, rb = 16.75, 0.95
    zc = z0 + 2
    groove = Pos(0, 0, zc) * Rot(0, 0, 0) * torus(rm, rb + 0.02)
    inner = tube(15.0, 16.2, z0, z0 + 4) - groove
    outer = tube(17.3, 18.5, z0, z0 + 4) - groove
    balls = [Pos(rm * cos(2 * pi * i / 24), rm * sin(2 * pi * i / 24), zc) * Sphere(rb) for i in range(24)]
    return inner, outer, balls


def torus(r, rr):
    from build123d import Torus
    return Torus(r, rr)


# ---------------------------------------------------------------- parts at rest, before motion
@lru_cache(maxsize=1)
def rest():
    p = {}
    zu, zt = GAP, GAP + PLATE_T                       # hour plate relief and back
    mu, mt = zt + GAP, zt + GAP + PLATE_T             # minute plate relief and back
    # glass
    p["Fixed plate"] = ("fixed", "fused silica", cyl(R_FIXED, -PLATE_T, 0))
    p["Hour plate"] = ("hour cell", "fused silica", cyl(R_HOUR, zu, zt))
    p["Minute plate"] = ("minute cell", "fused silica", cyl(R_MINUTE, mu, mt))
    # hub
    hub = tube(2.8, 5.0, -9, -0.5) + tube(2.8, 10, -9, -6)
    p["Fixed plate hub"] = ("fixed", "titanium", cut(hub, [at(7.5, a, cyl(1.0, -10, -5)) for a in LEG]))
    # groove rings
    def groove_ring(n, z0, top, screws, depth):
        g = tube(10.8, 13.2, z0, top)
        v = extrude(poly([(0, -GROOVE_DEPTH), (GROOVE_DEPTH + 0.2, 0.2), (-GROOVE_DEPTH - 0.2, 0.2)]), 4)
        tools = [Rot(0, 0, 360 / n * i) * Pos(10, 0, top) * Rot(0, 0, 90) * Rot(90, 0, 0) * v for i in range(n)]
        g = cut(g, tools)
        return cut(g, [at(R_BALL, a, cyl(0.8, z0 - 1, z0 + depth)) for a in screws])
    hr_top = zt - RING_TO_CELL
    p["Hour groove ring"] = ("fixed", "440C steel", groove_ring(N_HOUR, -9, hr_top, (15, 135, 255), 4))
    m_top, m_floor = 7.2, 5.2
    p["Minute groove ring"] = ("fixed", "440C steel", groove_ring(N_MINUTE, m_floor, m_top, (33, 153, 273), 1.35))
    # cells
    def cell(ri, under, snout=None):
        c = tube(ri, 16.4, under, under + 1.5)
        if snout is not None:
            c = c + tube(ri, 5.0, snout, under + 0.5)
        tools = [at(R_BALL, a, cyl(BALL_D / 2, under - 1, under + 0.4)) for a in BALLS]
        tools += [at(R_BALL, a, cyl(MAGNET_D / 2, under - 1, under + 1.0)) for a in MAGNETS]
        tools += [at(R_KEY, a, cyl(1.0, under - 1, under + 3)) for a in KEYS]
        return cut(c, tools)
    p["Hour cell"] = ("hour cell", "titanium", cell(5.8, zt))
    mu_cell = m_top + RING_TO_CELL
    p["Minute cell"] = ("minute cell", "titanium", cell(3.2, mu_cell, snout=mt))
    for g, u in (("Hour", zt), ("Minute", mu_cell)):
        zb = u - RING_TO_CELL - GROOVE_DEPTH + BALL_ABOVE_GROOVE_APEX
        for i, a in enumerate(BALLS):
            p[f"{g} seat ball {i + 1}"] = (f"{g.lower()} cell", "silicon nitride", at(R_BALL, a, Pos(0, 0, zb) * Sphere(BALL_D / 2)))
        for i, a in enumerate(MAGNETS):
            p[f"{g} magnet {i + 1}"] = (f"{g.lower()} cell", "NdFeB magnet", at(R_BALL, a, cyl(MAGNET_D / 2, u, u + 1.0)))
    # hour carrier: gear, sleeve below
    top = zt - FREE
    hc = external_gear(N_RING, -2.0, top) - cyl(13.6, -3, 3)
    hc = hc + tube(13.6, 15.0, -7.4, -1.9)
    p["Hour carrier"] = ("hour carrier", "brass", cut(hc, [at(R_KEY, a, cyl(0.75, top - 1.6, 3)) for a in KEYS]))
    for i, a in enumerate(KEYS):
        p[f"Hour drive pin {i + 1}"] = ("hour carrier", "steel", at(R_KEY, a, cyl(0.75, top - 1.6, 1.9)))
    p["Hour carrier nut"] = ("hour carrier", "steel", tube(15.0, 16.5, -7.2, -6.0))
    bi, bo, bb = bearing_6706(-6.0)
    p["Hour bearing inner"] = ("hour carrier", "bearing steel", bi)
    p["Hour bearing outer"] = ("hour elevator", "bearing steel", bo)
    p["Hour bearing balls"] = ("hour elevator", "bearing steel", Compound(children=bb))
    # hour elevator
    def lugs(r, angles, z0, z1):
        return [Rot(0, 0, a) * (Pos((r + 19.5) / 2, 0, z0) * Box(r - 19.5, 7, z1 - z0, align=BOT) + Pos(r, 0, 0) * cyl(3.5, z0, z1)) for a in angles]
    he = join(cyl(21, -7, -3), lugs(R_HPIN, HPIN, -7, -4.5)) - cyl(17.6, -8, 0) - cyl(18.5, -6, 0)
    p["Hour elevator"] = ("hour elevator", "aluminium", cut(he, [at(R_HPIN, a, cyl(1.5, -8, 0)) for a in HPIN] + [at(A_RING, A_HMOTOR, cyl(3.9, -8, 0))]))
    # minute carrier
    cb = mu_cell + 1.5 + 0.3
    g1 = cb + 2.4
    bz = g1 + 1.3
    mc = external_gear(N_RING, cb, g1) - cyl(13.6, cb - 1, cb + 5)
    mc = mc + tube(13.6, 16.0, g1 - 0.1, bz) + tube(13.6, 15.0, bz - 0.1, bz + 5.2)
    p["Minute carrier"] = ("minute carrier", "brass", cut(mc, [at(R_KEY, a, cyl(0.6, cb - 1, cb + 2.2)) for a in KEYS]))
    for i, a in enumerate(KEYS):
        h = mu_cell - FREE
        s = cyl(1.4, h - 1.0, h) + cyl(0.75, h, cb) + cyl(0.6, cb, cb + 2.0) - Pos(0, 0, h - 1.0) * Box(3, 0.3, 0.8)
        p[f"Minute lift screw {i + 1}"] = ("minute carrier", "steel", at(R_KEY, a, s))
    p["Minute carrier nut"] = ("minute carrier", "steel", tube(15.0, 16.5, bz + 4, bz + 5))
    bi, bo, bb = bearing_6706(bz)
    p["Minute bearing inner"] = ("minute carrier", "bearing steel", bi)
    p["Minute bearing outer"] = ("minute elevator", "bearing steel", bo)
    p["Minute bearing balls"] = ("minute elevator", "bearing steel", Compound(children=bb))
    ez = bz - 1.0
    me = join(cyl(21, ez, bz + 3.4), lugs(R_MPIN, MPIN, ez, ez + 2.5)) - cyl(17.6, ez - 1, bz + 9) - cyl(18.5, bz, bz + 9)
    p["Minute elevator"] = ("minute elevator", "aluminium", cut(me, [at(R_MPIN, a, cyl(1.5, ez - 1, ez + 9)) for a in MPIN] + [at(A_RING, A_MMOTOR, cyl(3.9, ez - 1, ez + 9))]))
    # lift pins with round tips
    for g, r, angles, z1 in (("Hour", R_HPIN, HPIN, -3.5), ("Minute", R_MPIN, MPIN, ez + 3.5)):
        for i, a in enumerate(angles):
            s = cyl(TIP, Z_CAM + TIP, z1) + Pos(0, 0, Z_CAM + TIP) * Sphere(TIP)
            p[f"{g} lift pin {i + 1}"] = (f"{g.lower()} elevator", "hardened steel", at(r, a, s))
    # base
    b = cyl(43, -14, -9) - cyl(2.8, -15, -8)
    t = [at(7.5, a, cyl(1.3, -15, -8) + cyl(2.3, -15, -11.5)) for a in LEG]
    t += [at(R_BALL, a, cyl(0.9, -15, -8) + cyl(1.65, -15, -11.5)) for a in (15, 135, 255)]
    t += [at(R_HPIN, a, cyl(2.5, -15, -8)) for a in HPIN] + [at(R_MPIN, a, cyl(2.5, -15, -8)) for a in MPIN]
    t += [at(37.5, a, cyl(1.7, -15, -8) + cyl(3.0, -15, -10.9)) for a in POST]
    t += [at(40.5, a, cyl(1.5, -15, -9.8)) for a in LEG]
    t += [at(A_RING, A_HMOTOR, cyl(2.75, -12, -8) + cyl(5.2, -15, -11)), at(A_CAM, A_LMOTOR, cyl(2.0, -15, -12.9))]
    p["Base plate"] = ("frame", "aluminium", cut(b, t))
    for i, a in enumerate(HPIN):
        p[f"Hour guide bush {i + 1}"] = ("frame", "bronze", at(R_HPIN, a, tube(1.5, 2.5, -14, -9)))
    for i, a in enumerate(MPIN):
        p[f"Minute guide bush {i + 1}"] = ("frame", "bronze", at(R_MPIN, a, tube(1.5, 2.5, -14, -9)))
    for i, a in enumerate(LEG):
        p[f"Hub screw {i + 1}"] = ("frame", "steel", at(7.5, a, Pos(0, 0, -11.5) * cap_screw(2, 5, 3.8, 2, 1.5)))
    for i, a in enumerate((15, 135, 255)):
        p[f"Hour ring screw {i + 1}"] = ("frame", "steel", at(R_BALL, a, Pos(0, 0, -11.5) * cap_screw(1.6, 6, 3.0, 1.6, 1.5)))
    # posts
    for i, a in enumerate(POST):
        lo = hexagon(7, -9, 3.2) - cyl(1.5, -10, -2) - cyl(1.5, -3.5, 4)
        p[f"Lower post {i + 1}"] = ("frame", "steel", at(37.5, a, lo))
        p[f"Post screw {i + 1}"] = ("frame", "steel", at(37.5, a, Pos(0, 0, -10.9) * cap_screw(3, 8, 5.5, 3, 2.5)))
        up = hexagon(7, 6.2, 19.5) + cyl(1.5, -2.5, 6.2) - cyl(1.5, 13, 20)
        p[f"Upper post {i + 1}"] = ("frame", "steel", at(37.5, a, up))
    # bridge
    br = cyl(43, 3.2, 6.2) - cyl(6.5, 0, 9) - cyl(13.25, m_floor, 9)
    t = [at(R_BALL, a, Pos(0, 0, 3.2) * flat_hole(1.8, 3.0, -1, 4)) for a in (33, 153, 273)]
    t += [at(37.5, a, cyl(1.7, 0, 9)) for a in POST] + [at(R_MPIN, a, cyl(1.9, 0, 9)) for a in MPIN]
    t += [at(R_HPIN, a, cyl(2.7, 0, 4.2)) for a in HPIN]
    p["Bridge plate"] = ("frame", "aluminium", cut(br, t))
    for i, a in enumerate((33, 153, 273)):
        p[f"Minute ring screw {i + 1}"] = ("frame", "steel", at(R_BALL, a, Pos(0, 0, 3.2) * flat_screw(1.6, 3.2, 3.0, 0.9)))
    # lid
    ld = cyl(44.6, 19.5, 22.5) - cyl(5.0, 19, 23) - cyl(6.35, 20.5, 23)
    t = [at(A_RING, A_MMOTOR, cyl(2.75, 19, 22) + cyl(5.2, 21.5, 23))]
    t += [at(R_MPIN, a, cyl(2.7, 19, 20.5)) for a in MPIN]
    t += [at(37.5, a, Pos(0, 0, 22.5) * Rot(180, 0, 0) * flat_hole(3.2, 6.0, -1, 4)) for a in POST]
    p["Lid"] = ("frame", "aluminium", cut(ld, t))
    for i, a in enumerate(POST):
        p[f"Lid screw {i + 1}"] = ("frame", "steel", at(37.5, a, Pos(0, 0, 22.5) * Rot(180, 0, 0) * flat_screw(3, 8, 6.0, 2.0)))
    p["Exit window"] = ("frame", "window glass", cyl(6.35, 20.5, 22.5))
    p["Dust cover"] = ("cover", "acrylic", tube(43.1, 44.6, -14, 19.5))
    # lower housing, cam
    hs = tube(37.2, 44.6, -19, -14)
    p["Cam housing"] = ("frame", "aluminium", cut(hs, [at(40.5, a, cyl(1.7, -20, -13)) for a in LEG]))
    bp = cyl(44.6, -22, -19) - cyl(3.0, -23, -18) - cyl(6.35, -23, -20) - tube(32.3, 36.4, -19.5, -18)
    mh = [Rot(0, 0, 45 + 90 * k) * Pos(5, 0, 0) for k in range(4)]
    t = [at(40.5, a, cyl(1.7, -23, -18)) for a in LEG] + [at(A_RING, A_HMOTOR, cyl(5.3, -23, -18))]
    t += [at(A_CAM, A_LMOTOR, cyl(3.0, -23, -20.8) + cyl(1.6, -23, -18))]
    t += [at(A_CAM, A_LMOTOR, h * (cyl(0.9, -23, -18) + cyl(1.6, -20.6, -18))) for h in mh]
    p["Bottom plate"] = ("frame", "aluminium", cut(bp, t))
    p["Entry window"] = ("frame", "window glass", cyl(6.35, -22, -20))
    for i, a in enumerate(LEG):
        leg = hexagon(7, -44, -22) + cyl(1.5, -22, -10)
        p[f"Leg {i + 1}"] = ("frame", "steel", at(40.5, a, leg))
    p["Cam guide ring"] = ("frame", "polymer", tube(36.5, 37.2, -19, -16))
    p["Thrust washer"] = ("frame", "hardened steel", tube(32.3, 36.4, -19.5, -19))
    cb_ang = [15 * k for k in range(24)]
    p["Thrust ball cage"] = ("cam cage", "polymer", cut(tube(32.3, 36.3, -18.8, -18.2), [at(34, a, cyl(0.5, -20, -17)) for a in cb_ang]))
    p["Thrust balls"] = ("cam cage", "bearing steel", Compound(children=[at(34, a, Pos(0, 0, -18.5) * Sphere(0.5)) for a in cb_ang]))
    space = poly(gear_points(N_CAM, MODULE, 1.25 * MODULE, MODULE, -BACKLASH / 2))
    cr = cyl(36.5, -18, -15.6) - Pos(0, 0, -19) * extrude(space, 3) - cyl(30.4, -17, -15)
    cr = cr - Pos(0, 0, -19) * extrude(space, 3)
    cam = Compound(children=[cr, cam_track("hour", 30.6, 33.4, -15.6), Rot(0, 0, 60) * cam_track("minute", 33.6, 36.4, -15.6)])
    p["Lift cam"] = ("cam", "hardened steel", Rot(0, 0, 0) * cam)
    # motors
    def am1020(flip=1):
        return cyl(5.0, -15.9, 0) + cyl(2.75, 0, 1.93), cyl(0.6, 1.93, 6.5)
    body, shaft = am1020()
    p["Hour motor"] = ("frame", "motor", at(A_RING, A_HMOTOR, Pos(0, 0, -11) * body))
    p["Hour motor shaft"] = ("hour pinion", "steel", at(A_RING, A_HMOTOR, Pos(0, 0, -11) * shaft))
    p["Minute motor"] = ("frame", "motor", at(A_RING, A_MMOTOR, Pos(0, 0, 21.5) * Rot(180, 0, 0) * body))
    p["Minute motor shaft"] = ("minute pinion", "steel", at(A_RING, A_MMOTOR, Pos(0, 0, 21.5) * Rot(180, 0, 0) * shaft))
    lbody = cyl(7.5, -16.4, 0) + cyl(3.0, 0, 1.0)
    for h in mh:
        lbody = lbody - h * cyl(0.8, -1.5, 1)
    p["Lift motor"] = ("frame", "motor", at(A_CAM, A_LMOTOR, Pos(0, 0, -22) * lbody))
    p["Lift motor shaft"] = ("lift pinion", "steel", at(A_CAM, A_LMOTOR, Pos(0, 0, -22) * cyl(0.75, 1.0, 8.1)))
    for i, h in enumerate(mh):
        p[f"Lift motor screw {i + 1}"] = ("frame", "steel", at(A_CAM, A_LMOTOR, h * Pos(0, 0, -20.6) * Rot(180, 0, 0) * cap_screw(1.6, 2.8, 3.0, 1.55, 1.5)))
    # pinions. Ring tooth 0 lies on +x, so the ring phase seen at angle a is a * N / 360 teeth
    def phase(n_ring, a):
        f = (a * n_ring / 360) % 1.0
        return f
    def ext_pinion(a, z0, z1, hub0, hub1, sh0, sh1):
        f = phase(N_RING, a)                          # fraction of a pitch from a tooth centre to the line of centres
        # pinion space faces the ring tooth: pinion tooth centre half a pitch away, direction 180 degrees, turning the other way
        ph = 180 + (0.5 + f) * 360 / N_PINION
        g = external_gear(N_PINION, z0, z1, ph) + cyl(1.5, hub0, hub1)
        return at(A_RING, a, g - cyl(0.6, sh0, sh1))
    p["Hour pinion"] = ("hour pinion", "steel", ext_pinion(A_HMOTOR, -2.2, 1.0, -8.6, -2.0, -12, -4.4))
    p["Minute pinion"] = ("minute pinion", "steel", ext_pinion(A_MMOTOR, cb - 0.15, g1 + 0.1, g1, 19.2, 14.9, 30))
    f = phase(N_CAM, A_LMOTOR)
    p["Lift pinion"] = ("lift pinion", "steel", at(A_CAM, A_LMOTOR, external_gear(N_PINION, -18.4, -15.9, -f * 360 / N_PINION) - cyl(0.75, -20, -10)))
    return p, dict(ez=ez, cb=cb)


def lifts(cam):
    """Elevator and cell heights for a cam angle in degrees."""
    h, m = pin_height("hour", cam), pin_height("minute", cam)
    return h, m, max(0.0, h - FREE), max(0.0, m - FREE)


MOVES = {}                    # placement of each group in the last call of parts()


def parts(cam=0.0, hour=0.0, minute=0.0, springs=True, only=None):
    """All parts for a cam angle and plate angles in degrees."""
    p, info = rest()
    eh, em, ch, cm = lifts(cam)
    centre = lambda r, a: (Rot(0, 0, a) * Pos(r, 0, 0))
    about = lambda r, a, ang: centre(r, a) * Rot(0, 0, ang) * centre(r, a).inverse()
    ratio = N_RING / N_PINION
    loc = {
        "fixed": Pos(0, 0, 0), "frame": Pos(0, 0, 0), "cover": Pos(0, 0, 0),
        "cam": Rot(0, 0, -cam), "cam cage": Rot(0, 0, -cam / 2),
        "hour cell": Pos(0, 0, ch) * Rot(0, 0, hour), "minute cell": Pos(0, 0, cm) * Rot(0, 0, minute),
        "hour carrier": Pos(0, 0, eh) * Rot(0, 0, hour), "minute carrier": Pos(0, 0, em) * Rot(0, 0, minute),
        "hour elevator": Pos(0, 0, eh), "minute elevator": Pos(0, 0, em),
        "hour pinion": about(A_RING, A_HMOTOR, -hour * ratio), "minute pinion": about(A_RING, A_MMOTOR, -minute * ratio),
        "lift pinion": about(A_CAM, A_LMOTOR, -cam * N_CAM / N_PINION),
    }
    MOVES.update(loc)
    out = [Part(n, g, m, loc[g] * s) for n, (g, m, s) in p.items() if only is None or n in only]
    if springs and only is None:
        for i, a in enumerate(HPIN):
            out.append(Part(f"Hour spring {i + 1}", "hour elevator", "spring steel", at(R_HPIN, a, spring(-4.5 + eh, 4.2))))
        for i, a in enumerate(MPIN):
            out.append(Part(f"Minute spring {i + 1}", "minute elevator", "spring steel", at(R_MPIN, a, spring(info["ez"] + 2.5 + em, 20.5))))
    return out
