"""Model of the rig in the photos (references/his_rig.md). Values: config/rig.yaml.
Writes cad/rig/*.stl and cad/manifest_rig.json.   uv run python scripts/cad_rig.py"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from build123d import (
    Align,
    Axis,
    Box,
    Circle,
    Compound,
    Cylinder,
    Plane,
    Polyline,
    Pos,
    RectangleRounded,
    RegularPolygon,
    Rot,
    Spline,
    Text,
    Vector,
    export_stl,
    extrude,
    fillet,
    make_face,
    revolve,
    sweep,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "cad" / "rig"
SIB = ROOT.parent / "20261228_objective_cover" / "cad"
RAW = yaml.safe_load((ROOT / "config" / "rig.yaml").read_text())
C = {g: {k: (x["v"] if isinstance(x, dict) and "v" in x else x) for k, x in d.items()} for g, d in RAW.items()}

BLACK, SATIN, STEEL, ALU, RED = "#1b1c1f", "#26282c", "#c9ccd1", "#a9adb3", "#9b1b3a"
SHIFT = C["rail_position"]["shift"]          # rail lowered in its pillar clamps compared with the photos
ON_RAIL = {"rail_fixed", "rail_moving", "tube_optics", "mpe_optics", "camera"}
parts, shapes = [], {}


# ---------- helpers ----------
def bx(x0, x1, y0, y1, z0, z1, r=0, axis="Z"):
    s = Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))
    if r:
        s = fillet(s.edges().filter_by({"X": Axis.X, "Y": Axis.Y, "Z": Axis.Z}[axis]), r)
    return s


def cyl(r, a, b, c=(0, 0), axis="Z"):
    """cylinder from a to b along axis; c = the two other coordinates in x, y, z order"""
    s = Cylinder(r, abs(b - a))
    m = (a + b) / 2
    if axis == "Z":
        return Pos(c[0], c[1], m) * s
    if axis == "X":
        return Pos(m, c[0], c[1]) * Rot(0, 90, 0) * s
    return Pos(c[0], m, c[1]) * Rot(90, 0, 0) * s


def poly(pts, h, plane="XY", at=0.0):
    """prism; plane XY extrudes +Z from at, XZ extrudes +Y from at, YZ extrudes +X from at"""
    f = make_face(Polyline(*[(p[0], p[1], 0) for p in pts], close=True))
    s = extrude(f, h)
    if plane == "XY":
        return Pos(0, 0, at) * s
    if plane == "XZ":   # local (a, b, c) -> (a, c, b)
        return Pos(0, at + h, 0) * Rot(90, 0, 0) * s
    return Plane(origin=(at, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)).location * s   # local (a, b, c) -> (c, a, b)


def rev(pts):
    """turn a closed (r, z) profile about Z"""
    f = make_face(Polyline(*[(p[0], 0, p[1]) for p in pts], close=True))
    return revolve(f, Axis.Z)


def tube(ro, ri, z0, z1, ch=0.3):
    return rev([(ri, z0), (ro - ch, z0), (ro, z0 + ch), (ro, z1 - ch), (ro - ch, z1), (ri, z1)])


def knurl(r, z0, z1, n, d=0.5, c=(0, 0), bore=0.0):
    pts = []
    for i in range(n):
        for k, rr in ((0.0, r), (0.55, r), (0.65, r - d), (0.9, r - d)):
            a = 2 * math.pi * (i + k) / n
            pts.append((rr * math.cos(a), rr * math.sin(a)))
    s = poly(pts, z1 - z0, at=z0)
    if bore:
        s -= cyl(bore, z0 - 1, z1 + 1)
    return Pos(c[0], c[1], 0) * s


def aim(d):
    """rotation matrix taking local +Z to direction d"""
    d = np.array(d, float) / np.linalg.norm(d)
    a = np.array([1, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1, 0])
    x = np.cross(a, d)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(d, x), d]).T


def rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


I3 = np.eye(3)
FLIPX = np.diag([1.0, -1, -1])


def reg(name, shape, tol=0.08, ang=0.25):
    """write one STL in its own frame"""
    f = OUT / f"{name}.stl"
    export_stl(shape, str(f), tolerance=tol, angular_tolerance=ang)
    shapes[name] = f
    return name


def put(pid, name, stl, pos=(0, 0, 0), rot=I3, group="stand", color=BLACK, metal=0.6, rough=0.5, setup="both", explode=None,
        kind="existing", variant=None, pose=None):
    follows = "rail" if group in C["motion"]["moving_groups"] else None
    if group in ON_RAIL:
        pos = (pos[0], pos[1], pos[2] + SHIFT)
    e = dict(id=pid, name=name, file=f"cad/rig/{stl}.stl", kind=kind, color=color, metal=metal, rough=rough,
             pos=[round(float(x), 3) for x in pos], rot=[[round(float(x), 6) for x in r] for r in np.array(rot)], group=group, qty=1,
             follows=follows, setup=setup, explode=explode)
    if variant:
        e["variant"] = variant
    if pose:
        e["pose"] = pose
    parts.append(e)


def shcs(d, L, dk, k, hexs):
    """socket head cap screw: bearing face at z = 0, head up"""
    s = cyl(d / 2, -L, 0) + cyl(dk / 2, 0, k)
    s = fillet(s.edges().sort_by(Axis.Z)[-1], 0.4)
    return s - extrude(Pos(0, 0, k - k * 0.55) * RegularPolygon(hexs / math.sqrt(3), 6), k)


def washer(do, di, t):
    return cyl(do / 2, 0, t) - cyl(di / 2, -1, t + 1)


# ---------- stand ----------
def stand():
    p, t = C["plate"], C["plate"]["thickness"]
    y0, y1 = C["key"]["plate_back_y"], C["key"]["plate_front_y"]
    w = p["size"][0]
    s = Pos(0, (y0 + y1) / 2, -t) * extrude(RectangleRounded(w, y1 - y0, p["corner_r"]), t)
    ls, cs = p["long_slots"], p["center_slot"]
    for sx in (1, -1):
        r = ls["width"] / 2
        s -= Pos(sx * ls["x"], sum(ls["y"]) / 2, -t - 1) * extrude(RectangleRounded(2 * r - 0.01, ls["y"][0] - ls["y"][1], r - 0.02), t + 2)
    s -= Pos(0, sum(cs["y"]) / 2, -t - 1) * extrude(RectangleRounded(cs["width"], cs["y"][0] - cs["y"][1], cs["width"] / 2 - 0.02), t + 2)
    for q, d in ((p["threaded_quarter_inch"], 6.5), (p["bracket_m8"], 8.2), (p["foot_screws"], 6.6)):
        for x, y in q:
            s -= cyl(d / 2, -t - 1, 1, (x, y))
    put("base_plate", "Base plate 270 x 170", reg("base_plate", s))
    d, h = p["foot"]["d"], p["foot"]["h"]
    f = rev([(0, 0), (d / 2 - 3, 0), (d / 2 - 1, -3), (d / 2, -5), (d / 2, -h + 2), (d / 2 - 2, -h), (0, -h)]) - cyl(3.3, -14, 1)
    reg("foot", f)
    reg("screw_foot", cyl(3.2, -t - 10, 0) + rev([(0, 0), (6.2, 0), (6.2, 1), (5, 1.4), (5, 3), (4.4, 3.6), (0, 3.6)]))
    for i, (x, y) in enumerate(p["foot_screws"], 1):
        put(f"foot_{i}", "Rubber foot", "foot", (x, y, -t), color="#101113", metal=0, rough=0.95)
        put(f"foot_screw_{i}", "Foot screw", "screw_foot", (x, y, 0), color=STEEL, metal=0.9, rough=0.3)
    # pillar
    q = C["pillar"]
    a, L, sl = q["size"][0], q["length"], q["slot"]
    sk = RectangleRounded(a, a, 2.5)
    for k in range(4):
        o, i_, lip, dep = sl["open"] / 2, sl["inner"] / 2, sl["lip"], sl["depth"]
        h2 = a / 2
        sk -= Rot(0, 0, 90 * k) * make_face(Polyline((-o, h2 + 1), (-o, h2 - lip), (-i_, h2 - lip), (-i_, h2 - dep + 3.2), (-i_ + 3.2, h2 - dep),
                                                     (i_ - 3.2, h2 - dep), (i_, h2 - dep + 3.2), (i_, h2 - lip), (o, h2 - lip), (o, h2 + 1), close=True))
    col = extrude(sk, L)
    for z in q["clamp_screws_z"]:
        col -= cyl(3.4, -a, a, (0, z), "Y")
    yc = C["key"]["pillar_face_y"] - a / 2
    put("pillar", "Pillar 420 mm", reg("pillar", col), (0, yc, 0))
    cap = extrude(RectangleRounded(a, a, 2.5), q["cap"])
    put("pillar_cap", "Pillar end cap", reg("pillar_cap", fillet(cap.faces().sort_by(Axis.Z)[-1].edges(), 1.5)), (0, yc, L), color="#202124", metal=0, rough=0.8)
    # brackets: local frame, pillar face at x = 0, base at z = 0
    b = C["bracket"]
    leg, bw, bt, bf, bz = b["leg"], b["width"], b["t"], b["bolt_from_face"], b["bolt_z"]
    g = poly([(0, 0), (leg, 0), (leg, bt), (31, bt), (bt, 31), (bt, leg + 1), (0, leg + 1)], bw, "XZ", -bw / 2)
    g -= poly([(bt, bt), (24, bt), (bt, 24)], bw - 12, "XZ", -bw / 2 + 6)
    g -= cyl(4.3, -1, bt + 1, (bf, 0))
    g -= cyl(4.3, -1, bt + 1, (0, bz), "X")
    reg("corner_bracket", g)
    reg("screw_m8", shcs(8, 16, 13, 8, 6))
    reg("washer_m8", washer(16, 8.4, 1.6))
    nut = bx(-3.0, 0, -6.8, 6.8, -10, 10) - cyl(4.05, -4, 1, (0, 0), "X")
    reg("pillar_nut", nut)
    for i, (px, py, ang) in enumerate(((20, yc, 0), (-20, yc, 180), (0, yc + 20, 90)), 1):
        R = rz(ang)
        o = np.array([px, py, 0.0])
        ex = R @ np.array([1.0, 0, 0])
        put(f"bracket_{i}", "Corner bracket", "corner_bracket", o, R)
        put(f"bracket_{i}_washer_base", "M8 washer", "washer_m8", o + ex * bf + [0, 0, bt], color=STEEL, metal=0.9, rough=0.3)
        put(f"bracket_{i}_screw_base", "M8 screw into the base", "screw_m8", o + ex * bf + [0, 0, bt + 1.6], color=STEEL, metal=0.9, rough=0.3)
        put(f"bracket_{i}_washer_pillar", "M8 washer", "washer_m8", o + ex * bt + [0, 0, bz], aim(ex), color=STEEL, metal=0.9, rough=0.3)
        put(f"bracket_{i}_screw_pillar", "M8 screw into the pillar", "screw_m8", o + ex * (bt + 1.6) + [0, 0, bz], aim(ex), color=STEEL, metal=0.9, rough=0.3)
        put(f"bracket_{i}_nut", "Nut in the pillar slot", "pillar_nut", o - ex * (sl["lip"] + 0.05) + [0, 0, bz], R, color=ALU, metal=0.8, rough=0.4)
    # clamps for the rail, screwed on from behind through the pillar
    clamp_part()
    wt = q["washer"]["t"]
    reg("washer_thick", washer(q["washer"]["d"], 6.8, wt))
    reg("screw_quarter_50", shcs(6.35, 50, 9.5, 6.35, 4.76))
    back = C["key"]["pillar_face_y"] - a
    for i, z in enumerate(q["clamp_screws_z"], 1):
        put(f"pillar_clamp_{i}", "Quick release clamp on the pillar", "quick_clamp", (0, C["rail"]["foot"]["back_y"], z))
        put(f"pillar_clamp_{i}_knob", "Clamp knob", "clamp_knob", (0, C["rail"]["foot"]["back_y"], z), color="#4d5a66", metal=0.8, rough=0.35)
        put(f"pillar_clamp_{i}_washer", "Thick washer", "washer_thick", (0, back, z), aim((0, -1, 0)), color=STEEL, metal=0.9, rough=0.35)
        put(f"pillar_clamp_{i}_screw", "1/4 inch screw, 50 mm", "screw_quarter_50", (0, back - wt, z), aim((0, -1, 0)), color="#3a3b3e", metal=0.8, rough=0.4)


def dovetail(t, w=38.0):
    """held plate, section in x (width) and y (0 = seat, up = free side)"""
    h = w / 2
    return [(-h, 0), (h, 0), (h, 1.4), (h - 3.6, 5), (h - 3.6, 7.0), (h - 1, 7.4), (h - 1, t), (-h + 1, t), (-h + 1, 7.4), (-h + 3.6, 7.0), (-h + 3.6, 5), (-h, 1.4)]


def clamp_part():
    """seat at y = 0, held plate on +y, screw face at -seat_t, knob toward +x"""
    c = C["clamp"]
    st, jh, L, hw = c["seat_t"], c["jaw_h"], c["length"], c["half_w"]
    g = 0.12
    prof = [(-hw, -st + 3), (-11, -st + 3), (-11, -st), (11, -st), (11, -st + 3), (hw, -st + 3), (hw, jh), (19 - 3.6 + g, jh), (19 - 3.6 + g, 5.1), (19 + g, 1.5),
            (19 + g, 0), (-19 - g, 0), (-19 - g, 1.5), (-19 + 3.6 - g, 5.1), (-19 + 3.6 - g, jh), (-hw, jh)]
    s = poly(prof, L, at=-L / 2)
    s += bx(-10.9, 10.9, -st, -st + 4.5, -23.5, 23.5)
    s -= bx(12.6, 13.8, -4.5, 9, -L, L)                                       # gap of the moving jaw
    s -= bx(12.6, hw + 1, -4.5, -3.5, -L, L)
    s -= bx(-hw - 1, -hw + 0.6, -5.5, 3.2, -11, 11)                           # label panel
    s += bx(-hw + 0.2, -hw + 0.62, -4.7, 2.4, -10.2, 10.2)
    s -= cyl(3.3, -st - 1, 1, (0, 0), "Y")
    s -= cyl(5.2, -1.2, 1, (0, 0), "Y")
    s -= cyl(2.6, 6, hw + 1, (-2.3, 0), "X")
    reg("quick_clamp", s)
    k = c["knob"]
    kn = Rot(0, 90, 0) * knurl(k["d"] / 2, hw + 4.5, k["out"], 36, 0.35)
    kn += cyl(3.6, hw + 0.2, hw + 4.6, (0, 0), "X") + cyl(2.15, 8, hw + 1, (0, 0), "X") + cyl(5.0, k["out"] - 0.1, k["out"] + 0.5, (0, 0), "X")
    reg("clamp_knob", Pos(0, -2.3, 0) * kn)


# ---------- rail ----------
def rail():
    r = C["rail"]
    f, rod, yr = r["foot"], r["rod"], r["rod"]["y"]
    zb, et = r["bottom_z"], r["end_plate_t"]
    L = f["z"][1] - f["z"][0]
    s = poly(dovetail(f["t"], f["w"]), L)
    for i in range(13):
        s -= cyl(2.6 if i % 3 else 3.3, 4.5, 12, (0, 18 + i * 13.5), "Y")
    G = dict(group="rail_fixed")
    put("rail_foot", "Rail foot plate", reg("rail_foot", s), (0, f["back_y"], f["z"][0]), **G)
    yf = f["back_y"] + f["t"]                       # front of the foot plate

    def plate_cut(s, z0, z1):
        for sx in (1, -1):
            s -= cyl(rod["d"] / 2 + 0.05, z0 - 1, z1 + 1, (sx * rod["x"], yr))
        return s

    s = bx(-40, 40, -107.3, -76.5, zb, zb + et, 4) + bx(-19, 19, yf, -100, zb, zb + et)
    s = plate_cut(s, zb, zb + et) - cyl(11.05, zb + 3, zb + et + 1, (0, yr)) - cyl(5, zb - 1, zb + 4, (0, yr))
    for x, y, d in ((19.5, -84.3, 6.35), (19.5, -98.2, 6.35), (-19.5, -84.3, 6.35), (-19.5, -98.2, 9.5)):
        s -= cyl(d / 2, zb - 1, zb + et + 1, (x, y))
    o = np.array([0, yr, zb])
    put("rail_end_lower", "Lower end plate", reg("rail_end_lower", Pos(*-o) * s), o, **G)
    be = Pos(0, 0, 0) * (rev([(4.05, 0), (11, 0), (11, 7), (9.6, 7), (9.6, 6.5), (6.2, 6.5), (6.2, 7), (4.05, 7)]))
    put("rail_bearing", "Screw bearing", reg("rail_bearing", be), o + [0, 0, 3.02], color=STEEL, metal=0.9, rough=0.25, **G)
    zt = f["z"][1] + 1 - et
    s = bx(-41, 41, -102, -82, zt, zt + et, 3) + bx(-21.3, 21.3, -112.5, -71, zt, zt + et, 3) + bx(-19, 19, yf, -108, zt, zt + et)
    s = plate_cut(s, zt, zt + et) - cyl(11.2, zt - 1, zt + et + 1, (0, yr))
    for x in (15.5, -15.5):
        for y in (15.5, -15.5):
            s -= cyl(1.6, zt - 1, zt + et + 1, (x, yr + y))
    o = np.array([0, yr, zt])
    put("rail_end_upper", "Upper end plate", reg("rail_end_upper", Pos(*-o) * s), o, **G)
    reg("guide_rod", cyl(rod["d"] / 2, 0, zt + et - 1 - zb - 1))
    for i, sx in enumerate((1, -1), 1):
        put(f"guide_rod_{i}", "Guide rod", "guide_rod", (sx * rod["x"], yr, zb + 1), color=STEEL, metal=0.95, rough=0.15, **G)
    # screw drawn with rings instead of a helix
    z1 = r["coupling"]["z"][0] + 10
    rs, pts, z = r["screw"]["d"] / 2 - 0.05, [(0, 0)], 12.0
    pts += [(rs, 0), (rs, z)]
    H = z1 - zb - 3
    while z < H - 12:
        pts += [(rs - 0.45, z + 0.6), (rs, z + 1.2), (rs, z + 1.6)]
        z += 1.6
    pts += [(rs, H), (0, H)]
    put("lead_screw", "Lead screw", reg("lead_screw", rev(pts), 0.2, 0.5), (0, yr, zb + 3), color="#b9bbbf", metal=0.9, rough=0.3, **G)
    c0, c1 = r["coupling"]["z"]
    s = tube(r["coupling"]["d"] / 2, 2.55, 0, c1 - c0, 0.6) - cyl(4.05, -1, 10.6)
    s -= bx(-12, 0, -0.6, 0.6, -1, c1 - c0 + 1) + bx(-12, 6, -12, 12, 10.7, 11.7)
    for z in (5.5, 17):
        s -= cyl(2, 3, 12, (-5.5, z), "Y") + cyl(2, -12, -3, (-5.5, z), "Y")
    put("coupling", "Shaft coupling", reg("coupling", s), (0, yr, c0), color=STEEL, metal=0.9, rough=0.25, **G)
    # motor
    m0, m1 = r["motor"]["z"]
    a = r["motor"]["side"]
    H = m1 - m0
    sq = [(a / 2 - 4, a / 2), (-a / 2 + 4, a / 2), (-a / 2, a / 2 - 4), (-a / 2, -a / 2 + 4), (-a / 2 + 4, -a / 2), (a / 2 - 4, -a / 2), (a / 2, -a / 2 + 4), (a / 2, a / 2 - 4)]
    s = poly(sq, 8.5) + poly(sq, 8.5, at=H - 8.5) + cyl(11, -2, 0.1)
    s += Pos(0, 0, 8) * extrude(Rot(0, 0, 0) * RectangleRounded(a - 1, a - 1, 6), H - 16)
    s -= cyl(2.5, -3, 4)
    for x in (15.5, -15.5):
        s -= cyl(1.6, H - 6, H + 1, (x, 15.5)) + cyl(1.6, H - 6, H + 1, (x, -15.5))
    put("motor", "Stepper motor", reg("motor", s), (0, yr, m0), color="#17181a", metal=0.5, rough=0.55, **G)
    put("motor_shaft", "Motor shaft", reg("motor_shaft", cyl(2.45, 0, 26)), (0, yr, m0 - 22.4), color=STEEL, metal=0.9, rough=0.25, **G)
    b = r["motor_bracket"]
    yb0, yb1 = b["y"][0] - yr, b["y"][1] - yr
    s = bx(b["x"], 20, yb1, yb0, H, H + b["t"]) + bx(b["x"], b["x"] + b["t"], yb1, yb0, b["bottom_z"] - m0, H + b["t"], 0)
    s = fillet(s.edges().filter_by(Axis.X).group_by(Axis.Z)[0], 7)
    kc = r["connector"]["z"] - m0
    s -= cyl(8, b["x"] - 1, b["x"] + 5, (0, kc), "X")
    for x, y in ((15.5, 15.5), (-15.5, -15.5)):
        s -= cyl(1.7, H - 1, H + 5, (x, y))
    put("motor_bracket", "Connector bracket", reg("motor_bracket", s), (0, yr, m0), **G)
    reg("screw_m3", shcs(3, 8, 5.5, 3, 2.5))
    for i, (x, y) in enumerate(((15.5, 15.5), (-15.5, -15.5)), 1):
        put(f"motor_screw_{i}", "Motor screw", "screw_m3", (x, yr + y, m1 + b["t"]), color=STEEL, metal=0.9, rough=0.3, **G)
    s = cyl(7.9, 0, 18, (0, 0), "X") + cyl(10, -2.5, -0.05, (0, 0), "X") + cyl(10, 3.05, 6, (0, 0), "X")
    s += Rot(0, 90, 0) * knurl(8.6, -9.5, -2.4, 40, 0.4) + cyl(7, -23, -9.4, (0, 0), "X") + cyl(5.4, -28, -22.9, (0, 0), "X")
    put("motor_connector", "Motor connector", reg("motor_connector", s), (b["x"], yr, r["connector"]["z"]), color=STEEL, metal=0.9, rough=0.25, **G)


def carriage():
    r, c = C["rail"], C["carriage"]
    yr, xr = r["rod"]["y"], r["rod"]["x"]
    z0, z1 = c["block_z"]
    ya, yb = c["block_y"]
    tp = c["t_plate"]
    G = dict(group="rail_moving")
    o = np.array([0, yr, z0])
    s = bx(-39.5, 39.5, yb, ya, z0, z1, 3)
    for sx in (1, -1):
        s += cyl(6.2, z0 - 5.5, z0 + 1, (sx * xr, yr))
        s -= cyl(4.1, z0 - 9, z1 + 1, (sx * xr, yr))
        s += bx(sx * 14, sx * 20, tp["y"][1] + 0.5, ya - 1, z0, z1)
        for zz, sg in ((z1, 1), (z0, -1)):      # rounded inner corners between arm and T plate
            c0, cx = (tp["y"][1] - 9, zz + sg * 9), (10, 30) if sx > 0 else (-30, -10)
            s += bx(sx * 14, sx * 20, tp["y"][1] + 0.5, tp["y"][1] - 9, zz - sg, zz + sg * 9) - cyl(9, *cx, c0, "X")
    s -= cyl(4.6, z0 - 1, z1 + 1, (0, yr))
    w = tp["w"] / 2
    pl = Pos(0, tp["y"][0], sum(tp["z"]) / 2) * Rot(90, 0, 0) * extrude(RectangleRounded(2 * w, tp["z"][1] - tp["z"][0], 9), tp["y"][0] - tp["y"][1])
    for z in c["clamp_z"]:
        pl -= cyl(3.4, -60, -45, (0, z), "Y")
    for z in (314, 355):
        pl -= cyl(2.2, -60, -45, (0, z), "Y")
    s += pl
    scr = [(sx * 35.6, y) for sx in (1, -1) for y in (-82.6, -100)]
    for x, y in scr:
        s -= cyl(1.55, z1 - 12, z1 + 1, (x, y))
    put("carriage", "Carriage with T plate", reg("carriage", Pos(*-o) * s), o, **G)
    reg("bushing_lip", tube(6.2, 4.1, 0, 1.4, 0.2))
    for i, sx in enumerate((1, -1), 1):
        put(f"bushing_{i}", "Bushing", "bushing_lip", (sx * xr, yr, z0 - 6.9), color="#b08a4a", metal=0.9, rough=0.35, **G)
    ct = c["cap_t"]
    s = bx(-39.5, 39.5, yb - yr, ya - yr, 0, ct, 3) - cyl(5.2, -1, ct + 1)
    for sx in (1, -1):
        s -= cyl(5, -1, ct + 1, (sx * xr, 0))
    for x, y in scr:
        s -= cyl(1.7, -1, ct + 1, (x, y - yr))
    put("carriage_cap", "Red carriage cap", reg("carriage_cap", s), (0, yr, z1), color=RED, metal=0.7, rough=0.4, **G)
    reg("screw_m3_12", shcs(3, 12, 5.5, 3, 2.5))
    for i, (x, y) in enumerate(scr, 1):
        put(f"cap_screw_{i}", "Cap screw", "screw_m3_12", (x, y, z1 + ct), color=STEEL, metal=0.9, rough=0.3, **G)
    nut = tube(4.55, 4.0, 0, z1 - z0, 0.2)
    put("screw_nut", "Nut on the lead screw", reg("screw_nut", nut), (0, yr, z0), color="#b08a4a", metal=0.9, rough=0.35, **G)
    reg("screw_quarter_14", shcs(6.35, 14, 10.5, 2.4, 4))
    RY = np.diag([-1.0, 1, -1])
    p2 = c["plate200"]
    for i, z in enumerate(c["clamp_z"], 1):
        e = [0, 45, 0]
        put(f"carriage_clamp_{i}", "Quick release clamp on the carriage", "quick_clamp", (0, p2["y"][1], z), RY, setup="10x", explode=e, **G)
        put(f"carriage_clamp_{i}_knob", "Clamp knob", "clamp_knob", (0, p2["y"][1], z), RY, color="#4d5a66", metal=0.8, rough=0.35, setup="10x", explode=e, **G)
        put(f"carriage_clamp_{i}_screw", "1/4 inch screw, 14 mm", "screw_quarter_14", (0, tp["y"][1], z), aim((0, -1, 0)), color=STEEL, metal=0.9, rough=0.3,
            setup="both" if i == 1 else "10x", explode=[0, -35, 0], **G)


# ---------- 10x tube optics ----------
UP = [0, 120, 0]


def optics():
    G = dict(group="tube_optics", setup="10x")
    c, t = C["carriage"], C["tube"]
    p2 = c["plate200"]
    L = p2["z"][1] - p2["z"][0]
    s = poly(dovetail(p2["y"][0] - p2["y"][1], p2["w"]), L)
    s = s - bx(-3.4, 3.4, -1, 12, 12, L - 12) - bx(-5.4, 5.4, -1, 5.2, 12, L - 12)
    put("plate_200", "Quick release plate 200 mm", reg("plate_200", s), (0, p2["y"][1], p2["z"][0]), explode=UP, **G)
    r = t["od"] / 2
    tz = t["tubes_z"]
    reg("tube_50", tube(r, 20.6, 0, tz[1] - tz[0]))
    for i in range(3):
        put(f"tube_50_{i + 1}", "Extension tube 50 mm", "tube_50", (0, 0, tz[i]), explode=UP, metal=0.4, rough=0.45, **G)
    put("tube_10", "Extension tube 10 mm", reg("tube_10", tube(r, 20.6, 0, tz[4] - tz[3])), (0, 0, tz[3]), explode=UP, metal=0.4, rough=0.45, **G)
    m0, m1 = t["mount"]["z"]
    R = t["mount"]["d"] / 2
    s = knurl(R, 0, m1 - m0, 30, 0.8, bore=20.6)
    s += tube(26.8, 20.6, m1 - m0 - 0.5, m1 - m0 + 5.5)
    for a in (20, 140, 260):
        seg = tube(28.6, 25, m1 - m0 + 3.2, m1 - m0 + 5)
        s += seg & (Rot(0, 0, a) * bx(10, 40, -14, 14, 0, 20))
    put("camera_mount", "Camera mount, Canon EF", reg("camera_mount", s), (0, 0, m0), color="#8f9398", metal=0.9, rough=0.35, explode=UP, **G)
    # ring clamps
    zc = t["clamp_z"][0]
    h = zc[1] - zc[0]
    hw, yf, ys = t["clamp_half_w"], t["clamp_front_y"], t["clamp_screw_y"]
    yb = p2["y"][0]
    pts = [(-19.5, yb), (19.5, yb), (hw, -23), (hw, 21), (22, 29.5), (15, 35), (7.5, 37.4), (0, yf), (-7.5, 37.4), (-15, 35), (-22, 29.5), (-hw, 21), (-hw, -23)]
    s = poly(pts, h, at=-h / 2) - cyl(r + 0.05, -h, h) - bx(-1.9, -0.1, 0, 60, -h, h)
    s -= bx(-40, -7, ys - 5.2, 60, -5.4, 5.4)
    s -= cyl(2.6, -10, 12, (ys, 0), "X")
    s -= cyl(3.2, yb - 1, yb + 6.5, (0, 0), "Y")
    s -= bx(8, 14, yf - 5.2, 60, -1.4, 1.4)
    reg("ring_clamp_46", s)
    s = cyl(2.5, -7, 11, (0, 0), "X") + cyl(4, -20, -7, (0, 0), "X") + Rot(0, 90, 0) * knurl(4.9, -26.3, -20, 28, 0.3)
    reg("ring_clamp_screw", s - Pos(-26.4, 0, 0) * Rot(0, 90, 0) * extrude(RegularPolygon(2.3, 6), 4))
    reg("screw_quarter_10", shcs(6.35, 10, 9.5, 4.5, 4.76))
    for i, (a, b) in enumerate(t["clamp_z"], 1):
        z = (a + b) / 2
        put(f"ring_clamp_{i}", "Ring clamp 46 mm", "ring_clamp_46", (0, 0, z), explode=UP, **G)
        put(f"ring_clamp_{i}_screw", "Ring clamp screw", "ring_clamp_screw", (0, ys, z), color=STEEL, metal=0.9, rough=0.25, explode=[-60, 120, 0], **G)
        put(f"ring_clamp_{i}_plate_screw", "1/4 inch screw through the plate", "screw_quarter_10", (0, p2["y"][1] + 5.2, z), aim((0, -1, 0)), color=STEEL, metal=0.9, rough=0.3,
            explode=[0, 85, 0], **G)
    # Raynox holder and adapter
    k0, k1 = t["knurled_ring"]["z"]
    kr = t["knurled_ring"]["d"] / 2
    f0, f1 = t["lower_flange"]["z"]
    zs = C["objective"]["shoulder_z"]
    km = k0 + 6.2
    s = tube(23, 20.6, k1 - 0.2, tz[0]) + knurl(kr, km + 0.6, k1, 90, 0.5, bore=20.6) + tube(kr - 1.2, 20.6, km - 0.1, km + 0.7, 0.05) + knurl(kr, k0, km, 90, 0.5, bore=20.6)
    put("raynox_holder", "Raynox DCR-150 in its holder", reg("raynox_holder", Pos(0, 0, -k0) * s), (0, 0, k0), explode=[0, 120, -30], metal=0.4, rough=0.5, **G)
    put("raynox_glass", "Raynox glass", reg("raynox_glass", cyl(20, 2, 5) + cyl(14, 1, 6)), (0, 0, k0 + 3), color="#9fc4d8", metal=0.1, rough=0.05, explode=[0, 120, -30], **G)
    s = tube(22.8, 20, f1 - 0.2, k0) + tube(t["lower_flange"]["d"] / 2, 13.15, f0, f1, 0.6) + tube(15.2, 13.15, zs + 0.02, f0 + 0.5)
    put("objective_adapter", "Adapter M42 to M26", reg("objective_adapter", Pos(0, 0, -zs) * s), (0, 0, zs), explode=[0, 120, -50], metal=0.4, rough=0.5, **G)
    shutil.copyfile(SIB / "objective_378-803-3.stl", OUT / "objective_10x.stl")
    put("objective_10x", "Mitutoyo M Plan Apo 10x", "objective_10x", (0, 0, zs), FLIPX, color="#d5d7da", metal=0.9, rough=0.25, explode=[0, 120, -80], **G)
    # printed holder and ring light
    sd = C["ringlight"]["screw_deg"]
    shutil.copyfile(SIB / "ringlight_adapter.stl", OUT / "ringlight_holder.stl")
    put("ringlight_holder", "Printed ring light holder", "ringlight_holder", (0, 0, zs - 48), rz(sd[0]), color="#e9eaec", metal=0, rough=0.7, explode=[0, 120, -115], **G)
    H = C["ringlight"]["height"]
    zr = C["key"]["ringlight_bottom_z"]
    R = C["key"]["ringlight_outer_d"] / 2
    zsr = C["ringlight"]["screw_z"] - zr
    s = rev([(30.3, 0), (31.5, 0), (31.5, 2.5), (44.5, 2.5), (44.5, 0), (R - 1.2, 0), (R, 1.5), (R, 13), (R - 1, 15.5), (R - 4, 17.5), (38, 18.6), (37.3, 19.5), (37, H - 0.6), (36.4, H), (30.3, H)])
    ja = C["ringlight"]["jack_deg"]
    jb = Rot(0, 0, ja) * (bx(33, 47.5, -13, 13, 3, H, 0) - cyl(32, -1, H + 1)) + Rot(0, 0, ja) * cyl(4.8, 47, 52, (0, 15), "X")
    s += jb
    for a in sd:
        s -= Rot(0, 0, a) * cyl(1.75, 28, 45, (0, zsr), "X")
    e = [0, 120, -150]
    put("ring_light", "Ring light", reg("ring_light", s), (0, 0, zr), color="#151618", metal=0.1, rough=0.45, explode=e, **G)
    leds = Compound(children=[Pos(rr * math.cos(2 * math.pi * (i + 0.5 * j) / 48), rr * math.sin(2 * math.pi * (i + 0.5 * j) / 48), 0) * Cylinder(1.4, 1.9, align=(Align.CENTER, Align.CENTER, Align.MIN))
                              for j, rr in enumerate((34.5, 38, 41.5)) for i in range(48)])
    put("ring_light_leds", "LEDs", reg("ring_light_leds", leds, 0.3, 0.9), (0, 0, zr + 0.55), color="#fff6d8", metal=0, rough=0.3, explode=e, **G)
    put("ring_light_plug", "Ring light plug", reg("ring_light_plug", cyl(4, 52.1, 74, (0, 15), "X") + cyl(1.8, 73, 86, (0, 15), "X")), (0, 0, zr), rz(ja), color="#101113", metal=0, rough=0.7, explode=e, **G)
    s = cyl(1.6, 24.4, 41.5, (0, 0), "X") + Rot(0, 90, 0) * knurl(3.3, 41, 54, 28, 0.3)
    reg("thumbscrew", s)
    for i, a in enumerate(sd, 1):
        d = rz(a) @ np.array([45.0, 0, 0])
        put(f"ring_light_screw_{i}", "Thumbscrew", "thumbscrew", (0, 0, C["ringlight"]["screw_z"]), rz(a), color=STEEL, metal=0.9, rough=0.3, explode=[round(d[0], 1), round(120 + d[1], 1), -150], **G)


# ---------- MP-E 65 ----------
def mpe():
    m = C["mpe"]
    o = (0, m["axis_y"], m["flange_z"])
    G = dict(group="mpe_optics", setup="mpe")
    fz = C["carriage"]["clamp_z"][0] - m["flange_z"]     # foot screw height in lens frame
    e = [0, 150, 0]
    rb, rr = m["barrel_d"] / 2, m["ring_d"] / 2
    s = tube(33.5, 26, -9, 0) + tube(33, 26, -58, -8.9)
    put("mpe_body", "Canon MP-E 65 mm, fixed part", reg("mpe_body", s), o, metal=0.3, rough=0.5, explode=e, **G)
    ya = -m["foot_to_axis"]
    s = tube(37.5, 33.1, fz - 10, fz + 10, 0.8) + bx(-15, 15, ya, -40, fz - 10, fz + 10) + bx(-17, 17, ya, ya + 9, fz - 24, fz + 24, 4, "Y")
    s = s - cyl(33.1, fz - 30, fz + 30) - cyl(3.25, ya - 1, ya + 10.5, (0, fz), "Y")
    put("mpe_collar", "Lens collar with foot", reg("mpe_collar", s), o, metal=0.4, rough=0.5, explode=e, **G)
    put("mpe_collar_knob", "Collar knob", reg("mpe_collar_knob", Rot(0, 90, 0) * knurl(7, 41, 52, 30, 0.5) + cyl(3, 37.45, 41.1, (0, 0), "X")), (o[0], o[1], o[2] + fz), color="#101113", metal=0.2, rough=0.6, explode=e, **G)
    for k, L in m["length"].items():
        zf = -(98 + (L - 98) / 2 - 9)             # front of the wide ring; the two sleeves are taken to extend equally
        s = tube(36.5, 33.6, zf + 30, -46) + knurl(rr, zf, zf + 34, 100, 0.6, bore=33.6)
        put(f"mpe_ring_{k}", f"Magnification ring at {k}", reg(f"mpe_ring_{k}", s), o, metal=0.2, rough=0.6, explode=e, variant=f"mpe_{k}", **G)
        s = rev([(rb - 4, zf + 20), (rb, zf + 20), (rb, -L + 0.8), (rb - 0.8, -L), (28.5, -L), (28.5, -L + 4), (12, -L + 9), (12, -L + 12), (rb - 4, -L + 12)])
        put(f"mpe_barrel_{k}", f"Front barrel at {k}", reg(f"mpe_barrel_{k}", s), o, metal=0.3, rough=0.5, explode=e, variant=f"mpe_{k}", **G)
        g = cyl(11.9, -L + 9.8, -L + 11.5) + cyl(8, -L + 9.2, -L + 10)
        put(f"mpe_glass_{k}", "Front glass", reg(f"mpe_glass_{k}", g), o, color="#7f9fc0", metal=0.1, rough=0.05, explode=e, variant=f"mpe_{k}", **G)


# ---------- camera ----------
def camera():
    """flange center at the origin, lens toward -Z, camera top toward +Y, grip toward +X"""
    W, H, D = C["camera"]["body"]
    yb = -C["camera"]["axis_to_base"]
    x1, x0 = 76.0, 76.0 - W
    s = Pos((x0 + x1) / 2, yb + 41, 5) * extrude(RectangleRounded(W, 82, 14), 53)
    s += bx(x1 - 40, x1, yb + 2, yb + 74, -4, 30, 12, "Y")                                     # grip
    s += poly([(-30, 36), (30, 36), (21, yb + H - 3), (15, yb + H), (-15, yb + H), (-21, yb + H - 3)], 50, at=8)   # prism
    s += bx(-19, 19, 34, 58, 50, 70, 5, "Z") + bx(-16, 16, 36, 56, 69, D - 4, 5, "Z")
    s += cyl(35.5, 0.6, 12)
    s -= cyl(28.7, -10, 26) + cyl(33.6, -1, 1.65)
    s -= bx(-45, 40, yb + 9, yb + 64, 56.5, 60)
    s -= cyl(3.2, yb - 1, yb + 9, (0, 28), "Y")
    body = s
    o = C["camera"]["flange_z_tube"]
    mo = (0, C["mpe"]["axis_y"], C["mpe"]["flange_z"] - o)
    items = [("camera_body", "Canon EOS 80D", body, "#1a1b1d", 0.1, 0.65)]
    ring = tube(33.4, 27.45, 0, 1.6, 0.2) + tube(28.2, 27.45, 1.4, 2.9, 0.1)
    items.append(("camera_mount_ring", "Camera bayonet", ring, STEEL, 0.9, 0.3))
    items.append(("camera_sensor", "Sensor, 22.3 x 14.9", bx(-11.15, 11.15, -7.45, 7.45, 24.6, 25.6), "#3d5a52", 0.6, 0.2))
    items.append(("camera_screen", "Rear screen", bx(-41, 36, yb + 12, yb + 61, 56.6, 60.5, 2), "#0c0e12", 0.2, 0.15))
    top = yb + 82
    ctl = cyl(9.5, top + 0.05, top + 8, (-46, 26), "Y") + cyl(4.8, top + 0.05, top + 4, (62, 9 + 6), "Y") + bx(38, 66, top + 0.05, top + 1.2, 24, 46)
    items.append(("camera_controls", "Dials and top display", ctl, "#33363b", 0.3, 0.4))
    shoe = yb + H
    items.append(("camera_hot_shoe", "Hot shoe", bx(-9.5, 9.5, shoe + 0.05, shoe + 2.2, 22, 42) - bx(-7, 7, shoe + 0.8, shoe + 5, 20, 40), STEEL, 0.9, 0.35))
    for pid, nm, sh, col, me, ro in items:
        reg(pid, sh)
        put(pid, nm, pid, (0, 0, o), group="camera", color=col, metal=me, rough=ro, setup="10x", explode=[0, 0, 160])
        put(pid + "_mpe", nm, pid, (0, mo[1], o + mo[2]), group="camera", color=col, metal=me, rough=ro, setup="mpe", explode=[0, 150, 160])


# ---------- 4-way slider ----------
def slider():
    g = C["slider"]
    b, lr, mb, ur, tp = g["base_block"], g["lower_rail"], g["middle_block"], g["upper_rail"], g["top_plate"]
    e = [0, 260, 0]
    G = dict(group="slider_old", explode=e)

    def rsec(top, bot, h):
        return [(-bot / 2, 0), (bot / 2, 0), (bot / 2, 2.2), (top / 2 + 0.8, h - 3.5), (top / 2, h - 3.2), (top / 2, h), (-top / 2, h), (-top / 2, h - 3.2), (-top / 2 - 0.8, h - 3.5), (-bot / 2, 2.2)]

    # rails: section in (y, z), extruded along x
    hl = lr["z"][1] - lr["z"][0]
    hu = ur["z"][1] - ur["z"][0]
    LL = lr["x"][1] - lr["x"][0]
    LU = ur["y"][1] - ur["y"][0]
    sec = rsec(lr["top_w"], lr["bottom_w"], hl)
    secu = rsec(lr["top_w"], lr["bottom_w"], hu)
    s = poly(sec, LL - 2, "YZ", 1)
    put("slider_lower_rail", "Lower rail", reg("slider_lower_rail", s), (lr["x"][0], lr["yc"], lr["z"][0]), **G)
    # end plates with two screws each
    ep = poly([(-22, -0.6), (22, -0.6), (15.4, hl + 0.3), (-15.4, hl + 0.3)], 1, "YZ", 0)
    ep -= cyl(1.5, -1, 2, (12.4, 5), "X") + cyl(1.5, -1, 2, (-12.4, 5), "X")
    reg("slider_end_plate", ep)
    reg("slider_end_screw", cyl(1.4, -0.95, 0.5) + cyl(2.7, 0, 0.9) + cyl(2.0, 0.5, 1.5))

    def end(pid, o, R):
        put(pid, "Rail end plate", "slider_end_plate", o, R, **G)
        for i, sy in enumerate((12.4, -12.4), 1):
            put(f"{pid}_screw_{i}", "End plate screw", "slider_end_screw", np.array(o) + R @ np.array([0, sy, 5.0]), R @ aim((-1, 0, 0)), color=STEEL, metal=0.9, rough=0.3, **G)

    end("slider_lower_end_1", (lr["x"][0], lr["yc"], lr["z"][0]), I3)
    end("slider_lower_end_2", (lr["x"][1], lr["yc"], lr["z"][0]), rz(180))
    s = poly(secu, LU - 2, "YZ", 1)
    put("slider_upper_rail", "Upper rail", reg("slider_upper_rail", s), (ur["xc"], ur["y"][1], ur["z"][0]), rz(-90), **G)
    end("slider_upper_end_1", (ur["xc"], ur["y"][1], ur["z"][0]), rz(-90))
    end("slider_upper_end_2", (ur["xc"], ur["y"][0], ur["z"][0]), rz(90))

    # scales
    def scale(n0, n1, zero, sgn, top_w, skip=()):
        ch = []
        for k in range(n0, n1 + 1):
            ln = 4.6 if k % 10 == 0 else 3.4 if k % 5 == 0 else 2.2
            for sy in (1, -1):
                ch.append(Pos(zero + sgn * k, sy * (top_w / 2 - 1.2 - ln / 2), 0.06) * Box(0.28, ln, 0.12))
        for c in range(math.ceil(max(n0, 1) / 10), n1 // 10 + 1):
            for sy in (1, -1):
                t = extrude(Text(str(c), 3.6), 0.12)
                ch.append(Pos(zero + sgn * 10 * c, sy * 6.6, 0) * Rot(0, 0, 90 if sy > 0 else -90) * t)
        return Compound(children=ch)

    reg("scale_100", scale(0, 100, 2, 1, lr["top_w"]), 0.12, 0.6)
    put("slider_lower_scale", "Scale, lower rail", "scale_100", (lr["x"][0], lr["yc"], lr["z"][1] + 0.01), color="#d8dadd", metal=0, rough=0.8, **G)
    reg("scale_50", scale(3, 50, 0, 1, lr["top_w"]), 0.12, 0.6)
    ym = sum(ur["y"]) / 2
    for i, sg in enumerate((1, -1), 1):
        put(f"slider_upper_scale_{i}", "Scale, upper rail", "scale_50", (ur["xc"], ym + sg * 26, ur["z"][1] + 0.01), rz(90 * sg), color="#d8dadd", metal=0, rough=0.8, **G)

    # base block, channel for the lower rail along x
    def channel(top_z, z0, h, wtop, wbot, c=0.15):
        return [(-wbot / 2 - c, z0 - c), (wbot / 2 + c, z0 - c), (wbot / 2 + c, z0 + 2.3), (wtop / 2 + 0.8 + c, z0 + h - 3.4), (wtop / 2 + 0.8 + c, top_z + 1), (-wtop / 2 - 0.8 - c, top_z + 1), (-wtop / 2 - 0.8 - c, z0 + h - 3.4), (-wbot / 2 - c, z0 + 2.3)]

    yc = (b["y"][0] + b["y"][1]) / 2
    x0, x1 = b["x"]
    s = bx(x0, x1, b["y"][0], b["y"][1], b["z"][0], b["z"][1])
    ztop = b["z"][1]
    s -= Pos(0, lr["yc"], 0) * poly(channel(ztop, lr["z"][0], hl, lr["top_w"], lr["bottom_w"]), x1 - x0 + 2, "YZ", x0 - 1)
    s -= bx(x0 - 1, x1 + 1, b["y"][1] - 2.2, b["y"][1] - 1, 21, 40)
    s -= bx(x0 - 1, x1 + 1, b["y"][1] - 6, b["y"][1] + 1, -1, 7) + bx(x0 - 1, x1 + 1, b["y"][0] - 1, b["y"][0] + 6, -1, 7)
    s -= cyl(3.4, -1, 12, (0, 0)) + cyl(5.6, 9, 40, (0, 0))
    s -= cyl(4.1, b["y"][1] - 8.2, b["y"][1] + 1, (0, 18), "Y") + cyl(3.2, b["y"][0] - 1, b["y"][0] + 4, (0, 25), "Y")
    o = np.array([0, yc, 0])
    put("slider_base_block", "Slider base block", reg("slider_base_block", Pos(*-o) * s), o, **G)
    put("slider_mount_screw", "1/4 inch screw through the base slot", reg("slider_mount_screw", Rot(180, 0, 0) * (cyl(3.1, -14, 0) + cyl(5.5, 0, 3.6))), (0, 0, -8), color=STEEL, metal=0.9, rough=0.3, group="slider_old", explode=[0, 0, -40])
    # middle block, fixed on the lower rail, channel for the upper rail along y
    x0, x1 = mb["x"]
    zc = 36.5
    s = bx(x0, x1, mb["y"][0], mb["y"][1], zc, mb["z"][1])
    s += bx(x0 + 2, lr["x"][1] - 3, lr["yc"] - 13, lr["yc"] + 13, mb["z"][0] + 0.02, zc + 1)
    s -= Pos(ur["xc"], 0, 0) * poly(channel(mb["z"][1], ur["z"][0], hu, lr["top_w"], lr["bottom_w"]), 70, "XZ", -35)
    s -= bx(x0 + 1.6, x0 + 2.8, -40, 40, 45, 70)
    s -= cyl(4.1, x1 - 12, x1 + 1, (2, 44), "X") + cyl(2.6, x0 - 1, x0 + 5, (5, 53), "X")
    o = np.array([ur["xc"], 1.75, mb["z"][0]])
    put("slider_middle_block", "Slider middle block", reg("slider_middle_block", Pos(*-o) * s), o, **G)
    # arch with top plate
    tx0, tx1 = tp["x"]
    y0, y1 = tp["y"]
    zt0, zt1 = tp["z"]
    zf = ur["z"][1] + 0.15
    s = poly([(2.6, zf), (32.2, zf), (32.2, zf + 3.5), (tx1 + 3, zt1 - 8), (tx1, zt1), (tx0, zt1), (tx0, zt0), (2.6, zt0)], y1 - y0, "XZ", y0)
    s -= poly([(7, zf - 1), (26, zf - 1), (7, zt0 - 3)], y1 - y0 - 10, "XZ", y0 + 5)
    s -= cyl(3.4, zt0 - 1, zt1 + 1, (-19, (y0 + y1) / 2))
    o = np.array([ur["xc"], (y0 + y1) / 2, zf])
    put("slider_top", "Slider top plate on its arch", reg("slider_top", Pos(*-o) * s), o, **G)
    ys = np.linspace(y0 + 1, y1 - 1, 13)
    rib = bx(tx0 + 1.5, tx1 - 1, y0 + 1, y1 - 1, 0, 1.6)
    for a, c in zip(ys[:-1], ys[1:]):
        rib += bx(tx0 + 1.5, tx1 - 1, a + 0.7, c - 0.7, 1.5, tp["rubber"])
    rib -= bx(-22.5, -15.5, y0 + 9, y1 - 9, -1, 9)
    put("slider_rubber", "Rubber pad", reg("slider_rubber", rib), (0, 0, zt1), color="#111214", metal=0, rough=0.95, **G)
    # hand wheel under the top plate
    n = 9
    pts = []
    for i in range(n * 12):
        a = 2 * math.pi * i / (n * 12)
        rr = 19.2 - 1.3 * (0.5 + 0.5 * math.cos(n * a)) ** 3
        pts.append((rr * math.cos(a), rr * math.sin(a)))
    w = poly(pts, 9, at=-1.2) - cyl(15.5, 1.5, 9) + cyl(6, -1.2, 16.9)
    for a in (0, 60, 120):
        w += Rot(0, 0, a) * bx(-16, 16, -1, 1, -1.2, 4.5)
    w += cyl(3.1, 16, 24)
    put("slider_hand_wheel", "Hand wheel for the camera screw", reg("slider_hand_wheel", w), (-19, (y0 + y1) / 2, 63.9), color="#17181b", metal=0.1, rough=0.5, **G)
    # focus knobs and lock knobs
    k = knurl(12.8, 3.4, 21.5, 52, 0.5) + cyl(10.8, 21.4, 22.3) + cyl(4, -8, 3.5)
    reg("slider_knob", k)
    put("slider_knob_x", "Knob, sideways travel", "slider_knob", (0, b["y"][1], 18.2 - 4.7 + 4.5), aim((0, 1, 0)), color="#17181b", metal=0.2, rough=0.6, **G)
    k2 = knurl(12.5, 3.4, 16, 50, 0.5) + cyl(10.5, 15.9, 16.6) + cyl(4, -10, 3.5)
    put("slider_knob_y", "Knob, front to back travel", reg("slider_knob_small", k2), (x1, 2, 44), aim((1, 0, 0)), color="#17181b", metal=0.2, rough=0.6, **G)
    s = cyl(2.5, -3, 6) + extrude(Pos(0, 0, 0.1) * RegularPolygon(4.2, 6), 2.2) + knurl(6.4, 5, 25, 12, 0.9)
    reg("slider_lock", s)
    put("slider_lock_x", "Lock, sideways travel", "slider_lock", (0, b["y"][0], 25), aim((0, -1, 0)), color="#17181b", metal=0.2, rough=0.5, **G)
    put("slider_lock_y", "Lock, front to back travel", "slider_lock", (x0, 5, 53), aim((-1, 0, 0)), color="#17181b", metal=0.2, rough=0.5, **G)


# ---------- modules ----------
def modules():
    m = C["module"]
    p, q, f = m["position"], m["qsfp"], m["osfp"]
    e = [0, 260, 60]
    o = (p["x"][1], p["yc"], p["bottom_z"])
    L, W, st = q["length"], q["width"], q["front_step"]
    h = W / 2
    G = dict(group="module", explode=e, variant="qsfp28")
    bt = q["board_top"]
    # x = 0 at the card edge, module runs toward -x, z = 0 at the body bottom
    s = bx(-L + 0, -8, -h, h, 0, 5.4) - bx(-L + 19, -7, -h + 1.05, h - 1.05, 1.0, 9)
    s += bx(-L + 24, -L + 27, -h + 1, h - 1, 0.5, 2.2) + bx(-16, -12, -h + 1, h - 1, 0.5, 2.2)
    s += bx(-L, -L + 19, -h - 0.2, h + 0.2, -st, 9.2)
    for sy in (1, -1):
        s -= bx(-L - 1, -L + 14, sy * 3.2 - 2.4 if sy > 0 else -3.2 - 2.9, sy * 3.2 + 2.9 if sy > 0 else -3.2 + 2.4, 0.2, 7.2)
        s -= bx(-L - 1, -L + 11, sy * 3.1 - 1.5, sy * 3.1 + 1.5, 6.9, 10)
        s -= bx(-46, -30, sy * (h - 0.35), sy * (h + 1), 1.6, 3.7)
    put("qsfp_shell", "Opened 100G QSFP28, bottom shell", reg("qsfp_shell", s), o, color="#c4c0b6", metal=0.95, rough=0.35, **G)
    b = bx(-L + 19.3, 0, -8.0, 8.0, bt - 1.0, bt)
    put("qsfp_board", "Circuit board", reg("qsfp_board", b), o, color="#3c5a45", metal=0.1, rough=0.5, **G)
    pads = Compound(children=[bx(-5.4, -0.6, -7.2 + i * 0.8 - 0.27, -7.2 + i * 0.8 + 0.27, bt + 0.01, bt + 0.06) for i in range(19)])
    put("qsfp_pads", "Card edge contacts", reg("qsfp_pads", pads), o, color="#d9a441", metal=1, rough=0.25, **G)
    chips = bx(-19, -13, -6.5, -1, bt + 0.02, bt + 1.2) + bx(-33, -28, 1, 6, bt + 0.02, bt + 1) + bx(-24, -21, 2, 5, bt + 0.02, bt + 0.8)
    put("qsfp_chips", "Chips", reg("qsfp_chips", chips), o, color="#8ea2bd", metal=0.4, rough=0.25, **G)
    small = Compound(children=[bx(x, x + 1, y, y + 0.55, bt + 0.02, bt + 0.5) for x in (-27, -24.5, -20.5, -11.5, -9.5) for y in (-7, -5.2, -3.4, -0.4, 6.2)])
    put("qsfp_small_parts", "Small parts", reg("qsfp_small_parts", small), o, color="#a5937a", metal=0.2, rough=0.5, **G)
    ring = tube(6.8, 4.4, 0, 1.1, 0.15)
    for a in range(0, 360, 45):
        ring += Rot(0, 0, a) * bx(6.3, 7.8, -1, 1, 0, 1.1)
    put("qsfp_optics_ring", "Fiber guide ring", reg("qsfp_optics_ring", ring), (o[0] - 42.5, o[1], o[2] + bt + 1.3), color="#dfeef0", metal=0, rough=0.2, **G)
    opt = bx(-46, -39, -3.2, 3.2, bt + 0.02, bt + 1.2) + bx(-52.4, -50.7, -6.5, 6.5, bt + 0.02, bt + 2.4)
    put("qsfp_optics", "Laser and receiver optics", reg("qsfp_optics", opt), o, color="#c7b98a", metal=0.6, rough=0.3, **G)
    # OSFP, closed
    L, W, H, st = f["length"], f["width"], f["height"], f["front_step"]
    h = W / 2
    G = dict(group="module", explode=e, variant="osfp")
    s = bx(-L, -2, -h, h, 0, H) - bx(-10, 0, -h + 1.5, h - 1.5, 1.2, 9.5)
    s += bx(-L, -L + 30, -h - 0.15, h + 0.15, -st, H)
    for i in range(9):
        y = -h + 2.2 + i * (W - 4.4) / 8
        s -= bx(-L + 32, -14, y - 0.65, y + 0.65, H - 3.2, H + 1)
    s -= bx(-L - 1, -L + 10, -6.5, 6.5, 1.5, 9.5)
    for sy in (1, -1):
        s -= bx(-54, -47, sy * (h - 0.9), sy * (h + 1), 2.95, 6.1)
    oo = (p["x"][1] + 18, p["yc"], p["bottom_z"])
    put("osfp_shell", "OSFP module", reg("osfp_shell", s), oo, color="#b4b7bb", metal=0.9, rough=0.35, **G)
    b = bx(-9.5, 0, -9.38, 9.38, 3.4, 4.4)
    put("osfp_board", "Card edge", reg("osfp_board", b), oo, color="#2f6b52", metal=0.1, rough=0.5, **G)
    pads = Compound(children=[bx(-4.6, -0.6, -8.7 + i * 0.6 - 0.2, -8.7 + i * 0.6 + 0.2, 4.41, 4.46) for i in range(30)])
    put("osfp_pads", "Card edge contacts", reg("osfp_pads", pads), oo, color="#d9a441", metal=1, rough=0.25, **G)
    put("osfp_tab", "Pull tab", reg("osfp_tab", bx(-L - 32, -L - 0.05, -8, 8, H - 4, H - 1.5, 3) - bx(-L - 27, -L - 10, -5, 5, 0, 30)), oo, color="#2a5fa8", metal=0, rough=0.7, **G)


# ---------- electronics ----------
def electronics():
    b = C["control_box"]
    L, W, H = b["size"]
    x, y, z = b["corner"]
    G = dict(group="electronics")
    s = bx(0, L, -W, 0, 0, H, 3, "X") - bx(4, L - 4, -W + 3, -3, 3, H - 3)
    for k in range(4):
        s -= bx(-1, L + 1, -0.6, 1, 8 + 3 * k, 9.2 + 3 * k)
    s -= cyl(8, -1, 5, (-28, 13), "X") + cyl(3.2, -1, 5, (-12, 13), "X")
    put("control_box", "Rail control box", reg("control_box", s), (x, y, z), color="#aeb1b5", metal=0.8, rough=0.4, **G)
    s = cyl(7.9, -4, 3.5, (0, 0), "X") + Rot(0, 90, 0) * knurl(9.6, -14, -4, 36, 0.4) + cyl(6.5, -30, -13.9, (0, 0), "X")
    put("box_motor_plug", "Motor plug", reg("box_motor_plug", s), (x, y - 28, z + 13), color=STEEL, metal=0.9, rough=0.25, **G)
    put("box_shutter_jack", "Shutter jack 3.5 mm", reg("box_shutter_jack", cyl(3.1, -5, 3.5, (0, 0), "X") + cyl(4.4, -4, -0.05, (0, 0), "X")), (x, y - 12, z + 13), color="#c9a34e", metal=1, rough=0.3, **G)
    r = C["rail"]
    xc = r["motor_bracket"]["x"] - 28.1
    yr = r["rod"]["y"]
    e = x - 30.1
    down = [(64, -118, 230), (78, -126, 155), (92, -150, 80), (90, -190, 20), (66, -212, -14), (20, -214, -26), (-50, -214, -26), (-100, -220, -26), (-122, -238, -24),
            (-112, y - 27, -20), (e - 14, y - 28, z + 13), (e, y - 28, z + 13)]
    for pid, pose, dz in (("motor_cable", "reclamped", SHIFT), ("motor_cable_photo", "photographed", 0)):
        P = [(xc, yr, 450 + dz), (xc - 14, yr - 6, 455 + dz), (-82, -122, 473 + dz), (-52, -146, 478 + dz), (-12, -154, 468 + dz / 2),
             (32, -150, 436 + dz / 2), (52, -130, 392 + dz), (60, -118, 320 + dz)] + down
        path = Spline(*[Vector(*p) for p in P], tangents=[(-1, 0, 0), (1, 0, 0)], tangent_scalars=[0.5, 0.3])
        cb = sweep(Plane(path @ 0, z_dir=path % 0) * Circle(3.4), path)
        put(pid, "Motor cable", reg(pid, cb, 0.25, 0.45), color="#121314", metal=0, rough=0.75, pose=pose, **G)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (stand, rail, carriage, optics, mpe, camera, slider, modules, electronics):
        f()
        print(f.__name__, len(parts), flush=True)
    ids = [p["id"] for p in parts]
    assert len(ids) == len(set(ids))
    (ROOT / "cad" / "manifest_rig.json").write_text(json.dumps(parts, indent=1) + "\n")
    import trimesh
    n = {k: len(trimesh.load(f).faces) for k, f in {**shapes, "objective_10x": OUT / "objective_10x.stl", "ringlight_holder": OUT / "ringlight_holder.stl"}.items()}
    big = sorted(n.items(), key=lambda kv: -kv[1])[:8]
    print("entries", len(parts), "STL", len(n), "triangles in files", sum(n.values()), "placed", sum(n[Path(p["file"]).stem] for p in parts))
    print("largest", big)


if __name__ == "__main__":
    main()
