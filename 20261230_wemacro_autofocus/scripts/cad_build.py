"""Build every printed and bought part, write STEP, STL, cad/manifest_printed.json and cad/motions.json.
Usage: uv run python scripts/cad_build.py [part name ...]   (names rebuild only those solids; manifests are always rewritten)"""
import json
import sys

import numpy as np
import trimesh
from build123d import Axis, Compound, Cone, Part, chamfer, export_step, export_stl

import cad_drive as dr
import cad_stand as st
from cad_common import MIN, P, ROOT, Pos, R, Rot, T, box, button, csk, cyl, cylx, cyly, grub, hexagon, nut, prism_x, shcs, washer, zto

PR, BO = ROOT / "cad/printed", ROOT / "cad/bought"
S, D, M, C, SW, TR = P.stage, P.drive, P.motor, P.clamp, P.switch, P.tray
t = P.adapter.t
Z_LOW, Z_UP, Z_TOP = t + S.axis_h_low, t + S.axis_h_up, t + S.top_h
Z_AX = Z_TOP + P.stand.axis_h


# ---------------------------------------------------------------- bought parts
STAGE_PARTS = ("stage_lower", "stage_middle", "stage_top", *(f"stage_{k}_{ax}" for ax in "yx" for k in ("micrometer", "sleeve", "knob", "lock_plate", "lock")))


def flutes(r, x0, x1, n=40, depth=0.35):
    """Knurled cylinder along +x, drawn with straight flutes; r is the outside radius."""
    pts = [((r - depth * (i % 2)) * np.cos(np.pi * i / n), (r - depth * (i % 2)) * np.sin(np.pi * i / n)) for i in range(2 * n)]
    return prism_x(pts, x0, x1)


def stage_half():
    """One axis of the SEMY100-AC in its micrometer frame: x = a, y = b, z = 0 at the underside of this half (20 high). From the drawing and two listing photos; the inside is a guess."""
    h, (z1, z2), zx = S.size / 2, S.layers, S.axis_h_low
    b, (a0, a1), (c0, c1) = S.block_b, S.block_a, S.block_c
    in_, out, zr, rd = S.rail_screw
    rh, g = S.rail_screw_h, 0.25
    edge = lambda p: chamfer(p.edges().filter_by(Axis.Z), 0.8)  # noqa: E731
    base = edge(box(-h, h, -h, h, 0, z1 - 0.1)) + box(-h, h, -36, 36, z1 - 0.2, 13.8)
    move = edge(box(-h, h, -h, h, z1 + 0.1, z2)) - box(-h - 1, h + 1, -36 - g, 36 + g, 0, 13.8 + g)
    move -= cylx(S.spindle_d / 2 + 1, h - 6, h + 1, 0, zx)                 # the spindle pushes on the bottom of this pocket
    for s in (-1, 1):                                                      # end screws of the rails: inner ones on the fixed half, outer ones on the moving half
        for t_ in (-1, 1):
            base -= cylx(rd / 2 + 0.6, *sorted((s * (h - 1), s * (h + 1))), t_ * in_, zr)
            base += cylx(rd / 2, *sorted((s * (h - 1.01), s * (h + rh))), t_ * in_, zr) - cylx(1.4, *sorted((s * (h + rh - 1), s * (h + rh + 1))), t_ * in_, zr)
            move += cylx(rd / 2, *sorted((s * (h - 0.01), s * (h + rh))), t_ * out, zr) - cylx(1.4, *sorted((s * (h + rh - 1), s * (h + rh + 1))), t_ * out, zr)
    zb = zx + c0
    base += box(h - 0.01, a0 + 0.01, -b, b, zb, zb + S.arm_h)
    ch = S.block_chamfer
    body = prism_x([(-b, zb), (b, zb), (b, zx + c1 - ch), (b - ch, zx + c1), (-b + ch, zx + c1), (-b, zx + c1 - ch)], a0, a1)
    body -= cylx(S.spindle_d / 2 + 0.6, a0 - 1, a1 + 1, 0, zx)
    for t_ in (-5.5, 5.5):
        body -= cylx(2.75, a1 - 5, a1 + 1, t_, zb + 4.5)                    # two screws that hold the block
    rs = S.sleeve_d / 2
    sleeve = cylx(rs, a1 - 0.01, S.knob_a[0] - 1 - S.travel_half, 0, zx)   # ends short of the inside of the thimble at full travel
    for i in range(int(S.thimble[0] + S.travel_half - a1)):                 # scale, 1 mm marks
        a = a1 + 2.5 + i
        sleeve -= Pos(a, 0, zx) * Rot(35, 0, 0) * box(-0.08, 0.08, -(3.0 if i % 5 == 0 else 1.8), 0, rs - 0.35, rs + 1) if a < S.knob_a[0] - 2 - S.travel_half else Part()
    sleeve -= cylx(S.spindle_d / 2 + 0.6, a1 - 1, S.knob_a[1], 0, zx)
    (t0, td), (k0, k1), (e1, ed) = S.thimble, S.knob_a, S.button
    r = td / 2
    knob = cylx(S.spindle_d / 2, h - 6, a0 + 2 + S.travel_half, 0, zx)
    th = Pos(t0, 0, zx) * Rot(0, 90, 0) * Cone(rs + 0.45, r, 5, align=MIN) + cylx(r, t0 + 4.99, k0 + 0.5, 0, zx)
    for i in range(50):
        th -= Pos(t0, 0, zx) * Rot(7.2 * i, 0, 0) * (Pos(0, 0, rs + 0.45) * Rot(0, -np.degrees(np.arctan2(r - rs - 0.45, 5)), 0) * box(-1, 5 if i % 5 == 0 else 3, -0.1, 0.1, -0.15, 1))
    grip = Pos(0, 0, zx) * flutes(S.knob_d / 2, k0, k1 - 0.6) + cylx(S.knob_d / 2 - 0.5, k1 - 0.7, k1, 0, zx)
    knob_out = th + grip + cylx(ed / 2, k1 - 0.1, e1, 0, zx)
    knob_out -= cylx(rs + 0.15, t0 - 1, k0 - 0.8, 0, zx)                    # hollow thimble slides over the sleeve
    # lock: slotted plate on the fixed half, knob in the moving half, on the +b face
    m, lz, ld, le = S.lock
    pc, pl, p0, p1 = S.lock_plate
    p0, p1 = p0 - 20, p1 - 20
    plate = box(pc - pl, pc + pl, h + 0.3, h + 1.3, p0, p1)
    plate = chamfer(plate.edges().filter_by(Axis.Y), 1.5)
    plate -= box(pc - 16.3 + 2.2, pc + 16.3 - 2.2, h - 1, h + 3, lz - 2.2, lz + 2.2) + cyly(2.2, h - 1, h + 3, pc - 14.1, lz) + cyly(2.2, h - 1, h + 3, pc + 14.1, lz)
    zs = 3.5                                                               # its two screws, photo
    for s in (-9.5, 9.5):
        plate += cyly(2.75, h + 1.29, h + 3.2, pc + s, zs) - hexagon_y(2.5, h + 2.0, h + 5, pc + s, zs)
        base += cyly(2.0, h - 0.1, h + 0.3, pc + s, zs)
    lock = cyly(1.9, h - 0.01, h + 2.01, m, lz) + cyly(4.2, h + 1.5, h + 3.0, m, lz)
    lock += Pos(m, 0, lz) * Rot(0, 0, 90) * flutes(ld / 2, h + 2.9, le, 16, 0.4) - box(m - 6, m + 6, le - 1.2, le + 1, lz - 0.6, lz + 0.6)
    return {"base": base, "body": body, "sleeve": sleeve, "spindle": knob, "knob": knob_out, "move": move, "plate": plate, "lock": lock}


def hexagon_y(af, y0, y1, x, z):
    return Pos(x, y0, z) * Rot(-90, 0, 0) * hexagon(af, 0, y1 - y0)


def stage_solids():
    """Project frame, z from the stage underside, mid travel."""
    H = stage_half()
    lo, up = Rot(0, 0, 90), Pos(0, 0, S.axis_h_up - S.axis_h_low)
    h = S.mount_pitch / 2
    lower, top = lo * H["base"], up * H["move"]
    tz = S.top_h
    for sx in (-1, 1):
        for sy in (-1, 1):
            lower -= cyl(2.25, -1, 10, sx * h, sy * h) + cyl(4.0, S.mount_land, 10, sx * h, sy * h)
    q, g = S.top_m4_pitch / 2, 25
    M4 = [(sx * v, sy * v) for v in (45, q, g) for sx in (-1, 1) for sy in (-1, 1)] + [(g, 0), (-g, 0), (0, g), (0, -g)]
    for x, y in M4:
        top -= cyl(1.65, tz - S.top_m4_depth, tz + 1, x, y) + Pos(x, y, tz - 0.4) * Cone(1.65, 2.2, 0.55, align=MIN)
    top -= cyl(7.5, tz - 6, tz + 1) + Pos(0, 0, tz - 0.8) * Cone(7.5, 8.4, 0.9, align=MIN)
    one = lambda *a: Part(Compound(children=[Part(k.wrapped) for k in a]).wrapped)  # noqa: E731
    out = {"stage_lower": lower, "stage_middle": lo * H["move"] + up * H["base"], "stage_top": top}
    for ax, F in (("y", lo), ("x", up)):
        out |= {f"stage_micrometer_{ax}": F * H["body"], f"stage_sleeve_{ax}": F * H["sleeve"], f"stage_knob_{ax}": one(F * H["spindle"], F * H["knob"]),
                f"stage_lock_plate_{ax}": F * H["plate"], f"stage_lock_{ax}": F * H["lock"]}
    return out


def motor():
    h = M.size / 2
    p = box(-h, h, -h, h, -M.length, 0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p -= Pos(sx * h, sy * h, -60) * R45(2.8, 70)
            p -= cyl(1.25, -M.hole_depth - 0.5, 1, sx * M.hole_pitch / 2, sy * M.hole_pitch / 2)
    p += cyl(M.boss_d / 2, -0.01, M.boss_h) + cyl(M.shaft_d / 2, 0, M.shaft_l)
    p += box(-5, 5, h - 0.01, h + 1.5, -M.length + 1.5, -M.length + 7.5)  # lead outlet, drawing (ISL)
    return p


def R45(w, length):
    from build123d import Box, Rot
    return Rot(0, 0, 45) * Box(w, w, length, align=MIN)


def switch():
    """x from the hinge end, y up from the terminal side, z thickness."""
    a, b, c = SW.body
    p = box(0, a, 0, b - 0.7, 0, c) + box(0, 11, 0, b, 0, c)
    for hx in SW.hole_x:
        p -= cyl(1.175, -1, 9, hx, SW.hole_y)
    for x in (1.6, 10.4, 17.7):
        p += box(x - 0.8, x + 0.8, -6.4, 0.01, c / 2 - 1.6, c / 2 + 1.6)
    tip = SW.hole_y + SW.fp
    p += extr([(3.0, b - 0.1), (3.3, b - 0.1), (4.0, b + 1.2), (18.2, tip), (18.2, tip - 0.3), (4.2, b + 0.9), (3.6, b - 0.1)], c / 2 - 2, c / 2 + 2)
    return p


def extr(pts, z0, z1):
    from cad_common import prism
    return prism(pts, z0, z1)


def tic():
    bl, bw, bt = P.tic.board
    p = box(0, bl, 0, bw, 0, bt)
    for x, y in P.tic.holes:
        p -= cyl(1.09, -1, 3, x, y)
    p += box(P.tic.usb_x[0], P.tic.usb_x[1], bw - 5, bw + 1.4, bt - 0.01, bt + 2.6)
    p += cyl(3.2, bt - 0.01, bt + 8.0, 15, 13) + box(20, 27.4, 5.6, 13, bt - 0.01, bt + 1) + box(31.5, 37.5, 1, 20, bt - 0.01, bt + 8.4)
    return p


def power_switch():
    """NKK S1A toggle, catalog page A102. Origin on the panel's inner face, z out of the panel, long side of the body along x."""
    p = box(-15, 15, -9, 9, -18.0, 0) + cyl(6, -0.01, 10.0)
    for x in (-9.5, 9.5):
        p += box(x - 0.4, x + 0.4, -2.4, 2.4, -23.7, -17.9)
    p -= box(-0.75, 0.75, -7, -5.5, 0.0, 11)
    p += hexagon(14, 3.0, 5.0) - cyl(5.9, 2, 6)
    return p + Pos(0, 0, 9.0) * Rot(0, 12.5, 0) * cyl(3.0, 0, 17.5)


def pi4():
    """Raspberry Pi 4 Model B, main shapes from the mechanical drawing. Origin at the board corner, z = 0 underside. Heights below the board are not on the drawing: 2.0 taken for solder points and the card."""
    (bl, bw), t = dr.PI.size, dr.PI_T
    p = box(0, bl, 0, bw, 0, t)
    for x, y in dr.PI.holes:
        p -= cyl(1.35, -1, 3, x, y)
    top = lambda x0, x1, y0, y1, h: box(x0, x1, y0, y1, t - 0.01, t + h)  # noqa: E731
    for y in (9, 27):
        p += top(70.5, 88, y - 6.7, y + 6.7, 16)
    p += top(67, 88, 45.75 - 8, 45.75 + 8, 13.5) + top(11.2 - 4.5, 11.2 + 4.5, -1.3, 6, 3.2)
    for x in (26, 39.5):
        p += top(x - 3.6, x + 3.6, -1.3, 6.5, 3.0)
    p += top(50.5, 57.5, -2, 12, 6.0) + top(7.1, 57.9, 50.0, 55.0, 8.5) + top(22, 37, 25, 40, 2.4)
    p += box(-2.5, 12, 22, 34, -1.6, 0.01) + box(68, 84, 3, 53, -2.0, 0.01)
    return p


def module(kind):
    """Opened module, simplified from the specification: bottom shell, board, enlarged front. x = 0 at the hard stop, z = 0 at the board top."""
    q = P[kind]
    b, w = q.board_top, q.width / 2
    wall = {"qsfp": 5.2, "osfp": 7.9}[kind]                    # estimate, measure on each module
    p = box(3.6, q.body_l, -w, w, -b, wall - b) - box(3.0, q.body_l - 1, -w + 1.2, w - 1.2, -b + 1.2, 20)
    p += box(0, 4.2, -w, w, -b, -1.05)
    p += box(-2.0 if kind == "qsfp" else -q.rear, 1, -q.lip_w / 2, q.lip_w / 2, -b, -b + q.lip_t)
    fw = q.front_w / 2
    x1 = q.overall - q.rear
    p += box(q.body_l, x1, -fw, fw, -b - q.step, q.height - b)
    p -= box(x1 - 12, x1 + 1, -fw + 3, -0.8, -b + 1, q.height - b - 1.4) + box(x1 - 12, x1 + 1, 0.8, fw - 3, -b + 1, q.height - b - 1.4)
    return p


def module_board(kind):
    q = P[kind]
    ew, bw = {"qsfp": (8.2, 7.9), "osfp": (9.38, 9.7)}[kind]
    L = q.body_l - 2
    p = box(-q.rear, 2.9, -ew, ew, -1, 0) + box(2.8, L, -bw, bw, -1, 0)
    for x0, x1, y0, y1, h in ((10, 17, -4, 4, 1.0), (21, 27, -6, -1, 1.4), (21, 27, 1, 6, 0.8), (31, 41, -5, 5, 2.2), (7, 8, -6, 6, 0.5)):
        p += box(x0, x1, y0, y1, -0.01, h)
    if kind == "osfp":
        p += box(46, 62, -7, 7, -0.01, 2.6)
    return p


# ---------------------------------------------------------------- catalogue: name -> builder
PRINTED = {
    "adapter_plate": dr.adapter, "motor_clamp": dr.clamp, "block_spacer": dr.block_spacer, "clamp_jaw": dr.jaw, "knob_gear": dr.gear, "motor_pinion": dr.pinion,
    "switch_shim": dr.shim, "controller_box": dr.box_body, "switch_cover": dr.switch_cover, "pi_box": dr.pi_box, "pi_cover": dr.pi_cover,
    "sample_plate": st.sample_plate, "stand_base": st.stand_base, "tilt_rocker": st.rocker, "turntable": st.turntable, "rim_clamp": st.dog,
    "carrier_qsfp": lambda: st.carrier("qsfp"), "carrier_osfp": lambda: st.carrier("osfp"),
    "front_stop": st.front_stop, "carrier_board": st.carrier_board, "board_stop": st.board_stop, "board_jaw": st.jaw_board, "carrier_chip": st.carrier_chip}
IN = 25.4
BOUGHT = {
    "motor_nema11": motor, "pi4": pi4, "power_switch": power_switch, "cap_100u": lambda: cyl(4.0, 0, 11.5) + cyl(0.3, -1.8, 0.1, 1.75, 0) + cyl(0.3, -1.8, 0.1, -1.75, 0), "screw_m2.5x6": lambda: shcs(2.5, 6), "switch_ss5gl": switch, "tic_t500": tic,
    "screw_quarter20_5-8": lambda: shcs(6.35, 15.9), "washer_quarter": lambda: washer(7.9, 18.6, 1.65),
    "screw_m4x12": lambda: shcs(4, 12), "screw_m4x8": lambda: shcs(4, 8), "screw_m4x35": lambda: shcs(4, 35), "nut_m4": lambda: nut(4),
    "washer_m4": lambda: washer(4.3, 9, 0.8), "screw_m2.5x5": lambda: shcs(2.5, 5), "screw_m3x16": lambda: shcs(3, 16), "screw_m3x10": lambda: shcs(3, 10),
    "screw_m3x8": lambda: shcs(3, 8), "screw_m3x6": lambda: shcs(3, 6), "nut_m3": lambda: nut(3), "nut_m3_nyloc": lambda: hexagon(5.5, 0, 4.0) - cyl(1.5, -1, 5), "screw_m2x16": lambda: shcs(2, 16),
    "screw_m2x6": lambda: shcs(2, 6), "screw_m2x12": lambda: shcs(2, 12), "screw_m2x5": lambda: shcs(2, 5), "nut_m2": lambda: nut(2), "setscrew_m3x5": lambda: grub(3, 5, 1.5), "setscrew_m3x6": lambda: grub(3, 6, 1.5),
    "setscrew_m3x8": lambda: grub(3, 8, 1.5), "setscrew_m3x10": lambda: grub(3, 10, 1.5), "insert_m3": lambda: cyl(2.3, 0, 5.7) - cyl(1.5, -1, 7), "screw_m3x10_button": lambda: button(3, 10),
    "screw_m5x30_flat": lambda: csk(5, 30), "nut_m5_nyloc": lambda: hexagon(8, 0, 5) - cyl(2.5, -1, 6), "pin_4x40": lambda: cyl(2, 0, 40),
    "ball_4mm": lambda: __import__("build123d").Sphere(2), "spring_4x10": lambda: cyl(1.9, 0, 6.6) - cyl(1.4, -1, 9),
    "module_qsfpdd": lambda: module("qsfp"), "module_qsfpdd_board": lambda: module_board("qsfp"),
    "module_osfp": lambda: module("osfp"), "module_osfp_board": lambda: module_board("osfp")}

# ---------------------------------------------------------------- frames, 4x4, project coordinates
STEP = T(0, 0, t)                             # stage parts are built in project X, Y, with z from the stage underside
LOW = T(0, 0, Z_LOW) @ R((0, 0, 1), 90)       # (a, b, c) of the lower micrometer
UP = T(0, 0, Z_UP)
TH = np.degrees(np.arctan2(dr.MC, dr.MB))     # direction from the knob to the motor in (b, c)
OY = P.stand.offset_y
STAND = T(0, OY, Z_TOP) @ R((0, 0, 1), 90)     # x = toward the end that goes down = +Y
CAR = T(0, OY, Z_AX - TR.under_board) @ R((0, 0, 1), 90)
FLAT = T(0, 0, Z_TOP + 5.0) @ R((0, 0, 1), 90)


def basis(x, z, o):
    x, z = np.array(x, float), np.array(z, float)
    m = np.eye(4)
    m[:3, 0], m[:3, 2], m[:3, 1], m[:3, 3] = x, z, np.cross(z, x), o
    return m


ITEMS = []
METAL = {"steel": ("#b9bdc4", 1.0, 0.35), "alu": ("#23252a", 0.6, 0.45), "chrome": ("#d4d7dc", 1.0, 0.25), "plastic": ("#1c1d20", 0.0, 0.6),
         "print": ("#d5d8dd", 0.0, 0.75), "black": ("#2b2d31", 0.0, 0.85), "pcb": ("#8a1f24", 0.1, 0.6), "green": ("#1f5a3c", 0.1, 0.6),
         "brass": ("#b8973f", 1.0, 0.35), "nickel": ("#a9a69f", 0.9, 0.4)}


def add(pid, part, m, look, follows, setup, step, explode, name=None, kind=None, optional=False, cable=None):
    d = PR if part in PRINTED else BO
    col, metal, rough = METAL[look]
    e = {"id": pid, "name": name or part.replace("_", " "), "file": str((d / f"{part}.stl").relative_to(ROOT)), "kind": kind or ("printed" if part in PRINTED else "bought"),
         "color": col, "metal": metal, "rough": rough, "pos": [round(float(v), 4) for v in m[:3, 3]], "rot": [[round(float(v), 6) for v in r] for r in m[:3, :3]],
         "group": GROUP[0], "qty": 1, "follows": follows, "setup": setup, "step": step, "explode": [float(v) for v in explode]}
    if optional:
        e["optional"] = True
    if cable:
        e["cable_exit"] = [{"pos": [round(float(v), 2) for v in (m @ np.array([*q, 1]))[:3]], "dir": [round(float(v), 3) for v in m[:3, :3] @ np.array(w, float)]} for q, w in cable]
    ITEMS.append(e)


GROUP = ["adapter"]


def assembly():
    up = lambda x, y, z: T(x, y, z)  # noqa: E731
    GROUP[0] = "adapter"
    rows = [P.base_plate.hole_y[i] for i in P.adapter.rows]
    hx = P.base_plate.hole_x
    h = S.mount_pitch / 2
    add("adapter_plate", "adapter_plate", np.eye(4), "print", None, "both", 1, (0, 0, 90), "Adapter plate")
    n = 0
    for sx in (-1, 1):
        for y in rows:
            n += 1
            add(f"adapter_washer_{n}", "washer_quarter", up(sx * hx, y, P.adapter.land), "steel", None, "both", 1, (0, 0, 120), "1/4 in washer")
            add(f"adapter_screw_{n}", "screw_quarter20_5-8", up(sx * hx, y, P.adapter.land + 1.65), "steel", None, "both", 1, (0, 0, 150), "1/4-20 x 5/8 in screw")
    n = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            n += 1
            add(f"stage_nut_{n}", "nut_m4", up(sx * h, sy * h, 3.75) @ R((0, 0, 1), 45 * sx * sy), "steel", None, "both", 1, (-60 * sx, -60 * sy, 0), "M4 nut, slides in from the middle window")
            add(f"stage_screw_{n}", "screw_m4x12", up(sx * h, sy * h, t + S.mount_land), "steel", None, "both", 2, (0, 0, 130), "M4 x 12 screw")
    GROUP[0] = "stage"
    names = {"stage_lower": ("Stage, fixed plate", "alu", None), "stage_micrometer_y": ("Micrometer body, lower axis", "alu", None),
             "stage_sleeve_y": ("Micrometer sleeve with scale, lower axis", "chrome", None), "stage_sleeve_x": ("Micrometer sleeve with scale, upper axis", "chrome", "y"),
             "stage_lock_plate_y": ("Slotted plate of the travel lock, lower axis", "steel", None), "stage_lock_y": ("Travel lock knob, lower axis: keep it loose", "steel", "y"),
             "stage_lock_plate_x": ("Slotted plate of the travel lock, upper axis", "steel", "y"), "stage_lock_x": ("Travel lock knob, upper axis: keep it loose", "steel", "x"),
             "stage_middle": ("Stage, middle", "alu", "y"), "stage_micrometer_x": ("Micrometer body, upper axis", "alu", "y"),
             "stage_top": ("Stage, top plate", "alu", "x"), "stage_knob_y": ("Micrometer knob, lower axis", "chrome", "gear_y"),
             "stage_knob_x": ("Micrometer knob, upper axis", "chrome", "gear_x")}
    for k, (nm, look, f) in names.items():
        add(k, k, STEP, look, f, "both", 2, (0, 0, 110), nm)
    for ax, F, base, st0 in (("y", LOW, None, 3), ("x", UP, "y", 4)):
        GROUP[0] = f"drive_{ax}"
        A = lambda v: F[:3, :3] @ np.array(v, float)  # noqa: E731,B023
        out = lambda d, extra=(0, 0, 0): A((d, 0, 0)) + A(extra)  # noqa: E731,B023
        nm = "lower" if ax == "y" else "upper"
        C0 = F @ T(0, 0, C.floor_c)
        add(f"clamp_{ax}", "motor_clamp", C0, "print", base, "both", st0, out(110), f"Motor clamp, {nm} axis")
        add(f"motor_{ax}", "motor_nema11", F @ basis((0, 1, 0), (1, 0, 0), (C.plate_a[0], dr.MB, dr.MC)), "plastic", base, "both", st0, out(110, (-70, 0, 0)),
            f"NEMA 11 motor, {nm} axis", cable=[((0, 15.5, -46.5), (0, 1, 0))])
        for i, (sb, sc) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), 1):
            o = (C.plate_a[0] + 3.0, dr.MB + sb * M.hole_pitch / 2, dr.MC + sc * M.hole_pitch / 2)
            add(f"motor_{ax}_screw_{i}", "screw_m2.5x5", F @ T(*o) @ zto((1, 0, 0)), "steel", base, "both", st0, out(140), "M2.5 x 5 screw")
        x = np.array([0, np.cos(np.radians(TH)), np.sin(np.radians(TH))])
        add(f"pinion_{ax}", "motor_pinion", F @ basis(-x, (1, 0, 0), (D.pinion_a[0], dr.MB, dr.MC)), "print", f"pinion_{ax}", "both", st0, out(170), f"Long pinion, {nm} axis")
        g = F @ basis(-x, (1, 0, 0), (D.pinion_a[0] + dr.SCREW_Z, dr.MB, dr.MC))
        add(f"pinion_{ax}_setscrew", "setscrew_m3x6", g @ T(8.0, 0, 0) @ zto((1, 0, 0)), "steel", f"pinion_{ax}", "both", st0, out(170) + g[:3, 0] * 25, "M3 x 6 set screw")
        add(f"pinion_{ax}_nut", "nut_m3", g @ T(dr.NUT_X[1] - 2.41, 0, 0) @ zto((1, 0, 0)), "steel", f"pinion_{ax}", "both", st0, out(150), "M3 nut")
        jb, jc = dr.JAW_B, dr.JAW_SCREW[1]
        add(f"spacer_{ax}", "block_spacer", F @ basis((0, 1, 0), (1, 0, 0), (dr.GRIP[0], -C.wall_b, S.block_c[0])), "print", base, "both", st0, out(110, (0, 0, 40)), f"Block spacer, {nm} axis")
        add(f"jaw_{ax}", "clamp_jaw", F @ basis((1, 0, 0), (0, -1, 0), (dr.GRIP[0], jb, dr.JAW_C0)), "print", base, "both", st0, A((0, 60, 0)), f"Clamp jaw, {nm} axis")
        for i, a in enumerate(dr.JAW_SCREW[0], 1):
            add(f"jaw_{ax}_screw_{i}", "screw_m3x16", F @ T(a, jb, jc) @ zto((0, 1, 0)), "steel", base, "both", st0, A((0, 95, 0)), "M3 x 16 screw")
            add(f"jaw_{ax}_nut_{i}", "nut_m3", F @ T(a, dr.NUT_B, jc) @ zto((0, 1, 0), 30), "steel", base, "both", st0, out(110, (0, 0, -25)), "M3 nut")
        G = F @ basis(x, (-1, 0, 0), (D.gear_a[1], 0, 0))
        add(f"gear_{ax}", "knob_gear", G, "print", f"gear_{ax}", "both", st0, out(75), f"Knob gear, {nm} axis")
        zs = D.gear_a[1] - D.hub_a0 - 6.0
        add(f"gear_{ax}_screw", "screw_m3x10", G @ T(dr.SCREW_R, dr.SEAT, zs) @ zto((0, 1, 0)), "steel", f"gear_{ax}", "both", st0, out(75) + G[:3, :3] @ np.array([0, 40, 0]), "M3 x 10 screw")
        add(f"gear_{ax}_nut", "nut_m3", G @ T(dr.SCREW_R, dr.NUT_Y, zs) @ zto((0, 1, 0), 0), "steel", f"gear_{ax}", "both", st0, out(75) - G[:3, :3] @ np.array([0, 30, 0]), "M3 nut")
        top = dr.ARM_TOP + dr.SHIM
        add(f"switch_shim_{ax}", "switch_shim", F @ T(dr.HOLE_A, dr.SW_B1 - SW.body[0], dr.ARM_TOP), "print", base, "both", st0, A((0, 0, 45)), "Switch spacer")
        add(f"switch_{ax}", "switch_ss5gl", F @ basis((0, -1, 0), (0, 0, -1), (dr.HOLE_A + SW.hole_y, dr.SW_B1, top + SW.body[2])), "plastic", base, "both", st0, A((0, 0, 60)),
            f"Homing switch, {nm} axis", cable=[((10, -6.4, 3.2), (0, -1, 0))])
        for i, hx in enumerate(SW.hole_x, 1):
            b = dr.SW_B1 - hx
            add(f"switch_{ax}_screw_{i}", "screw_m2x16", F @ T(dr.HOLE_A, b, top + SW.body[2]), "steel", base, "both", st0, A((0, 0, 90)), "M2 x 16 screw")
            add(f"switch_{ax}_nut_{i}", "nut_m2", F @ T(dr.HOLE_A, b, C.floor_c + 0.25), "steel", base, "both", st0, A((0, 0, -25)), "M2 nut")
        low = dr.ARM_TOP + SW.boss
        add(f"switch_in_{ax}", "switch_ss5gl", F @ basis((0, -1, 0), (0, 0, 1), (dr.HOLE_IN - SW.hole_y, dr.SW_IN_B1, low)), "plastic", base, "both", st0, out(110, (0, 0, 35)),
            f"Inner end switch, {nm} axis", cable=[((10, -6.4, 3.2), (0, -1, 0))])
        for i, hx in enumerate(SW.hole_x, 1):
            b = dr.SW_IN_B1 - hx
            add(f"switch_in_{ax}_screw_{i}", "screw_m2x12", F @ T(dr.HOLE_IN, b, low + SW.body[2]), "steel", base, "both", st0, out(110, (0, 0, 60)), "M2 x 12 screw")
            add(f"switch_in_{ax}_nut_{i}", "nut_m2", F @ T(dr.HOLE_IN, b, C.floor_c + 1.05), "steel", base, "both", st0, out(110, (0, 0, -25)), "M2 nut")
    # controller
    GROUP[0] = "controller"
    ear_y = P.base_plate.hole_y[0]
    B = T(-P.base_plate.hole_x, ear_y, 0) @ basis((0, -1, 0), (0, 0, 1), (0, 0, 0)) @ T(-dr.EAR_X, -dr.EAR_Y, 0)
    off = np.array([-60.0, 0, 60])
    cab = [((23 + 26 * k, dr.BY + dr.BW, dr.BW + 18), (0, 1, 0)) for k in range(3)] + [((x0 + P.tic.board[0] - 7.6, -dr.BW, dr.BW + 7), (0, -1, 0)) for x0 in dr.BOARD_X]
    add("controller_box", "controller_box", B, "print", None, "both", 5, off, "Controller box", cable=cab)
    add("controller_washer", "washer_quarter", B @ T(dr.EAR_X, dr.EAR_Y, 6), "steel", None, "both", 5, off + [0, 0, 20], "1/4 in washer")
    add("controller_screw", "screw_quarter20_5-8", B @ T(dr.EAR_X, dr.EAR_Y, 7.65), "steel", None, "both", 5, off + [0, 0, 40], "1/4-20 x 5/8 in screw")
    for i, x0 in enumerate(dr.BOARD_X, 1):
        bm = B @ T(x0 + P.tic.board[0], dr.BOARD_Y + P.tic.board[1], dr.BW + 4) @ R((0, 0, 1), 180)
        add(f"tic_{i}", "tic_t500", bm, "pcb", None, "both", 5, off + [0, 0, 40], f"Pololu Tic T500, {'lower' if i == 1 else 'upper'} axis")
        for j, (hx, hy) in enumerate(P.tic.holes, 1):
            add(f"tic_{i}_screw_{j}", "screw_m2x6", bm @ T(hx, hy, P.tic.board[2]), "steel", None, "both", 5, off + [0, 0, 60], "M2 x 6 screw")
    for i, y in enumerate(dr.CAP_Y, 1):
        add(f"cap_{i}", "cap_100u", B @ T(dr.CAP_X, y, dr.BW + 4.0) @ zto((0, 1, 0), 90), "plastic", None, "both", 5, off + [0, 0, 40], f"Capacitor 100 uF 50 V, driver {i}")
    add("power_switch", "power_switch", B @ T(dr.SWITCH_X, *dr.SWITCH_YZ) @ basis((0, -1, 0), (-1, 0, 0), (0, 0, 0)), "chrome", None, "both", 5, off + [0, 0, 60], "24 V motor power switch, NKK S1A",
        cable=[((-9.5, 0, -23.7), (0, 0, -1)), ((9.5, 0, -23.7), (0, 0, -1))])
    add("switch_cover", "switch_cover", B @ T(0, 0, dr.BW + dr.BZ) @ T(0, dr.BY, 2.0) @ R((1, 0, 0), 180), "print", None, "both", 5, off + [0, 0, 90], "Cover of the switch end")
    for i, (x, y) in enumerate(dr.SWITCH_COVER, 1):
        add(f"switch_cover_screw_{i}", "screw_m2.5x6", B @ T(x, y, dr.BW + dr.BZ + 2.0), "steel", None, "both", 5, off + [0, 0, 110], "M2.5 x 6 screw")
    pi_items(B @ T(0, 0, dr.BW + dr.BZ), "", None, off, lambda *a: add(*a[:5], "both", 5, *a[5:]))
    for i, (x, y) in enumerate(dr.LID_HOLES, 1):
        add(f"lid_screw_{i}", "screw_m3x8", B @ T(x, y, dr.BW + dr.BZ + 2.4), "steel", None, "both", 5, off + [0, 0, 120], "M3 x 8 screw")
        add(f"lid_insert_{i}", "insert_m3", B @ T(x, y, dr.BW + dr.BZ - 5.8), "brass", None, "both", 5, off, "M3 heat-set insert")
    # flat plate for the 10x
    GROUP[0] = "flat"
    q, q4 = P.stand.axis_h, S.top_m4_pitch / 2
    SP = T(0, 0, Z_TOP) @ R((0, 0, 1), 90)
    add("sample_plate", "sample_plate", SP, "print", "x", "10x", 6, (0, 0, 60), "Sample plate")
    n = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            n += 1
            add(f"sample_plate_screw_{n}", "screw_m4x8", up(sx * q4, sy * q4, Z_TOP + 3.5), "steel", "x", "10x", 6, (0, 0, 90), "M4 x 8 screw")
    for i, u in enumerate((-st.SET_U, st.SET_U), 1):
        add(f"sample_plate_lock_nut_{i}", "nut_m3_nyloc", SP @ T(u, st.NUT_Y[1] - 4.02, 5 + st.SET_Z) @ zto((0, 1, 0), 90), "steel", "x", "10x", 6, (0, 0, 85), "M3 lock nut")
        add(f"sample_plate_setscrew_{i}", "setscrew_m3x10", SP @ T(u, 26.25, 5 + st.SET_Z) @ zto((0, 1, 0)), "steel", "x", "10x", 6, SP[:3, :3] @ np.array([0, 30, 0]), "M3 x 10 set screw")
    carrier_items("qsfp", FLAT, "slide_flat", "10x", 7, "QSFP")
    add("carrier_chip", "carrier_chip", FLAT, "print", "slide_flat", "10x", 7, (0, 110, 0), "Carrier for a bare chip", optional=True)
    add("carrier_board", "carrier_board", FLAT, "print", "slide_flat", "10x", 7, (0, 110, 0), "Carrier for a bare board", optional=True)
    add("board_jaw", "board_jaw", FLAT @ T(st.JX, st.FIX_Y - 20.0, st.BT), "print", "slide_flat", "10x", 7, (0, 110, 25), "Sliding board jaw", optional=True)
    for i, x in enumerate((-14, 14), 1):
        add(f"board_jaw_screw_{i}", "screw_m3x6", FLAT @ T(st.JX + x, st.FIX_Y - 20 - st.JAW_D / 2, st.BT + 1.5), "steel", "slide_flat", "10x", 7, (0, 110, 45), "M3 x 6 screw", optional=True)
        add(f"board_jaw_nut_{i}", "nut_m3", FLAT @ T(st.JX + x, st.FIX_Y - 20 - st.JAW_D / 2, 0.25) @ R((0, 0, 1), 30), "steel", "slide_flat", "10x", 7, (0, 110, -10), "M3 nut", optional=True)
    xr = st.JX + st.JAW_L / 2 - BOARD_L
    add("board_stop", "board_stop", FLAT @ T(xr, 0, st.BT), "print", "slide_flat", "10x", 7, (0, 110, 25), "Rear stop for the board", optional=True)
    for i, y in enumerate(st.STOP_Y, 1):
        add(f"board_stop_screw_{i}", "screw_m2x6", FLAT @ T(xr - 3.2, y, st.BT + 2.0), "steel", "slide_flat", "10x", 7, (0, 110, 45), "M2 x 6 screw", optional=True)
        add(f"board_stop_nut_{i}", "nut_m2", FLAT @ T(xr - 3.2, y, 1.05), "steel", "slide_flat", "10x", 7, (0, 110, -10), "M2 nut", optional=True)
    # module stand for the MP-E
    GROUP[0] = "stand"
    add("stand_base", "stand_base", STAND, "black", "x", "mpe", 6, (0, 0, 60), "Stand base")
    n = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            n += 1
            add(f"stand_base_screw_{n}", "screw_m4x8", up(sx * q4, sy * q4, Z_TOP + 3.5), "steel", "x", "mpe", 6, (0, 0, 100), "M4 x 8 screw")
    RK = STAND @ T(0, 0, q - st.TOP) @ R((1, 0, 0), 180)
    add("tilt_rocker", "tilt_rocker", RK, "black", "tilt", "mpe", 7, (0, 0, 90), "Tilting plate")
    y1 = P.stand.rocker_t / 2 + P.stand.side_gap + P.stand.cheek_t
    for i, a in enumerate(P.stand.bolt_angles, 1):
        o = (P.stand.slot_r * np.sin(np.radians(a)), y1 + 0.8, q - P.stand.slot_r * np.cos(np.radians(a)))
        side = STAND[:3, :3] @ np.array([0, 1.0, 0])
        add(f"tilt_washer_{i}", "washer_m4", STAND @ T(o[0], y1, o[2]) @ zto((0, 1, 0)), "steel", "x", "mpe", 7, side * 50, "M4 washer")
        add(f"tilt_screw_{i}", "screw_m4x35", STAND @ T(*o) @ zto((0, 1, 0)), "steel", "x", "mpe", 7, side * 75, "M4 x 35 screw, tilt lock")
        add(f"tilt_nut_{i}", "nut_m4", STAND @ T(o[0], -y1 + 0.15, o[2]) @ zto((0, 1, 0)), "steel", "x", "mpe", 7, side * -40, "M4 nut")
    a = np.radians(P.stand.pin_angle)
    add("tilt_pin", "pin_4x40", STAND @ T(P.stand.pin_r * np.sin(a), -y1 + 1, q - P.stand.pin_r * np.cos(a)) @ zto((0, 1, 0)), "steel", "x", "mpe", 7, side * 60, "4 x 40 dowel pin, tilt stop")
    PT = STAND @ T(0, 0, q - st.TOP)                                       # tilt plate top
    add("detent_spring", "spring_4x10", PT @ T(st.BALL_R, 0, -9.7), "steel", "tilt", "mpe", 8, (0, 0, 20), "Compression spring")
    add("detent_ball", "ball_4mm", PT @ T(st.BALL_R, 0, -1.05), "steel", "tilt", "mpe", 8, (0, 0, 35), "4 mm steel ball")
    TT = PT @ T(0, 0, st.GAP)
    add("turntable", "turntable", TT, "black", "turn", "mpe", 8, (0, 0, 60), "Turntable")
    add("turntable_screw", "screw_m5x30_flat", TT @ T(0, 0, st.DISC_T - 0.1), "steel", "tilt", "mpe", 8, (0, 0, 90), "M5 x 30 flat head screw")
    add("turntable_nut", "nut_m5_nyloc", PT @ T(0, 0, -st.NUT5[1] + 0.1) @ R((0, 0, 1), 30), "steel", "tilt", "mpe", 8, STAND[:3, :3] @ np.array([0, 40.0, 0]), "M5 lock nut")
    for i, (r, ang) in enumerate(st.DOG, 1):
        dm = PT @ R((0, 0, 1), ang) @ T(r, 0, st.LEDGE_Z + st.GAP + 2.0) @ basis((-1, 0, 0), (0, 0, -1), (0, 0, 0))
        add(f"rim_clamp_{i}", "rim_clamp", dm, "black", "tilt", "mpe", 8, (0, 0, 75), "Rim clamp")
        add(f"rim_clamp_screw_{i}", "screw_m3x10_button", PT @ R((0, 0, 1), ang) @ T(r, 0, st.LEDGE_Z + st.GAP + 2.0), "steel", "tilt", "mpe", 8, (0, 0, 95), "M3 x 10 button head screw")
        xn, yn = r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang))
        add(f"rim_clamp_nut_{i}", "nut_m3", PT @ T(xn, yn, -5.5), "steel", "tilt", "mpe", 8, (0, 0, -20), "M3 nut")
    add("turntable_lock_nut", "nut_m3_nyloc", TT @ T(st.SET_U, st.NUT_Y[1] - 4.02, st.DISC_T + st.SET_Z) @ zto((0, 1, 0), 90), "steel", "turn", "mpe", 8, (0, 0, 85), "M3 lock nut")
    add("turntable_setscrew", "setscrew_m3x8", TT @ T(st.SET_U, 24.25, st.DISC_T + st.SET_Z) @ zto((0, 1, 0)), "steel", "turn", "mpe", 8, side * 40, "M3 x 8 set screw")
    carrier_items("osfp", CAR, "slide", "mpe", 9, "OSFP")


def pi_items(F, pre, follows, off, put):
    """Tray, Pi, cover and their screws on top of a controller box whose rim is the frame F. Shared with the motorized version."""
    o = np.array(off, float)
    ports = [((dr.PI_AT[0] + 88, dr.PI_AT[1] + y, dr.PI_Z + z), (1, 0, 0)) for y in (9, 27) for z in (4, 12)] + [((dr.PI_AT[0] + 11.2, dr.PI_AT[1] - 1.3, dr.PI_Z + 1.6), (0, -1, 0))]
    put(pre + "pi_box", "pi_box", F, "print", follows, o + [0, 0, 80], "Raspberry Pi tray, closes the controller box")
    put(pre + "pi_board", "pi4", F @ T(*dr.PI_AT, dr.BW + dr.PI_UP), "green", follows, o + [0, 0, 150], "Raspberry Pi 4 Model B")
    ITEMS_OF(put)[-1]["cable_exit"] = [{"pos": [round(float(v), 2) for v in (F @ np.array([*q, 1]))[:3]], "dir": [round(float(v), 3) for v in F[:3, :3] @ np.array(w, float)]} for q, w in ports]
    for i, (x, y) in enumerate(dr.PI.holes, 1):
        put(f"{pre}pi_screw_{i}", "screw_m2.5x6", F @ T(dr.PI_AT[0] + x, dr.PI_AT[1] + y, dr.PI_Z), "steel", follows, o + [0, 0, 175], "M2.5 x 6 screw")
    put(pre + "pi_cover", "pi_cover", F @ T(0, 0, dr.PI_H), "print", follows, o + [0, 0, 200], "Raspberry Pi cover")
    for i, (x, y) in enumerate(dr.COVER, 1):
        side = F[:3, :3] @ np.array([-25.0, 0, 0] if i < 3 else [0, -25.0, 0])
        put(f"{pre}pi_cover_nut_{i}", "nut_m3", F @ T(x, y, dr.PI_H - 6.42) @ R((0, 0, 1), 0 if i < 3 else 30), "steel", follows, o + [0, 0, 80] + side, "M3 nut")
        put(f"{pre}pi_cover_screw_{i}", "screw_m3x10", F @ T(x, y, dr.PI_H + 2.0), "steel", follows, o + [0, 0, 225], "M3 x 10 screw")


def ITEMS_OF(put):
    return getattr(put, "items", ITEMS)


BOARD_L = 62.0   # example bare board, 20 wide


def carrier_items(kind, F, follows, setup, step, label):
    look = "print" if setup == "10x" else "black"
    add(f"carrier_{kind}", f"carrier_{kind}", F, look, follows, setup, step, (0, 120, 0), f"Module carrier, {label}")
    mod = {"qsfp": "module_qsfpdd", "osfp": "module_osfp"}[kind]
    mm = F @ T(-st.CAR_MID[kind] + 0.02, 0, TR.under_board)
    add(mod, mod, mm, "nickel", follows, setup, step, (0, 120, 45), f"Opened {label} module, simplified", kind="existing")
    add(mod + "_board", mod + "_board", mm, "green", follows, setup, step, (0, 120, 60), "Module board, simplified", kind="existing")
    q, fs = P[kind], P.front_stop
    front = q.overall - q.rear - st.CAR_MID[kind] + 0.05
    fz = max(TR.under_board - q.board_top - q.step - 0.8, TR.taper_h)
    long = kind == "qsfp"
    add(f"front_stop_{kind}", "front_stop", F @ T(front, 0, fz), look, follows, setup, step, (0, 150, 30), f"Front stop, {label}")
    for i, y in enumerate((-fs.screw_y, fs.screw_y), 1):
        add(f"front_stop_{kind}_screw_{i}", "screw_m2x6" if long else "screw_m2x5", F @ T(front + fs.screw_x, y, fz + st.STOP_SEAT), "steel", follows, setup, step, (0, 150, 50), f"M2 x {6 if long else 5} screw")
        add(f"front_stop_{kind}_nut_{i}", "nut_m2", F @ T(front + fs.screw_x, y, st.nut_deep(fz) - 1.65), "steel", follows, setup, step, (0, 150, -20), "M2 nut")


def motions():
    r = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
    out = {"units": "mm, deg", "note": "Apply a part's own motion first, then its parent, up to the root. Axes and points are in the home pose. "
           "turn rides on tilt (not the other way round): the camera looks straight down, so only turning on top of the tilt changes the view.",
           "motions": {
               "y": {"type": "linear", "axis": [0, 1, 0], "point": [0, 0, Z_LOW], "range": [-S.travel_half, S.travel_half], "home": 0, "parent": None, "what": "lower stage axis"},
               "x": {"type": "linear", "axis": [1, 0, 0], "point": [0, 0, Z_UP], "range": [-S.travel_half, S.travel_half], "home": 0, "parent": "y", "what": "upper stage axis"},
               "tilt": {"type": "rotary", "axis": r(STAND[:3, 1]), "point": [0, OY, Z_AX], "range": [0, P.stand.tilts[-1]], "stops": P.stand.tilts, "home": 0, "parent": "x", "setup": "mpe"},
               "turn": {"type": "rotary", "axis": [0, 0, 1], "point": [0, OY, Z_AX], "range": [0, 360], "stops": [45 * i for i in range(8)], "home": 0, "parent": "tilt", "setup": "mpe"},
               "slide": {"type": "linear", "axis": [0, 1, 0], "point": [0, OY, Z_AX], "range": [-37, 37], "home": 0, "parent": "turn", "setup": "mpe"},
               "slide_flat": {"type": "linear", "axis": [0, 1, 0], "point": [0, 0, Z_TOP + 15], "range": [-37, 37], "home": 0, "parent": "x", "setup": "10x"}}}
    k = 360 / D.pitch_mm_per_turn
    for ax, F, par in (("y", LOW, None), ("x", UP, "y")):
        pt = (F @ np.array([D.gear_a[0], 0, 0, 1]))[:3]
        pp = (F @ np.array([D.gear_a[0], dr.MB, dr.MC, 1]))[:3]
        out["motions"][f"gear_{ax}"] = {"type": "rotary", "axis": r(F[:3, 0]), "point": r(pt), "driver": ax, "deg_per_mm": k, "home": 0, "parent": ax,
                                        "what": "knob, gear: turns and moves with the stage"}
        out["motions"][f"pinion_{ax}"] = {"type": "rotary", "axis": r(F[:3, 0]), "point": r(pp), "driver": ax, "deg_per_mm": -k * D.gear_ratio, "home": 0, "parent": par, "what": "motor shaft"}
    out["gears"] = {"teeth": [D.z_gear, D.z_pinion], "module": D.module, "ratio_pinion_to_gear": -D.gear_ratio, "mm_per_knob_turn": D.pitch_mm_per_turn,
                    "mm_per_knob_turn_basis": "vendor page", "sign": "looking along +axis (outward), positive deg moves the stage outward; right-hand micrometer thread assumed"}
    out["homing"] = {"trips_at_mm_from_mid": SW.trip_at, "direction": "+axis (micrometer drawn back)", "inner_switch_trips_at_mm_from_mid": -SW.trip_at}
    return out


def sequence():
    """Assembly order. Each entry: ids move by -move from (assembled position + move) to the assembled position.
    pose = stage position while the entry is done. bench = built away from the machine; those ids then travel together in the entry that lists them again with "carry": true."""
    ids = [i["id"] for i in ITEMS]
    pick = lambda *k: [i for i in ids if any(i == q or i.startswith(q + "_") and q.endswith(("screw", "nut", "washer", "insert", "setscrew")) for q in k)]  # noqa: E731
    out = []

    def go(text, ids_, move, setup="both", bench=False, carry=False):
        assert ids_, text
        out.append({"n": len(out) + 1, "text": text, "ids": ids_, "move": [round(float(v), 3) for v in move], "setup": setup, "bench": bench, "carry": carry})

    def load_carrier(kind, mod, setup):
        go("Slide the opened module onto its carrier from the front, rear lip under the bridge", [mod, mod + "_board"], (0, 90, 0), setup, bench=True)
        go("Front stop against the module front, two M2 screws from above", [f"front_stop_{kind}", *pick(f"front_stop_{kind}_screw")], (0, 0, 40), setup, bench=True)
        go("Two M2 nuts from below, tighten", pick(f"front_stop_{kind}_nut"), (0, 0, -20), setup, bench=True)

    for n, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), 1):
        go(f"Slide M4 nut {n} from the middle window into its slot until it drops into the seat", [f"stage_nut_{n}"], (-20 * sx, -20 * sy, 0), bench=True)
    go("Lay the adapter plate on the base plate", ["adapter_plate", *pick("stage_nut")], (0, 0, 90), carry=True)
    go("Bolt it to four threaded holes, washers under the heads, slots centered", pick("adapter_washer", "adapter_screw"), (0, 0, 60))
    go("Set the stage on the adapter plate, lower micrometer toward you", [i for i in ids if i.startswith("stage_") and "screw" not in i and "nut" not in i], (0, 0, 90))
    go("Wind the lower axis fully in: two M4 screws at the front are open from above", ["stage_screw_2", "stage_screw_4"], (0, 0, 60))
    out[-1]["pose"] = {"y": -S.travel_half}
    go("Wind it fully out: the two at the back", ["stage_screw_1", "stage_screw_3"], (0, 0, 60))
    out[-1]["pose"] = {"y": S.travel_half}
    for ax, F, nm in (("y", LOW, "lower"), ("x", UP, "upper")):
        A = lambda *v: F[:3, :3] @ np.array(v, float)  # noqa: E731,B023
        go(f"Slide a motor into the clamp from the stage side, {nm} axis", [f"motor_{ax}"], A(-70, 0, 0), bench=True)
        go("Four M2.5 screws", pick(f"motor_{ax}_screw"), A(60, 0, 0), bench=True)
        go("M3 nut into the pinion, push it on the shaft, set screw on the flat", [f"pinion_{ax}", f"pinion_{ax}_setscrew", f"pinion_{ax}_nut"], A(60, 0, 0), bench=True)
        go("Two M3 nuts up into the clamp", pick(f"jaw_{ax}_nut"), A(0, 0, -30), bench=True)
        go("Inner end switch on its seat, two M2 screws from above", [f"switch_in_{ax}", *pick(f"switch_in_{ax}_screw")], A(0, 0, 45), bench=True)
        go("Two M2 nuts from below", pick(f"switch_in_{ax}_nut"), A(0, 0, -20), bench=True)
        go("Hang the block spacer on the wall of the clamp", [f"spacer_{ax}"], A(0, 0, 40), bench=True)
        go(f"Slide the clamp over the {nm} micrometer until its lip meets the block",
           [f"clamp_{ax}", f"spacer_{ax}", f"motor_{ax}", *pick(f"motor_{ax}_screw"), f"pinion_{ax}", f"pinion_{ax}_setscrew", f"pinion_{ax}_nut", *pick(f"jaw_{ax}_nut"), f"switch_in_{ax}", *pick(f"switch_in_{ax}_screw", f"switch_in_{ax}_nut")], A(110, 0, 0), carry=True)
        go("Clamp jaw and two M3 screws", [f"jaw_{ax}", *pick(f"jaw_{ax}_screw")], A(0, 45, 0))
        go("Slide the gear over the knob into the pinion, tighten its screw", [f"gear_{ax}", f"gear_{ax}_screw", f"gear_{ax}_nut"], A(60, 0, 0))
        go("Spacer and homing switch, two M2 screws from above. Set both switches so that they click before the end of travel, and never wind the stage past the click by hand: at the very end the gear is 0.1 mm from the switch body", [f"switch_shim_{ax}", f"switch_{ax}", *pick(f"switch_{ax}_screw")], A(0, 0, 45))
        go("Two M2 nuts from below", pick(f"switch_{ax}_nut"), A(0, 0, -20))
    go("Two controller boards into the box", ["tic_1", "tic_2", *pick("tic_1_screw", "tic_2_screw")], (0, 0, 45), bench=True)
    go("Two capacitors between the ribs, leads into the motor power terminals of the two boards, stripe to GND", ["cap_1", "cap_2"], (0, 0, 45), bench=True)
    go("24 V switch into the front end from above, nut tight on the panel", ["power_switch"], (0, 0, 50), bench=True)
    go("Its cover, two M2.5 screws", ["switch_cover", *pick("switch_cover_screw")], (0, 0, 45), bench=True)
    go("Heat-set inserts into the box", pick("lid_insert"), (0, 0, 45), bench=True)
    go("The Raspberry Pi tray closes the box, three M3 screws", ["pi_box", *pick("lid_screw")], (0, 0, 45), bench=True)
    go("Three M3 nuts into the tray, two from the card end", ["pi_cover_nut_1", "pi_cover_nut_2"], (0, 20, 0), bench=True)
    go("One from the power side", ["pi_cover_nut_3"], (-20, 0, 0), bench=True)
    go("Raspberry Pi, four M2.5 screws", ["pi_board", *pick("pi_screw")], (0, 0, 60), bench=True)
    go("Cover, three M3 screws", ["pi_cover", *pick("pi_cover_screw")], (0, 0, 60), bench=True)
    go("Bolt the box to the free threaded hole at the front right", ["controller_box", "tic_1", "tic_2", "cap_1", "cap_2", *pick("tic_1_screw", "tic_2_screw", "lid_insert", "lid_screw", "pi_screw", "pi_cover_screw", "pi_cover_nut", "switch_cover_screw"), "pi_box", "pi_board", "pi_cover", "power_switch", "switch_cover"], (0, 0, 70), carry=True)
    go("1/4 in screw and washer", ["controller_washer", "controller_screw"], (0, 0, 50))
    go("For the 10x: sample plate, four M4 screws", ["sample_plate", *pick("sample_plate_lock_nut"), *pick("sample_plate_screw")], (0, 0, 60), "10x")
    load_carrier("qsfp", "module_qsfpdd", "10x")
    go("Slide the carrier into the rails", ["carrier_qsfp", "module_qsfpdd", "module_qsfpdd_board", "front_stop_qsfp", *pick("front_stop_qsfp_screw", "front_stop_qsfp_nut")], (0, 110, 0), "10x", carry=True)
    go("Set screws", pick("sample_plate_setscrew"), (-30, 0, 0), "10x")
    go("For the MP-E: stand base, four M4 screws, slots centered", ["stand_base", *pick("stand_base_screw")], (0, 0, 60), "mpe")
    go("Lock nut into the side slot of the tilting plate", ["turntable_nut"], (-40, 0, 0), "mpe", bench=True)
    go("Lower the tilting plate between the cheeks", ["tilt_rocker", "turntable_nut"], (0, 0, 70), "mpe", carry=True)
    go("Two M4 screws through the arc slot", pick("tilt_screw", "tilt_washer"), (-60, 0, 0), "mpe")
    go("Their nuts from the other side", pick("tilt_nut"), (40, 0, 0), "mpe")
    go("Stop pin: 0, 35, 45 or 55 degrees", ["tilt_pin"], (-60, 0, 0), "mpe")
    go("Spring and ball", ["detent_spring", "detent_ball"], (0, 0, 40), "mpe")
    go("Turntable and its M5 screw", ["turntable", "turntable_lock_nut", "turntable_screw"], (0, 0, 60), "mpe")
    go("Two rim clamps, nuts from below", ["rim_clamp_1", "rim_clamp_2", *pick("rim_clamp_screw")], (0, 0, 50), "mpe")
    go("Rim clamp nuts", pick("rim_clamp_nut"), (0, 0, -15), "mpe")
    load_carrier("osfp", "module_osfp", "mpe")
    go("Slide the carrier with the module into the turntable", ["carrier_osfp", "module_osfp", "module_osfp_board", "front_stop_osfp", *pick("front_stop_osfp_screw", "front_stop_osfp_nut")], (0, 130, 0), "mpe", carry=True)
    go("Set screw", ["turntable_setscrew"], (-25, 0, 0), "mpe")
    left = {i["id"] for i in ITEMS if not i.get("optional")} - {q for e in out for q in e["ids"]}
    assert not left, left
    return out


def main():
    names = sys.argv[1:]
    for d in (PR, BO):
        d.mkdir(parents=True, exist_ok=True)
    todo = {**PRINTED, **BOUGHT}
    stage = None
    for n in [*todo, *STAGE_PARTS]:
        d = PR if n in PRINTED else BO
        if names and n not in names:
            continue
        if n.startswith("stage_"):
            stage = stage or stage_solids()
            p = stage[n]
        else:
            p = todo[n]()
        if not isinstance(p, Part):
            p = Part(p.wrapped) if hasattr(p, "wrapped") else Part(Compound(children=list(p)).wrapped)
        if n in PRINTED:
            assert len(p.solids()) == 1, f"{n}: {len(p.solids())} solids"
            export_step(p, str(d / f"{n}.step"))
        f = d / f"{n}.stl"
        export_stl(p, str(f), tolerance=0.04 if n in PRINTED else 0.08, angular_tolerance=0.35 if n.startswith("stage_") else 0.25)
        m = trimesh.load(f, process=False)                    # drop zero-area triangles left at sphere poles
        m.merge_vertices(digits_vertex=4)
        m.update_faces(m.nondegenerate_faces())
        m.export(f)
        b = p.bounding_box()
        print(f"{n:22s} solids {len(p.solids())} size {b.size.X:.1f} x {b.size.Y:.1f} x {b.size.Z:.1f} zmin {b.min.Z:.2f} vol {p.volume / 1000:.1f} cm3")
    assembly()
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))
    (ROOT / "cad/manifest_printed.json").write_text(json.dumps(ITEMS, indent=1))
    (ROOT / "cad/motions.json").write_text(json.dumps({**motions(), "sequence": sequence()}, indent=1))
    print(len(ITEMS), "manifest entries")


if __name__ == "__main__":
    main()
