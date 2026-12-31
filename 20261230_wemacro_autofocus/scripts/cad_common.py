"""Shared CAD helpers: parameters, gear profile, simple fasteners. mm, deg."""
import math
from pathlib import Path

import numpy as np
import yaml
from build123d import (
    Align,
    Axis,
    Box,
    Cone,
    Cylinder,
    Face,
    GeomType,
    Location,
    Part,
    Plane,
    Polygon,
    Pos,
    Rot,
    Solid,
    Wire,
    chamfer,
    extrude,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = yaml.safe_load((ROOT / "config/params.yaml").read_text())


class NS(dict):
    __getattr__ = dict.__getitem__


P = NS({k: NS({n: e["v"] for n, e in sec.items()}) for k, sec in RAW.items()})
MIN = (Align.CENTER, Align.CENTER, Align.MIN)


def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def cyl(r, z0, z1, x=0, y=0):
    return Pos(x, y, z0) * Cylinder(r, z1 - z0, align=MIN)


def cylx(r, x0, x1, y=0, z=0):
    return Pos(x0, y, z) * Rot(0, 90, 0) * Cylinder(r, x1 - x0, align=MIN)


def cyly(r, y0, y1, x=0, z=0):
    return Pos(x, y0, z) * Rot(-90, 0, 0) * Cylinder(r, y1 - y0, align=MIN)


def prism(pts, z0, z1):
    """Polygon in XY, extruded in Z."""
    w = Wire.make_polygon([(x, y, z0) for x, y in pts], close=True)
    return Part(Solid.extrude(Face(w), (0, 0, z1 - z0)).wrapped)


def prism_x(pts, x0, x1):
    """Polygon in (y, z), extruded along X."""
    w = Wire.make_polygon([(x0, y, z) for y, z in pts], close=True)
    return Part(Solid.extrude(Face(w), (x1 - x0, 0, 0)).wrapped)


def prism_y(pts, y0, y1):
    """Polygon in (x, z), extruded along Y."""
    w = Wire.make_polygon([(x, y0, z) for x, z in pts], close=True)
    return Part(Solid.extrude(Face(w), (0, y1 - y0, 0)).wrapped)


def hexagon(af, z0, z1, x=0, y=0, a0=0):
    r = af / math.sqrt(3)
    return prism([(x + r * math.cos(math.radians(a0 + 60 * i)), y + r * math.sin(math.radians(a0 + 60 * i))) for i in range(6)], z0, z1)


def slot(w, length, z0, z1, x=0, y=0, along="x"):
    """Rounded slot; length = distance between the end-circle centers."""
    h = length / 2
    if along == "x":
        return cyl(w / 2, z0, z1, x - h, y) + cyl(w / 2, z0, z1, x + h, y) + box(x - h, x + h, y - w / 2, y + w / 2, z0, z1)
    return cyl(w / 2, z0, z1, x, y - h) + cyl(w / 2, z0, z1, x, y + h) + box(x - w / 2, x + w / 2, y - h, y + h, z0, z1)


# ---------------------------------------------------------------- gears
def gear_pts(z, m, alpha, thin, n=7):
    """Involute spur gear outline, tooth centered on angle 0. thin = tooth thickness taken off at the pitch circle."""
    a = math.radians(alpha)
    rp, rb, ra, rf = m * z / 2, m * z / 2 * math.cos(a), m * z / 2 + m, m * z / 2 - 1.25 * m
    inv = lambda t: math.tan(t) - t  # noqa: E731
    half = (math.pi * m / 2 - thin) / (2 * rp)
    flank = []
    for i in range(n):
        r = max(rb, rf) + (ra - max(rb, rf)) * i / (n - 1)
        flank.append((r, half + inv(a) - inv(math.acos(min(1, rb / r)))))
    if rf < rb:
        flank.insert(0, (rf, flank[0][1]))
    pts = []
    for k in range(z):
        c = 2 * math.pi * k / z
        for r, t in flank:
            pts.append((r * math.cos(c - t), r * math.sin(c - t)))
        pts.append((ra * math.cos(c), ra * math.sin(c)))
        for r, t in reversed(flank):
            pts.append((r * math.cos(c + t), r * math.sin(c + t)))
        pts.append((rf * math.cos(c + math.pi / z), rf * math.sin(c + math.pi / z)))
    return pts


# ---------------------------------------------------------------- fasteners: seat of the head at z = 0, shank down
SCREW = {  # d: head d, head h, key; ISO 4762
    2.5: (4.5, 2.5, 2.0), 2: (3.8, 2.0, 1.5), 3: (5.5, 3.0, 2.5), 4: (7.0, 4.0, 3.0), 6.35: (9.52, 6.35, 4.76)}
NUT = {2: (4.0, 1.6), 3: (5.5, 2.4), 4: (7.0, 3.2)}  # ISO 4032 / 4032 / 4032: across flats, height


def shcs(d, length):
    hd, hh, key = SCREW[d]
    return cyl(d / 2, -length, 0) + cyl(hd / 2, 0, hh) - hexagon(key, hh * 0.45, hh + 1)


def button(d=3, length=10):  # ISO 7380: M3 head 5.7 x 1.65, key 2
    return cyl(d / 2, -length, 0) + Pos(0, 0, 0) * Cone(2.85, 1.7, 1.65, align=MIN) - hexagon(2.0, 0.6, 2)


def csk(d=5, length=25):  # ISO 10642 M5: head 10, 90 deg; z = 0 is the top face here
    return Pos(0, 0, -2.5) * Cone(2.5, 5.0, 2.5, align=MIN) + cyl(d / 2, -length, -2.4) - hexagon(3, -1.6, 1)


def grub(d, length, key):
    return cyl(d / 2, -length, 0) - hexagon(key, -length * 0.45, 1)


def nut(d):
    af, h = NUT[d]
    return hexagon(af, 0, h) - cyl(d / 2, -1, h + 1)


def washer(di, do, t):
    return cyl(do / 2, 0, t) - cyl(di / 2, -1, t + 1)


# ---------------------------------------------------------------- transforms
def T(x=0, y=0, z=0):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return m


def R(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + s * k + (1 - c) * k @ k
    return m


def about(point, axis, deg):
    return T(*point) @ R(axis, deg) @ T(*(-np.asarray(point, float)))


def zto(vec, spin=0):
    """Rotation that sends local +z to vec, after a spin about local z."""
    v = np.asarray(vec, float) / np.linalg.norm(vec)
    z = np.array([0, 0, 1.0])
    ax = np.cross(z, v)
    if np.linalg.norm(ax) < 1e-9:
        base = np.eye(4) if v[2] > 0 else R((1, 0, 0), 180)
    else:
        base = R(ax, math.degrees(math.acos(np.clip(v @ z, -1, 1))))
    return base @ R((0, 0, 1), spin)


__all__ = [n for n in dir() if not n.startswith("__")]
