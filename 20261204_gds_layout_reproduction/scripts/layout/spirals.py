"""spirals part of the layout. Owner: spirals subagent. Coordinates in image px (see common.py).

Three double (interleaved Archimedean) spirals with an S-bend at the centre, plus
their two leads up to the coupler row.

Geometry convention (image px, y down): screen angle t is measured from +x and
grows clockwise on screen. Arm A starts at the inner radius at angle t_a0 and
winds outward counter-clockwise (t decreasing); arm B is arm A rotated by 180 deg.
One arm turn adds `pitch` (= 2 x the visible ring spacing) to the radius.
Going inward along either arm is therefore clockwise on screen, as in the image.

Path order per spiral: lead A (reversed) -> arm A inward -> S-bend -> arm B outward -> lead B.
"""

from __future__ import annotations

import numpy as np

import gdsfactory as gf

from .common import LAYER, L, pts

# The inter-stage diagonals (rim of each spiral -> previous coupler stage, or the
# vertical at x ~ 144 px for spiral 1) are drawn by waveguides.py (DRAW_DIAGONALS).
# Arm A always ends at the rim seam point (first knot of lead_a); set this True only
# if waveguides.py stops drawing them, to add this module's own copy (knots in diag).
DRAW_DIAGONAL_LEADS = False

# Per-spiral parameters (image px, degrees). Measured from the micrograph.
#   c: ring centre (px); ay: vertical/horizontal aspect of the rings as they appear in
#       the micrograph (the image is ~8 % taller than wide here; all radii below are
#       horizontal px, vertical extent = ay x radius)
#   r_in: centreline radius of the innermost ring (both arms start there)
#   pitch: radial growth per arm turn (visible ring spacing = pitch / 2)
#   t_a0: screen angle where arm A meets the S-bend (-90 = top)
#   u_a, u_b: arm length in turns
#   s_c, s_bx, s_by, s_alpha: S-bend centre offset from c, lobe half-width, lobe height
#       offset, slope of the centre crossing (deg below horizontal, heading down-left);
#       all in the un-stretched frame (y is multiplied by ay afterwards); optional
#       s_lx: x of the lobe-pair centre when the crossing is off-centre
#   lead_a, lead_b: knots after the arm end: (x, y, dir_deg or None); dir is the
#       travel direction (screen degrees, 0 = +x, 90 = down); last knot needs a dir.
#       lead_a ends at the diagonal seam on the rim; lead_b (C-shaped / jogged lead)
#       ends on the centre of the coupler-row horizontal drawn by waveguides.py.
#   diag: further knots of arm A's diagonal, used only when DRAW_DIAGONAL_LEADS.
SPIRALS = [
    dict(  # spiral 1 (left)
        c=(263.8, 621.4), ay=1.074, r_in=66.77, pitch=13.61, width=4.0,
        t_a0=-72.0, u_a=5.0, u_b=4.56,
        s_c=(0.2, 0.3), s_bx=29.0, s_by=38.6, s_alpha=43.0,
        lead_a=[(258.0, 481.0, -152.6)],
        lead_b=[(246.0, 455.0, -90.0), (266.0, 432.0, 0.0)],
        diag=[(185.0, 442.0, None), (150.0, 424.0, None), (144.0, 410.0, -90.0)],
    ),
    dict(  # spiral 2 (middle)
        c=(669.0, 607.3), ay=1.085, r_in=55.86, pitch=13.36, width=4.0,
        t_a0=-73.9, u_a=5.0, u_b=4.54,
        s_c=(1.0, -0.3), s_bx=24.0, s_by=32.7, s_alpha=43.0,
        lead_a=[(658.0, 477.0, -152.9)],
        lead_b=[(651.0, 455.0, -90.0), (668.0, 430.0, 0.0)],
        diag=[(600.0, 446.0, None), (568.0, 431.0, None), (552.0, 431.0, 180.0)],
    ),
    dict(  # spiral 3 (right)
        c=(1067.6, 606.0), ay=1.092, r_in=55.33, pitch=13.23, width=4.0,
        t_a0=-76.0, u_a=5.0, u_b=4.54,
        s_c=(-3.5, 0.0), s_lx=2.0, s_bx=23.0, s_by=33.0, s_alpha=43.0,
        lead_a=[(1052.0, 474.0, -151.9)],
        lead_b=[(1053.0, 450.0, -90.0), (1064.0, 429.0, 0.0)],
        diag=[(1000.0, 445.0, None), (966.0, 428.0, None), (940.0, 428.0, 180.0)],
    ),
]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.hypot(*v)


def _dir(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([np.cos(a), np.sin(a)])


def _to_img(p: dict, q: np.ndarray) -> np.ndarray:
    """Un-stretched frame (relative to the centre) -> image px."""
    q = np.atleast_2d(q)
    return np.column_stack([p["c"][0] + q[:, 0], p["c"][1] + p["ay"] * q[:, 1]])


def _dir_to_img(p: dict, d: np.ndarray) -> np.ndarray:
    return _unit([d[0], p["ay"] * d[1]])


def _arm_local(p: dict, which: str, u: np.ndarray) -> np.ndarray:
    t = np.deg2rad(p["t_a0"] + (180.0 if which == "b" else 0.0)) - 2 * np.pi * u
    r = p["r_in"] + p["pitch"] * u
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def arm(p: dict, which: str, u_end: float) -> np.ndarray:
    """Arm centreline (image px) from the inner end (u=0) outward to u_end turns."""
    r_mean = p["r_in"] + 0.5 * p["pitch"] * u_end
    n = max(int(2 * np.pi * r_mean * u_end / 0.5), 8)
    return _to_img(p, _arm_local(p, which, np.linspace(0.0, u_end, n)))


def arm_tangent(p: dict, which: str, u: float) -> np.ndarray:
    """Unit outward tangent of an arm at u turns, in image px."""
    t = np.deg2rad(p["t_a0"] + (180.0 if which == "b" else 0.0)) - 2 * np.pi * u
    r = p["r_in"] + p["pitch"] * u
    d = p["pitch"] * np.array([np.cos(t), np.sin(t)]) + 2 * np.pi * r * np.array([np.sin(t), -np.cos(t)])
    return _dir_to_img(p, d)


def hermite(knots: list[tuple[np.ndarray, np.ndarray | None]], step: float = 0.5) -> np.ndarray:
    """Smooth curve through (point, unit tangent or None) knots; cubic Hermite segments."""
    P = [np.asarray(k[0], float).ravel() for k in knots]
    T = []
    for i, (_, d) in enumerate(knots):
        if d is not None:
            T.append(_unit(d))
        else:
            T.append(_unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]))
    out = [P[0]]
    for i in range(len(P) - 1):
        ch = np.hypot(*(P[i + 1] - P[i]))
        m0, m1 = T[i] * ch, T[i + 1] * ch
        n = max(int(ch * 1.5 / step), 4)
        s = np.linspace(0, 1, n + 1)[1:, None]
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        out.extend(h00 * P[i] + h10 * m0 + h01 * P[i + 1] + h11 * m1)
    return np.array(out)


def s_bend(p: dict) -> np.ndarray:
    """S-bend from the inner end of arm A to the inner end of arm B (image px)."""
    a = _arm_local(p, "a", np.array([0.0]))[0]
    b = _arm_local(p, "b", np.array([0.0]))[0]
    sx, sy = p["s_c"]
    lx = p.get("s_lx", sx)  # x of the lobe pair centre (defaults to the crossing)
    bx, by = p["s_bx"], p["s_by"]
    al = np.deg2rad(p["s_alpha"])
    ta = np.deg2rad(p["t_a0"])
    tin_a = np.array([-np.sin(ta), np.cos(ta)])  # inward (clockwise) tangent at A start
    tb = ta + np.pi
    tout_b = np.array([np.sin(tb), -np.cos(tb)])  # outward (counter-clockwise) at B start
    knots = [
        (a, tin_a),
        (np.array([lx + bx, sy - by]), np.array([0.0, 1.0])),
        (np.array([sx, sy]), np.array([-np.cos(al), np.sin(al)])),
        (np.array([lx - bx, sy + by]), np.array([0.0, 1.0])),
        (b, tout_b),
    ]
    return _to_img(p, hermite(knots))


def lead(p: dict, which: str) -> np.ndarray:
    """Lead from the outer end of an arm through its knots (excluding the arm end point)."""
    u_end = p["u_a"] if which == "a" else p["u_b"]
    start = arm(p, which, u_end)[-1]
    knots = [(start, arm_tangent(p, which, u_end))]
    ks = list(p["lead_a"]) + (list(p["diag"]) if DRAW_DIAGONAL_LEADS else []) if which == "a" else p["lead_b"]
    for x, y, d in ks:
        knots.append((np.array([x, y]), None if d is None else _dir(d)))
    return hermite(knots)[1:]


def centreline(p: dict) -> np.ndarray:
    """Full centreline: lead A (reversed) -> arm A inward -> S -> arm B outward -> lead B."""
    parts = [
        lead(p, "a")[::-1],
        arm(p, "a", p["u_a"])[::-1][:-1],
        s_bend(p),
        arm(p, "b", p["u_b"])[1:],
        lead(p, "b"),
    ]
    pts_px = np.vstack(parts)
    # drop near-duplicate points so the extrusion stays clean
    keep = np.concatenate([[True], np.hypot(*np.diff(pts_px, axis=0).T) > 0.05])
    return pts_px[keep]


def build(c: gf.Component) -> None:
    """Add all spirals geometry to component c (in place)."""
    for p in SPIRALS:
        path = gf.Path(np.array(pts(centreline(p))))
        xs = gf.cross_section.cross_section(width=L(p["width"]), layer=LAYER["WG"])
        c.add_ref(gf.path.extrude(path, cross_section=xs))
