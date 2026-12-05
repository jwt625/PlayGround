"""waveguides part of the layout. Owner: waveguides subagent. Coordinates in image px (see common.py).

Contents (layer WG unless noted):
  - top bus: four phase-shifter sections (dark band + bottom line), the four tracks that
    run on to the arrow-like termination near (1340, 148), and their feeds from the
    vertical waveguides at x ~ 144, 246, 651, 1049 px
  - lower row: three MZI-like stages (splitter, two arms, combiner), input bends from the
    verticals, inter-stage diagonals into the spiral rims, exit to the right-side taper
  - Y-splitter near (1395, 148) and its two tapers/pads
  - right column: tapers (drawn as their two dark edges), pads (layer PAD), U-loop with the
    long vertical at x ~ 1530 px, C-loop between the two lowest pads
Spiral bodies and the spiral-to-coupler leads belong to spirals.py.
All numbers below are image pixels measured from references/target_micrograph.png.
"""

from __future__ import annotations

import os
import sys

import numpy as np

import gdsfactory as gf

from .common import LAYER, L, poly, pts, px, rect  # noqa: F401

W = 5.0  # apparent waveguide width (FWHM of the dark lines is 5-7 px)
W_BAR = 6.5  # thicker straight section in front of each taper
W_EDGE = 2.5  # taper edge line
R = 10.0  # default bend radius

# Inter-stage diagonals (stage output / left vertical -> spiral rim). spirals.py has its own
# copy behind DRAW_DIAGONAL_LEADS; keep exactly one of the two switched on.
DRAW_DIAGONALS = True

# ---------------------------------------------------------------- top bus
# phase-shifter sections: dark upper band (x0, y0, x1, y1) and bottom line (x0, x1, y)
SECTION_BANDS = [
    (190, 106.5, 391, 115.5),
    (434, 118.5, 641, 131.5),
    (691, 134.5, 900, 149.0),
    (1088, 151.5, 1297, 164.5),
]
SECTION_BOTTOMS = [
    (186, 390, 127.5),
    (440, 637, 147.0),
    (695, 893, 164.0),
    (1100, 1290, 181.5),
]

# routed polylines (x, y) with rounded corners; (points, radius)
TOP_PATHS = [
    # track A: from section 1 (under the metal square) to the arrow
    ([(386, 111), (399, 111), (411, 121), (1324, 122.5), (1336, 134)], 5),
    # track B: from section 2 right end
    ([(634, 129), (641, 129), (656, 138.5), (1312, 139), (1330, 143.5), (1334, 144)], 5),
    # track C: from section 3 right end; runs merged with B (not resolved in the image)
    # until it steps down at x ~ 972
    ([(896, 141), (966, 141), (976, 156), (1334, 156.5)], 5),
    # track D: section 4 bottom line rising into the arrow
    ([(1286, 181.5), (1296, 181.5), (1320, 165), (1334, 164)], 5),
]

# arrow-like termination: wedge + bar
ARROW_WEDGE = [(1331, 131), (1347, 141), (1347, 155), (1331, 166)]
ARROW_BAR = (1348.5, 134, 1353.5, 162.5)

# ---------------------------------------------------------------- verticals
# each vertical: from its top-bus feed down to its lower-row end
VERTICAL_PATHS = [
    # x ~ 144: feeds section 1 at the top; at the bottom bends into the diagonal to spiral 1
    ([(190, 123.5), (144, 123.5), (144, 422)], R),
    # x ~ 246.5: feeds section 2 via y ~ 137 (under metal); bottom bends into stage-A input
    ([(436, 133), (416, 133), (404, 137), (300, 137)], 5),
    ([(300, 137), (246.5, 137), (246.5, 432), (302, 432)], 12),
    # x ~ 651.5: feeds section 3; bottom bends into stage-B input
    ([(692, 150), (664, 154.5), (651.5, 158.5), (651.5, 430), (705, 430)], 9),
    # x ~ 1049: feeds section 4; bottom bends into stage-C input
    ([(1090, 163), (1049, 176), (1049, 429), (1100, 429)], 22),
]

# ---------------------------------------------------------------- lower row stages
# split_x/in_y: splitter start; arms (x0, x1, y); comb_x/out_y: combiner end
STAGES = [
    dict(split=(300, 432), up=(322, 522, 413.0), lo=(340, 515, 450.5), comb=(552, 431)),
    dict(split=(705, 430), up=(728, 908, 411.5), lo=(737, 912, 448.5), comb=(940, 428)),
    dict(split=(1100, 429), up=(1122, 1318, 411.0), lo=(1135, 1322, 449.0), comb=(1352, 428)),
]

DIAGONALS = [
    # x ~ 144 vertical -> spiral 1 rim
    ([(144, 410), (144, 422), (258, 481)], R),
    # stage A output -> spiral 2 rim
    ([(552, 431), (568, 431), (658, 477)], 15),
    # stage B output -> spiral 3 rim
    ([(940, 428), (966, 428), (1052, 474)], 15),
]

# stage C output -> right-side taper at y ~ 377
EXIT_PATH = ([(1352, 428), (1374, 428), (1418, 377), (1436, 377)], 10)

# ---------------------------------------------------------------- right side
PAD_X = (1476, 1496)
PAD_H = 22.0
TAPER_X = (1456, 1476)
# pad centre y and the x where the thick bar in front of the taper starts
PADS = [(72, 1418), (224.5, 1418), (377, 1434), (528, 1436), (680, 1412), (834, 1414)]

# Y-splitter (stub + two near-vertical arms), each arm ends at its bar start
Y_SPLIT = [
    ([(1366, 148), (1396, 148), (1417.5, 72), (1430, 72)], 6),
    ([(1366, 148), (1396, 148), (1416.5, 224.5), (1430, 224.5)], 6),
]

# fillet between the two arms at the Y junction
Y_FILLET = [(1386, 145), (1399, 137), (1402, 148), (1399, 159), (1386, 151)]

# loops between pads (from bar start)
LOOPS = [
    # U-loop: pad y 528 -> down -> right -> long vertical x ~ 1530 to the chip top edge
    ([(1436, 528), (1399.5, 528), (1399.5, 577), (1529.5, 577), (1531, 8)], 18),
    # C-loop: pad y 680 -> pad y 833.5
    ([(1412, 680), (1398.5, 680), (1398.5, 834), (1414, 834)], 11),
]


# ---------------------------------------------------------------- helpers
def _xs(width: float):
    return gf.cross_section.cross_section(width=L(width), layer=LAYER["WG"], radius=None)


def route(c: gf.Component, points_px, width: float = W, radius: float = R) -> None:
    """Smooth polyline (image px) with rounded corners, extruded on WG."""
    p_um = np.array(pts(points_px), dtype=float)
    if len(p_um) > 2:
        r = L(radius)
        while True:  # shrink the radius until every corner fits between its points
            try:
                path = gf.path.smooth(points=p_um, radius=r, bend=gf.path.arc)
                break
            except ValueError:
                if r < L(0.5):
                    raise
                r *= 0.8
        if r < L(radius) and os.environ.get("WG_DEBUG"):
            print(f"route {points_px[0]}..: radius {radius} -> {r / L(1):.1f} px", file=sys.stderr)
    else:
        path = gf.Path(p_um)
    c.add_ref(path.extrude(cross_section=_xs(width)))


def sbend(c: gf.Component, x0, y0, x1, y1, width: float = W, n: int = 40) -> None:
    """Cosine S-bend from (x0, y0) to (x1, y1), horizontal at both ends."""
    t = np.linspace(0, 1, n)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * (1 - np.cos(np.pi * t)) / 2
    path = gf.Path(np.array(pts(list(zip(xs, ys)))))
    c.add_ref(path.extrude(cross_section=_xs(width)))


def hline(c, x0, x1, y, width: float = W) -> None:
    rect(c, x0, y - width / 2, x1, y + width / 2, "WG")


def taper_with_pad(c: gf.Component, yc: float, x_bar: float) -> None:
    tx0, tx1 = TAPER_X
    hline(c, x_bar, tx0 + 1, yc, W_BAR)
    # taper drawn as its two dark edges (interior looks like background in the micrograph)
    h0, h1 = W_BAR / 2, PAD_H / 2
    for s in (-1, 1):
        route(c, [(tx0, yc + s * (h0 - W_EDGE / 2)), (tx1, yc + s * (h1 - W_EDGE / 2))], W_EDGE)
    rect(c, PAD_X[0], yc - PAD_H / 2, PAD_X[1], yc + PAD_H / 2, "PAD")


def mzi_stage(c: gf.Component, split, up, lo, comb) -> None:
    sx, sy = split
    cx, cy = comb
    for x0, x1, y in (up, lo):
        sbend(c, sx, sy, x0, y)
        hline(c, x0, x1, y)
        sbend(c, x1, y, cx, cy)


# ---------------------------------------------------------------- build
def build(c: gf.Component) -> None:
    """Add all waveguides geometry to component c (in place)."""
    for x0, y0, x1, y1 in SECTION_BANDS:
        rect(c, x0, y0, x1, y1, "WG")
    for x0, x1, y in SECTION_BOTTOMS:
        hline(c, x0, x1, y)
    for p, r in TOP_PATHS:
        route(c, p, W, r)
    poly(c, ARROW_WEDGE, "WG")
    rect(c, *ARROW_BAR, "WG")

    for p, r in VERTICAL_PATHS:
        route(c, p, W, r)
    for st in STAGES:
        mzi_stage(c, **st)
    if DRAW_DIAGONALS:
        for p, r in DIAGONALS:
            route(c, p, W, r)
    route(c, *EXIT_PATH[:1], W, EXIT_PATH[1])

    for p, r in Y_SPLIT:
        route(c, p, W, r)
    poly(c, Y_FILLET, "WG")
    for p, r in LOOPS:
        route(c, p, W, r)
    for yc, xb in PADS:
        taper_with_pad(c, yc, xb)
