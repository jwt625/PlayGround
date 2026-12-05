"""metal part of the layout. Owner: metal subagent. Coordinates in image px (see common.py).

All light-grey metal (layer METAL): routing traces fanning in from the left and bottom chip
edges, their staircase jogs, the vertical traces running up to the phase-shifter / coupler
sections, and the electrode ends beside those sections. Metal is continued straight under
the spirals and under waveguide crossings.

Geometry is measured on references/target_micrograph.png: edges are the sub-pixel crossings
of the metal threshold (gray 172), median over 20 px windows along each bar, snapped to
0.5 px. Every segment is a bar:
    H(x0, x1, top, bot)              horizontal bar, constant edges
    V(y0, y1, left, right)           vertical bar, constant edges
    HK((x, top, bot), ...)           horizontal bar with edge knots, linear between knots
    VK((y, left, right), ...)        vertical bar with edge knots
Knots follow the slight drift of long bars in the micrograph (image distortion: the
lower-left fan bands drift up by up to ~9 px toward the right; verticals lean by ~1-2 px).
Overlapping bars of one trace form its corners.
"""

from __future__ import annotations

import gdsfactory as gf

from .common import poly

X_EDGE = 11.0  # left chip edge (traces run off-chip)
Y_EDGE = 933.0  # bottom chip edge


def HK(*knots):
    """Horizontal bar through knots (x, top, bot), x increasing; edges linear between knots."""
    return [(x, t) for x, t, _ in knots] + [(x, b) for x, _, b in reversed(knots)]


def VK(*knots):
    """Vertical bar through knots (y, left, right), y increasing; edges linear between knots."""
    return [(r, y) for y, _, r in knots] + [(le, y) for y, le, _ in reversed(knots)]


def H(x0, x1, top, bot):
    return HK((x0, top, bot), (x1, top, bot))


def V(y0, y1, left, right):
    return VK((y0, left, right), (y1, left, right))


# name -> list of bars. Order: left fan (top to bottom), bottom fan (left to right).
TRACES: dict[str, list] = {
    # --- left edge, upper bands -------------------------------------------------------
    "left band 1 -> top phase-shifter section 1 (left end)": [
        H(X_EDGE, 190.5, 93, 120.5),
    ],
    "left band 2 -> loop down x=273..299 -> left band 7": [
        HK((X_EDGE, 130, 157.5), (248, 130, 158)),
        H(248, 440, 140.5, 157.5),  # top edge here sits under a waveguide running along it
        V(140, 204, 413, 440),
        HK((273, 176.5, 204), (370, 176.5, 203), (440, 176.5, 204)),
        VK((176, 273.5, 300), (611, 273, 299)),
        HK((X_EDGE, 583, 611), (125, 582.5, 610), (299, 582.5, 610)),
    ],
    "left band 3 -> jog up (y=169..196) -> ends past the waveguide at x~145": [
        HK((X_EDGE, 207, 234.5), (124, 206.5, 234.5)),
        V(169, 234.5, 97, 124),
        H(97, 156, 169, 196.5),
    ],
    "left band 5 -> up x=200..225 -> short stub right to x~258 (under waveguide x~247)": [
        HK((X_EDGE, 493, 521), (225, 493, 519.5)),
        V(169, 521, 199.5, 225.5),
        H(199.5, 258, 169, 196.5),
    ],
    "left band 4 (ends at waveguide bend x~150)": [
        HK((X_EDGE, 413, 441), (150, 412.5, 440)),
    ],
    "left band 6 -> up x=238..262 to coupler 1 (left)": [
        HK((X_EDGE, 537, 564.5), (262, 536.5, 563.5)),
        V(410, 563.5, 238, 262),
    ],
    "left band 8 -> up x=316..341 to coupler 1 (left end)": [
        HK((X_EDGE, 627.5, 655), (341, 627, 654.5)),
        VK((403, 316, 341), (655, 315.5, 341)),
        V(403, 445, 311, 341),  # wider top end beside the coupler
    ],
    # --- left edge, lower bands (bottom fan, under spirals 1 and 2) ----------------------
    "left band 9 -> up x=522..547 to coupler 1 (right end)": [
        HK((X_EDGE, 671.5, 697.5), (75, 669, 697), (485, 666, 693), (546.5, 666, 693)),
        VK((403, 522, 547), (693, 521, 546.5)),
    ],
    "left band 10 -> up x=559..584 -> top section 2 (right end)": [
        HK((X_EDGE, 713, 740.5), (165, 712.5, 739), (505, 708.5, 736), (582, 708.5, 735.5)),
        VK((164, 558.5, 584), (480, 558.5, 584), (735.5, 557.5, 582)),
        H(558.5, 650, 164, 179),
        V(148, 179, 637, 650),
    ],
    "left band 11 -> up x=601..626 to top (y=189)": [
        HK(
            (X_EDGE, 761, 788.5),
            (155, 759.5, 787),
            (235, 759.5, 786.5),
            (355, 755.5, 782.5),
            (624.5, 753.5, 780),
        ),
        VK((189, 601, 626.5), (780, 600, 624.5)),
        H(601, 648, 189, 205),
        H(601, 640, 205, 217),
    ],
    "left band 12 -> up x=640..665 to crossing (y=411)": [
        HK((X_EDGE, 807, 834.5), (385, 803.5, 830), (515, 799.5, 826.5), (663.5, 799, 826)),
        VK((411, 640.5, 665), (590, 640, 665), (740, 640, 663.5), (826, 639, 663.5)),
    ],
    "left band 13 -> up x=680..705 -> top section 3 (left end)": [
        HK((X_EDGE, 851, 878.5), (475, 845.5, 873), (703, 845, 872)),
        VK((166, 680, 705.5), (465, 680, 705), (872, 679, 703)),
        V(161, 207, 675, 690),
    ],
    "left band 14 -> up x=713..737 to coupler 2 (left end)": [
        HK(
            (X_EDGE, 893.5, 921),
            (315, 891, 918),
            (365, 889.5, 917),
            (505, 888.5, 915.5),
            (605, 885.5, 912),
            (736.5, 884.5, 911.5),
        ),
        VK((417, 713.5, 738.5), (740, 712.5, 737.5), (911.5, 711.5, 736.5)),
    ],
    # --- bottom edge, right group (around spiral 3) ---------------------------------------
    "bottom x=910..934 -> coupler 2 (right end)": [
        VK((418, 910.5, 935), (830, 910, 934), (Y_EDGE, 909, 934)),
    ],
    "bottom x=947..971 -> top section 3 (left end)": [
        VK((160.5, 947, 972), (Y_EDGE, 946, 970.5)),
        H(893, 971, 160.5, 178.5),
        V(152, 161, 893, 901),  # small tab at the section 3 left end
    ],
    "bottom x=981..1006 -> jog right x=1007..1033 -> top section 3 (right end)": [
        VK((277, 982.5, 1006.5), (460, 982.5, 1006.5), (500, 981.5, 1006.5), (Y_EDGE, 981, 1005)),
        H(982.5, 1033, 277, 303),  # jog between the two vertical pieces
        VK((170, 1007.5, 1033), (303, 1008, 1032.5)),
        H(997, 1046, 170, 194),
        H(1046, 1058, 170, 187),
    ],
    "bottom x=1021..1046 -> crossing (y=405)": [
        VK((405, 1023, 1046.5), (Y_EDGE, 1021, 1046)),
        H(1046, 1057, 418, 438),  # bracket toward the crossing
    ],
    "bottom x=1066..1090 -> top section 4 (left end)": [
        VK((175, 1066.5, 1091), (Y_EDGE, 1064.5, 1090)),
        H(1066, 1098, 174, 188),
    ],
    "bottom x=1101..1123 -> coupler 3 (left end)": [
        VK(
            (403, 1102, 1124),
            (590, 1101.5, 1122.5),
            (860, 1101.5, 1123.5),
            (Y_EDGE, 1100.5, 1123.5),
        ),
    ],
    "bottom x=1329..1354 -> coupler 3 (right end)": [
        VK((414, 1329.5, 1354), (Y_EDGE, 1329, 1354)),
        H(1317.5, 1342, 395, 440),
    ],
    "bottom x=1373..1398 -> jog left y=286..313 -> top section 4 (right end)": [
        V(286, Y_EDGE, 1373, 1398),
        H(1287, 1398, 286, 312.5),
        VK((179, 1287.5, 1312.5), (312.5, 1287, 1312.5)),
        V(168, 180, 1288, 1294),  # small tab at the section 4 right end
    ],
}


def build(c: gf.Component) -> None:
    """Add all metal geometry to component c (in place)."""
    for bars in TRACES.values():
        for pts_px in bars:
            poly(c, pts_px, "METAL")
