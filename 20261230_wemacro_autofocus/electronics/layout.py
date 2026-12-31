"""Board layout for the four-motor controller. DevLog-013.
Run with the Python that comes with KiCad 10 (it holds the pcbnew module):
    <KiCad>/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 electronics/layout.py
Reads  out/board.net (parts, nets), out/placement_plan.csv (positions), kicad/autorouted.csv (tracks of the slow signals, found by a grid router).
Writes kicad/wemacro_controller.kicad_pcb, .kicad_pro, .kicad_dru.
    layout.py --check       reads the saved board again and compares it with out/board.net and the values given to the box
    layout.py --fab         writes out/fab/ (Gerber, drill, parts and placement files) with kicad-cli
    layout.py --job FILE    writes the hand-made copper as text for the grid router, which writes kicad/autorouted.csv
Coordinates here: mm, seen from the top, x to the right, y up, origin at the lower left corner (as DevLog-010 section 1)."""
import csv, json, math, os, re, sys
from pathlib import Path
import pcbnew
from pcbnew import F_Cu, B_Cu, In1_Cu, In2_Cu, VECTOR2I, FromMM, ToMM

HERE = Path(__file__).resolve().parent
OUT, KI = HERE / "out", HERE / "kicad"
KI.mkdir(exist_ok=True)
NAME = "wemacro_controller"
FPLIB = Path(os.environ.get("KICAD_FOOTPRINTS", Path(pcbnew.__file__).resolve().parents[6] / "SharedSupport/footprints"))
if not FPLIB.exists():
    FPLIB = next(p / "SharedSupport/footprints" for p in Path(pcbnew.__file__).resolve().parents if (p / "SharedSupport/footprints").exists())
W, H, R = 85.0, 56.0, 3.0
OX, OY = 50.0, 106.0                      # page position of the lower left corner
HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]
G, V3, VM = "GND", "+3V3", "+24V_M"
COL = {"TURN": 12.8, "X": 25.9, "Y": 39.0, "TILT": 52.1}


def P(x, y):
    return VECTOR2I(FromMM(round(OX + x, 4)), FromMM(round(OY - y, 4)))


def XY(v):
    return ToMM(v.x) - OX, OY - ToMM(v.y)


# ---------------------------------------------------------------- positions that differ from out/placement_plan.csv
MOVE = {   # ref: x, y, rotation
    "D2": (70.0, 18.9, 180), "C2": (70.8, 22.5, 0), "C3": (75.0, 22.65, 0),
    "U2": (60.9, 37.5, 180), "C4": (65.1, 38.9, 270), "C5": (60.9, 34.5, 0),
    "C44": (37.2, 17.45, 0), "C49": (40.3, 17.75, 0), "C51": (37.0, 15.2, 0), "C50": (37.0, 13.6, 0), "R9": (39.4, 14.6, 90), "R8": (41.0, 14.6, 90),
    "C41": (26.5, 23.3, 0), "C42": (30.775, 23.3, 0), "C43": (34.375, 23.3, 0), "C45": (27.65, 12.7, 0), "C46": (30.775, 12.7, 0), "C47": (33.9, 12.4, 0),
    "C48": (25.4, 16.3, 270), "Y1": (21.5, 18.0, 180), "C52": (21.8, 21.0, 180), "R39": (22.9, 15.4, 180), "C53": (19.9, 14.3, 270),
    "U11": (45.4, 19.8, 270), "C54": (46.5, 13.9, 180), "R40": (44.6, 27.4, 270), "R41": (46.3, 27.4, 90),
    "U8": (24.3, 10.1, 90),
    "S1": (52.4, 21.1, 0), "S2": (52.4, 15.1, 0), "R42": (57.2, 15.1, 90),
    "TP1": (82.5, 23.8, 0), "TP2": (79.45, 23.8, 0), "TP7": (8.5, 12.7, 0), "TP8": (8.5, 16.3, 0), "TP3": (73.0, 38.6, 0), "TP4": (2.5, 9.6, 0), "TP5": (2.5, 12.6, 0), "TP6": (2.5, 15.6, 0),
}
for i, x in enumerate(COL.values()):
    MOVE[f"R{10 + 3 * i}"] = (x - 1.9, 44.0, 90)
    MOVE[f"R{11 + 3 * i}"] = (x + 1.9, 44.0, 90)
    MOVE[f"R{12 + 3 * i}"] = (x - 5.9, 36.1, 90)
    MOVE[f"C{7 + 7 * i}"] = (x - 4.1, 42.7, 90)
    MOVE[f"C{8 + 7 * i}"] = (x + 4.1, 42.7, 90)
    MOVE[f"C{12 + 7 * i}"] = (x - 1.6, 33.4, 180)


# ---------------------------------------------------------------- read the netlist
def netlist():
    t = (OUT / "board.net").read_text()
    parts = {}
    for m in re.finditer(r'\(comp \(ref "([^"]+)"\)\s*\(value "([^"]*)"\)\s*\(footprint "([^"]+)"\)(.*?)\(libsource', t, re.S):
        lc = re.search(r'\(name "LCSC"\) "([^"]*)"', m[4])
        parts[m[1]] = dict(value=m[2], fp=m[3], lcsc=lc[1] if lc else "", pads={})
    for b in t.split("(net (code ")[1:]:
        net = b.split('(name "')[1].split('"')[0]
        for r, k in re.findall(r'\(ref "([^"]*)"\) \(pin "([^"]*)"\)', b):
            parts[r]["pads"][k] = net
    return parts


PARTS = netlist()
PLAN = {r["Designator"]: r for r in csv.DictReader(open(OUT / "placement_plan.csv"))}
board = pcbnew.NewBoard(str(KI / f"{NAME}.kicad_pcb")) if sys.argv[1:2] not in (["--check"], ["--fab"]) else None
FP, NETS = {}, {}


def net(n):
    if n not in NETS:
        NETS[n] = pcbnew.NETINFO_ITEM(board, n)
        board.Add(NETS[n])
    return NETS[n]


def setup():
    board.SetCopperLayerCount(4)
    for l, n in ((In1_Cu, "GND_plane"), (In2_Cu, "Power_plane")):
        board.SetLayerType(l, pcbnew.LT_POWER)
        board.SetLayerName(l, n)
    ds = board.GetDesignSettings()
    ds.SetBoardThickness(FromMM(1.6))
    ds.m_TrackMinWidth, ds.m_MinClearance = FromMM(0.15), FromMM(0.13)
    ds.m_ViasMinSize, ds.m_MinThroughDrill, ds.m_ViasMinAnnularWidth = FromMM(0.45), FromMM(0.2), FromMM(0.1)
    ds.m_HoleClearance, ds.m_HoleToHoleMin, ds.m_CopperEdgeClearance = FromMM(0.2), FromMM(0.25), FromMM(0.3)
    ds.m_SolderMaskExpansion, ds.m_SolderMaskMinWidth = 0, FromMM(0.0)
    ds.m_MinSilkTextHeight, ds.m_MinSilkTextThickness, ds.m_SilkClearance = FromMM(1.0), FromMM(0.15), FromMM(0.0)
    ds.SetAuxOrigin(P(0, 0))
    ds.SetGridOrigin(P(0, 0))
    nc = ds.m_NetSettings.GetDefaultNetclass()
    nc.SetClearance(FromMM(0.15)); nc.SetTrackWidth(FromMM(0.2)); nc.SetViaDiameter(FromMM(0.5)); nc.SetViaDrill(FromMM(0.3))


def outline():
    def add(shape, a, b, m=None):
        s = pcbnew.PCB_SHAPE(board, shape)
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(FromMM(0.1))
        s.SetArcGeometry(P(*a), P(*m), P(*b)) if m else (s.SetStart(P(*a)), s.SetEnd(P(*b)))
        board.Add(s)
    L, A, k = pcbnew.SHAPE_T_SEGMENT, pcbnew.SHAPE_T_ARC, R * (1 - math.sqrt(0.5))
    add(L, (R, 0), (W - R, 0)); add(L, (W, R), (W, H - R)); add(L, (W - R, H), (R, H)); add(L, (0, H - R), (0, R))
    add(A, (W - R, 0), (W, R), (W - k, k)); add(A, (W, H - R), (W - R, H), (W - k, H - k))
    add(A, (R, H), (0, H - R), (k, H - k)); add(A, (0, R), (R, 0), (k, k))
    for i, (x, y) in enumerate(HOLES):
        f = pcbnew.FootprintLoad(str(FPLIB / "MountingHole.pretty"), "MountingHole_2.7mm_M2.5")
        f.SetReference(f"H{i + 1}")
        f.SetAttributes(pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES | pcbnew.FP_BOARD_ONLY)
        f.SetPosition(P(x, y))
        f.Reference().SetVisible(False); f.Value().SetVisible(False)
        board.Add(f)
        k = pcbnew.ZONE(board)                         # no copper under the screw heads
        k.SetIsRuleArea(True); k.SetDoNotAllowZoneFills(True); k.SetDoNotAllowTracks(True); k.SetDoNotAllowVias(True); k.SetDoNotAllowPads(False); k.SetDoNotAllowFootprints(False)
        ls = pcbnew.LSET()
        for l in (F_Cu, In1_Cu, In2_Cu, B_Cu):
            ls.AddLayer(l)
        k.SetLayerSet(ls); k.SetZoneName(f"screw {i + 1}")
        k.Outline().NewOutline()
        for a in range(0, 360, 10):
            k.Outline().Append(P(x + 3 * math.cos(math.radians(a)), y + 3 * math.sin(math.radians(a))))
        board.Add(k)


LABEL = {"JM_TURN": "TURN", "JM_X": "STAGE X", "JM_Y": "STAGE Y", "JM_TILT": "TILT", "JS_X_IN": "X IN", "JS_Y_IN": "Y IN", "JS_X_OUT": "X OUT", "JS_Y_OUT": "Y OUT",
         "JS_TILT_H": "TILT SW", "JS_TURN_H": "TURN SW"}


def place():
    for ref, p in PARTS.items():
        lib, name = p["fp"].split(":")
        f = pcbnew.FootprintLoad(str(FPLIB / f"{lib}.pretty"), name)
        f.SetFPID(pcbnew.LIB_ID(lib, name))
        f.SetReference(ref)
        f.SetValue(p["value"])
        q = PLAN[ref]
        x, y, r = MOVE.get(ref) or (float(q["x_mm"]), float(q["y_mm"]), float(q["rotation_deg"]))
        f.SetPosition(P(x, y))
        f.SetOrientationDegrees(r)
        if p["lcsc"]:
            f.SetField("LCSC", p["lcsc"])
            f.GetField("LCSC").SetVisible(False)
        else:
            f.SetAttributes(f.GetAttributes() | pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES)
        for pad in f.Pads():
            n = p["pads"].get(pad.GetNumber())
            if n:
                pad.SetNet(net(n))
        if ref in ("U4", "U5", "U6", "U7", "U10"):
            for pad in f.Pads():
                if pad.GetSize().x > FromMM(1.5) or pad.GetDrillSize().x:
                    pad.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)      # die pads: solid copper, no spokes
        if ref == "D2":
            for pad in f.Pads():
                pad.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
        if ref in ("C12", "C19", "C26", "C33"):
            for pad in f.Pads():                          # ground of the 5 V capacitor goes to pin 7 and the die pad only
                pad.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_NONE)
        for it in (f.Reference(), f.Value()):          # small parts are named on the assembly layer only, there is no room on the board
            it.SetLayer(pcbnew.F_Fab)
            it.SetTextSize(VECTOR2I(FromMM(0.6), FromMM(0.6)))
            it.SetTextThickness(FromMM(0.1))
        f.Value().SetVisible(False)
        f.Reference().SetPosition(f.GetPosition())
        board.Add(f)
        FP[ref] = f


def text(s, x, y, size=1.0, rot=0, layer=pcbnew.F_SilkS, bold=False):
    t = pcbnew.PCB_TEXT(board)
    t.SetText(s); t.SetPosition(P(x, y)); t.SetLayer(layer)
    t.SetTextSize(VECTOR2I(FromMM(size), FromMM(size))); t.SetTextThickness(FromMM(0.15 if size < 1.3 else 0.2))
    t.SetTextAngleDegrees(rot)
    if layer == pcbnew.B_SilkS:
        t.SetMirrored(True)
    board.Add(t)


# ---------------------------------------------------------------- copper helpers
def tr(n, pts, w=0.2, layer=F_Cu):
    for a, b in zip(pts, pts[1:]):
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(P(*a)); t.SetEnd(P(*b)); t.SetWidth(FromMM(w)); t.SetLayer(layer); t.SetNet(net(n)); t.SetLocked(True)
        board.Add(t)


def via(n, x, y, d=0.6, h=0.3):
    v = pcbnew.PCB_VIA(board)
    v.SetPosition(P(x, y)); v.SetWidth(FromMM(d)); v.SetDrill(FromMM(h)); v.SetNet(net(n)); v.SetLocked(True)
    board.Add(v)


def zone(n, layer, pts, prio=1, solid=True, clear=0.2, minw=0.2, name=""):
    z = pcbnew.ZONE(board)
    z.SetLayer(layer); z.SetNet(net(n)); z.SetAssignedPriority(prio)
    o = z.Outline(); o.NewOutline()
    for x, y in pts:
        o.Append(P(x, y))
    z.SetLocalClearance(FromMM(clear)); z.SetMinThickness(FromMM(minw))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL if solid else pcbnew.ZONE_CONNECTION_THERMAL)
    z.SetThermalReliefGap(FromMM(0.2)); z.SetThermalReliefSpokeWidth(FromMM(0.3))
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    z.SetZoneName(name or f"{n} {board.GetLayerName(layer)}")
    board.Add(z)
    return z


def pad(ref, num):
    return XY(next(p for p in FP[ref].Pads() if p.GetNumber() == num).GetPosition())


# ---------------------------------------------------------------- hand-made copper
CAP_GROUND = [(-3.3, 32.45), (-1.8, 32.45), (-1.8, 34.4), (-1.9, 34.5), (-1.9, 36.7), (-3.1, 36.7), (-3.1, 34.4), (-3.3, 34.2)]      # around C12, C19, C26, C33


def driver(name, x, i):
    a = lambda s: f"{name}_{s}"
    u = f"U{4 + i}"
    N = PARTS[u]["pads"]
    at = lambda pts: [(x + px, y) for px, y in pts]
    # inner ends of the ground pins to the die pad
    for k, (px, py) in {3: (-1, 38.5), 7: (-1, 36.5), 17: (1, 37.5), 18: (1, 38.0), 20: (1, 39.0)}.items():
        tr(G, at([(px * 2.46, py), (px * 1.6, py)]), 0.25)
    tr(G, at([(0, 40.46), (0, 39.6)]), 0.25)
    tr(G, at([(1.0, 35.54), (1.0, 36.4)]), 0.25)
    for k, px in (("9", -1.0), ("10", -0.5)):
        if N[k] == G:
            tr(G, at([(px, 35.54), (px, 36.4)]), 0.25)
        else:
            tr(V3, at([(px, 35.54), (px, 34.8), (0.6, 34.8), (1.2, 34.2), (2.9, 34.2), (3.1, 34.4), (3.1, 35.3)]))
    # motor supply: area on the top at both VS pins with four vias each, capacitor on it
    for s in (-1, 1):
        zone(VM, F_Cu, at([(s * 1.35, 40.12), (s * 1.35, 41.6), (s * 3.5, 41.6), (s * 3.5, 42.45), (s * 4.75, 42.45), (s * 4.75, 40.12)]), 5, name=f"24 V {name} {'left' if s < 0 else 'right'}")
        for vx, vy in ((2.25, 41.2), (2.95, 40.55), (3.7, 40.55), (4.45, 40.55)):
            via(VM, x + s * vx, vy)
        # sense resistor: full-width area from the pin, own two vias to the ground plane
        n = a("BRB" if s < 0 else "BRA")
        zone(n, F_Cu, at([(s * 1.12, 40.4), (s * 0.89, 40.4), (s * 0.89, 43.1), (s * 2.77, 43.1), (s * 2.77, 41.85), (s * 1.12, 41.85)]), 6, name=f"sense {n}")
        zone(G, F_Cu, at([(s * 1.02, 44.9), (s * 2.77, 44.9), (s * 2.77, 47.0), (s * 1.02, 47.0)]), 6, name=f"sense ground {n}")
        via(G, x + s * 1.5, 46.55); via(G, x + s * 2.3, 46.55)
        # ceramic capacitor ground
        tr(G, at([(s * 4.1, 43.5), (s * 4.1, 44.6)]), 0.6); via(G, x + s * 4.1, 44.6)
    # motor outputs, all on the top, in the order of the plug: B2 B1 A1 A2 from left to right
    for s, n in ((-1, "B1"), (1, "A1")):
        tr(a(n), at([(s * 0.5, 40.46), (s * 0.5, 41.1), (s * 0.45, 41.4)]), 0.25)
    tr(a("B1"), at([(-0.45, 41.4), (-0.45, 47.4), (-1.25, 48.2), (-1.25, 52.5)]), 0.5)
    tr(a("A1"), at([(0.45, 41.4), (0.45, 47.4), (1.25, 48.2), (1.25, 52.5)]), 0.5)
    tr(a("B2"), at([(-2.46, 39.5), (-3.8, 39.5)]), 0.25)
    tr(a("B2"), at([(-3.8, 39.55), (-5.0, 39.55), (-5.35, 39.9), (-5.35, 46.15), (-3.75, 47.75), (-3.75, 52.5)]), 0.5)
    tr(a("A2"), at([(2.46, 39.5), (3.1, 39.5)]), 0.25)
    tr(a("A2"), at([(3.1, 39.55), (5.0, 39.55), (5.35, 39.9), (5.35, 46.15), (3.75, 47.75), (3.75, 52.5)]), 0.5)
    # charge pump, 5 V capacitor with its ground straight to pin 7 and the die pad
    tr(a("CPO"), at([(-2.46, 38.0), (-3.4, 38.0), (-3.8, 38.35), (-4.2, 38.35)]), 0.25)
    tr(a("CPI"), at([(-2.46, 37.5), (-3.3, 37.5), (-3.9, 36.9), (-4.2, 36.9)]), 0.25)
    tr(a("VCP"), at([(-2.46, 37.0), (-3.0, 37.0), (-3.25, 36.75), (-3.25, 35.6), (-3.6, 35.27), (-4.2, 35.27)]), 0.2)
    tr(VM, at([(-4.2, 33.7), (-4.2, 32.6)]), 0.4); via(VM, x - 4.2, 32.6)
    tr(a("5V"), at([(-1.5, 35.54), (-1.5, 34.3), (-1.3, 33.9), (-0.65, 33.9)]), 0.3)
    tr(G, at([(-2.55, 33.4), (-2.55, 36.4)]), 0.5)
    k = pcbnew.ZONE(board)                              # this ground stays apart from the ground area and gets no via (TMC2209 page 81)
    k.SetIsRuleArea(True); k.SetDoNotAllowZoneFills(True); k.SetDoNotAllowVias(True); k.SetDoNotAllowTracks(False); k.SetDoNotAllowPads(False); k.SetDoNotAllowFootprints(False)
    k.SetLayer(F_Cu); k.SetZoneName(f"5 V capacitor ground {name}")
    k.Outline().NewOutline()
    for px, py in at(CAP_GROUND):
        k.Outline().Append(P(px, py))
    board.Add(k)
    # 3.3 V at VCC_IO
    tr(V3, at([(2.46, 36.5), (3.3, 36.5), (3.8, 36.0), (4.2, 35.3)]), 0.25)
    tr(V3, at([(3.1, 35.3), (4.2, 35.3)]), 0.3); via(V3, x + 3.1, 35.3, 0.5)
    # enable and serial pins down to the other side right at the chip
    tr(a("EN"), at([(-2.46, 39.0), (-3.3, 38.97)])); via(a("EN"), x - 3.3, 38.97, 0.5)
    tr("UART", at([(1.5, 35.54), (1.5, 34.75)])); via("UART", x + 1.5, 34.75, 0.5)
    # 100 uF
    for k, n in ((-1, VM), (1, G)):
        zone(n, F_Cu, at([(k * 0.95, 27.5), (k * 4.45, 27.5), (k * 4.45, 30.1), (k * 0.95, 30.1)]), 5, name=f"bulk {n} {name}")
        for d in (1.4, 2.3, 3.2, 4.1):
            via(n, x + k * d, 29.7)


def pair(pts, d):
    """line parallel to pts at distance d, positive to the right of the direction of travel"""
    out = []
    for k, (x, y) in enumerate(pts):
        def nrm(a, b):
            l = math.hypot(b[0] - a[0], b[1] - a[1])
            return (b[1] - a[1]) / l, -(b[0] - a[0]) / l
        ns = ([nrm(pts[k - 1], pts[k])] if k else []) + ([nrm(pts[k], pts[k + 1])] if k + 1 < len(pts) else [])
        nx, ny = sum(n[0] for n in ns), sum(n[1] for n in ns)
        l2 = nx * nx + ny * ny
        nx, ny = nx * len(ns) / l2, ny * len(ns) / l2
        out.append((x + nx * d, y + ny * d))
    return out


def usb():
    w = 0.25
    tr("USB_N", [(78.255, 47.95), (76.5, 47.95), (76.1, 47.56), (75.45, 47.56)], w)
    tr("USB_N", [(78.255, 48.95), (79.2, 48.95), (79.2, 47.95), (78.255, 47.95)], 0.2)
    tr("USB_P", [(78.255, 48.45), (76.9, 48.45), (76.65, 48.7), (73.95, 48.7), (73.55, 48.3), (73.55, 47.56)], w)
    tr("USB_P", [(78.255, 49.45), (77.2, 49.45), (76.9, 49.15), (76.9, 48.45)], 0.2)
    c = [(74.5, 45.75), (74.5, 43.2), (64.6, 33.3), (64.6, 12.7), (64.05, 12.15), (42.0, 12.15)]
    p, n = pair(c, 0.2), pair(c, -0.2)                                   # 0.25 wide, 0.15 apart: about 91 ohm over the ground plane
    tr("USB_P", [(73.55, 47.56), (73.55, 46.5), p[0]] + p[1:-1] + [(41.3, 12.35), (41.0, 12.65), (41.0, 13.775)], w)
    tr("USB_N", [(75.45, 47.56), (75.45, 46.5), n[0]] + n[1:-1] + [(39.7, 11.95), (39.4, 12.25), (39.4, 13.775)], w)
    tr("MCU_DM", [(34.44, 16.6), (35.45, 16.6), (35.85, 16.2), (39.0, 16.2), (39.4, 15.8), (39.4, 15.425)])
    tr("MCU_DP", [(34.44, 17.0), (35.6, 17.0), (36.0, 16.6), (40.4, 16.6), (41.0, 16.0), (41.0, 15.425)])
    # 5 V of the plug
    tr("VBUS", [(78.255, 46.3), (76.9, 46.3)], 0.4); via("VBUS", 76.9, 46.3); via("VBUS", 76.3, 51.35)
    tr("VBUS", [(76.9, 46.3), (76.3, 46.9), (76.3, 51.35)], 0.5, B_Cu)
    tr("VBUS", [(78.255, 51.1), (76.6, 51.1), (76.3, 51.35), (74.5, 51.35)], 0.5)
    tr("VBUS", [(74.5, 49.84), (74.5, 51.35), (73.725, 52.1), (73.725, 52.6)], 0.5)
    tr("VBUS", [(73.725, 52.6), (69.3, 52.6), (68.0, 51.3), (68.0, 48.0)], 0.6)


def power():
    zone("24V_IN", F_Cu, [(75.1, 17.7), (77.7, 17.7), (77.7, 9.5), (79.3, 5.4), (82.8, 5.1), (82.8, 1.9), (79.4, 1.9), (75.1, 7.0)], 5)
    zone("24V_F", F_Cu, [(81.8, 12.2), (84.3, 12.2), (84.3, 21.0), (80.1, 21.0), (80.1, 18.6), (81.8, 18.6)], 5)
    zone(VM, F_Cu, [(68.5, 20.5), (70.6, 20.5), (70.6, 17.6), (74.4, 17.6), (74.4, 18.2), (79.0, 18.2), (79.0, 21.1), (70.3, 21.1), (70.3, 27.9), (68.5, 27.9)], 5, name="24 V after the diode")
    for x in (74.0, 74.8, 75.6):
        for y in (18.7, 19.6, 20.5):
            via(VM, x, y)
    zone("+5V_B", F_Cu, [(73.4, 21.8), (74.8, 21.8), (74.8, 24.6), (76.2, 24.6), (76.2, 36.4), (73.8, 36.4), (73.8, 34.4), (73.4, 28.0)], 5)
    zone("+5V", F_Cu, [(61.3, 38.05), (62.95, 38.05), (62.95, 36.95), (61.3, 36.95), (61.3, 36.15), (63.6, 36.15), (63.6, 38.95), (66.8, 38.95), (69.2, 41.3), (69.2, 45.3), (66.8, 45.3), (66.8, 43.0), (64.0, 41.0), (61.3, 41.0)], 5)
    zone("+5V", F_Cu, [(69.6, 34.4), (72.4, 34.4), (72.4, 37.2), (69.6, 37.2)], 5, name="+5V at the converter diode")
    for d in (0, 0.8, 1.6):
        via("+5V", 70.2 + d, 36.75); via("+5V", 65.6 + d, 40.6 + d * 0.75)
    zone("+5V", B_Cu, [(69.7, 36.2), (72.3, 36.2), (72.3, 37.3), (71.3, 38.1), (68.0, 42.4), (67.2, 42.4), (65.1, 41.0), (65.1, 40.0), (66.2, 40.0)], 5, name="+5V under the USB pair")
    tr(G, [(62.04, 37.5), (60.9, 37.5)], 0.4); via(G, 60.9, 37.5)
    zone(V3, F_Cu, [(58.9, 33.4), (60.6, 33.4), (60.6, 37.0), (58.9, 37.0)], 5, name="3.3 V regulator")
    for y in (32.6, 31.8):
        for x in (59.2, 60.0, 60.8):
            via(V3, x, y)
    zone(V3, F_Cu, [(58.8, 31.4), (61.2, 31.4), (61.2, 33.0), (60.6, 33.5), (58.8, 33.5)], 7, name="3.3 V to the plane")
    # surge diode and converter capacitor: several vias to ground
    for x in (67.1, 67.85, 68.6):
        tr(G, [(x, 18.4), (x, 17.0)], 0.6); via(G, x, 17.0)
    for x in (71.95, 72.65):
        tr(G, [(x, 22.8), (x, 24.0)], 0.6); via(G, x, 24.0)
    # inner layers: layer 2 is ground without any cut, layer 3 carries 24 V and 3.3 V as interlocking areas
    e = 0.5
    full = [(e, e), (W - e, e), (W - e, H - e), (e, H - e)]
    zone(G, In1_Cu, full, 0, name="ground plane")
    zone(G, In2_Cu, full, 0, name="ground, rest of layer 3")
    zone(VM, In2_Cu, [(4.5, 25.4), (66.0, 25.4), (66.0, 16.4), (79.3, 16.4), (79.3, 31.0), (72.0, 38.0), (66.0, 47.6), (4.5, 47.6)], 3, name="24 V area")
    p = [(0.8, 0.8), (74.0, 0.8), (74.0, 12.6), (65.4, 12.6), (65.4, 38.4), (54.0, 38.4)]
    for x in (52.1, 39.0, 25.9, 12.8):
        p += [(x + 1.9, 38.4), (x + 1.9, 25.0)]
        if x > 13:
            p += [(x - 13.1 + 6.7, 25.0), (x - 13.1 + 6.7, 38.4)]
    p = [q for k, q in enumerate(p) if k == 0 or q != p[k - 1]] + [(6.2, 25.0), (6.2, 38.4), (0.8, 38.4)]
    zone(V3, In2_Cu, p, 4, name="3.3 V area")


def mcu():
    s = 0.2
    # 1.1 V: from the regulator pin around the ground pad to the two core pins, inside the ring of pads
    tr("+1V1", [(34.44, 18.2), (32.95, 18.2), (32.95, 16.05), (29.05, 16.05), (29.05, 17.4), (27.56, 17.4), (26.0, 17.4), (25.4, 17.08)], s)
    tr("+1V1", [(32.95, 16.2), (35.3, 16.2), (35.85, 15.65), (36.225, 15.2)], s)
    tr("+1V1", [(34.44, 18.2), (39.0, 18.2), (39.4, 17.75)], s)
    tr(V3, [(34.44, 15.8), (35.0, 15.8), (35.25, 15.55), (35.25, 14.2), (35.8, 13.65), (36.225, 13.6)], s)
    tr(V3, [(34.44, 15.4), (35.25, 15.4)], s)
    tr(V3, [(34.44, 17.4), (36.425, 17.45)], s); tr(V3, [(34.44, 17.8), (35.9, 17.8), (36.3, 17.5)], s)
    tr(V3, [(34.0, 17.4), (33.5, 17.55), (34.0, 17.8)], s); via(V3, 33.48, 17.55, 0.5)
    tr(V3, [(27.56, 17.8), (28.3, 17.8), (28.48, 17.92)], s); via(V3, 28.48, 17.92, 0.5)
    tr(G, [(27.56, 19.0), (29.6, 19.0)], s)
    tr(V3, [(30.0, 21.44), (30.0, 23.3)], s); tr(V3, [(33.6, 21.44), (33.6, 23.3)], s)
    tr(V3, [(30.0, 14.56), (30.0, 12.7)], s); tr(V3, [(33.6, 14.56), (33.6, 13.3), (33.125, 12.8), (33.125, 12.4)], s)
    # crystal
    tr("XIN", [(27.56, 18.6), (24.3, 18.6), (24.05, 18.85), (22.6, 18.85), (22.6, 21.0)], s)
    tr("XOUT", [(27.56, 18.2), (24.3, 18.2), (23.95, 17.85), (23.95, 15.6), (23.725, 15.4)], s)
    tr("XTAL2", [(22.075, 15.4), (19.9, 15.4)], s); tr("XTAL2", [(20.4, 15.4), (20.4, 17.15)], s)
    # flash, all on the top without a via
    tr("Q3", [(34.44, 18.6), (41.7, 18.6), (42.0, 18.3), (42.0, 15.0), (42.3, 14.7), (45.7, 14.7), (46.035, 15.05), (46.035, 16.2)], s)
    tr("QCLK", [(34.44, 19.0), (42.1, 19.0), (42.4, 18.7), (42.4, 15.4), (42.7, 15.1), (44.5, 15.1), (44.765, 15.4), (44.765, 16.2)], s)
    tr("Q0", [(34.44, 19.4), (42.5, 19.4), (42.8, 19.1), (42.8, 16.9), (43.495, 16.2)], s)
    tr("Q2", [(34.44, 19.8), (42.1, 19.8), (42.4, 20.1), (42.4, 24.4), (42.7, 24.7), (44.4, 24.7), (44.765, 24.3), (44.765, 23.4)], s)
    tr("Q1", [(34.44, 20.2), (41.7, 20.2), (42.0, 20.5), (42.0, 24.8), (42.3, 25.1), (45.7, 25.1), (46.035, 24.7), (46.035, 23.4)], s)
    tr("QCS", [(34.44, 20.6), (41.3, 20.6), (41.6, 20.9), (41.6, 25.2), (41.9, 25.5), (46.9, 25.5), (47.305, 25.1), (47.305, 23.4)], s)
    tr("QCS", [(44.6, 25.5), (44.6, 26.575)], s); tr("QCS", [(46.3, 25.5), (46.3, 26.575)], s)
    tr(V3, [(47.305, 16.2), (47.305, 13.9)], 0.3)


# ---------------------------------------------------------------- free-place search for vias
class Free:
    def __init__(self):
        self.box, self.seg, self.cir = [], [], []
        for f in board.GetFootprints():
            for p in f.Pads():
                b = p.GetBoundingBox()
                x0, y1 = XY(b.GetPosition()); x1, y0 = XY(b.GetEnd())
                L = p.GetLayerSet()
                self.box.append((x0, y0, x1, y1, p.GetNetname(), L.Contains(F_Cu), L.Contains(B_Cu), ToMM(p.GetDrillSize().x)))
        for t in board.GetTracks():
            if t.Type() == pcbnew.PCB_VIA_T:
                self.cir.append((*XY(t.GetPosition()), ToMM(t.GetWidth(F_Cu)) / 2, t.GetNetname()))
            else:
                self.seg.append((*XY(t.GetStart()), *XY(t.GetEnd()), ToMM(t.GetWidth()) / 2, t.GetNetname(), t.GetLayer()))
        self.zones = [(z.GetNetname(), z.GetLayer(), z.Outline(), (*XY(z.GetBoundingBox().GetPosition()), *XY(z.GetBoundingBox().GetEnd()))) for z in board.Zones() if not z.GetIsRuleArea() and z.GetLayer() in (F_Cu, B_Cu) and z.GetAssignedPriority() > 1]

    @staticmethod
    def dseg(x, y, s):
        x0, y0, x1, y1 = s[:4]
        l = (x1 - x0) ** 2 + (y1 - y0) ** 2
        t = 0 if l == 0 else max(0, min(1, ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / l))
        return math.hypot(x - x0 - t * (x1 - x0), y - y0 - t * (y1 - y0))

    def ok(self, n, x, y, r, layers=(F_Cu, B_Cu), c=0.16, is_via=True, inpad=False):
        if not (0.4 + r < x < W - 0.4 - r and 0.4 + r < y < H - 0.4 - r):
            return False
        for hx, hy in HOLES:
            if math.hypot(x - hx, y - hy) < (3.1 if is_via else 1.7) + r:
                return False
        if is_via and any(-3.3 - r < x - cx < -1.8 + r and 32.45 - r < y < 36.7 + r for cx in COL.values()):
            return False                                              # CAP_GROUND: no via
        for x0, y0, x1, y1, m, f, b, dr in self.box:
            if x < x0 - 1.5 or x > x1 + 1.5 or y < y0 - 1.5 or y > y1 + 1.5:
                continue
            d = math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))
            if is_via and not inpad and d < r + 0.05 and m == n:
                return False                                          # no holes in solder pads
            if m != n and d < r + c and ((f and F_Cu in layers) or (b and B_Cu in layers) or dr):
                return False
            if is_via and dr and d < 0.45:
                return False
        for s in self.seg:
            if (x < s[0] - 1.5 and x < s[2] - 1.5) or (x > s[0] + 1.5 and x > s[2] + 1.5) or (y < s[1] - 1.5 and y < s[3] - 1.5) or (y > s[1] + 1.5 and y > s[3] + 1.5):
                continue
            if s[5] != n and s[6] in layers and self.dseg(x, y, s) < r + s[4] + c:
                return False
        for vx, vy, vr, m in self.cir:
            d = math.hypot(x - vx, y - vy)
            if (m != n and d < r + vr + c) or (is_via and d < 0.6):
                return False
        for m, l, z, (bx0, by1, bx1, by0) in self.zones:
            if m != n and l in layers and bx0 - 1 < x < bx1 + 1 and by0 - 1 < y < by1 + 1 and z.Collide(P(x, y), FromMM(r + 0.21)):
                return False
        return True

    def track_ok(self, n, a, b, w, layer=F_Cu):
        k = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05))
        return all(self.ok(n, a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k, w / 2, (layer,), is_via=False) for i in range(k + 1))


def plane_vias():
    """short track and via from every surface pad on GND, 3.3 V or 24 V to its plane, unless it already has one"""
    fr = Free()
    region = {z.GetZoneName(): z for z in board.Zones()}
    missed = []
    def inside(n, x, y):
        z24, z33 = region["24 V area"].Outline().Contains(P(x, y)), region["3.3 V area"].Outline().Contains(P(x, y))
        return n == G or (n == V3 and z33) or (n == VM and z24 and not z33)
    for ref, f in FP.items():
        for p in f.Pads():
            n = p.GetNetname()
            if n not in (G, V3, VM) or p.GetDrillSize().x or ref in ("U4", "U5", "U6", "U7", "U10", "C12", "C19", "C26", "C33") or not p.GetNumber():
                continue
            x, y = XY(p.GetPosition())
            if any(m == n and math.hypot(vx - x, vy - y) < 1.9 for vx, vy, _, m in fr.cir) and ref[0] in "CR" and any(z.GetNetname() == n and z.GetAssignedPriority() > 1 and z.GetLayer() == F_Cu and z.Outline().Contains(P(x, y)) for z in board.Zones()):
                continue
            if any(s[5] == n and min(math.hypot(s[0] - x, s[1] - y), math.hypot(s[2] - x, s[3] - y)) < 0.4 and any(m == n and Free.dseg(vx, vy, s) < 0.1 for vx, vy, _, m in fr.cir) for s in fr.seg):
                continue
            b = p.GetBoundingBox()
            hw, hh = ToMM(b.GetWidth()) / 2, ToMM(b.GetHeight()) / 2
            best = None
            for d in [0.4 + 0.1 * k for k in range(18)]:
                for ang in range(0, 360, 15):
                    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                    q = (x + c * (hw + d) if abs(c) >= abs(s) else x + c * (hh + d)), (y + s * (hh + d) if abs(s) >= abs(c) else y + s * (hw + d))
                    if inside(n, *q) and fr.ok(n, *q, 0.25) and fr.track_ok(n, (x, y), q, 0.3):
                        away = math.hypot(q[0] - 31, q[1] - 18)
                        cost = d - (0.12 * away if away < 9 else 0) + (0.05 if ang % 90 else 0)
                        if best is None or cost < best[0]:
                            best = cost, q
                if best and d > 0.9:
                    break
            if best:
                q = best[1]
                tr(n, [(x, y), q], 0.3); via(n, *q, 0.5)
                fr.seg.append((x, y, *q, 0.15, n, F_Cu)); fr.cir.append((*q, 0.25, n))
            else:
                missed.append(f"{ref}.{p.GetNumber()} {n}")
    print("surface pads without a via of their own:", missed or "none")


def stitch():
    fr, k = Free(), 0
    for i in range(1, 34):
        for j in range(1, 23):
            for dx, dy in ((0, 0), (0.6, 0), (0, 0.6), (-0.6, 0), (0, -0.6), (0.6, 0.6)):
                x, y = i * 2.5 + dx, j * 2.5 - 0.5 + dy
                if fr.ok(G, x, y, 0.3, c=0.21) and not any(m == G and math.hypot(x - vx, y - vy) < 1.8 for vx, vy, _, m in fr.cir):
                    via(G, x, y); fr.cir.append((x, y, 0.3, G)); k += 1
                    break
    print("extra ground vias:", k)


def silk():
    for ref, s in LABEL.items():
        xs = [pad(ref, str(k))[0] for k in range(1, 5) if any(p.GetNumber() == str(k) for p in FP[ref].Pads())]
        text(s, (min(xs) + max(xs)) / 2, 47.7 if ref.startswith("JM") else 6.2)
        if ref.startswith("JM"):                       # the coil end at each pin
            for x, t in zip(xs, ("A2", "A1", "B1", "B2")):
                text(t, x, 49.35)


# part numbers on the board: x, y, rotation. No free place beside the part for D3, D8, J1; the plugs JM_ and JS_ carry their use instead
NUMBER = {"D1": (82.85, 21.98, 0), "D2": (66.45, 16.97, 0), "D4": (64.27, 17.55, 90), "D5": (57.15, 13.0, 0), "D6": (70.65, 37.87, 0), "D7": (65.85, 49.07, 0), "D9": (64.75, 20.28, 0),
          "D10": (10.87, 16.67, 90), "F1": (83.5, 18.96, 90), "J2": (81.39, 54.2, 0), "J3": (16.1, 24.02, 0), "U1": (79.52, 28.52, 0), "U2": (61.32, 39.92, 0), "U3": (71.58, 48.48, 0),
          "U4": (16.93, 38.77, 0), "U5": (30.02, 38.77, 0), "U6": (43.13, 38.77, 0), "U7": (56.23, 38.77, 0), "U8": (21.37, 11.57, 0), "U9": (56.57, 9.67, 0), "U10": (36.65, 18.98, 0), "U11": (40.8, 19.72, 0)}


def numbers():
    for ref, (x, y, rot) in NUMBER.items():
        t = FP[ref].Reference()
        t.SetLayer(pcbnew.F_SilkS); t.SetKeepUpright(False)
        t.SetTextSize(VECTOR2I(FromMM(1.0), FromMM(1.0))); t.SetTextThickness(FromMM(0.15))
        t.SetTextAngleDegrees(rot); t.SetPosition(P(x, y))


def more_silk():
    for t, x, y in (("+", 76.3, 3.2), ("-", 76.3, 9.2), ("USB", 81.6, 43.0), ("BOOT", 57.9, 24.4), ("RST", 57.2, 17.75), ("3V3", 5.1, 9.6), ("1V1", 5.1, 12.6), ("UART", 5.4, 15.6), ("GND", 8.5, 14.5),
                    ("FW", 10.6, 22.4), ("5V", 59.2, 22.4), ("3V3", 62.7, 22.4), ("24V", 73.4, 12.2), ("VIN", 82.5, 25.7), ("VM", 79.45, 25.7), ("5V", 75.2, 38.6),
                    ("CLK", 17.9, 22.0), ("GND", 17.9, 19.46), ("DIO", 17.9, 16.92)):
        text(t, x, y)
    text("24 V", 76.3, 6.2, rot=90)
    text("Four-motor controller, revision A, 2026-12-31", 42.5, 32.0, 1.4, layer=pcbnew.B_SilkS)
    text("Sense resistors 0.22 ohm. Plugs in and out only with the power off.", 42.5, 24.0, 1.0, layer=pcbnew.B_SilkS)


RULES = """(version 1)
# Limits of JLCPCB for 4 layers, https://jlcpcb.com/capabilities/pcb-capabilities, read 2026-12-30
(rule "copper to plated part holes, inner layers"
  (layer inner)
  (condition "A.Type == 'Pad' && A.Pad_Type == 'Through-hole'")
  (constraint hole_clearance (min 0.3mm)))
(rule "own holes of the USB socket, as in the KiCad footprint"
  (condition "A.Type == 'Pad' && B.Type == 'Pad' && A.memberOfFootprint('J2') && B.memberOfFootprint('J2')")
  (constraint hole_clearance (min 0.18mm)))
(rule "motor plugs side by side: bodies 0.7 apart, courtyards touch"
  (condition "A.Reference == 'JM_*' && (B.Reference == 'JM_*' || B.Reference == 'H*')")
  (constraint courtyard_clearance (min -0.7mm)))
"""


def rules():
    (KI / f"{NAME}.kicad_dru").write_text(RULES)
    libs = sorted({p["fp"].split(":")[0] for p in PARTS.values()} | {"MountingHole"})
    (KI / "fp-lib-table").write_text("(fp_lib_table\n  (version 7)\n" + "".join(f'  (lib (name "{l}")(type "KiCad")(uri "${{KICAD10_FOOTPRINT_DIR}}/{l}.pretty")(options "")(descr ""))\n' for l in libs) + ")\n")


# JLC04161H-7628, https://jlcpcb.com/impedance, read 2026-12-31: thickness in mm, dielectric constant. Solder mask from the same page: 0.6 mil over tracks, 3.8
STACK = [("F.SilkS", "Top Silk Screen"), ("F.Paste", "Top Solder Paste"), ("F.Mask", "Top Solder Mask", 0.01524, 3.8), ("F.Cu", "copper", 0.035), ("dielectric 1", "prepreg", 0.2104, 4.4, "7628"),
         ("In1.Cu", "copper", 0.0152), ("dielectric 2", "core", 1.065, 4.6, "FR4"), ("In2.Cu", "copper", 0.0152), ("dielectric 3", "prepreg", 0.2104, 4.4, "7628"), ("B.Cu", "copper", 0.035),
         ("B.Mask", "Bottom Solder Mask", 0.01524, 3.8), ("B.Paste", "Bottom Solder Paste"), ("B.SilkS", "Bottom Silk Screen")]


def stack(f):
    """KiCad's Python cannot set the layer stack, so it goes into the saved file as text"""
    t = "\t(setup\n\t\t(stackup\n"
    for n, kind, *v in STACK:
        t += f'\t\t\t(layer "{n}" (type "{kind}")' + (f" (thickness {v[0]})" if v else "") + (f' (material "{v[2]}")' if len(v) > 2 else "") + (f" (epsilon_r {v[1]})" if len(v) > 1 else "") + ")\n"
    s = Path(f).read_text()
    assert s.count("\t(setup\n") == 1 and "(stackup" not in s
    Path(f).write_text(s.replace("\t(setup\n", t + "\t\t)\n"))


# ---------------------------------------------------------------- build
def autorouted():
    f = KI / "autorouted.csv"
    if not f.exists():
        return
    for r in csv.DictReader(open(f)):
        if r["kind"] == "via":
            via(r["net"], float(r["x1"]), float(r["y1"]), float(r["width"]), 0.3)
        else:
            tr(r["net"], [(float(r["x1"]), float(r["y1"])), (float(r["x2"]), float(r["y2"]))], float(r["width"]), {"F": F_Cu, "B": B_Cu}[r["layer"]])


def hand():
    setup(); outline(); place()
    for i, (n, x) in enumerate(COL.items()):
        driver(n, x, i)
    usb(); power(); mcu()
    plane_vias()


def job(path):
    """plain text for the grid router: every copper shape with its net, layer and connected group"""
    sh = []                                                        # kind, net, layers (1 top, 2 bottom), x0, y0, x1, y1, half width, hole
    for f in board.GetFootprints():
        for p in f.Pads():
            b = p.GetBoundingBox()
            (x0, y1), (x1, y0) = XY(b.GetPosition()), XY(b.GetEnd())
            L = p.GetLayerSet()
            l = (1 if L.Contains(F_Cu) else 0) | (2 if L.Contains(B_Cu) else 0)
            if l:
                sh.append(["P", p.GetNetname(), l, x0, y0, x1, y1, 0, ToMM(p.GetDrillSize().x)])
    for t in board.GetTracks():
        if t.Type() == pcbnew.PCB_VIA_T:
            sh.append(["V", t.GetNetname(), 3, *XY(t.GetPosition()), *XY(t.GetPosition()), ToMM(t.GetWidth(F_Cu)) / 2, 0.3])
        else:
            sh.append(["T", t.GetNetname(), 1 if t.GetLayer() == F_Cu else 2, *XY(t.GetStart()), *XY(t.GetEnd()), ToMM(t.GetWidth()) / 2, 0])
    areas = []
    for z in board.Zones():
        if z.GetIsRuleArea() or z.GetLayer() not in (F_Cu, B_Cu):
            continue
        b = z.GetBoundingBox()
        (x0, y1), (x1, y0) = XY(b.GetPosition()), XY(b.GetEnd())
        areas.append(len(sh))
        g = 0.1
        for i in range(int((x1 - x0) / g) + 1):                     # area as short upright strips
            x, run = x0 + g * i + g / 2, None
            for j in range(int((y1 - y0) / g) + 2):
                y = y0 + g * j
                if z.Outline().Contains(P(x, y)):
                    run = [y, y] if run is None else [run[0], y]
                elif run:
                    sh.append(["Z", z.GetNetname(), 1 if z.GetLayer() == F_Cu else 2, x, run[0], x, run[1], 0.05, 0]); run = None
    par = list(range(len(sh)))
    def root(i):
        while par[i] != i:
            i = par[i]
        return i
    def gap(a, b):                                                  # good enough for copper drawn to meet at centers
        def pts(s):
            n = max(1, int(math.hypot(s[5] - s[3], s[6] - s[4]) / 0.1))
            return [(s[3] + (s[5] - s[3]) * k / n, s[4] + (s[6] - s[4]) * k / n) for k in range(n + 1)] if s[0] != "P" else None
        A, B = pts(a), pts(b)
        if A is None and B is None:
            return max(a[3] - b[5], b[3] - a[5], a[4] - b[6], b[4] - a[6])
        if A is None:
            a, b, A, B = b, a, B, A
        if B is None:
            return min(math.hypot(max(b[3] - x, 0, x - b[5]), max(b[4] - y, 0, y - b[6])) for x, y in A) - a[7]
        return min(math.hypot(x - u, y - v) for x, y in A for u, v in B) - a[7] - b[7]
    for i, k in zip(areas, areas[1:] + [len(sh)]):                  # the strips of one area belong together, no tracks between them
        for j in range(i, k):
            par[root(j)] = root(i)
    by = {}
    for i, s in enumerate(sh):
        by.setdefault(s[1], []).append(i)
    for n, ids in by.items():
        if not n:
            continue
        plane = None
        for k, i in enumerate(ids):
            if n in (G, V3, VM) and sh[i][8] and (n != V3 or True):
                if plane is None:
                    plane = i
                par[root(i)] = root(plane)
            for j in ids[:k]:
                if root(i) != root(j) and sh[i][2] & sh[j][2] and gap(sh[i], sh[j]) < -0.01:
                    par[root(i)] = root(j)
    with open(path, "w") as f:
        for x in COL.values():                                      # keep other tracks off the copper behind the drivers
            f.write(f"P - 2 {x - 2.3} 35.7 {x + 2.3} 40.3 0 0 -1\n")
        f.write("P - 1 19.3 13.4 24.6 21.8 0 0 -1\n")                   # and off the crystal
        for i, s in enumerate(sh):
            f.write(f"{s[0]} {s[1] or '-'} {s[2]} " + " ".join(f"{v:.4f}" for v in s[3:]) + f" {root(i)}\n")
        for x, y in HOLES:
            f.write(f"H - 3 {x} {y} {x} {y} 3.0 2.7 -1\n")


def check():
    b = pcbnew.LoadBoard(str(KI / f"{NAME}.kicad_pcb"))
    got, fps = {}, {f.GetReference(): f for f in b.GetFootprints()}
    for ref, f in fps.items():
        for p in f.Pads():
            if p.GetNetname():
                got.setdefault((ref, p.GetNumber()), set()).add(p.GetNetname())
    want = {(r, k): {n} for r, p in PARTS.items() for k, n in p["pads"].items()}
    print(f"netlist: {len(want)} connections in board.net, {len(got)} on the board, differences: {[(k, want.get(k), got.get(k)) for k in set(want) | set(got) if want.get(k) != got.get(k)] or 'none'}")
    print("parts differ:", sorted(set(PARTS) ^ {r for r in fps if not re.match(r"H\d$", r)}) or "none",
          "| values or footprints differ:", [r for r, p in PARTS.items() if fps[r].GetValue() != p["value"] or fps[r].GetFPIDAsString() != p["fp"]] or "none")
    bb = [s for s in b.GetDrawings() if s.GetLayer() == pcbnew.Edge_Cuts]
    xs = [XY(q) for s in bb for q in (s.GetStart(), s.GetEnd())]
    print("outline:", [round(v, 3) for v in (min(x for x, _ in xs), min(y for _, y in xs), max(x for x, _ in xs), max(y for _, y in xs))], "thickness", ToMM(b.GetDesignSettings().GetBoardThickness()))
    print("holes:", [(round(XY(fps[f"H{i}"].GetPosition())[0], 3), round(XY(fps[f"H{i}"].GetPosition())[1], 3), ToMM(next(iter(fps[f"H{i}"].Pads())).GetDrillSize().x)) for i in range(1, 5)])
    for ref in list(LABEL) + ["J1", "J2"]:
        q = [XY(p.GetPosition()) for p in fps[ref].Pads() if p.GetNumber()]
        print(f"  {ref}: center of the pins x {(min(x for x, _ in q) + max(x for x, _ in q)) / 2:.2f}, y {(min(y for _, y in q) + max(y for _, y in q)) / 2:.2f}; pin 1 at {[tuple(round(v, 2) for v in XY(p.GetPosition())) for p in fps[ref].Pads() if p.GetNumber() in ('1', 'A1')][0]}")


def fab():
    import subprocess, zipfile
    cli = next(p / "MacOS/kicad-cli" for p in Path(pcbnew.__file__).resolve().parents if (p / "MacOS/kicad-cli").exists())
    d, pcb = OUT / "fab", str(KI / f"{NAME}.kicad_pcb")
    d.mkdir(exist_ok=True)
    layers = "F.Cu,GND_plane,Power_plane,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts"
    subprocess.run([cli, "pcb", "export", "gerbers", "--layers", layers, "--subtract-soldermask", "--use-drill-file-origin", "--no-x2", "-o", str(d) + "/", pcb], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([cli, "pcb", "export", "drill", "--format", "excellon", "--drill-origin", "plot", "--excellon-separate-th", "--excellon-units", "mm", "-o", str(d) + "/", pcb], check=True, stdout=subprocess.DEVNULL)
    g = sorted(p for p in d.iterdir() if p.suffix.startswith(".g") or p.suffix == ".drl")
    with zipfile.ZipFile(d / f"{NAME}_gerbers.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in g:
            z.write(p, p.name)
    b = pcbnew.LoadBoard(pcb)
    kinds, pos = {}, []
    for f in b.GetFootprints():
        ref = f.GetReference()
        if not PARTS.get(ref, {}).get("lcsc"):
            continue
        kinds.setdefault((PARTS[ref]["lcsc"], PARTS[ref]["value"], PARTS[ref]["fp"].split(":")[1]), []).append(ref)
        q = [XY(p.GetPosition()) for p in f.Pads()]
        tht = any(p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for p in f.Pads()) and ref[0] in "JU" and ref not in ("J2", "U4", "U5", "U6", "U7", "U10")
        x, y = ((min(v[k] for v in q) + max(v[k] for v in q)) / 2 for k in (0, 1)) if tht else XY(f.GetPosition())      # plug-in parts: middle of the pins
        pos.append([ref, f"{x:.3f}mm", f"{y:.3f}mm", "Top", round(f.GetOrientationDegrees() % 360, 1)])
    nat = lambda r: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", r)]
    with open(d / "jlcpcb_parts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for (l, v, fp), rs in sorted(kinds.items()):
            w.writerow([v, ",".join(sorted(rs, key=nat)), fp, l])
    with open(d / "jlcpcb_placement.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"]); w.writerows(sorted(pos, key=lambda p: nat(p[0])))
    print("fab files:", sorted(p.name for p in d.iterdir()), len(pos), "fitted parts")


def main():
    a = sys.argv[1:]
    if a[:1] == ["--check"]:
        return check()
    if a[:1] == ["--fab"]:
        return fab()
    hand()
    if a[:1] == ["--job"]:
        job(a[1])
        return
    autorouted()
    e = 0.4
    full = [(e, e), (W - e, e), (W - e, H - e), (e, H - e)]
    zone(G, F_Cu, full, 0, solid=False, name="ground, top")
    zone(G, B_Cu, full, 0, solid=False, name="ground, bottom")
    stitch(); silk(); more_silk(); numbers()
    board.GetTitleBlock().SetTitle("Four-motor controller")
    board.GetTitleBlock().SetDate("2026-12-31"); board.GetTitleBlock().SetRevision("A")
    f = str(KI / f"{NAME}.kicad_pcb")
    pcbnew.SaveBoard(f, board)
    stack(f)
    rules()
    b2 = pcbnew.LoadBoard(f)                           # fill the areas on a freshly read board
    pcbnew.ZONE_FILLER(b2).Fill(b2.Zones())
    pcbnew.SaveBoard(f, b2)
    print("saved, tracks and vias:", len(board.GetTracks()))


main()
