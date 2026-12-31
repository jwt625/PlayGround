# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab", "shapely"]
# ///
"""Paper print of the controller board: page 1 at 1:1, page 2 at 2:1 with a list of things to compare. DevLog-013 section 7.
    uv run electronics/print_sheet.py            writes out/board_1to1.pdf
    uv run electronics/print_sheet.py --check    prints the clearances (converter, plugs, screws); writes nothing
Reads kicad/wemacro_controller.kicad_pcb with the Python that comes with KiCad 10 (set KICAD_PYTHON if it is elsewhere).
Coordinates: mm, seen from the top, x to the right, y up, origin at the lower left corner of the board."""
import json, math, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PCB = HERE / "kicad/wemacro_controller.kicad_pcb"
OX, OY = 50.0, 106.0
KIPY = os.environ.get("KICAD_PYTHON", "/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3")


def dump():                                             # runs inside KiCad's Python
    import pcbnew
    mm = pcbnew.ToMM
    b = pcbnew.LoadBoard(str(PCB))
    P = lambda v: (round(mm(v.x) - OX, 4), round(OY - mm(v.y), 4))

    def polys(s):
        r = []
        for i in range(s.OutlineCount()):
            o = s.Outline(i)
            r.append([P(o.CPoint(k)) for k in range(o.PointCount())])
        return r

    def shape(g):
        t = g.GetShape()
        if t == pcbnew.SHAPE_T_SEGMENT:
            return [P(g.GetStart()), P(g.GetEnd())]
        if t in (pcbnew.SHAPE_T_CIRCLE, pcbnew.SHAPE_T_ARC):
            c, s = P(g.GetCenter()), P(g.GetStart())
            r, a0 = math.dist(c, s), math.atan2(s[1] - c[1], s[0] - c[0])
            sweep = 2 * math.pi if t == pcbnew.SHAPE_T_CIRCLE else -g.GetArcAngle().AsRadians()
            return [(c[0] + r * math.cos(a0 + sweep * k / 48), c[1] + r * math.sin(a0 + sweep * k / 48)) for k in range(49)]
        if t == pcbnew.SHAPE_T_RECT:
            (x, y), (u, v) = P(g.GetStart()), P(g.GetEnd())
            return [(x, y), (u, y), (u, v), (x, v), (x, y)]
        if t == pcbnew.SHAPE_T_POLY:
            q = polys(g.GetPolyShape())[0]
            return q + q[:1]
        raise SystemExit(f"shape {t} is not handled")

    d = dict(edge=[], parts={}, tracks=[])
    for g in b.GetDrawings():
        if g.GetLayer() == pcbnew.Edge_Cuts:
            d["edge"].append(shape(g))
    for f in b.GetFootprints():
        p = dict(value=f.GetValue(), at=P(f.GetPosition()), fab=[], pads=[], cy=polys(f.GetCourtyard(pcbnew.F_CrtYd)))
        for g in f.GraphicalItems():
            if g.GetClass() == "PCB_SHAPE" and g.GetLayer() == pcbnew.F_Fab:
                p["fab"].append(shape(g))
        for a in f.Pads():
            h, s = a.GetDrillSize(), pcbnew.SHAPE_POLY_SET()
            if a.IsOnLayer(pcbnew.F_Cu):
                a.TransformShapeToPolygon(s, pcbnew.F_Cu, 0, pcbnew.FromMM(0.005), pcbnew.ERROR_INSIDE)
            turn = a.GetOrientationDegrees() % 180
            hw, hh = mm(h.x), mm(h.y)
            p["pads"].append(dict(n=a.GetNumber(), at=P(a.GetPosition()), drill=(hh, hw) if abs(turn - 90) < 1 else (hw, hh), net=a.GetNetname(), poly=polys(s)))
        d["parts"][f.GetReference()] = p
    for t in b.GetTracks():
        v = t.GetClass() == "PCB_VIA"
        d["tracks"].append(dict(via=v, a=P(t.GetStart()), b=P(t.GetEnd()), w=mm(t.GetWidth(pcbnew.F_Cu) if v else t.GetWidth()), layer=t.GetLayerName(), net=t.GetNetname()))
    print("JSON" + json.dumps(d))


def load():
    r = subprocess.run([KIPY, __file__, "--dump"], capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("JSON")]
    if not line:
        raise SystemExit(r.stderr)
    return json.loads(line[0][4:])


# ---------------------------------------------------------------- sizes from the makers' drawings (LCSC data sheets by part number, opened 2026-12-31)
def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


CONV = dict(w=11.6, d=8.0, near=2.3, tol=0.5)            # pins 2.3 from the near side; "general tolerances 0.5"
TERM = dict(depth=7.6, back=4.0, length=10.0, rib=0.67)  # pins 4.0 from the back; a rib of 0.67 on one end
PLUG = {2: 7.3, 3: 9.8, 4: 12.3}                         # width of the cable plug XHP-2, 3, 4
HEAD = 5.0                                               # M2.5 pan head; socket head 4.5, washer 6.0
BODYMAX = {"C2": (3.4, 1.8), "C3": (2.15, 1.4), "D6": (4.5, 2.8), "D2": (4.85, 3.94)}   # largest body, from the drawings


def conv(p, tol=0.0, dy=0.0):                            # every side at its own worst case; middle in x taken as the middle pin
    x, y = p["pads"][1]["at"]
    y += dy
    return x - (CONV["w"] + tol) / 2, y - CONV["near"] - tol, x + (CONV["w"] + tol) / 2, y + CONV["d"] - CONV["near"] + (2 * tol)


def term(p):
    x, y = p["pads"][0]["at"]
    m = (y + p["pads"][1]["at"][1]) / 2
    return x - TERM["back"], m - TERM["length"] / 2, x - TERM["back"] + TERM["depth"], m + TERM["length"] / 2


# ---------------------------------------------------------------- drawing
MOTOR = {"JM_TURN": ("TURN", "motor"), "JM_X": ("STAGE X", "motor"), "JM_Y": ("STAGE Y", "motor"), "JM_TILT": ("TILT", "motor")}
SWITCH = {"JS_X_IN": ("X IN", "switch"), "JS_Y_IN": ("Y IN", "switch"), "JS_X_OUT": ("X OUT", "switch"), "JS_Y_OUT": ("Y OUT", "switch"),
          "JS_TILT_H": ("TILT", "switch"), "JS_TURN_H": ("TURN", "switch")}


def sheet():
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase.pdfmetrics import registerFont, stringWidth
    from reportlab.pdfbase.ttfonts import TTFont
    fonts = ["Helvetica", "Helvetica-Bold"]             # Arial goes into the file, so no printer swaps the letters
    for i, n in enumerate(("Arial", "Arial Bold")):
        q = Path(f"/System/Library/Fonts/Supplemental/{n}.ttf")
        if q.exists():
            registerFont(TTFont(n, str(q))); fonts[i] = n
    d = load()
    parts = d["parts"]
    out = HERE / "out/board_1to1.pdf"
    PW, PH = 215.9, 279.4
    c = canvas.Canvas(str(out), pagesize=(PW * mm, PH * mm), invariant=1)
    c.setTitle("Controller board, 1:1 paper print")
    c.setViewerPreference("PrintScaling", "None")

    def txt(s, x, y, h=2.6, bold=False, mid=False, rot=0, white=False):      # h: letter height of the font in mm
        f = fonts[bold]
        c.saveState(); c.translate(x * mm, y * mm); c.rotate(rot)
        w = stringWidth(s, f, h * mm)
        if white:
            c.setFillGray(1); c.rect((-w / 2 if mid else 0) - 0.3 * mm, -0.25 * h * mm, w + 0.6 * mm, h * 1.05 * mm, stroke=0, fill=1)
        c.setFillGray(0); c.setFont(f, h * mm)
        (c.drawCentredString if mid else c.drawString)(0, 0, s)
        c.restoreState()

    def path(pts, fill=None, lw=0.12, dash=None):
        c.setLineWidth(lw * mm); c.setDash([v * mm for v in dash] if dash else [])
        p = c.beginPath(); p.moveTo(pts[0][0] * mm, pts[0][1] * mm)
        for q in pts[1:]:
            p.lineTo(q[0] * mm, q[1] * mm)
        if fill is not None:
            p.close(); c.setFillGray(fill)
        c.drawPath(p, stroke=1 if lw else 0, fill=0 if fill is None else 1)
        c.setDash([])

    def check_line(x, y, vertical):
        c.setLineWidth(0.15 * mm); c.setLineCap(0)
        e = (0, 100) if vertical else (100, 0)
        c.line(x * mm, y * mm, (x + e[0]) * mm, (y + e[1]) * mm)
        for k in (0, 100):
            if vertical:
                c.line((x - 2) * mm, (y + k) * mm, (x + 2) * mm, (y + k) * mm)
            else:
                c.line((x + k) * mm, (y - 2) * mm, (x + k) * mm, (y + 2) * mm)
        if vertical:
            txt("100 mm", x - 1.2, y + 50, 3, mid=True, rot=90)
        else:
            txt("100 mm", x + 50, y + 1.2, 3, mid=True)

    def board(bx, by, k):                                # lower left corner of the board on the page, scale
        T = lambda q: (bx + k * q[0], by + k * q[1])
        L = lambda pts, **a: path([T(q) for q in pts], **a)
        for p in parts.values():
            for a in p["pads"]:
                for q in a["poly"]:
                    L(q, fill=0.82, lw=0.05)
        for r, p in parts.items():
            if r in ("U1", "J1"):                        # these two from the makers' drawings, KiCad's outlines are 0.2 to 0.5 off
                continue
            for q in p["fab"]:
                L(q, lw=0.1 if k == 1 else 0.14)
        L(rect(*conv(parts["U1"])), lw=0.25)
        L(rect(*conv(parts["U1"], CONV["tol"])), lw=0.12, dash=(0.8, 0.5))
        x0, y0, x1, y1 = term(parts["J1"])
        L(rect(x0, y0, x1, y1), lw=0.25)
        L([(x0 + 0.6, y1), (x0 + 0.6, y1 + TERM["rib"]), (x0 + 1.8, y1 + TERM["rib"]), (x0 + 1.8, y1)], lw=0.12)
        for e in d["edge"]:
            L(e, lw=0.3)
        for p in parts.values():
            for a in p["pads"]:
                w, h = a["drill"]
                if max(w, h) < 0.45:                     # cooling holes
                    continue
                X, Y = T(a["at"])
                big = min(w, h) > 2.5
                c.setLineWidth(0.12 * mm); c.setFillGray(1)
                c.roundRect((X - k * w / 2) * mm, (Y - k * h / 2) * mm, k * w * mm, k * h * mm, k * min(w, h) / 2 * mm, stroke=1, fill=1)
                s = k * (3.4 if big else min(w, h) / 2)
                c.setLineWidth(0.08 * mm)
                c.line((X - s) * mm, Y * mm, (X + s) * mm, Y * mm); c.line(X * mm, (Y - s) * mm, X * mm, (Y + s) * mm)
                if big:
                    c.setDash([0.8 * mm, 0.5 * mm]); c.circle(X * mm, Y * mm, k * HEAD / 2 * mm); c.setDash([])

        def mark(x, y, h, left=False):                               # filled triangle, tip at the pin
            X, Y = T((x, y)); s = 0.9 if k == 1 else 1.4
            path([(X, Y), (X - s * 0.6, Y + h * s), (X + s * 0.6, Y + h * s), (X, Y)], fill=0, lw=0)
            txt("1", X + s * (-2.1 if left else 0.9), Y + (0.1 if h > 0 else -1.7 * k ** 0.4), 2.1 * k ** 0.5)
        for tab, s in ((MOTOR, -1), (SWITCH, 1)):
            for r, (a, b) in tab.items():
                p = parts[r]
                xs = [q[0] for z in p["fab"] for q in z]
                m = (min(xs) + max(xs)) / 2
                x, y = p["pads"][0]["at"]
                mark(x, y + s * 1.2, s, s < 0)
                X, Y = T((m, 56.0 if s < 0 else 0.0))     # names on the part that reaches past the edge
                u, v = (2.05, 0.45) if s < 0 else (-1.95, -3.65)
                txt(a, X, Y + k * u, 1.9 * k, True, True); txt(b, X, Y + k * v, 1.65 * k, mid=True)
        z = 1.75 if k == 1 else 3.0                      # letter height for parts
        N = lambda s, x, y, h=z, **a: txt(s, *T((x, y)), h, mid=True, **a)
        x, y = parts["U1"]["at"]
        N("5 V converter", 72.04, 30.0, 1.55 * k, bold=True)
        mark(x, y + 1.1, 1)
        N("24 V", 79.6, 5.45, 1.6 * k, bold=True)
        for a, s in zip(parts["J1"]["pads"], "+-"):
            X, Y = T((a["at"][0] + 2.3, a["at"][1]))
            txt("+" if s == "+" else "\u2013", X, Y - 1.1 * k, 3.2 * k, True, True)
        X, Y = T((parts["J1"]["at"][0] - 2.2, parts["J1"]["at"][1]))
        txt("1", X, Y - 0.7 * k ** 0.5, 2.1 * k ** 0.5, mid=True)
        N("USB-C", 82.6, 48.7, z * 1.2, bold=True, rot=90)
        for n, m in (("TURN", 12.8), ("X", 25.9), ("Y", 39.0), ("TILT", 52.1)):
            N("driver", m, 37.3, 1.3 * k, white=True)
        N("RP2040", 31.0, 17.6, z, white=True); N("flash", 45.4, 19.4, z, white=True)
        N("BOOT", 52.4, 20.7, 1.2 * k, white=True); N("RESET", 52.4, 14.7, 1.1 * k, white=True)
        N("fuse", 79.5, 14.6, z)
        if k > 1:
            N("capacitors", 79.6, 21.75, 2.0)
        for r in ("U2", "U3", "U4", "U5", "U6", "U7", "U8", "U10", "U11", "U9"):       # dot beside pin 1 of the chips
            if r in parts:
                p = parts[r]; a = next(q for q in p["pads"] if q["n"] == "1")["at"]; o = p["at"]
                X, Y = T((a[0] + (o[0] - a[0]) * 0.27, a[1] + (o[1] - a[1]) * 0.27))
                c.setFillGray(0); c.circle(X * mm, Y * mm, 0.17 * k * mm, stroke=0, fill=1)

    # page 1
    txt("Controller board for four motors, top face, 1:1", 25, 258, 5, True)
    txt("Print at 100 %, no fit to page, then measure both 100 mm lines.", 25, 250, 3.8)
    check_line(58, 232, False)
    check_line(37, 115, True)
    board(65.0, 140.0, 1)
    txt("85.0", 65 + 42.5, 127, 3, mid=True); txt("56.0", 163, 168, 3, mid=True, rot=90)
    for x in (65, 150):
        c.setLineWidth(0.1 * mm); c.line(x * mm, 128 * mm, x * mm, 134 * mm)
    c.line(65 * mm, 128 * mm, 102 * mm, 128 * mm); c.line(113 * mm, 128 * mm, 150 * mm, 128 * mm)
    for y in (140, 196):
        c.line(158 * mm, y * mm, 163 * mm, y * mm)
    c.line(162 * mm, 140 * mm, 162 * mm, 163 * mm); c.line(162 * mm, 173 * mm, 162 * mm, 196 * mm)
    y = 104
    for s in ("Thick line: board edge, 85.0 x 56.0 mm. Thin lines: parts, also where they reach past the edge. Gray: solder pads. White circles: holes.",
              "Filled triangle and 1: first pin of a plug. Dot: first pin of a chip.",
              "Dashed frame at the 5 V converter: its largest size. Dashed circles: screw heads of 5.0 mm. Tiny holes are left out."):
        txt(s, 25, y, 2.9); y -= 5
    c.showPage()

    # page 2
    txt("The same board at 2:1, for reading", 22, 263, 4.6, True)
    txt("Do not lay parts on this page.", 110, 263, 3.4)
    board(22.0, 138.0, 2)
    y = 116
    txt("Compare on page 1", 22, y, 4.2, True)
    cols = (22, 68, 128)
    y -= 6
    for x, s in zip(cols, ("Part", "Size in mm, from the drawings", "Look at")):
        txt(s, x, y, 2.8, True)
    rows = [
        (("24 V screw terminal", "KF301-5.0-2P (C474881)"), ("pins 5.0 apart, holes 1.3 in the board", "body 10.0 x 7.6, rib 0.67 on one end"),
         ("Pins on the two holes, wire openings to", "the board edge, rib clear of the fuse.")),
        (("5 V converter", "K7805M-1000R3 (C5369649)"), ("pins 2.54 apart, body 11.6 x 8.0, +/-0.5", "pins 2.3 from the near long side"),
         ("Pin 1 at the mark. Gap to the two capacitors", "in front: 1.0 as drawn, 0.4 at the largest sizes.")),
        (("USB-C socket", "HC-TYPE-C-16P-01A (C2894897)"), ("shell 8.94 x 7.35, +/-0.25 in length", "front pegs 8.64 apart"),
         ("Pegs on the long holes, front about 0.7 past", "the edge. Push a cable in: plug clear of the edge.")),
        (("Motor plugs, JST XH, 4 pins", "S4B-XH-A-1 (C163037)"), ("pins 2.5 apart, 13.1 from plug to plug", "socket 12.4 wide, cable plug 12.3 wide"),
         ("Lay cable plugs side by side: 0.8 between", "them. Can you grip and pull one?")),
        (("Switch plugs, JST XH", "2 and 3 pins"), ("sockets 7.4 and 9.9 wide", "cable plugs 7.3 and 9.8 wide"),
         ("Cable plugs side by side, at least 1.3", "between them.")),
        (("Four M2.5 screws", ""), ("holes 2.7; heads: socket 4.5, pan 5.0", "washer 6.0"),
         ("Head on each hole, clear of the plugs. The", "holes at the motor plugs are the tight ones.")),
    ]
    y -= 2
    for r in rows:
        c.setLineWidth(0.1 * mm); c.line(22 * mm, y * mm, 196 * mm, y * mm)
        for x, t in zip(cols, r):
            for i, s in enumerate(t):
                txt(s, x, y - 4.2 - 4 * i, 2.7)
        y -= 10.6
    c.line(22 * mm, y * mm, 196 * mm, y * mm)
    txt("Paper cannot show heights, soldering or the fit of a pin in its hole.", 22, y - 5, 2.7)
    c.showPage(); c.save()
    print("wrote", out)


# ---------------------------------------------------------------- clearances
def check():
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union
    d = load(); parts = d["parts"]
    fab = {}
    for r, p in parts.items():
        q = [LineString(z) for z in p["fab"] if len(z) > 1]
        if q:
            fab[r] = unary_union(q).convex_hull
    big = dict(fab)
    for r, (l, w) in BODYMAX.items():
        x, y = parts[r]["at"]; big[r] = box(x - l / 2, y - w / 2, x + l / 2, y + w / 2)
    x0, y0, x1, y1 = term(parts["J1"])
    fab["J1"] = box(x0, y0, x1, y1).union(box(x0, y1, x0 + 2, y1 + TERM["rib"]))
    big["J1"] = box(x0 - .3, y0 - .15, x1 + .3, y1 + .15).union(box(x0 - .3, y1, x0 + 2, y1 + TERM["rib"] + .35))
    pins = parts["U1"]["pads"]
    print("converter pins", [(a["n"], a["at"], a["drill"], a["net"]) for a in pins])
    hole = pins[0]["drill"][0]
    play = (math.sqrt(hole ** 2 - 0.7 ** 2) - 0.3) / 2
    print(f"play of the pins in the {hole:.2f} holes, across the body: {play:.2f}; along: {(math.sqrt(hole**2-.3**2)-.7)/2:.2f}")

    def signed(a, b):                                    # distance, or minus the depth of the overlap
        if not a.intersects(b):
            return a.distance(b)
        i = a.intersection(b).bounds
        return -min(i[2] - i[0], i[3] - i[1])
    print("part  what  gap nominal | converter largest | and neighbor largest | and pin play")
    for r in fab:
        if r == "U1":
            continue
        a = signed(box(*conv(parts["U1"])), fab[r])
        if a < 3:
            m = box(*conv(parts["U1"], CONV["tol"]))
            print(f"{r:5s} {parts[r]['value'][:16]:16s} {a:6.2f} {signed(m, fab[r]):6.2f} {signed(m, big[r]):6.2f} {signed(m.buffer(play, join_style=2), big[r]):6.2f}")
    print("terminal largest, gap to neighbors under 3:")
    for r in fab:
        if r != "J1" and fab[r].distance(fab["J1"]) < 3:
            print(f"  {r:5s} {parts[r]['value'][:16]:16s} nominal {signed(fab['J1'], fab[r]):.2f}  largest {signed(big['J1'], big[r]):.2f}")
    print("plugs, neighbor to neighbor: pitch, gap of sockets, gap of cable plugs")
    row = {}
    for r in list(MOTOR) + list(SWITCH):
        a = [q["at"][0] for q in parts[r]["pads"]]
        row[r] = (sum(a) / len(a), len(a))
    for tab in (list(MOTOR), list(SWITCH)):
        for a, b in zip(tab, tab[1:]):
            pitch = row[b][0] - row[a][0]
            print(f"  {a} {b}: {pitch:.2f}  {pitch - (PLUG[row[a][1]] + PLUG[row[b][1]]) / 2 - .1:.2f}  {pitch - (PLUG[row[a][1]] + PLUG[row[b][1]]) / 2:.2f}")
    print("screw heads: distance from hole middle to the nearest bodies, room for head 4.5 / 5.0 / washer 6.0 (screw can sit 0.1 off)")
    for h in ("H1", "H2", "H3", "H4"):
        o = Point(parts[h]["at"])
        near = sorted((o.distance(g), r) for r, g in fab.items())[:3]
        print(f"  {h} {parts[h]['at']}", "; ".join(f"{r} {v:.2f} -> {v - 2.25:.2f} {v - 2.5:.2f} {v - 3:.2f}" for v, r in near))


if __name__ == "__main__":
    dump() if "--dump" in sys.argv else check() if "--check" in sys.argv else sheet()
