"""Print files for the film pair and an independent readback. Writes outputs/diy/print/.

One sheet, 92 x 92 mm, two identical pairs. Everything is drawn as seen from the laser side; drawn = opaque.
Gerber RS-274X (mm, all edges on a 1 um grid = 25,400 dpi), GDSII, and 1-bit PNGs of the two apertures.
  uv run python scripts/diy_export.py
"""

import json
import math
import re

import gdstk
import matplotlib
import numpy as np
from diy_design import OUT, digits
from PIL import Image, ImageDraw

matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

PRINT = OUT / "print"
P, N = 12, 256  # pixel in um, pixels across
SQ = 46_000  # um, piece size
R_BLOCK = 7_500  # um, opaque surround
FONT = FontProperties(family="DejaVu Sans", weight="bold")


def opaque_pixels(plate):
    n = plate.shape[0]
    c = (np.arange(n) + 0.5 - n / 2) * P
    out = c[None] ** 2 + c[:, None] ** 2 > (n * P / 2) ** 2
    return (plate < 0.5) | out


def rectangles(a):
    """Cover the true cells of a with rectangles: horizontal runs, equal runs in following rows joined."""
    n = a.shape[0]
    live, out = {}, []
    for y in range(n + 1):
        row = np.zeros(n + 2, int)
        if y < n:
            row[1:-1] = a[y]
        d = np.flatnonzero(np.diff(row))
        now = {(s, e) for s, e in zip(d[::2], d[1::2], strict=True)}
        for k in list(live):
            if k not in now:
                out.append((k[0], live.pop(k), k[1], y))
        for k in now:
            live.setdefault(k, y)
    return out  # x0, y0, x1, y1 in pixels


def ring(r, w):
    return ("ring", r, w)


def text(s, x, y, size):
    """Outlines of a centred label as polygons (um), holes joined by gdstk."""
    tp = TextPath((0, 0), s, size=size, prop=FONT)
    res = []
    for poly in tp.to_polygons():
        if len(poly) > 3:
            res = gdstk.boolean(res, gdstk.Polygon(poly[:-1]), "xor", precision=1)
    (x0, y0), (x1, y1) = tp.get_extents().get_points()
    return [q.translate(x - (x0 + x1) / 2, y - (y0 + y1) / 2).points.round() for q in res]


def sector(r0, r1, a, half):
    t = np.radians([a - half, a + half])
    return np.round(
        [
            [r0 * np.cos(t[0]), r0 * np.sin(t[0])],
            [r1 * np.cos(t[0]), r1 * np.sin(t[0])],
            [r1 * np.cos(t[1]), r1 * np.sin(t[1])],
            [r0 * np.cos(t[1]), r0 * np.sin(t[1])],
        ]
    )


def marks(film):
    """Alignment marks outside the picture area. Rings show sideways error, spokes show turn error."""
    pitch, spokes = (200, 60) if film == "A" else (210, 61)
    rings = [ring(8_000 + i * pitch, 100) for i in range(int(6_300 / pitch) + 1)]
    polys = [sector(14_800, 16_800, 90 + 360 * i / spokes, 90 / spokes) for i in range(spokes)]
    if film == "A":
        for k in range(6):
            a = 90 + 60 * k
            polys.append(sector(17_100, 18_300, a, 0.35))
            polys += text(str(k + 1), 20_100 * math.cos(math.radians(a)), 20_100 * math.sin(math.radians(a)), 2_600)
        for k in range(72):
            if k % 12:
                polys.append(sector(17_100, 17_700, 90 + 5 * k, 0.12))
    else:
        polys.append(np.array([[0, 17_100], [-500, 18_600], [500, 18_600]], float))
    y = -20_300 if film == "A" else 20_300  # labels of the two films stay apart
    polys += text(f"FILM {film}", -16_500, y, 2_000) + text("LASER SIDE", 14_800, y, 1_500)
    h = SQ // 2
    for sx in (-1, 1):  # cut corners
        for sy in (-1, 1):
            x, y = sx * h, sy * h
            polys.append(
                np.array([[x, y], [x - sx * 2_000, y], [x - sx * 2_000, y - sy * 100], [x, y - sy * 100]], float)
            )
            polys.append(
                np.array([[x, y], [x - sx * 100, y], [x - sx * 100, y - sy * 2_000], [x, y - sy * 2_000]], float)
            )
    return rings, polys


def gerber(pieces, path):
    """pieces: list of (film, rects, rings, polys, ox, oy). Coordinates in nm, whole um only."""
    f = lambda v: f"{int(round(v)) * 1000:d}"  # noqa: E731
    head = [
        "G04 Two-film projector, drawn = opaque, seen from the laser side*",
        "%TF.FilePolarity,Positive*%",
        "%FSLAX46Y46*%",
        "%MOMM*%",
        "%LPD*%",
    ]
    ap, body = {}, []

    def tool(key):
        return ap.setdefault(key, 10 + len(ap))

    for _, rects, rings, polys, ox, oy in pieces:
        body += ["%LPD*%", f"D{tool(f'C,{2 * R_BLOCK / 1000:.3f}')}*", f"X{f(ox)}Y{f(oy)}D03*", "%LPC*%"]
        s = N * P / 1000
        body += [f"D{tool(f'R,{s:.3f}X{s:.3f}')}*", f"X{f(ox)}Y{f(oy)}D03*", "%LPD*%"]
        by = {}
        for x0, y0, x1, y1 in rects:
            by.setdefault((x1 - x0, y1 - y0), []).append(((x0 + x1 - N) * P // 2 + ox, (y0 + y1 - N) * P // 2 + oy))
        for (w, h), at in sorted(by.items()):
            body.append(f"D{tool(f'R,{w * P / 1000:.3f}X{h * P / 1000:.3f}')}*")
            body += [f"X{f(x)}Y{f(y)}D03*" for x, y in at]
        body += [f"D{tool('C,0.100')}*", "G75*"]
        for _, r, _w in rings:
            body += [f"X{f(ox + r)}Y{f(oy)}D02*", "G03*", f"X{f(ox + r)}Y{f(oy)}I{f(-r)}J0D01*", "G01*"]
        for q in polys:
            q = np.vstack([q, q[:1]]) + [ox, oy]
            body += ["G36*", f"X{f(q[0][0])}Y{f(q[0][1])}D02*"] + [f"X{f(x)}Y{f(y)}D01*" for x, y in q[1:]] + ["G37*"]
    tools = [f"%ADD{n}{k}*%" for k, n in ap.items()]
    path.write_text("\n".join(head + tools + body + ["M02*"]) + "\n")


def gds(cells, places, path):
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("SHEET")
    made = {}
    for name, (rects, rings, polys) in cells.items():
        c = made[name] = lib.new_cell(f"FILM_{name}")
        for x0, y0, x1, y1 in rects:
            c.add(
                gdstk.rectangle(((x0 - N // 2) * P, (y0 - N // 2) * P), ((x1 - N // 2) * P, (y1 - N // 2) * P), layer=1)
            )
        half = N // 2 * P
        c.add(
            *gdstk.boolean(
                gdstk.ellipse((0, 0), R_BLOCK, tolerance=1),
                gdstk.rectangle((-half, -half), (half, half)),
                "not",
                layer=1,
            )
        )
        for _, r, w in rings:
            c.add(gdstk.ellipse((0, 0), r + w / 2, inner_radius=r - w / 2, tolerance=2, layer=1))
        for q in polys:
            c.add(gdstk.Polygon(q, layer=1))
    for name, ox, oy in places:
        top.add(gdstk.Reference(made[name], (ox, oy)))
    lib.write_gds(path)


def read_gerber(path, ox, oy):
    """Separate reader: only flashes and polarity inside one aperture, painted on a 1 um raster (row 0 = lowest y)."""
    n = N * P
    img = np.zeros((n, n), bool)
    tools, cur, dark = {}, None, True
    for ln in path.read_text().splitlines():
        if m := re.fullmatch(r"%ADD(\d+)([CR]),([\d.]+)(?:X([\d.]+))?\*%", ln):
            tools[m[1]] = (m[2], round(float(m[3]) * 1000), round(float(m[4] or 0) * 1000))
        elif m := re.fullmatch(r"D(\d+)\*", ln):
            cur = tools[m[1]]
        elif ln in ("%LPD*%", "%LPC*%"):
            dark = ln == "%LPD*%"
        elif m := re.fullmatch(r"X(-?\d+)Y(-?\d+)D03\*", ln):
            x, y = int(m[1]) / 1000 - ox + n / 2, int(m[2]) / 1000 - oy + n / 2
            if max(abs(x - n / 2), abs(y - n / 2)) > n:
                continue
            w, h = (cur[1], cur[2]) if cur[0] == "R" else (n * 2, n * 2)
            x0, x1, y0, y1 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
            assert cur[0] == "C" or all(float(v).is_integer() for v in (x0, x1, y0, y1)), "off grid"
            img[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)] = dark
    return img  # True = opaque


def read_gds(cell):
    """Paint the pixel rectangles of a cell read back from the GDS file on a 1 um raster."""
    n = N * P
    img = np.zeros((n, n), bool)
    for q in cell.polygons:
        (x0, y0), (x1, y1) = q.bounding_box()
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= n / 2 + 1e-6:
            assert abs(q.area() - (x1 - x0) * (y1 - y0)) < 1e-3
            x0, y0, x1, y1 = (round(v + n / 2) for v in (x0, y0, x1, y1))
            img[y0:y1, x0:x1] = True
    return img


def wall(open_a, open_b, deg):
    """Second far-field code, numpy only, from the 1 um rasters. Rotates film B by nearest neighbour."""
    n = open_a.shape[0]
    s = 2  # sample every 2 um
    c = np.arange(s / 2, n, s) - n / 2
    x, y = np.meshgrid(c, c)
    a = math.radians(deg)
    bx, by = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
    in_r = x**2 + y**2 < (n / 2) ** 2
    ix, iy = (np.clip(np.floor(v + n / 2), 0, n - 1).astype(int) for v in (bx, by))
    ax, ay = np.floor(x + n / 2).astype(int), np.floor(y + n / 2).astype(int)
    e = open_a[ay, ax] * open_b[iy, ix] * in_r * np.exp(-(x**2 + y**2) / 1500**2)  # 3 mm beam
    u = (np.arange(128) + 0.5) / 2 - 32
    v = 76 + 44 - (np.arange(176) + 0.5) / 2
    return np.abs(np.exp(-2j * np.pi * np.outer(v, c) / n) @ e @ np.exp(-2j * np.pi * np.outer(c, u) / n)) ** 2


def paint(cell, half, px):
    """Raster preview of a GDS cell, opaque = 0."""
    s = px / (2 * half)
    im = Image.new("L", (px, px), 255)
    g = ImageDraw.Draw(im)
    for q in cell.get_polygons():
        g.polygon([((x + half) * s, (half - y) * s) for x, y in q.points], fill=0)
    return np.asarray(im)


def main():
    PRINT.mkdir(parents=True, exist_ok=True)
    plates = np.load(OUT / "film.npz")["plates"]
    cells = {}
    for name, p in zip("AB", plates, strict=True):
        cells[name] = (rectangles(opaque_pixels(p)), *marks(name))
    places = [("A", -SQ // 2, SQ // 2), ("B", SQ // 2, SQ // 2), ("A", -SQ // 2, -SQ // 2), ("B", SQ // 2, -SQ // 2)]
    gerber([(n, *cells[n], x, y) for n, x, y in places], PRINT / "two_film_sheet.gbr")
    gds(cells, places, PRINT / "two_film_sheet.gds")
    rep = {"sheet_mm": [2 * SQ / 1000] * 2, "smallest_square_um": P, "grid_um": 1}
    lib = gdstk.read_gds(PRINT / "two_film_sheet.gds")
    by = {c.name: c for c in lib.cells}
    opens = {}
    for name, ox, oy in places:
        img = read_gerber(PRINT / "two_film_sheet.gbr", ox, oy)
        want = np.kron(opaque_pixels(plates["AB".index(name)]), np.ones((P, P), bool))
        gimg = read_gds(by[f"FILM_{name}"])
        rep.setdefault("readback", []).append(
            {
                "film": name,
                "gerber_wrong_um2": int((img != want).sum()),
                "gds_wrong_um2": int((gimg != want).sum()),
                "clear_fraction_of_circle": round(float((~img).sum() / (math.pi * (N * P / 2) ** 2)), 4),
            }
        )
        png = PRINT / f"film_{name}_aperture_25400dpi.png"
        if name not in opens:
            Image.fromarray(~img[::-1]).save(png, dpi=(25400, 25400), optimize=True)
            back = np.asarray(Image.open(png))[::-1]
            rep["readback"][-1] |= {
                "png_wrong_dots": int((back == img).sum()),
                "png_dpi": Image.open(png).info["dpi"][0],
            }
            opens[name] = ~img
    t = digits(6, 64, 88)
    z = lambda q: (q - q.mean()) / q.std()  # noqa: E731
    shots = [wall(opens["A"], opens["B"], 60 * k) for k in range(6)]
    rep["pictures_from_gerber_corr"] = [round(float((z(i) * z(q)).mean()), 3) for i, q in zip(shots, t, strict=True)]
    rep["reads_as"] = [int(np.argmax([(z(i) * z(q)).mean() for q in t])) + 1 for i in shots]
    (PRINT / "readback.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    # previews: sheet, and the marks as the eye sees them for three assemblies
    a, b = paint(by["FILM_A"], SQ / 2, 2300), paint(by["FILM_B"], SQ / 2, 2300)
    Image.fromarray(np.vstack([np.hstack([a, b])] * 2)).resize((1150, 1150), Image.BOX).save(OUT / "sheet_preview.png")

    def eye(dx, dy, deg):
        q = Image.fromarray(b).rotate(deg, Image.BICUBIC, fillcolor=255, translate=(dx / 20, -dy / 20))
        m = a / 255 * (np.asarray(q) / 255)
        im = Image.fromarray((m * 255).astype("uint8")).resize((575, 575), Image.BOX)
        return np.asarray(im)

    Image.fromarray(np.hstack([eye(0, 0, 0), eye(100, 0, 0), eye(0, 0, 1), eye(0, 0, 60)])).save(
        OUT / "marks_preview.png"
    )


if __name__ == "__main__":
    main()
