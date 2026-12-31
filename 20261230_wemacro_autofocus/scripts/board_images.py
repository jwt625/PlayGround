# /// script
# requires-python = ">=3.11"
# dependencies = ["cadquery", "pillow", "playwright"]
# ///
"""Pictures of the controller board for the assembly page, and where each part sits on it. Writes web/board/*.webp and web/board/places.js.
Repeat after a change of the board (about 2 minutes; needs KiCad and Google Chrome), then build the page:
    uv run scripts/board_images.py
    cd web && node build.mjs
Same views and part models as electronics/render_3d.py, drawn without a background so that they stand on the dark page. All positions come from the board file."""
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "electronics"))
import render_3d as r3

OUT = ROOT / "web/board"
W, H, HOLES = 85.0, 56.0, [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]  # mm, from the lower left corner
SIZE = {"flat": (3000, 2125), "side": (2400, 1700)}  # pixels asked from KiCad
LAYERS = {"top_copper": ("F.Cu", "#e5705c"), "ground": ("In1.Cu", "#63b57a"), "power": ("In2.Cu", "#dba53f"), "bottom_copper": ("B.Cu", "#6a9cf0")}
ORIGIN = (50.0, 50.0)  # upper left corner of the board in the board file; checked below
PX = 26  # pixels per mm of the copper pictures
# area on the page: parts whose bodies and pads it covers
AREAS = {
    **{f"driver_{n}": [f"U{4 + i}", *(f"R{10 + 3 * i + k}" for k in range(3)), *(f"C{7 + 7 * i + k}" for k in range(7))] for i, n in enumerate(("turn", "x", "y", "tilt"))},
    **{f"motor_{n.lower()}": [f"JM_{n}"] for n in ("TURN", "X", "Y", "TILT")},
    **{f"switch_{n.lower()}": [f"JS_{n}"] for n in ("X_IN", "Y_IN", "X_OUT", "Y_OUT", "TILT_H", "TURN_H")},
    "mcu": ["U10", "Y1"], "flash": ["U11"], "conv5": ["U1", "C2", "C3", "D6"], "reg3": ["U2", "C4", "C5"], "protection": ["F1", "D1"], "clamp": ["D2"],
    "usb": ["J2", "U3", "R6", "R7", "C6"], "terminal": ["J1"], "boot": ["S1"], "reset": ["S2"], "debug": ["J3"],
    "light_24": ["D3"], "light_5": ["D8"], "light_3": ["D9"], "light_fw": ["D10"],
}


def tree(text):
    """the board file as nested lists"""
    stack = [[]]
    for t in re.finditer(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)', text):
        if t[2] == "(":
            stack.append([])
        elif t[2] == ")":
            x = stack.pop()
            stack[-1].append(x)
        else:
            stack[-1].append(t[1] if t[1] is not None else t[3])
    return stack[0][0]


def sub(x, *names):
    return [y for y in x if isinstance(y, list) and y and y[0] in names]


def bodies(board):
    """reference -> x0, y0, x1, y1 in mm from the upper left corner, y down: outline of the body and the pads"""
    edge = [tuple(map(float, p[1:3])) for g in sub(board, "gr_line", "gr_arc", "gr_rect") if sub(g, "layer")[0][1] == "Edge.Cuts" for p in sub(g, "start", "end")]
    ox, oy = min(p[0] for p in edge), min(p[1] for p in edge)
    assert abs(max(p[0] for p in edge) - ox - W) < 0.01 and abs(max(p[1] for p in edge) - oy - H) < 0.01
    assert abs(ox - ORIGIN[0]) < 0.01 and abs(oy - ORIGIN[1]) < 0.01
    out = {}
    for f in sub(board, "footprint"):
        ref = next(p[2] for p in sub(f, "property") if p[1] == "Reference")
        at = [float(v) for v in sub(f, "at")[0][1:]]
        a = math.radians(at[2] if len(at) > 2 else 0)
        pts = []
        for g in sub(f, "fp_line", "fp_rect", "fp_poly", "fp_arc", "fp_circle"):
            if sub(g, "layer")[0][1] == "F.Fab":
                pts += [tuple(map(float, p[1:3])) for p in sub(g, "start", "end", "mid") + [q for s in sub(g, "pts") for q in sub(s, "xy")]]
        for p in sub(f, "pad"):
            x, y, *turn = [float(v) for v in sub(p, "at")[0][1:]]
            w, h = [float(v) / 2 for v in sub(p, "size")[0][1:3]]
            if round((turn[0] if turn else 0) - math.degrees(a)) % 180 == 90:
                w, h = h, w
            pts += [(x - w, y - h), (x + w, y + h)]
        q = [(at[0] - ox + x * math.cos(a) + y * math.sin(a), at[1] - oy - x * math.sin(a) + y * math.cos(a)) for x, y in pts]
        out[ref] = (min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q))
    return out


def render(pcb, f, args, size, models=r3.LIB):
    subprocess.run([r3.CLI, "pcb", "render", *args, "--background", "transparent", "-w", str(size[0]), "-h", str(size[1]), "-D", f"KICAD10_3DMODEL_DIR={models}", "-o", str(f), str(pcb)], check=True, capture_output=True)
    return Image.open(f).convert("RGBA")


def crop(im, least=6):
    return im.getchannel("A").point(lambda v: 255 if v > least else 0).getbbox()


def save(im, name, quality=84):
    f = OUT / f"{name}.webp"
    im.save(f, quality=quality, method=6, alpha_quality=80)
    print(f"{f.name:20} {im.width} x {im.height}  {f.stat().st_size / 1e3:.0f} kB", flush=True)


def copper(text, board, work):
    """one color per layer: tracks, pads and vias bright, the large copper areas dimmed, gaps and holes empty"""
    bare, lines = work / "all.kicad_pcb", work / "lines.kicad_pcb"
    bare.write_text(text)
    lines.write_text(re.sub(r"^\t\(zone\n.*?^\t\)\n", "", text, flags=re.MULTILINE | re.DOTALL))
    ox, oy = ORIGIN
    holes = []  # holes without copper: screws and pegs
    for f in sub(board, "footprint"):
        x, y, *turn = [float(v) for v in sub(f, "at")[0][1:]]
        a = math.radians(turn[0] if turn else 0)
        for p in sub(f, "pad"):
            if p[2] == "np_thru_hole":
                u, v = [float(q) for q in sub(p, "at")[0][1:3]]
                holes.append((x - ox + u * math.cos(a) + v * math.sin(a), y - oy - u * math.sin(a) + v * math.cos(a), float(sub(p, "drill")[0][1]) / 2))
    assert len(holes) >= 4
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        pg = b.new_page(viewport={"width": int(W * PX), "height": int(H * PX)})

        def plot(pcb, layers):
            f = work / "layer.svg"
            subprocess.run([r3.CLI, "pcb", "export", "svg", "--mode-single", "--page-size-mode", "2", "--exclude-drawing-sheet", "--black-and-white", "--layers", layers, "-o", str(f), str(pcb)], check=True, capture_output=True)
            svg = f.read_text()
            pg.set_content(f'<style>body{{margin:0;background:#fff}}svg{{display:block;width:{int(W * PX)}px;height:{int(H * PX)}px}}</style>' + svg[svg.index("<svg"):])
            pg.screenshot(path=str(work / "layer.png"))
            return Image.open(work / "layer.png").convert("L").point(lambda v: 255 - v)

        for name, (layer, color) in LAYERS.items():
            every, fine = plot(bare, f"{layer},Edge.Cuts"), plot(lines, f"{layer},Edge.Cuts")
            a = ImageChops.lighter(every.point(lambda v: round(v * 0.36)), fine)
            for x, y, r in holes:
                ImageDraw.Draw(a).ellipse([(x - r) * PX, (y - r) * PX, (x + r) * PX, (y + r) * PX], fill=0)
            im = Image.new("RGBA", a.size, color)
            im.putalpha(a)
            save(im, name, 70)
        b.close()


def main():
    text = r3.PCB.read_text()
    board = tree(text)
    place = bodies(board)
    views = {}
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        pcb = r3.prepare(work)
        bare = work / "bare.kicad_pcb"
        bare.write_text(text)
        flat = r3.VIEWS["top"]
        # the bare board fills the outline exactly: that gives pixels per mm, the same for the view with parts
        top = render(bare, work / "a.png", flat, SIZE["flat"], work / "none")
        x0, y0, x1, y1 = top.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
        k = (x1 - x0) / W
        assert abs((y1 - y0) / H / k - 1) < 0.002, "the view is not straight from above"
        full = render(pcb, work / "b.png", flat, SIZE["flat"])
        for im in (top, full):
            for x, y in HOLES:  # each screw hole must be open where the board file has it, and closed next to it
                at = [im.getpixel((round(x0 + (x + dx) * k), round(y0 + (H - y + dy) * k)))[3] for dx, dy in ((0, 0), (1.2, 0), (-1.2, 0), (0, 1.2), (0, -1.2), (1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5))]
                assert max(at[:5]) == 0 and min(at[5:]) == 255, f"screw hole {x, y} is not where expected: {at}"
        for name, im in (("bare_top", top), ("above", full)):
            c = crop(im)
            save(im.crop(c), name)
            views[name] = [round(v, 3) for v in ((c[0] - x0) / k, (c[1] - y0) / k, (c[2] - x0) / k, (c[3] - y0) / k)]
        for name, src, args, size in (("bare_bottom", bare, ["--side", "bottom", *flat[2:]], "flat"), ("motor_side", pcb, r3.VIEWS["motor_side"], "side"), ("usb_side", pcb, r3.VIEWS["usb_side"], "side")):
            im = render(src, work / "c.png", args, SIZE[size], r3.LIB if src is pcb else work / "none")
            im = im.crop(crop(im))
            save(im, name)
            views[name] = [0, 0, im.width, im.height]
        copper(text, board, work)
    views |= {n: [0, 0, W, H] for n in LAYERS}
    areas = {}
    for name, refs in AREAS.items():
        b = [place[x] for x in refs]
        areas[name] = [round(v, 2) for v in (min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b))]
    rows = "".join(f"  {json.dumps(n)}: {json.dumps(v)},\n" for n, v in areas.items())
    (OUT / "places.js").write_text("// Written by scripts/board_images.py from the board file. mm from the upper left corner of the board, y down: x0, y0, x1, y1. The two side views and the bare bottom: size in pixels.\n"
                                   f"export const VIEWS = {json.dumps(views)};\nexport const AREAS = {{\n{rows}}};\n")


if __name__ == "__main__":
    main()
