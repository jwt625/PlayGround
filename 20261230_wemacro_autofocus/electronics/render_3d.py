# /// script
# requires-python = ">=3.11"
# dependencies = ["cadquery", "pillow"]
# ///
"""Pictures and a STEP file of the controller board with all parts fitted. DevLog-013.
    uv run electronics/render_3d.py            into out/: board_3d_top.png, board_3d_motor_side.png, board_3d_usb_side.png, board_3d.step
    uv run electronics/render_3d.py top        only this picture (top, motor_side, usb_side, step)
The part models come from KiCad's own library and are fetched once, slowly, into references/vendor/kicad_3dmodels. Where the library has none, or one that
differs from the part we buy, SUBSTITUTE below draws a simple body. The board file is not touched: a copy in a temporary folder names the substitutes."""
import re, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

import cadquery as cq
from PIL import Image

HERE = Path(__file__).resolve().parent
PCB, OUT = HERE / "kicad/wemacro_controller.kicad_pcb", HERE / "out"
LIB = HERE.parent / "references/vendor/kicad_3dmodels"
URL = "https://gitlab.com/kicad/libraries/kicad-packages3D/-/raw/10.0.9/"
CLI = "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"
VAR = "${KICAD10_3DMODEL_DIR}/"
SOFT = ["--quality", "high", "--light-top", "0.4", "--light-side", "0.3", "--light-camera", "0.2"]
VIEWS = {   # name: arguments of kicad-cli pcb render. The top view without the shadows of "high": they fall on both sides and look like a second board
    "top": ["--side", "top", "--zoom", "1.12", "--quality", "basic", "--light-top", "0.4", "--light-side", "0.3", "--light-camera", "0"],
    "motor_side": ["--perspective", "--rotate", "-50,0,160", "--pan", "0,0.8,0", *SOFT],
    "usb_side": ["--perspective", "--rotate", "-50,0,-70", "--zoom", "0.95", "--pan", "0,1,0", *SOFT],
}
BLACK, TIN, STEEL, BRASS, BLUE, GREEN, WHITE = (0.09, 0.09, 0.1), (0.8, 0.8, 0.8), (0.55, 0.56, 0.58), (0.8, 0.65, 0.3), (0.1, 0.3, 0.65), (0.1, 0.32, 0.2), (0.85, 0.85, 0.85)


# ---------------------------------------------------------------- substitutes. Frame of the KiCad footprint seen from the top: x right, y up, z = 0 on the board. mm
def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(x, y, r, z0, z1):
    return cq.Workplane("XY", origin=(x, y, z0)).circle(r).extrude(z1 - z0)


def converter():
    """YLPTEC K7805M-1000R3, data sheet page 5: 11.6 x 8.0 x 10.4 with 0.5 feet, pins 0.7 x 0.3 x 4.1, 2.3 from the near side. Pin 1 at the origin."""
    b = box(-3.26, 8.34, -2.3, 5.7, 0, 10.4) - box(-2.76, 7.84, -3, 6, -1, 0.5)
    dot = cq.Workplane("XZ", origin=(-1.7, -2.3, 1.45)).circle(0.4).extrude(0.02)
    pins = [box(x - 0.35, x + 0.35, -0.15, 0.15, -4.1, 0.6) for x in (0, 2.54, 5.08)]
    return [(b, BLACK), (dot, WHITE)] + [(p, TIN) for p in pins]


def terminal():
    """KEFA KF301-5.0-2P, drawing of 2021-03-13: 10.0 x 7.6 x 10.0, pins 4.0 from the back, 1.0 thick, 3.6 long; wires enter at the front (-y). Slopes and openings scaled from the drawing."""
    b = cq.Workplane("YZ", origin=(-2.5, 0, 0)).polyline([(-3.6, 0), (4.0, 0), (4.0, 6.7), (2.19, 10), (-2.81, 10), (-3.6, 6.7)]).close().extrude(10.0)
    b += box(7.49, 8.17, 2.35, 3.35, 0, 6.65)
    out = []
    for x in (0, 5):
        b -= box(x - 1.98, x + 1.98, -4, 2.0, 1.0, 5.85) + cyl(x, 0, 1.98, 5.8, 11)
        cage = box(x - 1.7, x + 1.7, -2.6, 1.9, 1.05, 5.7) - cq.Workplane("XZ", origin=(x, 1, 3.0)).circle(1.4).extrude(5)
        screw = cyl(x, 0, 1.9, 7.4, 9.0) - box(x - 1.5, x + 1.5, -0.35, 0.35, 8.3, 10) - box(x - 0.35, x + 0.35, -1.5, 1.5, 8.3, 10)
        out += [(cage, TIN), (screw, STEEL), (cyl(x, 0, 1.6, 8.29, 8.31) & (box(x - 1.5, x + 1.5, -0.35, 0.35, 8, 9) + box(x - 0.35, x + 0.35, -1.5, 1.5, 8, 9)), BLACK), (cyl(x, 0, 0.5, -3.6, 1.1), TIN)]
    return [(b, BLUE)] + out


def usb():
    """HCTL HC-TYPE-C-16P-01A, drawing: 8.94 x 7.35, 3.26 above the board, opening 8.34 x 2.56 x 4.8 deep at -y, center 1.68 high, four shell legs 0.9 and two pegs."""
    def slab(w, h, y0, y1):
        return cq.Workplane("XZ", origin=(0, y1, 1.68)).slot2D(w, h).extrude(y1 - y0)
    f = -3.675
    out = [(slab(8.94, 3.16, f, -f) - slab(8.34, 2.56, f - 1, f + 4.8), STEEL), (box(-3.345, 3.345, f + 0.35, f + 4.9, 1.33, 2.03), BLACK)]
    out += [(box(x - 0.1, x + 0.1, f + 0.9, f + 3.5, 2.03, 2.06), BRASS) for x in (-2.8, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.8)]
    for y in (f + 2.6, f + 6.88):
        out += [(box(*sorted((s * 4.22, s * 4.47)), y - 0.4, y + 0.4, -0.9, 1.7), TIN) for s in (-1, 1)]
    out += [(cyl(x, f + 6.28, 0.25, -0.6, 0.3), BLACK) for x in (-2.89, 2.89)]
    return out + [(box(x - w / 2, x + w / 2, 3.5, 4.05, 0, 0.12), TIN) for x, w in [(s * k, 0.3) for s in (-1, 1) for k in (0.25, 0.75, 1.25, 1.75)] + [(s * k, 0.5) for s in (-1, 1) for k in (2.4, 3.2)]]


def qfn28():
    """TMC2209, data sheet page 84: 5 x 5 x 0.85, leads 0.25 x 0.4, 0.5 apart. Dot at pin 1, upper left."""
    out = [(box(-2.49, 2.49, -2.49, 2.49, 0.02, 0.85) - cyl(-1.9, 1.9, 0.3, 0.8, 1), BLACK), (cyl(-1.9, 1.9, 0.29, 0.79, 0.82), WHITE)]
    for i in range(7):
        q = -1.5 + 0.5 * i
        for a in (box(-2.5, -2.1, q - 0.125, q + 0.125, 0, 0.2), box(2.1, 2.5, q - 0.125, q + 0.125, 0, 0.2), box(q - 0.125, q + 0.125, -2.5, -2.1, 0, 0.2), box(q - 0.125, q + 0.125, 2.1, 2.5, 0, 0.2)):
            out.append((a, TIN))
    return out


def button():
    """XKB TS-1187A-B-A-B: 5.1 x 5.1 x 1.5 from the shop pages; leads from the footprint, height of the frame estimated."""
    b = box(-2.55, 2.55, -2.55, 2.55, 0.05, 1.0).edges("|Z").chamfer(0.6)
    return [(b, STEEL), (cyl(0, 0, 1.0, 1.0, 1.5), BLACK)] + [(box(*sorted((s * 2.3, s * 3.2)), y - 0.3, y + 0.3, 0, 0.2), TIN) for s in (-1, 1) for y in (-1.875, 1.875)]


def fuse():
    """Littelfuse 2920L: middle of 6.73 to 7.98 and of 4.80 to 5.44; 1.25 high is the largest in the sheet of its 15 and 24 V sisters, the 48 V type is not listed there."""
    return [(box(-3.3, 3.3, -2.56, 2.56, 0.03, 1.22), GREEN)] + [(box(*sorted((s * 3.0, s * 3.68)), -2.56, 2.56, 0, 1.25), TIN) for s in (-1, 1)]


SUBSTITUTE = {
    "Converter_DCDC_RECOM_R-78E-0.5_THT": converter, "TerminalBlock_MaiXu_MX126-5.0-02P_1x02_P5.00mm": terminal, "USB_C_Receptacle_HCTL_HC-TYPE-C-16P-01A": usb,
    "QFN-28-1EP_5x5mm_P0.5mm_EP3.75x3.75mm": qfn28, "SW_Push_1P1T_XKB_TS-1187A": button, "Fuse_2920_7451Metric": fuse,
}


def prepare(work):
    """Fetches missing library models, draws the substitutes, returns the copy of the board that uses them."""
    text = PCB.read_text()
    for f in sorted(set(re.findall(re.escape(VAR) + r'([^"]+\.step)', text))):
        name = Path(f).stem
        if name in SUBSTITUTE:
            a = cq.Assembly(name=name)
            for i, (s, c) in enumerate(SUBSTITUTE[name]()):
                a.add(s, name=f"s{i}", color=cq.Color(*c))
            a.export(str(work / f"{name}.step"))
            text = text.replace(VAR + f, f"{work}/{name}.step")
        elif not (LIB / f).exists():
            time.sleep(3)
            try:
                d = urllib.request.urlopen(URL + f, timeout=60).read()
            except urllib.error.HTTPError as e:
                raise SystemExit(f"{f}: {e.code}. Draw a substitute, or stop if the site refuses us")
            assert d.startswith(b"ISO-10303"), f
            (LIB / f).parent.mkdir(parents=True, exist_ok=True)
            (LIB / f).write_bytes(d)
    pcb = work / PCB.name
    pcb.write_text(text)
    return pcb


def main():
    want = sys.argv[1:] or [*VIEWS, "step"]
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        pcb = prepare(work)
        for v in want:
            if v == "step":
                cmd, f = ["export", "step", "--force", "--subst-models", "--user-origin", "50x106mm"], OUT / "board_3d.step"     # origin at the lower left corner of the board
            else:
                cmd, f = ["render", *VIEWS[v], "--background", "transparent", "-w", "2400", "-h", "1700"], OUT / f"board_3d_{v}.png"
            r = subprocess.run([CLI, "pcb", *cmd, "-D", f"KICAD10_3DMODEL_DIR={LIB}", "-o", str(f), str(pcb)], capture_output=True, text=True)
            print(v, r.returncode, (r.stdout + r.stderr).strip()[-600:], flush=True)
            if r.returncode:
                raise SystemExit(1)
            if v != "step":
                im = Image.open(f).convert("RGBA")
                g = Image.new("RGBA", im.size, (226, 227, 229, 255))
                g.alpha_composite(im)
                g.convert("RGB").save(f)


if __name__ == "__main__":
    main()
