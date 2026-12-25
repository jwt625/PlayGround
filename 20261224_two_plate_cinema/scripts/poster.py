"""Poster: all 720 wall pictures of the clock, simulated from the exported plates, and the three plate reliefs.

  uv run --with reportlab --with uharfbuzz python scripts/poster.py [--font-dir DIR]

Angle on the dial = angle of the minute plate, ring = hour (12 inside, 11 outside). One exposure for all pictures.
Every number in the text is read or computed from web/data/clock/reel.json. The first run needs about 40 s of GPU;
the pictures are then cached in tmp/. Needs poppler (pdftoppm) for the PNG preview and the Inter typeface as OTF or
TTF files (TeX Live has them; SIL Open Font License 1.1).
"""

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "web/data/clock"
MM = 72 / 25.4
PAGE = (609.6, 914.4)  # 24 x 36 in, trimmed
BLEED = 3.175
MARGIN = 36.0
GUTTER = 18.0
PLATE_TOP = 628.0
TYPE, LEAD, TITLE = 5.6, 7.8, 16.5  # text sizes and line spacing, mm
HOLE = 36.0  # radius of the empty centre
GROW = 1.8  # picture width in the outermost ring / innermost ring
GAP = 0.13  # space between rings / picture width
ROWS = (0.104, 0.917)  # rows of the picture window that are printed; the digits lie within them
GAMMA = 2.2
FULL = 1.2  # intensity shown at full brightness, in units of reel.json "white"
LASER = (30 / 255, 1.0, 60 / 255)  # 532 nm, same screen colour as laserColor in web/js/engine.js


def load():
    reel = json.loads((DATA / "reel.json").read_text())
    plates = [np.asarray(Image.open(DATA / f"plate{i}.png")) for i in range(len(reel["optics"]["gaps"]) + 1)]
    return reel, plates


def simulate(reel, plates, limit=None, sub=4, over=4):
    """Intensity of every minute, (720, h, w), normalised as in DevLog-001, as means over half a wall unit.

    Cached under the reel version.
    """
    cache = ROOT / f"tmp/poster_frames_{reel['version']}.npz"
    if cache.exists():
        return np.load(cache)["intensity"]
    import torch
    from core import Model, Optics

    o = reel["optics"]
    m = Model(Optics(**{**o, "gaps": tuple(o["gaps"]), "colors_um": tuple(o["colors_um"]), "sub": sub, "over": over}))
    relief = [torch.as_tensor(p.astype("f4") / 256 * o["waves"]).flatten().to(m.dev) for p in plates]
    out, key, front, t0 = [], None, None, time.time()
    with torch.no_grad():
        for a in reel["angles"][:limit]:
            if a[:-1] != key:  # the light reaching the minute plate changes only on the hour
                key = a[:-1]
                front = m.field([*relief[:-1], None], [m.index(x)[None] for x in a[:-1]] + [m.index(0.0)[None]])
            t = relief[-1][m.index(a[-1])] * m.k
            i = m.far(front * torch.polar(torch.ones_like(t), t))[0]
            k = over // 2
            out.append(i.reshape(i.shape[0] // k, k, -1, k).mean((1, 3)).cpu().numpy())
    i = np.stack(out)
    print(f"{len(i)} frames, {time.time() - t0:.1f} s on {m.dev}", flush=True)
    if limit is None:
        np.savez(cache, intensity=i)
    return i


def ink(intensity, full):
    """8-bit RGB as it should look: laser colour times intensity, clipped at full, display gamma."""
    v = np.clip(intensity / full, 0, 1) ** (1 / GAMMA)
    return Image.fromarray(np.round(v[..., None] * np.array(LASER) * 255).astype("u1"))


def font(name, folder):
    """Register a static Inter font and return it for shaping.

    OTF outlines are converted to TrueType, which reportlab can embed.
    """
    import uharfbuzz as hb
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    from reportlab.pdfbase import pdfmetrics, ttfonts

    if folder:
        src = next(Path(folder).glob(f"{name}.[ot]tf"))
    else:
        ask = subprocess.run(["kpsewhich", f"{name}.otf"], capture_output=True, text=True, check=True)
        src = Path(ask.stdout.strip())
    f = TTFont(src)
    if "CFF " in f:
        order, gs, glyphs = f.getGlyphOrder(), f.getGlyphSet(), {}
        for g in order:
            pen = TTGlyphPen(gs)
            gs[g].draw(Cu2QuPen(pen, 0.5, reverse_direction=True))
            glyphs[g] = pen.glyph()
        f["loca"], f["glyf"] = newTable("loca"), newTable("glyf")
        f["glyf"].glyphOrder, f["glyf"].glyphs = order, glyphs
        for g in order:
            glyphs[g].recalcBounds(f["glyf"])  # the side bearings below must equal the outline bounds
        f["hmtx"].metrics = {g: (f["hmtx"][g][0], getattr(glyphs[g], "xMin", 0)) for g in order}
        m = f["maxp"]
        m.tableVersion = 0x00010000
        for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                  "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
            setattr(m, k, int(k == "maxZones"))
        f["post"].formatType, f["post"].extraNames, f["post"].mapping = 2.0, [], {}
        f["post"].glyphOrder = order
        for t in ("CFF ", "VORG"):
            if t in f:
                del f[t]
        f.sfntVersion = "\0\1\0\0"
    path = Path(tempfile.gettempdir()) / f"poster-{name}.ttf"
    f.save(path)
    pdfmetrics.registerFont(ttfonts.TTFont(name, str(path)))
    face = hb.Face(path.read_bytes())
    path.unlink()
    return hb.Font(face), face.upem


def poster(reel, plates, intensity, out, folder):
    import uharfbuzz as hb
    from reportlab import rl_config
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    rl_config.useA85 = 0
    faces = {n: font(n, folder) for n in ("Inter-Regular", "Inter-SemiBold")}
    W, H = PAGE
    b = BLEED
    box = [b * MM, b * MM, (W + b) * MM, (H + b) * MM]
    c = Canvas(str(out), pagesize=((W + 2 * b) * MM, (H + 2 * b) * MM), pageCompression=1, invariant=1,
               initialFontName="Inter-Regular",
               cropBox=box, trimBox=box, bleedBox=[0, 0, (W + 2 * b) * MM, (H + 2 * b) * MM])
    o, title = reel["optics"], reel["title"]
    c.setTitle(title)
    c.setFillColorRGB(0, 0, 0)
    c.rect(0, 0, (W + 2 * b) * MM, (H + 2 * b) * MM, stroke=0, fill=1)
    c.scale(MM, MM)
    c.translate(b, b)  # from here on: millimetres, origin at the lower left corner of the trimmed sheet

    def text(x, y, s, size, face="Inter-Regular", grey=0.62):
        """Baseline at y from the top, ink of the first letter at x, both in mm. Kerned pair by pair."""
        hf, upem = faces[face]
        buf = hb.Buffer()
        buf.add_str(s)
        buf.guess_segment_properties()
        hb.shape(hf, buf, {"kern": True, "liga": False, "calt": False, "ccmp": False})
        k = size / upem
        x -= hf.get_glyph_extents(buf.glyph_infos[0].codepoint).x_bearing * k
        c.setFillGray(grey)
        c.setFont(face, size)
        for g, q in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
            c.drawString(x + q.x_offset * k, H - y, s[g.cluster])
            x += q.x_advance * k

    # Dial. Widths grow outwards in proportion to the radius of a ring as far as the ring pitch allows.
    lo, hi = [round(v * intensity.shape[1]) for v in ROWS]
    half = intensity[:, lo:hi]
    aspect = (hi - lo) / half.shape[2]
    full = FULL * reel["white"]
    R, x0, y0 = W / 2 - MARGIN, W / 2, H - MARGIN - (W / 2 - MARGIN)
    grow = np.linspace(1, GROW, 12)
    unit = (R - HOLE) / (grow.sum() + GAP * grow[:-1].sum())
    r = HOLE
    print("inner ring: picture height / space", round(grow[0] * unit * aspect / (2 * math.pi * r / 60), 3))
    for h in range(12):
        w = grow[h] * unit
        for m in range(60):
            i = 60 * h + m
            deg = math.degrees(reel["angles"][i][-1]) % 360
            c.saveState()
            c.translate(x0, y0)
            c.rotate(90 - deg)
            c.translate(r + w / 2, 0)
            if m >= 30:
                c.rotate(180)  # keeps the left half of the dial upright
            c.drawImage(ImageReader(ink(half[i], full)), -w / 2, -w * aspect / 2, w, w * aspect)
            c.restoreState()
        print(f"ring {h or 12}: picture width {w:.1f} mm at radius {r:.1f}")
        r += w * (1 + GAP)

    # Plates
    d = (W - 2 * MARGIN - 2 * GUTTER) / 3
    top = H - PLATE_TOP
    size = o["pixels"] * o["pitch_um"] / 1000
    step = [np.unique(np.round(np.degrees(np.diff([a[q] for a in reel["angles"]])), 3)).max() for q in range(3)]
    name = [("Fixed plate", "does not turn"), ("Hour plate", f"turns {step[1]:.0f}\u00b0 on the hour"),
            ("Minute plate", f"turns {step[2]:.0f}\u00b0 every minute")]
    for q, p in enumerate(plates):
        x = MARGIN + q * (d + GUTTER)
        c.saveState()
        path = c.beginPath()
        path.circle(x + d / 2, top - d / 2, d / 2)
        c.clipPath(path, stroke=0, fill=0)
        # row 0 of a plate is its lowest row
        c.drawImage(ImageReader(Image.fromarray(p[::-1]).convert("RGB")), x, top - d, d, d)
        c.restoreState()
        y = PLATE_TOP + d + 12
        text(x, y, name[q][0], TYPE, "Inter-SemiBold", 0.95)
        text(x, y + LEAD, name[q][1], TYPE)

    # Title and facts, last lines on the lower margin
    base = H - MARGIN
    text(MARGIN, base, title, TITLE, "Inter-SemiBold", 0.95)
    facts = [[f"{len(reel['labels'])} pictures, one for each minute", "Angle: minute. Ring: hour, 12 innermost",
              f"{o['wavelength_um'] * 1000:.0f} nm laser through all three plates"],
             [f"Plates {size:.1f} mm wide, shown {d / size:.0f} times larger",
              f"Grey: surface relief, {reel['metrics']['relief_levels']} levels",
              "Simulated wave optics, not fabricated"]]
    for q, lines in enumerate(facts, 1):
        for j, s in enumerate(reversed(lines)):
            text(MARGIN + q * (d + GUTTER), base - LEAD * j, s, TYPE)
    c.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", help="folder with Inter-Regular and Inter-SemiBold; default: ask TeX (kpsewhich)")
    a = ap.parse_args()
    reel, plates = load()
    out = ROOT / "outputs/poster/poster_720_minutes.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    poster(reel, plates, simulate(reel, plates), out, a.font_dir)
    with tempfile.TemporaryDirectory() as t:  # rendered large, then reduced, so that nothing aliases
        subprocess.run(["pdftoppm", "-cropbox", "-r", "300", "-singlefile", str(out), f"{t}/p"], check=True)
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(f"{t}/p.ppm")
        im = im.resize((2400, round(2400 * im.height / im.width)), Image.LANCZOS)
        im.save(out.with_suffix(".png"), optimize=True)
    for f in (out, out.with_suffix(".png")):
        print(f.relative_to(ROOT), f.stat().st_size)


if __name__ == "__main__":
    main()
