# ruff: noqa: E501
"""Four binary etch masks per plate for the 16-level reels, written as OASIS, read back and compared bit for bit.

  uv run python scripts/export_masks.py [horse clock snow]

A drawn polygon is a region that is etched. Plate level L (0..15, glass left standing) needs 15 - L etch units, so
the mask of weight w opens every pixel where bit w of L is 0. Everything outside the pattern stays unetched.
"""

import json
import math
import sys
from pathlib import Path

import gdstk
import numpy as np
from PIL import Image
from verify import version_matches

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/masks"
WEIGHTS = (8, 4, 2, 1)  # etch units of masks 1 to 4
APERTURE = 10  # layer number of the opening in the light stop


def silica(wl):
    w = wl * wl  # Malitson 1965
    return math.sqrt(1 + 0.6961663 * w / (w - 0.0684043**2) + 0.4079426 * w / (w - 0.1162414**2)
                     + 0.8974794 * w / (w - 9.896161**2))


def exit_faces(gaps):
    """True where the relief is on the face the light leaves by, from the glass listed in the gaps.

    A gap holding glass in front of its air means the light crosses the substrate of the plate before it, so that
    plate carries its relief on the entry face. The first gap is bare air: plates 1 and 2 have relief face to face.
    """
    out = [not any(m == "silica" for _, m in g) for g in gaps]
    if out != [True] + [False] * (len(gaps) - 1):
        raise ValueError(f"unexpected stack {gaps}: decide the relief faces by hand")
    return [*out, False]


def bit_cell(bits, pitch, layer, cell):
    """Merge horizontal runs of open pixels; equal runs in one row share a rectangle with a list of offsets."""
    p = len(bits)
    d = np.diff(np.pad(bits.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    for r in range(p):
        a, b = np.nonzero(d[r] == 1)[0], np.nonzero(d[r] == -1)[0]
        for w in np.unique(b - a):
            x = a[b - a == w]
            x0, y0 = (x[0] - p / 2) * pitch, (r - p / 2) * pitch
            q = gdstk.rectangle((x0, y0), (x0 + w * pitch, y0 + pitch), layer=layer)
            if len(x) > 1:
                q.repetition = gdstk.Repetition(x_offsets=((x[1:] - x[0]) * pitch).tolist())
            cell.add(q)


def furniture(cell, half, steps, moving, label):
    """Angle ring with the zero mark at +y, layer-to-layer registration boxes, label. All outside the pixel square."""
    r = half * math.sqrt(2) * 1.05
    marks = {round(a, 6): 120 for a in np.arange(0, 360, 6)} if moving else {}
    marks |= {round(a, 6) % 360: 240 for a in (steps if moving else [0])}
    for a, length in marks.items():
        t = gdstk.rectangle((-5, r), (5, r + length), layer=1)
        cell.add(t.rotate(math.radians(-a)))
    cell.add(gdstk.Polygon([(0, r + 260), (-60, r + 380), (60, r + 380)], layer=1))  # zero degrees
    if moving:
        cell.add(*gdstk.boolean(gdstk.ellipse((0, 0), r - 20, tolerance=0.05), gdstk.ellipse((0, 0), r - 40,
                                                                                         tolerance=0.05), "not",
                                layer=1))
    c = r + 100
    for sx in (-1, 1):
        for sy in (-1, 1):
            for m in (2, 3, 4):  # mask 1 leaves a frame, mask m drops a square into it
                x, y = sx * (c - 200 * (m - 2)), sy * c
                sq = lambda q: gdstk.rectangle((x - q, y - q), (x + q, y + q))  # noqa: E731, B023
                cell.add(*gdstk.boolean(sq(60), sq(50), "not", layer=1))
                cell.add(gdstk.rectangle((x - 30, y - 30), (x + 30, y + 30), layer=m))
    lines = label.split("\n")
    for i, t in enumerate(lines):
        cell.add(*gdstk.text(t, 150, (-c, -c - 350 - 220 * i), layer=1))


def raster(cell, p, pitch, layer):
    """Independent of bit_cell: expand every repetition, demand exact grid alignment and no overlaps."""
    n = np.zeros((p, p + 1), np.int32)
    half = p * pitch / 2
    count = 0
    for q in cell.polygons:
        (x0, y0), (x1, y1) = q.points.min(0), q.points.max(0)
        if q.layer != layer or max(abs(x0), abs(x1), abs(y0), abs(y1)) > half + 1e-6:
            continue
        if len(q.points) != 4 or len(np.unique(q.points, axis=0)) != 4 or not np.isin(q.points, (x0, x1, y0, y1)).all():
            raise ValueError("not a rectangle")
        off = np.array([(0.0, 0.0)]) if q.repetition.size == 0 else np.asarray(q.repetition.get_offsets()).reshape(-1, 2)
        g = (np.array([x0, y0, x1, y1]) + np.concatenate([off, off], 1) + half) / pitch
        k = np.rint(g).astype(int)
        if np.abs(g - k).max() > 1e-6 or (k[:, 3] - k[:, 1] != 1).any():
            raise ValueError("off grid")
        np.add.at(n, (k[:, 1], k[:, 0]), 1)
        np.add.at(n, (k[:, 1], k[:, 2]), -1)
        count += len(off)
    n = n.cumsum(1)[:, :p]
    if n.min() < 0 or n.max() > 1:
        raise ValueError("overlapping rectangles")
    return n.astype(bool), count


def export(reel):
    d = ROOT / "web/data" / reel
    js = json.loads((d / "reel.json").read_text())
    o = js["optics"]
    p, pitch = o["pixels"], o["pitch_um"]
    if o["waves"] != 1.0 or o["colors_um"]:
        raise ValueError(f"{reel} is not a one-wave, one-laser reel")
    if version_matches(js, [np.asarray(Image.open(d / f"plate{i}.png")) for i in range(len(o["gaps"]) + 1)]) is False:
        raise ValueError(f"{reel}: plates and reel.json do not belong together")
    ang = np.degrees(np.array(js["angles"]))
    faces = exit_faces(o["gaps"])
    lib = gdstk.Library(f"{reel}_masks", unit=1e-6, precision=1e-9)
    top = lib.new_cell(reel)
    maps = []
    for i, ex in enumerate(faces):
        g = np.asarray(Image.open(d / f"plate{i}.png"))
        if g.shape != (p, p) or (g % 16).any():
            raise ValueError(f"{reel} plate {i} is not a 16-level map")
        lev = g // 16
        maps.append(lev)
        view = lev[:, ::-1] if ex else lev  # layout = looking at the relief; the light comes towards you on exit faces
        cell = lib.new_cell(f"{reel}_plate{i + 1}")
        for layer, w in enumerate(WEIGHTS, 1):
            bit_cell((view & w) == 0, pitch, layer, cell)
        cell.add(gdstk.ellipse((0, 0), p * pitch / 2, tolerance=0.01, layer=APERTURE))
        moving = np.ptp(ang[:, i]) > 0
        steps = np.unique(np.round(ang[:, i], 3) % 360)
        furniture(cell, p * pitch / 2, steps if len(steps) <= 60 else np.arange(0, 360, 30), moving,
                  f"{reel.upper()} PLATE {i + 1} {'TURNS' if moving else 'FIXED'}\n"
                  f"RELIEF ON {'EXIT' if ex else 'ENTRY'} FACE\n{p} PX {pitch:g} UM {o['wavelength_um'] * 1000:g} NM")
        top.add(gdstk.Reference(cell, (i * p * pitch * 2.2, 0)))
    f = OUT / f"{reel}.oas"
    lib.write_oas(f, compression_level=9, detect_rectangles=True, validation="crc32")
    # proof: read the file, rebuild the level map, undo the mirror, compare with the published PNG
    back = {c.name: c for c in gdstk.read_oas(f).cells}
    total = 0
    for i, ex in enumerate(faces):
        lev = np.full((p, p), 15)
        for layer, w in enumerate(WEIGHTS, 1):
            b, n = raster(back[f"{reel}_plate{i + 1}"], p, pitch, layer)
            lev -= w * b
            total += n
        lev = lev[:, ::-1] if ex else lev
        bad = int((lev != maps[i]).sum())
        if bad:
            raise SystemExit(f"FAILED: {reel} plate {i + 1}: {bad} pixels differ after reading back")
    print(f"{reel}: {len(faces)} plates, {total} rectangles, {f.stat().st_size / 1e6:.2f} MB, "
          f"all {len(faces) * p * p} pixels equal after reading back")
    return {"reel": reel, "version": js.get("version", "none"), "file": f.name, "mb": f.stat().st_size / 1e6, "faces": faces, "rects": total,
            "wl": o["wavelength_um"], "p": p, "pitch": pitch, "gaps": o["gaps"]}


def readme(done):
    wl = done[0]["wl"]
    n = silica(wl)
    full = wl * 1000 / (n - 1)
    etch = "\n".join(f"| {k} | {k}/0 | 1/{16 // w} | {full * w / 16:.1f} |" for k, w in enumerate(WEIGHTS, 1))
    files = "\n".join(
        f"| {r['file']} | {r['version']} | {len(r['faces'])} | {r['p']} x {r['p']}, {r['pitch']:g} um | {r['rects']} | {r['mb']:.2f} | "
        + ", ".join(f"plate {i + 1}: {'exit' if e else 'entry'}" for i, e in enumerate(r["faces"])) + " |" for r in done)
    (OUT / "README.md").write_text(f"""# Etch masks

**Nothing here has been fabricated.** These are layouts of simulated designs; no plate, mask or process has been tried.

| File | Version | Plates | Pixels | Rectangles | MB | Relief face |
|---|---|---|---|---|---|---|
{files}

Version is the "version" field of the published `reel.json` the masks were made from.

The Earth reel is not here: it needs a 4-wave, 256-level relief, which four binary masks cannot make.

## Etch table
Fused silica, n = {n:.5f} at {wl * 1000:g} nm (Malitson 1965). One wave of relief = {full:.1f} nm.

| Mask | Layer | Fraction of a wave | Depth (nm) |
|---|---|---|---|
{etch}

All four together: {full * 15 / 16:.1f} nm.

- Drawn = etched. Glass left standing: level = 15 - (8 x mask 1 + 4 x mask 2 + 2 x mask 3 + mask 4), and the PNG value is
  16 x level. More glass means more delay.
- Layer 10/0 is the clear aperture: the opening in an opaque stop, not an etch. The simulations assume it on every plate.
- Mask 1 also carries the label, the angle ring and the frames for registration; masks 2 to 4 drop a square into theirs
  at each corner (left to right on the right side, mirrored on the left: mask 4, 3, 2).

## Which way round
- The plate PNGs, and the wall picture, are drawn as seen looking along the light, from the laser to the wall:
  x to the right, y up. PNG row 0 is the lowest y, so a PNG opened in a viewer appears upside down.
- Plate 1 is fixed and has its relief on the exit face. Plate 2 has it on the entry face, so the two reliefs face each
  other across 50 um of air. In the clock, light then crosses 500 um of glass (the substrate of plate 2) and 50 um of air
  and meets plate 3, relief on its entry face. This is what the gaps in the simulation say.
- Every layout is drawn as seen looking at the relief from outside the glass. For entry faces that is the PNG
  orientation. For plate 1 you look against the light, so its layout is mirrored left to right. The label is not mirrored:
  if it reads correctly, you are looking at the relief.
- A mask shop may need a further mirror for chrome-down exposure. That is its usual convention and is not applied here.

## Angle
The triangle marks zero, at +y. All plates at zero: triangles aligned. Positive angles are counter-clockwise looking along
the light (as on the entry-face layouts). Long marks on a turning plate are the frame angles: 24 degrees apart
for the horse, 12 for the snow crystal, 30 for the clock's hour plate, 6 for its minute plate. Short marks fill in every 6 degrees.

## Check
`scripts/export_masks.py` reads each file back, expands and rasterises the rectangles, undoes the mirror and compares with
the published PNG. It stops with an error on any differing pixel, off-grid edge or overlap. The files listed passed.
OASIS is used instead of GDSII because it stores repeated rectangles once; GDSII spends 64 bytes on
each rectangle, about {sum(r['rects'] for r in done) * 64 / 1e6:.0f} MB for these files.
""")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reels = sys.argv[1:] or [r for r in ("horse", "clock", "snow") if (ROOT / "web/data" / r / "reel.json").exists()]
    readme([export(r) for r in reels])
