"""Rasterize a layout into the micrograph px frame and compare it with the micrograph.

Rendering uses klayout: per render class the shapes overlapping the window are collected hierarchically
(cell arrays such as dummy fill are never expanded in Python), mapped to output px with one integer
transform, optionally grown (render-only, config/render.yaml grow_px) and rasterized with exact area
coverage (Region.rasterize, anti-aliased by construction). Classes are alpha-composited in numpy.

Python API (bbox_px = (x0, y0, x1, y1) in full-res image px; scale = output px per image px):
    render(obj, bbox_px, scale, cell=None, grow=True) -> PIL.Image
    micrograph(bbox_px, scale) -> PIL.Image                       (same size as render)
    compare(obj, bbox_px, scale, out_png, cell=None, alpha=0.5, grow=True, header=None, labels=None) -> Path
    die_compare(gds, out_png, scale=1/8) -> Path                  (full-die figure, fixed window, plain-word header)
    place(cell, anchor_px, rotation=0, mirror=False, ref=None) -> gf.Component
    compare_cell(cell, anchor_px, rotation=0, mirror=False, bbox_px=None, scale=1.0, out=None, ref=None) -> Path
obj: gdsfactory Component, klayout Cell, or a GDS path (then `cell` = cell name, default: top cell).

CLI:
    python scripts/harness/render.py GDS [--cell NAME] (--bbox x0 y0 x1 y1 | --id REGISTRY_ID | --die)
           [--pad PX] [--scale S] --out PNG [--compare] [--no-grow]
    python scripts/harness/render.py GDS --die-compare --out outputs/compare/die_compare_1_8.png
           (also written by scripts/build_pic.py --compare)
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import cache
from pathlib import Path

import klayout.db as kdb
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop import TILES  # noqa: E402
from geom import (  # noqa: E402
    CONFIG,
    DIE_BBOX_PX,
    IMG_H,
    IMG_W,
    pad_bbox,
    px_to_um,
    registry_bbox_px,
    um_per_px,
    um_to_px,
)

K = 64  # raster units per output px (vertex quantization 1/64 px)
CHUNK_PX = 1 << 20  # rasterize in row strips of ~1 Mpx to bound memory
EDGE_RGB = (0, 255, 255)
PANEL_BG = (24, 26, 30)
LABEL_H = 26
# Full-die figure window: the die box (config/scale.yaml die_px, (938, 1772)-(18223, 19051)) with a 38-77 px margin,
# rounded to 100 px [assumed]; the window of the outputs/compare/die_compare_1_8.png figure since 2026-12-05.
DIE_FIGURE_BBOX_PX = (900, 1700, 18300, 19100)


@cache
def render_cfg() -> dict:
    return yaml.safe_load((CONFIG / "render.yaml").read_text())


# --- layout access ------------------------------------------------------------------------------------
@cache
def _read_gds(path: str, mtime: float) -> kdb.Layout:
    ly = kdb.Layout()
    ly.read(path)
    return ly


def layout_cell(obj, cell: str | None = None) -> tuple[kdb.Layout, kdb.Cell]:
    """(klayout Layout, Cell) for a gdsfactory Component, a klayout Cell or a GDS path (+ cell name)."""
    if isinstance(obj, (str, Path)):
        p = Path(obj).resolve()
        ly = _read_gds(str(p), p.stat().st_mtime)
        if cell:
            c = ly.cell(cell)
            if c is None:
                raise KeyError(f"cell {cell!r} not in {p}")
            return ly, c
        tops = sorted(ly.top_cells(), key=lambda t: -t.dbbox().area())
        return ly, tops[0]
    if isinstance(obj, kdb.Cell):
        return obj.layout(), obj
    return obj.kcl.layout, obj.kdb_cell  # gdsfactory / kfactory component


# --- rasterization ------------------------------------------------------------------------------------
def _window(bbox_px, scale: float) -> tuple[int, int, float, float, float]:
    """Output size (W, H), pixel size in um and the window's bottom-left corner in um."""
    x0, y0, x1, y1 = bbox_px
    w, h = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    pix_um = um_per_px() / scale
    ox, top = px_to_um(x0, y0)
    return w, h, pix_um, ox, top - h * pix_um


def _rasterize(reg: kdb.Region, w: int, h: int) -> np.ndarray:
    """Coverage in [0, 1], rows top-down (image order), for a region already in raster units."""
    out = np.zeros((h, w), np.float32)
    if reg.is_empty():
        return out
    rows = max(1, CHUNK_PX // w)
    for r0 in range(0, h, rows):
        n = min(rows, h - r0)
        a = np.asarray(reg.rasterize(kdb.Point(0, r0 * K), kdb.Vector(K, K), w, n), np.float32)
        out[h - r0 - n:h - r0] = a[::-1]
    return np.clip(out / (K * K), 0.0, 1.0, out=out)


def class_masks(obj, bbox_px, scale: float, cell: str | None = None, grow: bool = True) -> dict[str, np.ndarray]:
    """Coverage mask (H x W float32) per render class, in draw order."""
    ly, c = layout_cell(obj, cell)
    cfg = render_cfg()
    w, h, pix_um, ox, oy = _window(bbox_px, scale)
    dbu = ly.dbu
    max_grow_um = max(float(k.get("grow_px", 0)) for k in cfg["classes"]) * um_per_px() if grow else 0.0
    m = 2 * pix_um + max_grow_um
    search = kdb.Box(int((ox - m) / dbu), int((oy - m) / dbu), int((ox + w * pix_um + m) / dbu),
                     int((oy + h * pix_um + m) / dbu))
    mag = K * dbu / pix_um
    tr = kdb.ICplxTrans(mag, 0.0, False, kdb.Vector(round(-ox / pix_um * K), round(-oy / pix_um * K)))
    cache_reg: dict[tuple[int, int], kdb.Region] = {}

    def layer_region(ld: tuple[int, int]) -> kdb.Region:
        if ld not in cache_reg:
            li = ly.find_layer(ld[0], ld[1])
            reg = kdb.Region()
            if li is not None:
                reg = kdb.Region(c.begin_shapes_rec_overlapping(li, search)).transformed(tr)
            cache_reg[ld] = reg
        return cache_reg[ld]

    masks: dict[str, np.ndarray] = {}
    for k in cfg["classes"]:
        if not grow and k.get("appearance_only"):
            continue
        reg = kdb.Region()
        for ld in k["layers"]:
            reg += layer_region(tuple(ld))
        g = float(k.get("grow_px", 0)) if grow else 0.0
        if g and not reg.is_empty():
            reg = reg.sized(round(g * scale * K))
        masks[k["name"]] = _rasterize(reg, w, h)
    return masks


def compose(masks: dict[str, np.ndarray]) -> Image.Image:
    cfg = render_cfg()
    first = next(iter(masks.values()))
    img = np.empty(first.shape + (3,), np.float32)
    img[:] = cfg["background"]
    for k in cfg["classes"]:
        if k["name"] not in masks:
            continue
        a = masks[k["name"]] * float(k.get("alpha", 1.0))
        if not a.any():
            continue
        img += a[..., None] * (np.asarray(k["color"], np.float32) - img)
    return Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8))


def render(obj, bbox_px, scale: float, cell: str | None = None, grow: bool = True) -> Image.Image:
    """Render `obj` over image window bbox_px at `scale` output px per image px."""
    return compose(class_masks(obj, bbox_px, scale, cell, grow))


# --- micrograph ---------------------------------------------------------------------------------------
def micrograph(bbox_px, scale: float) -> Image.Image:
    """Micrograph over bbox_px resized to the render size, built tile by tile (memory bounded; never loads
    the full image). Uses references/overview_8x.png for scale <= 1/8. Outside the image: black."""
    x0, y0, x1, y1 = (int(round(v)) for v in bbox_px)
    w, h = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    if scale <= 0.125:
        with Image.open(TILES.parent / "overview_8x.png") as ov:
            fx, fy = ov.width / IMG_W, ov.height / IMG_H
            return ov.convert("RGB").transform((w, h), Image.EXTENT, (x0 * fx, y0 * fy, x1 * fx, y1 * fy),
                                               Image.BICUBIC)
    t = 2048
    out = Image.new("RGB", (w, h))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(IMG_W, x1), min(IMG_H, y1)
    for ty in range(cy0 // t, (cy1 - 1) // t + 1):
        for tx in range(cx0 // t, (cx1 - 1) // t + 1):
            bx0, by0 = max(cx0, tx * t), max(cy0, ty * t)
            bx1, by1 = min(cx1, tx * t + t), min(cy1, ty * t + t)
            if bx1 <= bx0 or by1 <= by0:
                continue
            ox0, oy0 = round((bx0 - x0) * scale), round((by0 - y0) * scale)
            ox1, oy1 = round((bx1 - x0) * scale), round((by1 - y0) * scale)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            with Image.open(TILES / f"{tx}_{ty}.png") as tile:
                piece = tile.crop((bx0 - tx * t, by0 - ty * t, bx1 - tx * t, by1 - ty * t))
            if piece.size != (ox1 - ox0, oy1 - oy0):
                piece = piece.resize((ox1 - ox0, oy1 - oy0), Image.LANCZOS if scale < 1 else Image.BICUBIC)
            out.paste(piece, (ox0, oy0))
    return out


# --- figures ------------------------------------------------------------------------------------------
def _font(size: int = 15):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    except OSError:
        return ImageFont.load_default()


def panels(images: list[Image.Image], labels: list[str], header: str | None = None, gap: int = 8) -> Image.Image:
    """Side by side (stacked when the panels are wide), a label strip above each panel (clipped to the panel
    width) and an optional full-width header line."""
    w, h = images[0].size
    vertical = w > 1.5 * h
    n = len(images)
    top = LABEL_H if header else 0
    if vertical:
        fig = Image.new("RGB", (w, top + n * (h + LABEL_H) + (n - 1) * gap), PANEL_BG)
        pos = [(0, top + i * (h + LABEL_H + gap) + LABEL_H) for i in range(n)]
    else:
        fig = Image.new("RGB", (n * w + (n - 1) * gap, top + h + LABEL_H), PANEL_BG)
        pos = [(i * (w + gap), top + LABEL_H) for i in range(n)]
    f = _font()
    if header:
        ImageDraw.Draw(fig).text((6, 5), header, fill=(220, 222, 226), font=f)
    for im, (x, y), lab in zip(images, pos, labels, strict=True):
        fig.paste(im, (x, y))
        strip = Image.new("RGB", (w, LABEL_H), PANEL_BG)
        ImageDraw.Draw(strip).text((6, 5), lab, fill=(220, 222, 226), font=f)
        fig.paste(strip, (x, y - LABEL_H))
    return fig


def _edges(mask: np.ndarray) -> np.ndarray:
    b = mask > 0.5
    e = b.copy()
    e[1:] &= b[:-1]
    e[:-1] &= b[1:]
    e[:, 1:] &= b[:, :-1]
    e[:, :-1] &= b[:, 1:]
    return b & ~e


def compare(obj, bbox_px, scale: float, out_png, cell: str | None = None, alpha: float = 0.5,
            grow: bool = True, edges: bool = True, header: str | None = None, labels: list[str] | None = None,
            overlay: bool = True) -> Path:
    """Write micrograph | layout | overlay (alpha blend; cyan = layout outlines of WG core and metals). header /
    labels: figure header line and the panel labels (default: window in px, short panel names). overlay=False:
    micrograph | layout only."""
    t = time.time()
    masks = class_masks(obj, bbox_px, scale, cell, grow)
    lay = compose(masks)
    mic = micrograph(bbox_px, scale)
    ov = Image.blend(mic, lay, alpha)
    if edges:
        a = np.asarray(ov).copy()
        for name, m in masks.items():
            if name in ("DIE", "DUMMY_FILL", "WG_HALO", "WG_TRENCH", "SLAB"):
                continue
            a[_edges(m)] = EDGE_RGB
        ov = Image.fromarray(a)
    x0, y0, x1, y1 = bbox_px
    tag = header or f"px {x0:.0f},{y0:.0f}-{x1:.0f},{y1:.0f} x{scale:g}"
    imgs = [mic, lay, ov] if overlay else [mic, lay]
    labs = labels or ["micrograph", "layout", f"overlay a={alpha:g}"]
    fig = panels(imgs, labs[: len(imgs)], header=tag)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out)
    print(f"compare -> {out} ({fig.width}x{fig.height}, {time.time() - t:.2f} s)")
    return out


def die_compare(gds, out_png, scale: float = 1 / 8, overlay: bool = True) -> Path:
    """Full-die micrograph | layout | overlay over DIE_FIGURE_BBOX_PX (the outputs/compare/die_compare_1_8.png
    figure; overlay=False: micrograph | layout, die_compare_1_8_two_panel.png), header and panel labels in plain
    words."""
    x0, y0, x1, y1 = DIE_FIGURE_BBOX_PX
    header = (f"Full die, scale 1:{1 / scale:g} of the micrograph; image px x {x0}-{x1}, y {y0}-{y1}")
    labels = ["Micrograph", "gdsfactory layout", "Overlay: 50 % blend, cyan = layout outlines"]
    return compare(gds, DIE_FIGURE_BBOX_PX, scale, out_png, header=header, labels=labels, overlay=overlay)


# --- unit-cell placement --------------------------------------------------------------------------------
def place(cell, anchor_px, rotation: float = 0.0, mirror: bool = False, ref: str | None = None):
    """New gf.Component with one instance of `cell` placed so that its reference point lands on image px
    `anchor_px`. ref: None = cell origin, a port name (e.g. 'o1'), or 'center' (bbox centre).
    rotation: degrees CCW as seen on screen (GDS CCW; the y flip keeps the sense). mirror: flip about the
    cell's x axis (GDS y -> -y) before rotation, i.e. a vertical flip on screen at rotation 0; use
    mirror=True, rotation=180 for a horizontal flip."""
    import gdsfactory as gf

    if ref is None:
        p = kdb.DPoint(0, 0)
    elif ref == "center":
        p = cell.dbbox().center()
    else:
        cp = cell.ports[ref]
        p = kdb.DPoint(*cp.center) if hasattr(cp, "center") else cp.dcenter
    t0 = kdb.DCplxTrans(1.0, rotation, mirror, 0.0, 0.0)
    q = t0 * p
    ax, ay = px_to_um(*anchor_px)
    top = gf.Component()
    inst = top << cell
    inst.dcplx_trans = kdb.DCplxTrans(1.0, rotation, mirror, ax - q.x, ay - q.y)
    top.add_ports(inst.ports)
    return top


def ports_px(component) -> dict[str, tuple[float, float, float]]:
    """Port name -> (x_px, y_px, orientation deg, GDS convention: 0 = east, 90 = north on screen)."""
    out = {}
    for p in component.ports:
        x, y = um_to_px(*p.center)
        out[p.name] = (round(x, 1), round(y, 1), p.orientation)
    return out


def compare_cell(cell, anchor_px, rotation: float = 0.0, mirror: bool = False, bbox_px=None, scale: float = 1.0,
                 out=None, ref: str | None = None, pad_px: float = 40, grow: bool = True, alpha: float = 0.5) -> Path:
    """Place one cell at a measured anchor and write micrograph | layout | overlay in one call.
    bbox_px default: the placed cell's bbox padded by pad_px. Prints the placed port positions in px."""
    comp = place(cell, anchor_px, rotation, mirror, ref)
    if bbox_px is None:
        b = comp.dbbox()
        x0, y0 = um_to_px(b.left, b.top)
        x1, y1 = um_to_px(b.right, b.bottom)
        bbox_px = pad_bbox((x0, y0, x1, y1), pad_px)
    out = Path(out) if out else Path(".scratch") / f"compare_{cell.name[:40]}.png"
    for n, v in ports_px(comp).items():
        print(f"  port {n:8s} px=({v[0]:8.1f},{v[1]:8.1f}) orient={v[2]:.0f}")
    return compare(comp, bbox_px, scale, out, grow=grow, alpha=alpha)


# --- CLI ----------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gds")
    ap.add_argument("--cell")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bbox", nargs=4, type=float)
    g.add_argument("--id", help="registry component id (bbox from references/pic_map_data.js)")
    g.add_argument("--die", action="store_true", help="die outline bbox")
    g.add_argument("--die-compare", action="store_true",
                   help="full-die compare figure over the fixed window DIE_FIGURE_BBOX_PX at 1:8 (plain-word header)")
    ap.add_argument("--pad", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--no-grow", action="store_true")
    a = ap.parse_args()
    if a.die_compare:
        die_compare(a.gds, a.out)
        return
    box = a.bbox or (registry_bbox_px(a.id) if a.id else DIE_BBOX_PX)
    box = pad_bbox(box, a.pad)
    if a.compare:
        compare(a.gds, box, a.scale, a.out, cell=a.cell, grow=not a.no_grow)
        return
    t = time.time()
    im = render(a.gds, box, a.scale, cell=a.cell, grow=not a.no_grow)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    im.save(a.out)
    print(f"render -> {a.out} ({im.width}x{im.height}, {time.time() - t:.2f} s)")


if __name__ == "__main__":
    main()
