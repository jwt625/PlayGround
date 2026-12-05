"""Render a GDS in micrograph-like colors at target-image resolution and compare.

usage:
  python scripts/render_compare.py GDS --outdir DIR [--config config/layout.yaml]
         [--crop x0 y0 x1 y1] [--zoom 2] [--tag name]

The config gives the scale (um_per_px), render classes (which GDS layers draw as
which micrograph feature), colors, draw order, alpha and optional per-class
dilation in px (to emulate optical blur of sub-pixel waveguides).

Writes into DIR:
  <tag>render.png   full-frame render (same pixel grid as the target)
  <tag>compare.png  target (top) over render (bottom), cropped/zoomed if --crop
  <tag>overlay.png  target with render outlines per class
  <tag>blend.png    50/50 blend of target and render
Prints metal IoU (target metal mask vs rendered METAL class, white overlay pixels ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gdstk
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SS = 4  # supersampling for antialiased render
OUTLINE_COLORS = [(255, 40, 40), (0, 230, 255), (255, 220, 0), (80, 255, 80), (255, 0, 255)]


def load_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if "render_classes" not in cfg:  # traced config: one GDS layer per class
        cfg["render_classes"] = {k: [v] for k, v in cfg["layers"].items()}
    return cfg


def layer_masks(
    gds_path: Path, cfg: dict, crop: tuple[int, int, int, int] | None = None, zoom: float = 1.0,
    dilate_out_px: dict[str, float] | None = None,
) -> dict[str, Image.Image]:
    """Rasterize render classes. Default: full micrograph grid. With crop/zoom: render the crop
    directly at zoom x resolution (true geometry, not an upscaled native render); dilation is then
    given in output px (dilate_out_px), so fine features such as grating teeth stay resolved."""
    s = float(cfg["scale"]["um_per_px"])
    hh = int(cfg["image"]["height_px"])
    x0, y0, x1, y1 = crop if crop else (0, 0, int(cfg["image"]["width_px"]), hh)
    w, h = int(round((x1 - x0) * zoom)), int(round((y1 - y0) * zoom))
    lib = gdstk.read_gds(str(gds_path))
    top = [t for t in lib.top_level() if not t.name.startswith("$$$")][0]
    rev = {tuple(ld): cls for cls, lds in cfg["render_classes"].items() for ld in lds}
    masks = {k: Image.new("L", (w * SS, h * SS), 0) for k in cfg["render_classes"]}
    draws = {k: ImageDraw.Draw(m) for k, m in masks.items()}
    for p in top.get_polygons():
        cls = rev.get((p.layer, p.datatype))
        if cls is None:
            continue
        xy = [((x / s - x0) * zoom * SS, ((hh - y / s) - y0) * zoom * SS) for x, y in p.points]
        if len(xy) >= 3:
            draws[cls].polygon(xy, fill=255)
    dil = dilate_out_px if dilate_out_px is not None else cfg["render"].get("dilate_px", {})
    for cls, d in dil.items():
        k = int(round(d * SS)) * 2 + 1
        if cls in masks and k > 1:
            masks[cls] = masks[cls].filter(ImageFilter.MaxFilter(k))
    return masks


def render(masks: dict[str, Image.Image], cfg: dict) -> Image.Image:
    rc = cfg["render"]
    size = next(iter(masks.values())).size
    w, h = size[0] // SS, size[1] // SS
    img = Image.new("RGB", size, tuple(rc["background"]))
    alpha = rc.get("alpha", {})
    for name in rc["draw_order"]:
        if name not in masks:
            continue
        m = masks[name].point(lambda v, a=float(alpha.get(name, 1.0)): int(v * a))
        img.paste(Image.new("RGB", img.size, tuple(rc[name])), mask=m)
    return img.resize((w, h), Image.LANCZOS)


def outline(mask: Image.Image, w: int, h: int) -> np.ndarray:
    m = mask.resize((w, h), Image.BILINEAR)
    a = np.asarray(m) > 127
    e = np.asarray(m.filter(ImageFilter.MinFilter(3))) > 127
    return a & ~e


def crop_zoom(im: Image.Image, crop, zoom: float) -> Image.Image:
    if crop:
        im = im.crop(tuple(crop))
    if zoom != 1:
        im = im.resize((int(im.width * zoom), int(im.height * zoom)), Image.NEAREST)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gds")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--config", default=str(ROOT / "config" / "layout.yaml"))
    ap.add_argument("--crop", nargs=4, type=int)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = load_cfg(Path(a.config))
    w, h = int(cfg["image"]["width_px"]), int(cfg["image"]["height_px"])
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.tag}_" if a.tag else ""

    target = Image.open(ROOT / cfg["image"]["path"]).convert("RGB")
    masks = layer_masks(Path(a.gds), cfg)
    rend = render(masks, cfg)

    tg = np.asarray(target).astype(float).mean(2)
    cc = cfg["compare"]
    valid = tg < cc["white_overlay_min_gray"]
    tmetal = (tg >= cc["metal_gray_range"][0]) & (tg < cc["metal_gray_range"][1])
    if "METAL" in masks:
        rmetal = np.asarray(masks["METAL"].resize((w, h), Image.BILINEAR)) > 127
        inter = (tmetal & rmetal & valid).sum()
        union = ((tmetal | rmetal) & valid).sum()
        if a.crop:
            x0, y0, x1, y1 = a.crop
            sl = (slice(y0, y1), slice(x0, x1))
            ci = (tmetal & rmetal & valid)[sl].sum()
            cu = ((tmetal | rmetal) & valid)[sl].sum()
            print(f"metal IoU crop: {ci / cu if cu else 0:.4f}")
        print(f"metal IoU full: {inter / union if union else 0:.4f}")

    ov = np.asarray(target).copy()
    legend = []
    for i, (name, m) in enumerate(masks.items()):
        col = OUTLINE_COLORS[i % len(OUTLINE_COLORS)]
        ov[outline(m, w, h)] = col
        legend.append(f"{name}={col}")
    print("overlay outline colors:", ", ".join(legend))
    overlay = Image.fromarray(ov)
    blend = Image.blend(target, rend, 0.5)

    rz = crop_zoom(rend, a.crop, a.zoom)
    tz = crop_zoom(target, a.crop, a.zoom)
    comp = Image.new("RGB", (tz.width, tz.height * 2 + 6), (255, 255, 255))
    comp.paste(tz, (0, 0))
    comp.paste(rz, (0, tz.height + 6))

    rend.save(out / f"{tag}render.png")
    comp.save(out / f"{tag}compare.png")
    crop_zoom(overlay, a.crop, a.zoom).save(out / f"{tag}overlay.png")
    crop_zoom(blend, a.crop, a.zoom).save(out / f"{tag}blend.png")
    print(f"wrote {out}/{tag}{{render,compare,overlay,blend}}.png")


if __name__ == "__main__":
    main()
