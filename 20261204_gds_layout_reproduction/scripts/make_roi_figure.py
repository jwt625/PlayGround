"""Side-by-side comparison figure (micrograph | gdsfactory layout render) for one region of interest.

usage:
  python scripts/make_roi_figure.py --crop x0 y0 x1 y1 --out outputs/roi_NAME.png [--zoom 2]
         [--gds outputs/layout.gds] [--config config/components.yaml]
Crop is in micrograph pixels. The render uses the same pixel grid as the micrograph.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_compare import ROOT, layer_masks, load_cfg, render  # noqa: E402

GAP = 12
LABEL_H = 34


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", nargs=4, type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zoom", type=float, default=2.0)
    ap.add_argument("--gds", default=str(ROOT / "outputs" / "layout.gds"))
    ap.add_argument("--config", default=str(ROOT / "config" / "components.yaml"))
    ap.add_argument("--wg-dilate-out-px", type=float, default=1.0)
    a = ap.parse_args()

    cfg = load_cfg(Path(a.config))
    target = Image.open(ROOT / cfg["image"]["path"]).convert("RGB")
    box = tuple(a.crop)
    # Layout panel rendered from the GDS at the zoomed resolution (true geometry). Waveguides are
    # widened by a fixed number of output px only so sub-um lines stay visible; 0 keeps grating
    # teeth separate.
    dil = {"WG": a.wg_dilate_out_px} if a.wg_dilate_out_px > 0 else {}
    right = render(layer_masks(Path(a.gds), cfg, crop=box, zoom=a.zoom, dilate_out_px=dil), cfg)
    size = right.size
    left = target.crop(box).resize(size, Image.LANCZOS)

    vertical = size[0] > 1.5 * size[1]  # wide regions: stack the panels
    if vertical:
        w, h = size[0], 2 * (size[1] + LABEL_H) + GAP
        pos = [(0, LABEL_H), (0, 2 * LABEL_H + size[1] + GAP)]
    else:
        w, h = size[0] * 2 + GAP, size[1] + LABEL_H
        pos = [(0, LABEL_H), (size[0] + GAP, LABEL_H)]
    fig = Image.new("RGB", (w, h), (24, 26, 30))
    fig.paste(left, pos[0])
    fig.paste(right, pos[1])
    draw = ImageDraw.Draw(fig)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()
    for (x, y), text in zip(pos, ("Micrograph", "gdsfactory layout")):
        draw.text((x + 10, y - LABEL_H + 7), text, fill=(220, 222, 226), font=font)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out)
    print(f"wrote {out} ({w}x{h})")


if __name__ == "__main__":
    main()
