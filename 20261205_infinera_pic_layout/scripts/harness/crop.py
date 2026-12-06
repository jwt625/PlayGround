"""Crop a region of the micrograph from the tile set without loading the full image.

Coordinates are full-resolution display-orientation px (same frame as references/pic_map_data.js).
CLI: python scripts/harness/crop.py x0 y0 x1 y1 --scale 0.25 --out out.png
"""
import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TILES = ROOT / "references" / "tiles"


def crop(x0: int, y0: int, x1: int, y1: int, scale: float = 1.0) -> Image.Image:
    m = json.loads((TILES / "manifest.json").read_text())
    T = m["tile"]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(m["width"], int(x1)), min(m["height"], int(y1))
    canvas = Image.new("RGB", (x1 - x0, y1 - y0))
    for ty in range(y0 // T, (y1 - 1) // T + 1):
        for tx in range(x0 // T, (x1 - 1) // T + 1):
            with Image.open(TILES / f"{tx}_{ty}.png") as t:
                ox, oy = tx * T, ty * T
                box = (max(x0, ox) - ox, max(y0, oy) - oy, min(x1, ox + T) - ox, min(y1, oy + T) - oy)
                canvas.paste(t.crop(box), (box[0] + ox - x0, box[1] + oy - y0))
    if scale != 1.0:
        canvas = canvas.resize((max(1, round(canvas.width * scale)), max(1, round(canvas.height * scale))), Image.LANCZOS)
    return canvas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("x0", "y0", "x1", "y1"):
        ap.add_argument(k, type=int)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    crop(a.x0, a.y0, a.x1, a.y1, a.scale).save(a.out)
