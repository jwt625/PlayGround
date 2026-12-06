"""Split the source micrograph into 2048 px PNG tiles (display orientation) for cheap ROI crops.

Usage: python scripts/harness/make_tiles.py references/infinera_1p6tbpspic_evilmonkeyz_mx_am10x.jpg references/tiles
Skips tiles that already exist.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
T = 2048


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    W, H = im.size
    for ty in range(0, H, T):
        for tx in range(0, W, T):
            p = out / f"{tx // T}_{ty // T}.png"
            if not p.exists():
                im.crop((tx, ty, min(W, tx + T), min(H, ty + T))).save(p, compress_level=1)
    (out / "manifest.json").write_text(json.dumps({"width": W, "height": H, "tile": T}))
    im.resize((W // 8, H // 8), Image.LANCZOS).save(out.parent / "overview_8x.png")


if __name__ == "__main__":
    main()
