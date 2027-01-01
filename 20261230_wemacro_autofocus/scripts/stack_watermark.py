"""Put the "outside five sigma" watermark on a finished stack picture (JPG and 16-bit TIF).

Inputs stay untouched; writes NAME.jpg and NAME.tif to outputs/watermarked/ and checks them.
Look at the picture first: the text must sit on plain background, not on the part.
Run: uv run --no-project --with opencv-python-headless --with numpy --with pillow \
     python scripts/stack_watermark.py PICTURE.jpg MASTER.tif NAME [--corner br|bl|tr|tl] [--dark]
"""

import argparse
import pathlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
TEXT = "outside five sigma"


def text_mask(width, height, corner):
    """Coverage 0..1 of the text and its box; same relative size and margin on every picture."""
    long_side = max(width, height)
    margin = round(long_side * 0.02)
    font = ImageFont.truetype(FONT, round(long_side * 0.0185), index=0)
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    b = draw.textbbox((0, 0), TEXT, font=font)
    x = width - margin - b[2] if corner[1] == "r" else margin - b[0]
    y = height - margin - b[3] if corner[0] == "b" else margin - b[1]
    draw.text((x, y), TEXT, font=font, fill=255)
    return np.asarray(mask) / 255.0, mask.getbbox()


def blend(image, mask, box, level, opacity):
    x0, y0, x1, y1 = box
    a = mask[y0:y1, x0:x1, None] * opacity
    out = image.copy()
    part = out[y0:y1, x0:x1].astype(np.float64)
    out[y0:y1, x0:x1] = np.rint(part * (1 - a) + level * np.iinfo(image.dtype).max * a).astype(image.dtype)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jpg", type=pathlib.Path)
    ap.add_argument("tif", type=pathlib.Path)
    ap.add_argument("name")
    ap.add_argument("--corner", choices=["br", "bl", "tr", "tl"], default="br")
    ap.add_argument("--dark", action="store_true", help="near-black text, for a light background")
    ap.add_argument("--opacity", type=float, default=0.6)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/watermarked"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jpg, tif = args.out / f"{args.name}.jpg", args.out / f"{args.name}.tif"
    level = 0.06 if args.dark else 1.0
    picture = Image.open(args.jpg)
    sampling = max(JpegImagePlugin.get_sampling(picture), 0)
    pixels = np.asarray(picture.convert("RGB"))
    master = cv2.imread(str(args.tif), cv2.IMREAD_UNCHANGED)
    if master.dtype != np.uint16 or master.shape != pixels.shape:
        raise SystemExit(f"master is {master.dtype} {master.shape}, picture is {pixels.shape}")
    mask, box = text_mask(pixels.shape[1], pixels.shape[0], args.corner)
    marked = blend(pixels, mask, box, level, args.opacity)
    Image.fromarray(marked).save(jpg, quality=95, subsampling=sampling, optimize=True)
    cv2.imwrite(str(tif), blend(master, mask, box, level, args.opacity), [cv2.IMWRITE_TIFF_COMPRESSION, 5])

    changed = (cv2.imread(str(tif), cv2.IMREAD_UNCHANGED) != master).any(2)
    x0, y0, x1, y1 = box
    inside = int(changed[y0:y1, x0:x1].sum())
    if not inside or changed.sum() != inside:
        raise SystemExit("the TIF differs from its master outside the text")
    print(f"text box x {x0}..{x1}, y {y0}..{y1}; TIF unchanged outside it")
    print(f"{jpg}\n{tif}")


if __name__ == "__main__":
    main()
