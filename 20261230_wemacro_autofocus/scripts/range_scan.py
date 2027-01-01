"""Step the rail through focus and map which position is sharp in each part of the picture.

Gives the travel a focus stack needs, and which rail direction is toward the sample.
Needs camera_link.py running. Live view is on only during the scan. Takes no pictures.
Run: uv run --no-project --with bleak --with numpy --with pillow python scripts/range_scan.py
     uv run --no-project --with bleak --with numpy --with pillow python scripts/range_scan.py --analyse FOLDER
"""

import argparse
import asyncio
import datetime
import json
import pathlib

import autofocus as af
import numpy as np
from focus_metric import blur
from PIL import Image, ImageDraw
from rail import PULSES_PER_UM, Rail

ROOT = pathlib.Path(__file__).resolve().parent.parent
TILE = 32  # pixels of the 960 x 640 live frame


def detail(image, tile=TILE):
    """Fine detail energy per tile."""
    fine, coarse = blur(image, 2)[2:-2, 2:-2], blur(image, 5)
    h, w = min(fine.shape[0], coarse.shape[0]), min(fine.shape[1], coarse.shape[1])
    d = np.pad((fine[:h, :w] - coarse[:h, :w]) ** 2, ((0, image.shape[0] - h), (0, image.shape[1] - w)))
    ny, nx = image.shape[0] // tile, image.shape[1] // tile
    return d[: ny * tile, : nx * tile].reshape(ny, tile, nx, tile).mean((1, 3))


def tile_peaks(z, stack, rise=1.25, floor=1.0):
    """Best position per tile, NaN where there is no clear peak inside the scan.

    A peak counts if it stands `rise` above both ends of the scan and falls off on both sides.
    """
    raw = np.stack([detail(s) for s in stack])
    y = np.concatenate([raw[:1], (raw[:-2] + 2 * raw[1:-1] + raw[2:]) / 4, raw[-1:]])
    best = np.full(y.shape[1:], np.nan)
    for r, c in np.ndindex(best.shape):
        v = y[:, r, c]
        i = int(v[1:-1].argmax()) + 1
        rough = np.abs(np.diff(raw[:, r, c], 2)).mean()  # scatter from one position to the next
        if v[i] > max(rise * v[1], rise * v[-2], floor) and v[i] - max(v[1], v[-2]) > 3 * rough:
            best[r, c] = af.peak(list(zip(z, v)))
    return best


def fit_plane(best, tile=TILE, rounds=8):
    """Robust plane z = a x + b y + c, in um and pixels from the centre. Returns (coef, used mask).

    Fits where in the picture each rail position is sharp, not the other way round: a short scan
    sees only the parts that focus inside it, and a direct fit then comes out too flat.
    """
    r, c = np.nonzero(np.isfinite(best))
    if len(r) < 8:
        raise RuntimeError(f"only {len(r)} parts of the picture came into focus; not enough for a plane")
    x, y = (c + 0.5 - best.shape[1] / 2) * tile, (r + 0.5 - best.shape[0] / 2) * tile
    z = best[r, c]
    across = abs(np.corrcoef(x, z)[0, 1]) >= abs(np.corrcoef(y, z)[0, 1])  # focus runs mostly left to right
    main, other = (x, y) if across else (y, x)
    a, keep = np.stack([z, other, np.ones_like(z)], 1), np.ones(len(z), bool)
    for _ in range(rounds):
        per_um, per_other, start = np.linalg.lstsq(a[keep], main[keep], rcond=None)[0]
        off = np.abs(main - a @ (per_um, per_other, start))
        keep = off < max(tile, 2.5 * np.median(off))
    slope = np.array([1, -per_other]) / per_um
    used = np.zeros(best.shape, bool)
    used[r[keep], c[keep]] = True
    return np.array([*(slope if across else slope[::-1]), -start / per_um]), used


def shift(a, b):
    """Movement of b against a in pixels (x, y), and peak strength."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = (np.fft.rfft2((i - i.mean()) * win) for i in (a, b))
    corr = np.fft.irfft2(fb * fa.conj(), a.shape)
    p = np.array(np.unravel_index(corr.argmax(), corr.shape))

    def sub(axis):
        lo, hi = (corr[tuple((p + d * np.eye(2, dtype=int)[axis]) % corr.shape)] for d in (-1, 1))
        q = p[axis] + 0.5 * (lo - hi) / (lo - 2 * corr[tuple(p)] + hi)
        return q - corr.shape[axis] if q > corr.shape[axis] / 2 else q

    return sub(1), sub(0), corr.max() / corr.std()


def growth(z, stack, best, tile=96):
    """Relative change of image size per mm of rail travel, from local shifts between frames near focus."""
    rows, h, w = [], *stack[0].shape
    gap = max(1, round(300 / (z[1] - z[0])))
    for i in range(len(z) - gap):
        mid = (z[i] + z[i + gap]) / 2
        for y0 in range(0, h - tile + 1, tile // 2):
            for x0 in range(0, w - tile + 1, tile // 2):
                here = best[y0 // TILE : (y0 + tile) // TILE, x0 // TILE : (x0 + tile) // TILE]
                if np.isfinite(here).sum() < 3 or abs(np.nanmedian(here) - mid) > 200:
                    continue
                cut = np.s_[y0 : y0 + tile, x0 : x0 + tile]
                dx, dy, power = shift(stack[i][cut], stack[i + gap][cut])
                if power > 4 and max(abs(dx), abs(dy)) < 8:
                    rows.append((x0 + tile / 2 - w / 2, y0 + tile / 2 - h / 2, dx, dy))
    if len(rows) < 8:
        return None
    x, y, dx, dy = np.array(rows).T
    one, nil = np.ones_like(x), np.zeros_like(x)
    a = np.concatenate([np.stack([x, one, nil], 1), np.stack([y, nil, one], 1)])
    d, keep = np.concatenate([dx, dy]), np.ones(2 * len(x), bool)
    for _ in range(8):
        coef = np.linalg.lstsq(a[keep], d[keep], rcond=None)[0]
        off = np.abs(d - a @ coef)
        keep = off < max(0.15, 2.5 * np.median(off))
    mm = gap * (z[1] - z[0]) / 1000
    error = off[keep].std() / np.sqrt(keep.sum()) / a[keep, 0].std() / mm
    return {"per_mm": coef[0] / mm, "error": error, "drift_px_per_mm": (coef[1:] / mm).tolist(), "samples": len(x)}


def analyse(z, stack):
    z = np.asarray(z, float)
    best = tile_peaks(z, stack)
    coef, used = fit_plane(best)
    h, w = stack[0].shape
    corners = {
        n: float(coef @ (sx * w / 2, sy * h / 2, 1))
        for n, sx, sy in (("top left", -1, -1), ("top right", 1, -1), ("bottom left", -1, 1), ("bottom right", 1, 1))
    }
    seen = best[np.isfinite(best)]
    r, c = np.nonzero(np.isfinite(best))
    plane = coef[0] * (c + 0.5 - best.shape[1] / 2) * TILE + coef[1] * (r + 0.5 - best.shape[0] / 2) * TILE + coef[2]
    return best, {
        "scanned_um": [float(z[0]), float(z[-1])],
        "tiles_in_focus": int(len(seen)),
        "tiles": int(best.size),
        "tiles_on_plane": int(used.sum()),
        "seen_um": [float(np.percentile(seen, 1)), float(np.percentile(seen, 99))],
        "plane_um_per_px": coef[:2].tolist(),
        "centre_um": float(coef[2]),
        "plane_corners_um": corners,
        "plane_range_um": [min(corners.values()), max(corners.values())],
        "off_plane_um": [float(np.percentile(seen - plane, 2)), float(np.percentile(seen - plane, 98))],
        "image_growth": growth(z, stack, best),
    }


def picture(z, stack, best):
    """Sharpest value of each tile, with the tile's position as colour beside it."""
    i = np.where(np.isfinite(best), np.abs(np.nan_to_num(best)[..., None] - z).argmin(-1), len(z) // 2)
    out = np.zeros_like(stack[0])
    for r, c in np.ndindex(best.shape):
        cut = np.s_[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE]
        out[cut] = stack[i[r, c]][cut]
    t = (np.nan_to_num(best) - z[0]) / (z[-1] - z[0])
    colour = np.stack([255 * t, 255 * (1 - np.abs(2 * t - 1)), 255 * (1 - t)], -1)
    colour[~np.isfinite(best)] = 30
    colour = np.kron(colour, np.ones((TILE, TILE, 1)))
    sheet = Image.fromarray(np.clip(np.hstack([np.repeat(out[..., None], 3, 2), colour]), 0, 255).astype("uint8"))
    draw = ImageDraw.Draw(sheet)
    for r, c in zip(*np.nonzero(np.isfinite(best))):
        draw.text((out.shape[1] + c * TILE + 2, r * TILE + 10), f"{best[r, c] / 1000:+.1f}", fill="black")
    return sheet


async def scan(cam, rail, low, high, step, log, count=2):
    await rail.move_to(round((low - af.TAKE_UP) * PULSES_PER_UM), 0)
    z, stack = [], []
    for um in np.arange(low, high + 0.001, step):
        await rail.move_to(round(um * PULSES_PER_UM), 0.15)
        stack.append((await asyncio.to_thread(cam.grab, count)).astype("float32"))
        z.append(float(um))
        log(f"{um:+7.0f} um  detail {detail(stack[-1]).mean():.2f}")
    return z, stack


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    ap.add_argument("--low", type=float, default=-650)
    ap.add_argument("--high", type=float, default=890)
    ap.add_argument("--step", type=float, default=50)
    ap.add_argument("--limit", type=float, default=af.TRAVEL_LIMIT, help="um from the start; over 900 only with his go")
    ap.add_argument("--return-to", type=float, default=0, help="um from the start, where the rail ends up")
    ap.add_argument("--analyse", type=pathlib.Path, help="work on a saved scan again; moves nothing")
    args = ap.parse_args()

    def finish(out, z, stack):
        best, result = analyse(z, stack)
        picture(np.array(z), stack, best).save(out / "focus_map.png")
        (out / "result.json").write_text(json.dumps(result | {"tile_um": np.round(best).tolist()}, indent=1))
        print(json.dumps(result, indent=1))

    if args.analyse:
        data = np.load(args.analyse / "stack.npz")
        return finish(args.analyse, data["z"].tolist(), list(data["stack"].astype("float32")))
    if args.low - af.TAKE_UP < -args.limit or args.high > args.limit:
        needs = f"{args.low - af.TAKE_UP:.0f} to {args.high:.0f}"
        raise SystemExit(f"scan with take-up needs {needs} um, limit is {args.limit:.0f}")
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    out = ROOT / "outputs" / f"range_scan_{stamp}"
    out.mkdir(parents=True)

    def log(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        with (ROOT / "logs" / f"range_scan_{stamp}.log").open("a") as f:
            f.write(line + "\n")

    cam = af.Camera(args.url)
    cam.settings()
    async with Rail(args.limit, log) as rail:
        await rail.slow()
        try:
            cam.live(180)
            z, stack = await scan(cam, rail, args.low, args.high, args.step, log)
        finally:
            cam.live(0)
            log("live view off")
        await rail.move_to(round((args.return_to - af.TAKE_UP) * PULSES_PER_UM), 0)
        await rail.move_to(round(args.return_to * PULSES_PER_UM))
    np.savez_compressed(out / "stack.npz", z=z, stack=np.clip(stack, 0, 255).astype("uint8"))
    log(f"saved in outputs/{out.name}")
    finish(out, z, stack)


if __name__ == "__main__":
    asyncio.run(main())
