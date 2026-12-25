"""Target films, as (frames, height, width) arrays in 0..1."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label

ROOT = Path(__file__).resolve().parent.parent


def horse(w, h):
    """Muybridge, Animal Locomotion plate 626 (1887), tone-inverted so the horse is light on a dark wall.

    Values are light intensities (display gamma 2.2 removed).
    """
    im = Image.open(ROOT / "references/muybridge/Muybridge_race_horse_animated.gif")
    fr = np.stack([np.asarray(f.convert("L"), float) for f in ImageSequence.Iterator(im)]) / 255
    bg = gaussian_filter(np.percentile(fr, 97, axis=0), 8)
    x = (bg - fr) / bg
    x[:, 185:] = 0
    x[14, 110:, :62] = 0  # stain on the last print
    out = []
    for a in x:
        g = gaussian_filter(a, 0.7)
        body = binary_opening(g > 0.2, iterations=1)
        legs = body | binary_closing(body, iterations=3)  # also bridges the rider's white breeches
        lab, _ = label(legs)
        size = np.bincount(lab.ravel())
        size[0] = 0
        solid = lab == np.argmax(size)  # horse and rider only
        holes, _ = label(~solid)
        solid |= (np.bincount(holes.ravel()) < 130)[holes]
        edge = np.clip(gaussian_filter(solid.astype(float), 0.7) * 2 - 0.5, 0, 1)
        out.append(edge * (0.5 + 0.5 * np.clip((a - 0.15) / 0.65, 0, 1)) ** 2.2)
    x = np.stack(out)
    return np.stack([np.asarray(Image.fromarray((a * 255).astype("uint8")).resize((w, h), Image.LANCZOS)) / 255
                     for a in x])


def text(labels, w, h, size=0.8):
    out = []
    for s in labels:
        im = Image.new("L", (w * 2, h * 2))
        f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(h * 2 * size), index=1)
        d = ImageDraw.Draw(im)
        b = d.textbbox((0, 0), s, font=f)
        d.text((w - (b[0] + b[2]) / 2, h - (b[1] + b[3]) / 2), s, fill=255, font=f)
        out.append(np.asarray(im.resize((w, h), Image.LANCZOS)) / 255)
    return np.stack(out)


def clock(w, h):
    """All 720 minutes of a 12-hour dial, digits at fixed positions."""
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(h * 2 * 0.98), index=1)
    slot, colon = w * 2 * 0.225, w * 2 * 0.1
    xs = [slot * 0.5, slot * 1.5, slot * 2 + colon * 0.5, slot * 2.5 + colon, slot * 3.5 + colon]
    out = []
    for m in range(720):
        s = f"{m // 60 or 12:2d}:{m % 60:02d}"
        im = Image.new("L", (w * 2, h * 2))
        d = ImageDraw.Draw(im)
        for ch, x in zip(s, xs, strict=True):
            d.text((x, h * 1.70), ch, fill=255, font=f, anchor="ms")
        out.append(np.asarray(im.resize((w, h), Image.LANCZOS), dtype="float32") / 255)
    return np.stack(out)


def snow(frames, w, h, n=401, alpha=1.0, beta=0.4, gamma=0.001):
    """Reiter's hexagonal cellular automaton for snow crystal growth, sampled at equal steps of radius."""
    s = np.full((n, n), beta)
    s[n // 2, n // 2] = 1.0
    nb = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)]
    lim, snaps = n // 2 - 30, []
    want = list(np.linspace(0.2 * lim, lim, frames))  # not from a dot: a dark picture shows ghosts
    while want:
        ice = s >= 1
        rec = ice.copy()
        for a in nb:
            rec |= np.roll(ice, a, (0, 1))
        u = np.where(rec, 0, s)
        v = np.where(rec, s + gamma, 0)
        s = v + u + alpha / 2 * (sum(np.roll(u, a, (0, 1)) for a in nb) / 6 - u)
        s[0], s[-1], s[:, 0], s[:, -1] = beta, beta, beta, beta
        r = np.nonzero((s >= 1)[n // 2])[0].max() - n // 2
        while want and r >= want[0]:
            snaps.append(np.where(s >= 1, np.clip(0.55 + 0.45 * (s - 1) / 0.6, 0, 1), 0))
            want.pop(0)
    yy, xx = np.mgrid[0:h, 0:w]
    k = lim * 2 / (h * 0.94)
    y, x = (yy - h / 2 + 0.5) * k, (xx - w / 2 + 0.5) * k
    out = []
    for a in snaps:
        a = gaussian_filter(a, k / 2.5)
        r = y * 2 / np.sqrt(3)
        q = x - r / 2
        iy, ix = np.rint(n // 2 + r).astype(int), np.rint(n // 2 + q).astype(int)
        ok = (iy >= 0) & (iy < n) & (ix >= 0) & (ix < n)
        out.append(np.where(ok, a[iy.clip(0, n - 1), ix.clip(0, n - 1)], 0))
    return np.stack(out)


def earth(frames, n):
    """Orthographic globe turning eastward, linear-light RGB. NASA Blue Marble 2002 (public domain)."""
    im = np.asarray(Image.open(ROOT / "references/earth/blue_marble_2002_1920.png").convert("RGB"), float) / 255
    im = np.stack([gaussian_filter(im[..., c], 3, mode=("nearest", "wrap")) for c in range(3)], -1) ** 2.2
    yy, xx = np.mgrid[0:n, 0:n]
    x, y = (xx + 0.5 - n / 2) / (n * 0.47), -(yy + 0.5 - n / 2) / (n * 0.47)
    r2 = x**2 + y**2
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    tilt = np.radians(18)
    yt, zt = y * np.cos(tilt) + z * np.sin(tilt), z * np.cos(tilt) - y * np.sin(tilt)
    lat, lon = np.arcsin(np.clip(yt, -1, 1)), np.arctan2(x, zt)
    edge = np.clip((1 - np.sqrt(r2)) * n * 0.47 + 0.5, 0, 1)[..., None]
    out = []
    for k in range(frames):
        lam = (lon - 2 * np.pi * k / frames) / (2 * np.pi) + 0.5
        hh, ww = im.shape[:2]
        a = im[((0.5 - lat / np.pi) * hh).astype(int).clip(0, hh - 1), (lam * ww).astype(int) % ww]
        a = np.clip(a * 1.9 + np.array([0.004, 0.012, 0.03]), 0, 1)
        out.append(a * (0.35 + 0.65 * z[..., None]) * edge)
    return np.stack(out).astype("float32")


def sheet(fr, path, cols=8, gamma=1.0):
    fr = np.clip(fr, 0, 1) ** gamma
    k, h, w = fr.shape
    rows = -(-k // cols)
    s = np.zeros((rows * h, cols * w))
    for i, a in enumerate(fr):
        s[i // cols * h : (i // cols + 1) * h, i % cols * w : (i % cols + 1) * w] = a
    Image.fromarray((s * 255).astype("uint8")).save(path)
