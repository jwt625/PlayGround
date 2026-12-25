"""Small control experiments for the write-up (CPU, minutes). Skips finished rows.

uv run python paper/controls.py staircase   designs with a fixed and with a moving sampling grid, scored on finer grids
uv run python paper/controls.py capacity    theory for the plate sizes of the capacity study
uv run python paper/controls.py drive       steady against jumping hour plate, for pictures with and without shared halves
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from theory_lib import Bench, corr, design, glyphs  # noqa: E402

DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
TAU = 2 * np.pi


def play(b, ph, ang):
    f = [np.exp(1j * q).astype("complex64") for q in ph]
    return np.stack([np.abs(b.field(f, [b.index(a) for a in row])[0]) ** 2 for row in ang])


def score(b, ph, ang, t):
    i = play(b, ph, ang)
    avg = t.mean(0)
    g = (i * t).sum() / (i * i).sum()
    mse = ((g * i - t) ** 2).mean((1, 2))
    return dict(corr=float(corr(i, t).mean()), corr_specific=float(corr(g * i - avg, t - avg).mean()),
                psnr_db=float((10 * np.log10(t.max() ** 2 / mse)).mean()), light=float(i.sum((1, 2)).mean() / b.over**2))


def run(name, key, fn):
    p = DATA / f"{name}.jsonl"
    old = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    if any(all(r[k] == v for k, v in key.items()) for r in old):
        return
    for r in fn():
        r = key | {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
        with p.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(r, flush=True)


def staircase():
    p, win, k = 128, 48, 15
    b = Bench(p, win, 36.0)
    ang = np.stack([np.zeros(k), np.arange(k) * TAU / k], 1)
    for seed in (0, 1):
        t = glyphs(k, 2 * win, seed)
        for eta in (0.05, 0.2):
            for moving in (False, True):
                def go():
                    ph, *_ = design(b, t, ang, eta=eta, iters=400, seed=seed, dither=moving)
                    for sub in (2, 3, 4, 8):
                        yield dict(score_samples_per_pixel=sub) | score(Bench(p, win, 36.0, sub=sub), ph, ang, t)
                run("staircase", dict(pixels=p, window=win, pictures=k, eta=eta, seed=seed, moving_grid=moving), go)


def halves(h, m, n):
    """Left character set by the hour, right character by the minute."""
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(n * 1.3), index=1)
    left, right = "ACEH", "KMPRTVXY2347"
    out = []
    for i in range(h):
        for j in range(m):
            im = Image.new("L", (n * 2, n * 2))
            d = ImageDraw.Draw(im)
            for x, ch in ((0.5, left[i]), (1.5, right[j])):
                d.text((n * x, n * 1.46), ch, fill=255, font=f, anchor="ms")
            out.append(np.asarray(im.resize((n, n), Image.LANCZOS), dtype="float32") / 255)
    return np.stack(out)


def drive():
    p, win, h, m = 64, 24, 4, 12
    b = Bench(p, win, 18.0)
    i, j = np.divmod(np.arange(h * m), m)
    jump = np.stack([0.0 * i, i * TAU / h, j * TAU / m], 1)
    steady = np.stack([0.0 * i, (i + j / m) * TAU / h, j * TAU / m], 1)
    for seed in (0, 1):
        for pics in ("shared halves", "shuffled"):
            t = halves(h, m, 2 * win)
            if pics == "shuffled":  # the same pictures, dealt to the angles at random
                t = t[np.random.default_rng(seed).permutation(len(t))]
            for name, ang in (("jump", jump), ("steady", steady)):
                def go():
                    ph, *_ = design(b, t, ang, eta=0.05, iters=400, seed=seed, dither=True)
                    yield score(Bench(p, win, 18.0, sub=4), ph, ang, t)
                run("drive", dict(pixels=p, hours=h, minutes=m, pictures=pics, drive=name, seed=seed), go)


def capacity():
    """One-picture model for the stacks of the capacity study. 48-unit window on P pixels = 24-unit window on P / 2."""
    from theory_ball import predict

    for big, ks in ((128, (4, 8, 16)), (256, (16, 32, 64)), (512, (64, 128, 256))):
        p = big // 2

        def share(plates, n=10):
            b, rng = Bench(p, 24, 18.0, 1), np.random.default_rng(0)
            e = [b.field([np.exp(2j * np.pi * rng.random(p * p)).astype("complex64") for _ in range(plates)],
                         [b.index(x) for x in np.r_[0, rng.random(plates - 1) * TAU]])[0] for _ in range(n)]
            return float(np.mean([(abs(x) ** 2).sum() for x in e]))

        s1, s2 = share(1), share(2)
        for k in ks:
            def go():
                yield dict(q=s2 / 0.05) | predict(1 / k, p=p, eta=0.05 * s1 / s2, target="glyphs", n=4, iters=200)
            run("capacity_theory", dict(pixels=big, plates=2, frames=k), go)


if __name__ == "__main__":
    {"staircase": staircase, "drive": drive, "capacity": capacity}[sys.argv[1]]()
