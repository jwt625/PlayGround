"""How many unrelated pictures fit in a stack? Sweeps picture count, plate size and number of plates.

uv run python scripts/study_capacity.py <P> <L> [seed]. Appends to outputs/study/capacity.jsonl, skips finished points.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from core import Model, Optics, design, efficiency, metrics, play
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/study/capacity.jsonl"


def glyphs(k, n, seed):
    """Unrelated test pictures: two letters or digits each, no pair used twice."""
    rng = np.random.default_rng(1000 + seed)
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(n * 1.3), index=1)
    abc = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    out = []
    pairs = rng.permutation(len(abc) ** 2)[:k]
    for pair in pairs:
        im = Image.new("L", (n * 2, n * 2))
        d = ImageDraw.Draw(im)
        for x, ch in ((0.5, pair // len(abc)), (1.5, pair % len(abc))):
            d.text((n * x, n * 1.46), abc[ch], fill=255, font=f, anchor="ms")
        out.append(np.asarray(im.resize((n, n), Image.LANCZOS), dtype="float32") / 255)
    return np.stack(out)


def angles(k, plates):
    """Two plates: k even steps. Three plates: a grid of a x b independent angles, as square as possible."""
    t = 2 * np.pi
    if plates == 2:
        return np.stack([np.zeros(k), np.arange(k) * t / k], 1)
    a = max(q for q in range(1, int(np.sqrt(k)) + 1) if k % q == 0)
    b = k // a
    i, j = np.divmod(np.arange(k), b)
    return np.stack([np.zeros(k), i * t / a, j * t / b], 1)


def main(p, plates, seed=0):
    torch.mps.set_per_process_memory_fraction(0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    seen = {(d["pixels"], d["plates"], d["seed"], d["frames"]) for d in done}
    o = Optics(pixels=p, gaps=(((50.0, "air"),),) * (plates - 1), win_w=48, win_h=48, win_cy=36)
    m, fine = Model(o), Model(replace(o, sub=4))
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        if (p, plates, seed, k) in seen or k * o.win_w * o.win_h > 6 * plates * p * p * np.pi / 4:
            continue
        per = min(k, 32)
        it = 300 * k // per  # every picture is seen 300 times
        t, ang = glyphs(k, 96, seed), angles(k, plates)
        rel, met = design(o, t, ang, iters=it, eff=0.05, per_step=per,
                        batch=16 if p <= 256 else 4, log=None, model=m, seed=seed)
        sel = np.unique(np.linspace(0, k - 1, min(k, 48)).astype(int))
        i = play(fine, rel, ang[sel])  # scored on a finer grid than the design used
        met |= metrics(i, torch.as_tensor(t[sel])) | {"efficiency": efficiency(i, o.over)}
        # the average picture alone already correlates with each one, so score what is specific to a picture too
        avg = torch.as_tensor(t.mean(0))
        gain = (i * torch.as_tensor(t[sel])).sum() / (i * i).sum()
        met["corr_floor"] = metrics(avg.expand(len(sel), -1, -1), torch.as_tensor(t[sel]))["corr"]
        met["corr_specific"] = metrics(gain * i - avg, torch.as_tensor(t[sel]) - avg)["corr"] if k > 1 else None
        load = k * o.win_w * o.win_h / (plates * p * p * np.pi / 4)
        rec = dict(pixels=p, plates=plates, seed=seed, frames=k, iters=it, load=load) | met
        with OUT.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print({a: round(b, 4) if isinstance(b, float) else b for a, b in rec.items()}, flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
