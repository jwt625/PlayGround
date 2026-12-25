"""Rebuild the 144-picture hologram of Feng et al., Nat. Commun. 17, 1605 (2026) and score it on two plate grids.

Taken from the paper: three square 400 x 400 phase layers, 9 um pixels, 532 nm, 200 x 200 picture on the axis,
6 layer orders x 8 rotation pairs x 3 spacings (13/13/34, 14/14/32, 15/15/30 cm), one sample per pixel,
intensity loss with one free brightness per picture, 4.5 percent efficiency floor.
Ours: letter shapes, number of optimizer steps, picture batches, weight of the efficiency term.
Free space is the paraxial Fresnel integral, written as two matrix products, so nothing wraps around.

uv run python scripts/compare_feng.py design <steps> <name> [sub] [start_name] [pixels] [pictures]
uv run python scripts/compare_feng.py score <name>
"""

import json
import math
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "outputs/compare"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
WL, PITCH = 0.532, 9.0


def channels(k):
    """(d1, d2, d3 in um, order, quarter turns of 2nd and 3rd layer).

    144 as published; 576 = all six spacings, 4 x 4 turns.
    """
    d1s, second = ((13, 14, 15), (0, 1)) if k <= 144 else (range(13, 19), range(4))
    out = [
        (d * 1e4, d * 1e4, (60 - 2 * d) * 1e4, o, a, b)
        for d in d1s
        for o in permutations(range(3))
        for b in second
        for a in range(4)
    ]
    return out[:k]


def letters(k, n, seed=0):
    """Two bold capitals per picture, centred, about 60 percent of the width, no pair twice."""
    pairs = np.random.default_rng(seed).permutation(676)[:k]
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(n * 4 * 0.42), index=1)
    out = []
    for p in pairs:
        im = Image.new("L", (n * 4, n * 4))
        ImageDraw.Draw(im).text((n * 2, n * 2), chr(65 + p // 26) + chr(65 + p % 26), fill=255, font=f, anchor="mm")
        out.append(np.asarray(im.resize((n, n), Image.LANCZOS), dtype="float32") / 255)
    return torch.as_tensor(np.stack(out))


class Stack:
    def __init__(self, n, sub, out_sub=1, scale=1.0):
        """scale shortens every distance, which keeps the connectivity when n is reduced."""
        self.n, self.sub, self.scale, self.fov = n, sub, scale, n // 2
        m = n * sub
        self.x = (torch.arange(m, dtype=torch.float64) + 0.5 - m / 2) * PITCH / sub
        w = self.fov * out_sub
        self.xo = (torch.arange(w, dtype=torch.float64) + 0.5 - w / 2) * PITCH / out_sub
        self.k = {}

    def kernel(self, d, last):
        d = d * self.scale
        if (d, last) not in self.k:
            a = self.xo if last else self.x
            ph = math.pi * (a[:, None] - self.x[None]) ** 2 / (WL * d) - math.pi / 4
            amp = PITCH / self.sub / math.sqrt(WL * d)
            self.k[d, last] = torch.polar(torch.full_like(ph, amp).float(), (ph % (2 * math.pi)).float()).to(DEV)
        return self.k[d, last]

    def __call__(self, phase, chans):
        """Intensity for unit input intensity. phase: three (n, n) maps in rad."""
        res = []
        for d1, d2, d3, order, a, b in chans:
            lay = [phase[order[0]], torch.rot90(phase[order[1]], a), torch.rot90(phase[order[2]], b)]
            t = [torch.polar(torch.ones_like(p), p) for p in lay]
            if self.sub > 1:
                t = [q.repeat_interleave(self.sub, 0).repeat_interleave(self.sub, 1) for q in t]
            k1, k2, k3 = self.kernel(d1, False), self.kernel(d2, False), self.kernel(d3, True)
            e = k1 @ t[0] @ k1.T
            e = k2 @ (e * t[1]) @ k2.T
            e = k3 @ (e * t[2]) @ k3.T
            res.append(e.real**2 + e.imag**2)
        return torch.stack(res)

    def efficiency(self, i):
        return i.mean((1, 2)) * (self.fov / self.n) ** 2


def scores(i, t):
    """The paper's metric (each picture divided by its own maximum) and this project's (one common brightness)."""
    g, o = t / t.amax((1, 2), keepdim=True), i / i.amax((1, 2), keepdim=True)
    paper = -10 * torch.log10(((g - o) ** 2).mean((1, 2)))
    s = (i * t).sum((1, 2), keepdim=True) / (i * i).sum((1, 2), keepdim=True)
    each = -10 * torch.log10(((s * i - t) ** 2).mean((1, 2)))
    s = (i * t).sum() / (i * i).sum()
    common = -10 * torch.log10(((s * i - t) ** 2).mean((1, 2)))
    a, b = i - i.mean((1, 2), keepdim=True), t - t.mean((1, 2), keepdim=True)
    corr = (a * b).sum((1, 2)) / torch.sqrt((a * a).sum((1, 2)) * (b * b).sum((1, 2)))
    return {
        "psnr_own_max_db": paper.mean().item(),
        "psnr_own_fit_db": each.mean().item(),
        "psnr_common_fit_db": common.mean().item(),
        "corr": corr.mean().item(),
        "corr_min": corr.min().item(),
    }


def design(steps, name, sub=1, start=None, n=400, k=144, eta=0.045, batch=16):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ch, t = channels(k), letters(k, n // 2)
    m = Stack(n, sub, scale=n / 400)
    if start:
        w = torch.as_tensor(np.load(OUT / f"feng_{start}.npz")["phase"]).to(DEV)
    else:
        w = (torch.rand(3, n, n) * 0.1).to(DEV)
    w.requires_grad_(True)
    lr0 = 0.15 if not start else 0.05
    opt = torch.optim.Adam([w], lr=lr0, betas=(0.9, 0.99))
    order, t0 = [], time.time()
    for it in range(steps):
        opt.param_groups[0]["lr"] = lr0 * min(1, 2 * (1 - it / steps) + 0.02)
        if len(order) < batch:
            order += rng.permutation(k).tolist()
        now, order = order[:batch], order[batch:]
        opt.zero_grad(set_to_none=True)
        i, g = m(w, [ch[q] for q in now]), t[now].to(DEV)
        s = (g * i).sum((1, 2)) / (i * i).sum((1, 2))
        err = ((s[:, None, None] * i - g) ** 2).sum((1, 2)) / (g * g).sum((1, 2))
        eff = m.efficiency(i)
        loss = (err + 0.1 * torch.relu(torch.log(eta / eff))).mean()
        loss.backward()
        opt.step()
        if it % max(1, steps // 8) == 0 or it == steps - 1:
            print(
                f"it {it} err {err.mean().item():.4f} eff {eff.mean().item():.4f} t {time.time() - t0:.0f}s", flush=True
            )
    np.savez_compressed(
        OUT / f"feng_{name}.npz",
        phase=(w.detach().cpu().numpy() % (2 * np.pi)).astype("float32"),
        n=n,
        k=k,
        steps=steps,
        sub=sub,
        start=start or "",
    )


@torch.no_grad()
def score(name, count=48):
    z = np.load(OUT / f"feng_{name}.npz")
    n, k = int(z["n"]), int(z["k"])
    ph = torch.as_tensor(z["phase"]).to(DEV)
    ch = channels(k)
    sel = np.unique(np.linspace(0, k - 1, min(k, count)).astype(int))
    rows, pics = [], {}
    levels = torch.round(ph / (2 * math.pi) * 16) * (2 * math.pi / 16)
    for sub, out_sub, p, lev in (
        (1, 1, ph, None),
        (1, 4, ph, None),
        (4, 1, ph, None),
        (4, 4, ph, None),
        (4, 1, levels, 16),
    ):
        m = Stack(n, sub, out_sub, n / 400)
        t = letters(k, n // 2)[sel]
        if out_sub > 1:  # same target, interpolated: a redrawn one has sharper edges and is a different target
            t = torch.nn.functional.interpolate(t[:, None], scale_factor=out_sub, mode="bicubic").clamp(0, 1)[:, 0]
        i = torch.cat([m(p, [ch[q]]).cpu() for q in sel])
        r = dict(
            name=name,
            pixels=n,
            frames=k,
            steps=int(z["steps"]),
            design_samples_per_pixel=int(z["sub"]),
            plate_samples_per_pixel=sub,
            picture_samples_per_pixel=out_sub,
            levels=lev,
            efficiency=m.efficiency(i).mean().item(),
            scored=len(sel),
        ) | scores(i, t)
        rows.append(r)
        pics[sub, out_sub, lev] = i
        print({a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()}, flush=True)
    f = OUT / "feng.jsonl"
    old = [x for x in f.read_text().splitlines() if json.loads(x)["name"] != name] if f.exists() else []
    f.write_text("\n".join(old + [json.dumps(r) for r in rows]) + "\n")
    show = [0, len(sel) // 3, 2 * len(sel) // 3, len(sel) - 1]
    t = letters(k, n // 2)[sel]
    line = [torch.cat([a[q] / a[q].max() for q in show], 1) for a in (t, pics[1, 1, None], pics[4, 1, None])]
    Image.fromarray((torch.cat(line).clamp(0, 1).numpy() * 255).astype("uint8")).save(OUT / f"feng_{name}.png")


if __name__ == "__main__":
    if DEV == "mps":
        torch.mps.set_per_process_memory_fraction(0.2)
    if sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        a = sys.argv[2:]
        design(
            int(a[0]),
            a[1],
            int(a[2]) if len(a) > 2 else 1,
            a[3] if len(a) > 3 and a[3] != "-" else None,
            int(a[4]) if len(a) > 4 else 400,
            int(a[5]) if len(a) > 5 else 144,
        )
