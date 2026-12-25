"""Rebuild the two-disc rotating hologram of Fan et al., Nat. Commun. 15, 9416 (2024) and score it on two plate grids.

Taken from the paper: two discs of 512 pixels diameter, 1.25 um pixels, 1000 um apart, 200 x 200 pictures of two-digit
numbers, even steps over a full turn, one sample per pixel, bilinear interpolation of the rotated field,
correlation coefficient as the score (0.856 for 30 pictures at 12 degree steps, Supplementary Fig. S1c).
Not stated in the texts read, assumed here: 532 nm, output plane 1000 um behind the second disc, picture on the axis,
output sampled at the plate pitch, light in the picture not reported. Digit shapes and optimizer steps are ours.

uv run python scripts/compare_fan.py design <pixels> <pictures> <steps> <name> [sub] [gap factor] [least light]
uv run python scripts/compare_fan.py score <name>
sub 1: the paper's model. sub 2: hard-edged pixels, nearest pixel, random grid offset (this project's rule).
"""

import json
import math
import sys
import time

import numpy as np
import torch
from compare_feng import DEV, OUT, scores
from PIL import Image, ImageDraw, ImageFont

WL, PITCH, GAP = 0.532, 1.25, 1000.0


def numbers(k, n):
    """Thin handwritten two-digit numbers 01..k, about 60 percent of the width."""
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf", int(n * 4 * 0.5))
    out = []
    for q in range(1, k + 1):
        im = Image.new("L", (n * 4, n * 4))
        ImageDraw.Draw(im).text((n * 2, n * 2), f"{q % 100:02d}", fill=255, font=f, anchor="mm")
        out.append(np.asarray(im.resize((n, n), Image.LANCZOS), dtype="float32") / 255)
    return torch.as_tensor(np.stack(out))


class Pair:
    def __init__(self, n, sub, near=1.0):
        """Gap scales with n, so the light of one pixel always covers the same share of the next disc.
        near multiplies the gap between the discs only."""
        self.n, self.sub, self.m = n, sub, n * sub
        self.gap = GAP * n / 512
        self.dx = PITCH / sub
        self.c = (torch.arange(self.m, dtype=torch.float32) + 0.5 - self.m / 2) * self.dx
        self.y, self.x = (q.to(DEV) for q in torch.meshgrid(self.c, self.c, indexing="ij"))
        self.ap = ((self.x**2 + self.y**2) <= (n * PITCH / 2) ** 2).float()
        f = torch.fft.fftfreq(2 * self.m, self.dx, dtype=torch.float64)
        f2 = f[:, None] ** 2 + f[None] ** 2

        # light steeper than this misses the next disc and would wrap around the padded grid
        def transfer(d):
            s = math.sin(math.atan(n * PITCH / d))
            kz = 2 * math.pi * d * torch.sqrt((1 / WL**2 - f2).clamp(min=0)) % (2 * math.pi)
            return torch.polar((f2 < (s / WL) ** 2).float(), kz.float()).to(DEV)

        self.h1, self.h2 = transfer(self.gap * near), transfer(self.gap)
        self.w = round(200 * n / 512) * sub
        self.off = (0.0, 0.0)

    def hop(self, e, h):
        m = self.m
        return torch.fft.ifft2(torch.fft.fft2(e, s=(2 * m, 2 * m)) * h)[..., :m, :m]

    def pixel(self, th):
        c, s, p = math.cos(th), math.sin(th), self.n
        x, y = self.x + self.off[0], self.y + self.off[1]
        return (c * x + s * y) / PITCH + p / 2, (-s * x + c * y) / PITCH + p / 2

    def turned(self, t, th):
        """Transmission of the first disc turned by th."""
        u, v = self.pixel(th)
        p = self.n
        if self.sub > 1:
            return t[v.floor().long().clamp(0, p - 1), u.floor().long().clamp(0, p - 1)]
        u, v = u - 0.5, v - 0.5
        i, j = u.floor(), v.floor()
        fu, fv = u - i, v - j
        out = 0
        for a, wa in ((0, 1 - fv), (1, fv)):
            for b, wb in ((0, 1 - fu), (1, fu)):
                out = out + t[(j.long() + a).clamp(0, p - 1), (i.long() + b).clamp(0, p - 1)] * wa * wb
        return out

    def __call__(self, phase, angles, up=1):
        """up: picture samples per grid sample. The same band-limited field, interpolated through its spectrum."""
        t = torch.polar(torch.ones_like(phase), phase)
        t2 = self.turned(t[1], 0.0) * self.ap
        e = torch.stack([self.turned(t[0], a) * self.ap for a in angles])
        e = self.hop(e, self.h1) * t2
        if up == 1:
            e, w, m = self.hop(e, self.h2), self.w, self.m
        else:
            w, m, b = self.w * up, self.m * up, self.m
            f = torch.fft.fftshift(torch.fft.fft2(e, s=(2 * b, 2 * b)) * self.h2, dim=(-2, -1))
            f = torch.nn.functional.pad(f, (m - b,) * 4)
            # centre the denser samples on the coarse ones
            r = (torch.arange(2 * m, device=DEV) - m) * (-math.pi * (up - 1) / (2 * m))
            f = f * torch.polar(torch.ones_like(r), r)[None, :, None] * torch.polar(torch.ones_like(r), r)[None, None]
            e = torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1)))
        a = (m - w) // 2
        e = e[:, a : a + w, a : a + w]
        return e.real**2 + e.imag**2

    def efficiency(self, i):
        return i.sum((1, 2)) / self.ap.sum().to(i.device)


def design(n, k, steps, name, sub=1, near=1.0, batch=8, eta=0.03):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Pair(n, sub, near)
    t = numbers(k, m.w)
    w = (torch.rand(2, n, n) * 0.1).to(DEV).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.15, betas=(0.9, 0.99))
    order, t0 = [], time.time()
    for it in range(steps):
        opt.param_groups[0]["lr"] = 0.15 * min(1, 2 * (1 - it / steps) + 0.02)
        if len(order) < batch:
            order += rng.permutation(k).tolist()
        now, order = order[:batch], order[batch:]
        if sub > 1:
            m.off = tuple((rng.random(2) - 0.5) * m.dx)
        opt.zero_grad(set_to_none=True)
        i, g = m(w, [2 * math.pi * q / k for q in now]), t[now].to(DEV)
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
        OUT / f"fan_{name}.npz",
        phase=(w.detach().cpu().numpy() % (2 * np.pi)).astype("float32"),
        n=n,
        k=k,
        steps=steps,
        sub=sub,
        near=near,
    )


@torch.no_grad()
def score(name):
    z = np.load(OUT / f"fan_{name}.npz")
    n, k = int(z["n"]), int(z["k"])
    ph = torch.as_tensor(z["phase"]).to(DEV)
    near = float(z["near"]) if "near" in z else 1.0
    sel = np.unique(np.linspace(0, k - 1, min(k, 30)).astype(int))
    rows, line = [], []
    for sub, up in ((1, 1), (1, 4), (4, 1)):
        m, den = Pair(n, sub, near), sub * up
        i = torch.cat([m(ph, [2 * math.pi * q / k], up).cpu() for q in sel])
        i = i * up**2  # longer inverse transform: intensity / up^4; up^2 more samples per area: x up^2
        t = numbers(k, m.w // sub)[sel]
        u = (
            torch.nn.functional.interpolate(t[:, None], scale_factor=den, mode="bicubic").clamp(0, 1)[:, 0]
            if den > 1
            else t
        )
        for binned in (False, True) if den > 1 else (False,):
            j = torch.nn.functional.avg_pool2d(i[:, None], den)[:, 0] if binned else i
            r = dict(
                name=name,
                gap_um_at_512=GAP * near,
                pixels=n,
                frames=k,
                steps=int(z["steps"]),
                design_samples_per_pixel=int(z["sub"]),
                plate_samples_per_pixel=sub,
                picture_samples_per_pixel=den,
                averaged_over_a_pixel=binned,
                efficiency=m.efficiency(i).mean().item(),
                scored=len(sel),
            ) | scores(j, u if j.shape[-1] == u.shape[-1] else t)
            rows.append(r)
            print({a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()}, flush=True)
        if up == 1:
            a = torch.nn.functional.avg_pool2d(i[:, None], den)[:, 0]
            line.append(torch.cat([a[q] / a[q].max() for q in (0, len(sel) // 2, len(sel) - 1)], 1))
    f = OUT / "fan.jsonl"
    old = [x for x in f.read_text().splitlines() if json.loads(x)["name"] != name] if f.exists() else []
    f.write_text("\n".join(old + [json.dumps(r) for r in rows]) + "\n")
    t = numbers(k, m.w // sub)[sel]
    line.insert(0, torch.cat([t[q] for q in (0, len(sel) // 2, len(sel) - 1)], 1))
    Image.fromarray((torch.cat(line).clamp(0, 1).numpy() * 255).astype("uint8")).save(OUT / f"fan_{name}.png")


if __name__ == "__main__":
    if DEV == "mps":
        torch.mps.set_per_process_memory_fraction(0.2)
    if sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        a = sys.argv[2:]
        design(
            int(a[0]),
            int(a[1]),
            int(a[2]),
            a[3],
            int(a[4]) if len(a) > 4 else 1,
            float(a[5]) if len(a) > 5 else 1.0,
            eta=float(a[6]) if len(a) > 6 else 0.03,
        )
