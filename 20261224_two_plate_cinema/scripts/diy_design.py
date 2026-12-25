"""Two binary (clear or opaque) films whose far field steps through digits when one film is turned.

Designs with a straight-through threshold and random placement errors in every step. Reuses the sampling, pixel index
maps and far-field kernels of core.Model. The air gap is left out while designing because it hardly matters at these
pixel sizes; diy_verify.py puts it back.
  uv run python scripts/diy_design.py sweep      trade-off table, outputs/diy/tradeoff.jsonl
  uv run python scripts/diy_design.py final      the recommended pair, outputs/diy/film.npz
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from core import DEV, Model, Optics, metrics
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "outputs/diy"
WL = 0.650  # um, common red pointer wavelength


def digits(k, w, h, over=2):
    """(k, h, w) pictures of 1..k with values 0..1, drawn as strokes so that little of the window has to be lit."""
    out = []
    for d in range(1, k + 1):
        im = Image.new("L", (w * over * 4, h * over * 4), 0)
        f = ImageFont.load_default(size=im.height * 1.15)
        g = ImageDraw.Draw(im)
        x0, y0, x1, y1 = g.textbbox((0, 0), str(d), font=f, stroke_width=im.width // 60)
        g.text(
            ((im.width - x1 - x0) / 2, (im.height - y1 - y0) / 2),
            str(d),
            fill=255,
            font=f,
            stroke_width=im.width // 60,
            stroke_fill=255,
        )
        out.append(np.asarray(im.resize((w * over, h * over), Image.LANCZOS)) / 255.0)
    return np.stack(out).clip(0, 1).astype("float32")


def optics(pitch, pixels, win=(64, 88), cy=76.0, sub=2, gap=100.0):
    return Optics(
        wavelength_um=WL,
        pitch_um=pitch,
        pixels=pixels,
        gaps=(((gap, "air"),),),
        sub=sub,
        win_w=win[0],
        win_h=win[1],
        win_cy=cy,
    )


def light(m, beam_mm=3.0, off_mm=(0.0, 0.0), clip_mm=None):
    """Gaussian beam of 1/e^2 intensity diameter beam_mm, clipped by the aperture and optionally by the laser's own."""
    r2 = (m.x / 1000 - off_mm[0]) ** 2 + (m.y / 1000 - off_mm[1]) ** 2
    m.ap = (m.x**2 + m.y**2 <= m.radius**2) * torch.exp(-r2 / (beam_mm / 2) ** 2)
    if clip_mm:
        m.ap = m.ap * (r2 <= (clip_mm / 2) ** 2)
    m.power = (m.ap**2).sum()
    return m


class Threshold(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save_for_backward(a)
        return (a > 0).float()

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        return g * torch.exp(-(a**2))


def design(o, t, angles, eff, jitter_um, jitter_deg, iters=400, lr=0.05, batch=4, seed=0, log=False, beam=None):
    """beam = (smallest, largest, rms offset, cut-off) in mm, redrawn every step. None = as wide as the film."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = light(Model(o), o.pixels * o.pitch_um / 1000)
    k = len(angles)
    amp = torch.sqrt(torch.as_tensor(t)).to(m.dev)
    norm = float(t.sum() / k)
    scale = eff * o.over**2 / norm
    ps = [(torch.randn(o.pixels**2, device=m.dev) * 0.3).requires_grad_(True) for _ in range(2)]
    opt = torch.optim.Adam(ps, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda q: min(1, 3 * (1 - q / iters) + 0.02))
    q2 = 0.35 * math.pi * (m.u[None] ** 2 / (o.win_w / 2) + (m.v[:, None] - o.win_cy) ** 2 / (o.win_h / 2))
    ph = torch.polar(torch.ones_like(q2), q2).to(m.dev)
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad(set_to_none=True)
        m.off = tuple((rng.random(2) - 0.5) * m.dx)
        if beam:
            light(m, rng.uniform(*beam[:2]), rng.normal(size=2) * beam[2], beam[3])
        a0 = m.index(0.0)
        tot = 0.0
        order = rng.permutation(k)
        for b in range(0, k, batch):
            ks = order[b : b + batch]
            j = rng.normal(size=(len(ks), 3))
            ix = torch.stack(
                [
                    m.index(angles[f] + math.radians(jitter_deg) * r[0], jitter_um * r[1], jitter_um * r[2])
                    for f, r in zip(ks, j, strict=True)
                ]
            )
            a, c = (Threshold.apply(p) for p in ps)
            e = m.far_field((a[a0] * c[ix] * m.ap).to(torch.complex64)) / math.sqrt(scale)
            tgt = amp[ks]
            if it < 0.3 * iters:
                d = e - tgt * ph
                loss = (d.real**2 + d.imag**2).sum()
            else:
                loss = ((torch.sqrt(e.real**2 + e.imag**2 + 1e-4) - tgt) ** 2).sum()
            loss = loss / (norm * k)
            loss.backward()
            tot += loss.detach()
        opt.step()
        sched.step()
        if log and it % 50 == 0:
            print(it, round(tot.item(), 4), round(time.time() - t0, 1), flush=True)
    return [(p.detach() > 0).reshape(o.pixels, -1).cpu().numpy() for p in ps], time.time() - t0


@torch.no_grad()
def show(m, plates, angle, dx=0.0, dy=0.0, leak=0.0, blur=None, gap=True, wavefront=None):
    """One picture. leak = amplitude passed by the opaque areas; blur = function applied to each sampled film."""
    out = None
    for q, p in enumerate(plates):
        ix = m.index(angle * q, dx * q, dy * q)
        a = torch.as_tensor(p, dtype=torch.float32).flatten().to(m.dev)[ix]
        if blur is not None:
            a = blur(a)
        a = leak + (1 - leak) * a
        if q == 0:
            out = (a * m.ap).to(torch.complex64)
            if wavefront is not None:
                out = out * wavefront
            if gap:
                out = torch.fft.ifft2(torch.fft.fft2(out) * m.h[0])
        else:
            out = out * a * (m.ap > 0)
    return m.far(out[None])[0]


def score(i, t, o):
    """i: (K, h, w) pictures shown, t: all K targets. Adds light share, contrast and whether each reads right."""
    r = metrics(i, t)
    on, off = t > 0.9, t < 0.02
    z = (i.flatten(1) - i.flatten(1).mean(1, True)) / i.flatten(1).std(1, keepdim=True)
    y = (t.flatten(1) - t.flatten(1).mean(1, True)) / t.flatten(1).std(1, keepdim=True)
    best = (z @ y.T).argmax(1)
    return r | {
        "light_percent": 100 * (i.sum((1, 2)) / o.over**2).mean().item(),
        "contrast": (i[on].mean() / i[off].mean()).item(),
        "read_right": (best == torch.arange(len(t))).float().mean().item(),
    }


def trial(plates, o, t, angles, jit_um, jit_deg, draws=6, seed=99, beam_mm=None, **kw):
    """Average over random placements. o should have a finer sub than the design."""
    rng = np.random.default_rng(seed)
    m = light(Model(o), beam_mm or o.pixels * o.pitch_um / 1000)
    t = torch.as_tensor(t)
    rows = []
    for _ in range(draws):
        j = rng.normal(size=(len(angles), 3))
        i = torch.stack(
            [
                show(m, plates, a + math.radians(jit_deg) * r[0], jit_um * r[1], jit_um * r[2], **kw).cpu()
                for a, r in zip(angles, j, strict=True)
            ]
        )
        rows.append(score(i, t, o))
    return {
        k: round(float(np.mean([r[k] for r in rows])) if k != "corr_min" else min(r[k] for r in rows), 3)
        for k in rows[0]
    }


def turns(k):
    return np.arange(k) * 2 * np.pi / k


def run(
    pitch,
    pixels,
    k,
    jit_um,
    jit_deg,
    eff,
    iters=300,
    win=(64, 88),
    cy=76.0,
    test=(20.0, 0.2),
    log=False,
    beam=None,
    seed=0,
):
    o = optics(pitch, pixels, win, cy)
    t = digits(k, *win)
    plates, sec = design(o, t, turns(k), eff, jit_um, jit_deg, iters, log=log, beam=beam, seed=seed)
    fine = optics(pitch, pixels, win, cy, sub=4)
    row = dict(
        pitch_um=pitch,
        pixels=pixels,
        aperture_mm=pitch * pixels / 1000,
        pictures=k,
        design_shift_um=jit_um,
        design_turn_deg=jit_deg,
        eff_target=eff,
        seconds=round(sec, 1),
        picture_mm_at_2m=round(win[1] * WL * 2000 / (pitch * pixels), 1),
        beam_mm=beam or pitch * pixels / 1000,
        clear=[round(float(p.mean()), 3) for p in plates],
        exact=trial(plates, fine, t, turns(k), 0, 0, 1),
        placed=trial(plates, fine, t, turns(k), *test, 3),
        test_shift_um=test[0],
        test_turn_deg=test[1],
    )
    return plates, row


if __name__ == "__main__":
    if DEV == "mps":
        torch.mps.set_per_process_memory_fraction(0.2)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "pilot":
        a = [float(v) for v in sys.argv[2:]]
        ps, row = run(a[0], int(a[1]), int(a[2]), a[3], a[4], a[5], int(a[6]), log=True)
        print(json.dumps(row, indent=1))
    if sys.argv[1] == "sweep":
        big = ((96, 132), 106.0), ((128, 176), 136.0)
        base = dict(pitch=20.0, pixels=512, k=6, jit_um=20.0, jit_deg=0.2, eff=0.02)
        todo = [("pictures", dict(k=k)) for k in (4, 6, 8, 12, 16)]
        todo += [
            ("placement", dict(jit_um=j, jit_deg=g, test=(j, g)))
            for j, g in ((0.0, 0.0), (5.0, 0.05), (10.0, 0.1), (30.0, 0.3), (50.0, 0.5), (100.0, 1.0))
        ]
        todo += [("pitch", dict(pitch=p)) for p in (5.0, 10.0, 15.0, 30.0, 40.0)]
        todo += [("picture size", dict(win=w, cy=c)) for w, c in big]
        todo += [("light", dict(eff=e)) for e in (0.01, 0.03, 0.045)]
        with open(OUT / "tradeoff.jsonl", "w") as f:
            for name, kw in todo:
                _, row = run(**(base | kw), iters=250)
                f.write(json.dumps({"sweep": name} | row) + "\n")
                f.flush()
                p = row["placed"]
                print(
                    name,
                    kw,
                    "exact",
                    row["exact"]["corr"],
                    "placed",
                    p["corr"],
                    p["corr_min"],
                    "light",
                    p["light_percent"],
                    "contrast",
                    p["contrast"],
                    "read",
                    p["read_right"],
                    row["seconds"],
                    flush=True,
                )
    if sys.argv[1] == "final":
        # the beam is redrawn in every step: 2.0 to 4.0 mm wide, cut off at 3.0 mm, 0.3 mm rms off centre
        for name, jit, beam, seeds in (
            ("film", (60.0, 0.8), (2.0, 4.0, 0.3, 3.0), 3),
            ("film_no_margin", (0.0, 0.0), None, 1),
        ):
            got = [run(12.0, 256, 6, *jit, 0.02, iters=800, test=(60.0, 0.8), beam=beam, seed=q) for q in range(seeds)]
            ps, row = max(got, key=lambda g: g[1]["placed" if beam else "exact"]["corr"])
            np.savez_compressed(OUT / f"{name}.npz", plates=np.stack(ps), angles=turns(6))
            (OUT / f"{name}.json").write_text(json.dumps(row, indent=1))
            print(name, [g[1]["placed"]["corr"] for g in got], row["exact"], row["placed"], flush=True)
