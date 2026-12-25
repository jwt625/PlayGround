# ruff: noqa: E501
"""Pictures behind the largest effects, one frame per reel: outputs/physics/examples.png (display gamma 2.2)."""

import numpy as np
from physics_lib import OUT, WL, Stack
from PIL import Image

rows = []
for r in ("horse", "clock"):
    s = Stack(r, 3)
    k = s.frames[2]
    R = s.D / 2
    q = np.exp(1j * np.pi * s.r2 / (WL * 2e6)).astype("c8")
    g = np.exp(-s.r2 / R**2) * np.sqrt(2)
    n = np.exp(-s.r2 / (R / 2) ** 2) * np.sqrt(8)
    off = [(0.0, 0.0), (5.0, 0.0), (5.0, 0.0)][: len(s.lev)]
    rng = np.random.default_rng(1)
    e = s.far(s.run(k))
    kern = s.kernels(np.arange(-s.o["win_w"] / 2, s.o["win_w"] / 2, 0.25) + 0.125,
                     s.o["win_cy"] + s.o["win_h"] / 2 - np.arange(0, s.o["win_h"], 0.25) - 0.125)
    f = s.far(s.run(k), kern)
    rho = np.hypot(np.fft.fftfreq(f.shape[0], 0.25)[:, None], np.fft.fftfreq(f.shape[1], 0.25)[None])
    sp = sum(np.abs(np.fft.ifft2(np.fft.fft2(f * np.exp(2j * np.pi * rng.random(f.shape))) * (rho < 0.25))) ** 2
             for _ in range(2))[::2, ::2]
    pics = [np.abs(e) ** 2, np.abs(s.far(s.run(k, illum=q))) ** 2, np.abs(s.far(s.run(k, illum=g))) ** 2,
            np.abs(s.far(s.run(k, illum=n))) ** 2, np.abs(s.far(s.run(k, shift=off))) ** 2, sp]
    t = s.target[k] > 0.5
    out = [np.clip(p / (1.2 * p[t].mean()), 0, 1) ** (1 / 2.2) for p in pics]
    out = [np.asarray(Image.fromarray((p * 255).astype("u1")).resize((384, 384 * p.shape[0] // p.shape[1]))) for p in out]
    rows += [np.hstack(out[:3]), np.hstack(out[3:])]
Image.fromarray(np.vstack(rows)).save(OUT / "examples.png")
