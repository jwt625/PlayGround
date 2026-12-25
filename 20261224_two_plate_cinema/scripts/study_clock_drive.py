"""Continuous hour gearing against a jumping hour, 512 px plates: uv run python scripts/study_clock_drive.py jump|geared."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import reels
import torch
from core import Model, Optics, design, metrics, play
from make_reel import AIR, THROUGH

OUT = Path(__file__).resolve().parent.parent / "outputs/study"
torch.mps.set_per_process_memory_fraction(0.3)
drive = sys.argv[1]
o = Optics(pixels=512, gaps=(AIR, THROUGH), win_w=144, win_h=48, win_cy=56)
t, m, tau = reels.clock(288, 96), np.arange(720), 2 * np.pi
hour = (m // 60) * tau / 12 if drive == "jump" else m * tau / 720
ang = np.stack([0 * m, hour, m * tau / 60], 1)
plates, met = design(o, t, ang, iters=260, eff=0.04, per_step=24, batch=6, log=None)
fine = Model(replace(o, sub=4))
res = {"drive": drive, "pixels": 512, "steps": 260}
for name, sel in (("spread", np.arange(0, 720, 37)), ("hour_change", np.r_[np.arange(59, 720, 60), np.arange(0, 720, 60)])):
    res[name] = metrics(play(fine, plates, ang[sel]), torch.as_tensor(t[sel]))
(OUT / f"clock_drive_{drive}.json").write_text(json.dumps(res, indent=1))
print(res)
