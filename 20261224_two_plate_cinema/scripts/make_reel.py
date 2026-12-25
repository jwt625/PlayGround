"""Design one reel: uv run python scripts/make_reel.py <name>. Writes outputs/<name>.npz and .json."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import reels
import torch
from core import Model, Optics, design

ROOT = Path(__file__).resolve().parent.parent
AIR = ((50.0, "air"),)
THROUGH = ((500.0, "silica"), (50.0, "air"))  # past the substrate of the plate in front
TAU = 2 * np.pi


def ring(k):
    a = np.arange(k) * TAU / k
    return np.stack([0 * a, a], 1)


def grow_and_melt(up):
    """Neighbouring angles leak into each other near the hub, so the loop must have no jump at its seam."""
    return np.concatenate([up, up[-2:0:-1]])


def spec(name):
    if name == "horse":
        o = Optics(pixels=1024, gaps=(AIR,))
        return o, reels.horse(o.win_w * 2, o.win_h * 2), ring(15), dict(iters=250, eff=0.05, batch=3, jitter_um=0.5, jitter_rad=2e-4)
    if name == "snow":
        o = Optics(pixels=1024, gaps=(AIR,), win_w=160, win_h=160, win_cy=100)
        return o, grow_and_melt(reels.snow(16, 320, 320)), ring(30), dict(iters=400, eff=0.04, per_step=15, batch=3, jitter_um=0.5, jitter_rad=2e-4)
    if name == "clock":
        o = Optics(pixels=1024, gaps=(AIR, THROUGH), win_w=144, win_h=48, win_cy=56)
        m = np.arange(720)
        ang = np.stack([0 * m, m // 60 * TAU / 12, m * TAU / 60], 1)  # jumping hour, minute jumps
        return o, reels.clock(288, 96), ang, dict(iters=1300, eff=0.04, per_step=24, batch=3)
    if name == "earth":
        o = Optics(pixels=1024, gaps=(AIR,), win_w=128, win_h=128, win_cy=88, colors_um=(0.638, 0.532, 0.450), waves=4.0)
        return o, reels.earth(24, 256), ring(24), dict(iters=500, eff=0.03, per_step=12, batch=3)
    raise SystemExit(f"unknown reel {name}")


if __name__ == "__main__":
    torch.mps.set_per_process_memory_fraction(0.4)
    name = sys.argv[1]
    o, t, ang, kw = spec(name)
    if len(sys.argv) > 2:
        kw["iters"] = int(sys.argv[2])
    if "--refine" in sys.argv:  # continue from the saved plates
        kw |= dict(init=np.load(ROOT / f"outputs/{name}.npz")["plates"], smooth=0.0, lr=0.03)
    out = name + ("_pilot" if "--pilot" in sys.argv else "")
    print(name, o, t.shape, {k: v for k, v in kw.items() if k != "init"}, time.strftime("%Y-%m-%dT%H:%M:%S"), flush=True)
    plates, met = design(o, t, ang, model=Model(o), **kw)
    print(met, flush=True)
    np.savez_compressed(ROOT / f"outputs/{out}.npz", plates=np.stack(plates).astype("float32"), angles=ang)
    (ROOT / f"outputs/{out}.json").write_text(json.dumps({"optics": o.dict(), "design": {k: v for k, v in kw.items() if k != "init"}, "metrics": met}, indent=1))
