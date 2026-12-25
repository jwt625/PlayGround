"""Picture quality of the three-plate clock when each plate lands where the ball seats put it. Processor only, two threads.

Run with the project environment: uv run --project .. python scripts/seat_effect.py
Writes out/seat_effect.json: correlation with the target digits against the error of one ball seat, and against a sideways shift of one plate.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import core  # noqa: E402
from make_reel import spec  # noqa: E402

torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent.parent / "out"
R_BALL, ARM = 12.0, {"hour": 0.01, "minute": -6.5}      # mm, ball circle radius and height of the plate above its seats


def seat(e_t, e_z, arm):
    a = np.radians([0, 120, 240])
    d = 2 / 3 * np.array([-(e_t * np.sin(a)).sum(), (e_t * np.cos(a)).sum()])
    g = 2 / (3 * R_BALL) * np.array([(e_z * np.cos(a)).sum(), (e_z * np.sin(a)).sum()])
    return *(d + g * arm), e_t.mean() / R_BALL * 1e-3    # um, um, rad


def main():
    js = json.loads((ROOT / "web/data/clock/reel.json").read_text())
    o, t, *_ = spec("clock")
    m = core.Model(replace(o, sub=2), "cpu")
    plates = [torch.as_tensor(np.asarray(Image.open(ROOT / f"web/data/clock/plate{q}.png")).astype("float32") / 256 * o.waves).flatten().to(m.dev) for q in range(3)]
    ang = np.array(js["angles"])
    rng = np.random.default_rng(3)

    @torch.no_grad()
    def corr(f, hour=(0, 0, 0), minute=(0, 0, 0)):
        off = ((0, 0, 0), hour, minute)
        idx = [m.index(a + d[2], d[0], d[1])[None] for a, d in zip(ang[f], off, strict=True)]
        return core.metrics(m.far(m.field(plates, idx)).cpu(), torch.as_tensor(np.asarray(t[f]), dtype=torch.float32)[None])["corr"]

    frames = rng.permutation(720)[:16]
    res = dict(plates_version=js.get("version"), device=str(m.dev), frames=[int(f) for f in frames])
    res["shift_of_one_plate_um"] = []
    for s in (0, 0.5, 1, 1.5, 2, 3):
        d = lambda: (lambda p: (s * np.cos(p), s * np.sin(p), 0))(rng.uniform(0, 2 * np.pi))
        row = [s, *(round(float(np.mean(x)), 4) for x in ([corr(f, hour=d()) for f in frames], [corr(f, minute=d()) for f in frames]))]
        res["shift_of_one_plate_um"].append(row)
        print("shift um, hour plate only, minute plate only", row, flush=True)
    res["ball_seat_error_um"] = []
    for s in (0.1, 0.3, 0.5, 1.0, 2.0):
        c = [corr(f, seat(rng.normal(0, s, 3), rng.normal(0, s, 3), ARM["hour"]), seat(rng.normal(0, s, 3), rng.normal(0, s, 3), ARM["minute"]))
             for f in np.tile(frames, 2)]
        row = [s, round(float(np.mean(c)), 4), round(float(np.quantile(c, 0.1)), 4), round(float(np.min(c)), 4)]
        res["ball_seat_error_um"].append(row)
        print("seat error um rms, mean, worst tenth, worst", row, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "seat_effect.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
