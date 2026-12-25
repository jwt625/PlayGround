"""How the published plates degrade when something is off. Writes outputs/study/tolerance_<reel>.json."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from core import Model, metrics, play
from make_reel import spec
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SWEEPS = {
    "shift_um": [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8],
    "rotation_mrad": [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
    "extra_gap_um": [-40, -20, -10, -5, 0, 5, 10, 20, 40, 80],
    "etch_depth_percent": [-20, -10, -5, -2, 0, 2, 5, 10, 20],
    "wavelength_nm": [-10, -5, -2, -1, 0, 1, 2, 5, 10],
}


def main(name):
    torch.mps.set_per_process_memory_fraction(0.3)
    js = json.loads((ROOT / f"web/data/{name}/reel.json").read_text())
    o, t, *_ = spec(name)
    plates = [np.asarray(Image.open(ROOT / f"web/data/{name}/plate{i}.png")).astype("float32") / 256 * o.waves
              for i in range(len(js["angles"][0]))]
    ang = np.array(js["angles"])
    sel = np.linspace(0, len(ang) - 1, 6).astype(int)
    t = torch.as_tensor(np.asarray(t[sel]), dtype=torch.float32)
    t = t[..., None] if t.ndim == 3 else t
    m = Model(replace(o, sub=4))
    colors = o.colors_um or (o.wavelength_um,)
    res = {}
    for key, vals in SWEEPS.items():
        if key == "wavelength_nm" and o.colors_um:
            continue
        res[key] = []
        for v in vals:
            cor = []
            for c, wl in enumerate(colors):
                m.set_color(wl + (v / 1000 if key == "wavelength_nm" else 0), v if key == "extra_gap_um" else 0.0)
                ps = [p * (1 + v / 100) for p in plates] if key == "etch_depth_percent" else plates
                i = play(m, ps, ang[sel], (v if key == "shift_um" else 0.0, 0.0),
                         v / 1000 if key == "rotation_mrad" else 0.0)
                cor.append(metrics(i, t[..., c])["corr"])
            res[key].append([v, round(float(np.mean(cor)), 4)])
        print(name, key, res[key], flush=True)
    out = ROOT / f"outputs/study/tolerance_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res | {"version": js["version"]}))


if __name__ == "__main__":
    main(sys.argv[1])
