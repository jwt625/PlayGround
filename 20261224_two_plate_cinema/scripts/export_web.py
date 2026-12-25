"""Quantise designed plates and write the published reel files plus reference pictures for parity tests."""

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from core import Model, Optics, efficiency, metrics, play
from make_reel import spec
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
INFO = {
    "clock": ("Clock without hands", "Digits set in Helvetica", 1, 16),
    "horse": ("Galloping horse", "Eadweard Muybridge, Animal Locomotion, plate 626, 1887", 14, 16),
    "earth": ("Turning Earth", "NASA Blue Marble, Reto Stockli and Robert Simmon", 6, 256),
    "snow": ("Snow crystal, growing and melting", "Cellular automaton after Reiter, 2005", 10, 16),
}


def labels(name, k):
    if name == "clock":
        return [f"{m // 60 or 12}:{m % 60:02d}" for m in range(720)]
    if name == "earth":
        west = [i * 15 for i in range(k)]
        return [f"{w}\u00b0" if w % 180 == 0 else f"{w}\u00b0 W" if w < 180 else f"{360 - w}\u00b0 E" for w in west]
    return [str(i + 1) for i in range(k)]


def fingerprint(levels, angles):
    """Ties every derived result to the exact plates and angles it was computed from.

    Computed from the unrounded angles, so compare the stored value; do not recompute it from reel.json.
    """
    h = hashlib.sha256()
    for p in levels:
        h.update(np.asarray(p).astype("uint8").tobytes())
    h.update(np.round(np.asarray(angles, float), 6).astype("<f8").tobytes())
    return h.hexdigest()[:16]


def main(name):
    import torch

    title, credit, fps, levels = INFO[name]
    o, t, _, kw = spec(name)
    z = np.load(ROOT / f"outputs/{name}.npz")
    ang = z["angles"]
    q = 256 // levels
    lev = np.round(z["plates"] / o.waves * levels).astype(int)
    lev = (np.clip(lev, 0, levels - 1) if o.colors_um else lev % levels) * q
    out = ROOT / f"web/data/{name}"
    out.mkdir(parents=True, exist_ok=True)
    version = fingerprint(lev, ang)
    m = Model(replace(o, sub=4))  # finer than the design grid: the published numbers must not depend on it
    sel = np.unique(np.linspace(0, len(ang) - 1, min(len(ang), 48)).astype(int))
    t = torch.as_tensor(np.asarray(t[sel]), dtype=torch.float32)
    t = t[..., None] if t.ndim == 3 else t
    eff, pics, num, den = [], [], 0.0, 0.0
    for c, wl in enumerate(o.colors_um or (o.wavelength_um,)):
        m.set_color(wl)
        i = play(m, list(lev / 256 * o.waves), ang[sel])
        eff.append(efficiency(i, o.over))
        num, den = num + (i * i).sum().item(), den + (i * t[..., c]).sum().item()
        pics.append(i.numpy())
    white = num / den
    stack = torch.as_tensor(np.concatenate(pics, 2))  # colours side by side share one brightness scale
    met = metrics(stack, torch.cat([t[..., c] for c in range(t.shape[-1])], 2)) | {"efficiency": float(np.mean(eff))}
    met = {k: round(v, 4) for k, v in met.items()} | {"relief_levels": levels, "frames_scored": len(sel)}
    ref = ROOT / f"tmp/ref/{name}"
    ref.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ref / "ref.npz", frames=sel[:: max(1, len(sel) // 6)],
                        intensity=np.stack(pics, -1)[:: max(1, len(sel) // 6)])
    optics = Optics(**{**o.dict()}).dict()
    optics.pop("sub"), optics.pop("over")
    js = {"version": version, "title": title, "credit": credit, "optics": optics, "angles": np.round(ang, 7).tolist(),
          "labels": labels(name, len(ang)), "fps": fps, "white": white, "metrics": met}
    for i, p in enumerate(lev):  # each file is swapped in whole, reel.json last
        Image.fromarray(p.astype("uint8")).save(out / f"plate{i}.tmp.png", optimize=True)
    (out / "reel.tmp").write_text(json.dumps(js))
    for i in range(len(lev)):
        os.replace(out / f"plate{i}.tmp.png", out / f"plate{i}.png")
    os.replace(out / "reel.tmp", out / "reel.json")
    print(name, met, "white", white, [f.stat().st_size // 1024 for f in sorted(out.iterdir())])


if __name__ == "__main__":
    main(sys.argv[1])
