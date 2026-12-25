"""This project's own design at the loads of the published stacks, scored with the papers' metrics.

uv run python scripts/compare_core.py <letters|numbers> <pixels> <plates> <pictures> <window>
    <steps> <per_step> <light> <name> [samples] [loss]
loss: amplitude (core.design, default) or intensity (the papers' loss, same model and start as core.design otherwise).
Load = pictures x window^2 / (plates x plate pixels), window in units of lambda / aperture.
"""

import json
import sys
import time
from dataclasses import replace

import numpy as np
import torch
from compare_fan import numbers
from compare_feng import OUT, letters, scores
from core import Model, Optics, design, efficiency, play
from PIL import Image
from study_capacity import angles


def intensity_design(m, t, ang, steps, eff, per, batch=8):
    """Relative squared intensity error with one free brightness per picture, plus a floor on the light."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    o = m.o
    w = [(torch.rand(o.pixels**2, device=m.dev) * o.waves).requires_grad_(True) for _ in ang[0]]
    opt = torch.optim.Adam(w, lr=0.08 / 6.283, betas=(0.9, 0.99))
    order, t0 = [], time.time()
    for it in range(steps):
        for g in opt.param_groups:
            g["lr"] = 0.08 / 6.283 * min(1, 5 * (1 - it / steps) + 0.02)
        opt.zero_grad(set_to_none=True)
        if len(order) < per:
            order += rng.permutation(len(t)).tolist()
        now, order = order[:per], order[per:]
        m.off = tuple((rng.random(2) - 0.5) * m.dx)
        for b in range(0, per, batch):
            ks = now[b : b + batch]
            idx = [torch.stack([m.index(ang[f, q]) for f in ks]) for q in range(len(w))]
            i, g = m.far(m.field(w, idx)), t[ks].to(m.dev)
            s = (g * i).sum((1, 2)) / (i * i).sum((1, 2))
            err = ((s[:, None, None] * i - g) ** 2).sum((1, 2)) / (g * g).sum((1, 2))
            light = i.sum((1, 2)) / o.over**2
            ((err + 0.1 * torch.relu(torch.log(eff / light))).sum() / per).backward()
        opt.step()
        if it % max(1, steps // 6) == 0 or it == steps - 1:
            print(
                f"it {it} err {err.mean().item():.4f} light {light.mean().item():.4f} t {time.time() - t0:.0f}s",
                flush=True,
            )
    m.off = (0.0, 0.0)
    return [(q.detach() % 1).reshape(o.pixels, -1).cpu().numpy() for q in w]


def main(kind, p, plates, k, win, steps, per, eff, name, dense=2, loss="amplitude"):
    make = letters if kind == "letters" else numbers
    o = Optics(
        pixels=p, gaps=(((50.0, "air"),),) * (plates - 1), win_w=win, win_h=win, win_cy=win // 2 + 12, over=dense
    )
    m, ang = Model(o), angles(k, plates)
    t = make(k, win * o.over)
    if loss == "amplitude":
        rel, _ = design(o, t.numpy(), ang, iters=steps, eff=eff, per_step=per, batch=8, model=m)
    else:
        rel = intensity_design(m, t, ang, steps, eff, per)
    del m
    np.savez_compressed(OUT / f"core_{name}.npz", relief=np.stack(rel).astype("float32"))
    sel = np.unique(np.linspace(0, k - 1, min(k, 48)).astype(int))
    rows = []
    for sub, over in ((2, dense), (4, 2), (4, 5)):
        q = replace(o, sub=sub, over=over)
        i = play(Model(q), rel, ang[sel])
        t = make(k, win * over)[sel]
        r = dict(
            name=name,
            picture=kind,
            pixels=p,
            plates=plates,
            frames=k,
            window=win,
            steps=steps,
            per_step=per,
            design_samples_per_cell=dense,
            loss=loss,
            load=k * win**2 / (plates * p * p * np.pi / 4),
            plate_samples_per_pixel=sub,
            picture_samples_per_cell=over,
            efficiency=efficiency(i, over),
            scored=len(sel),
        ) | scores(i, t)
        rows.append(r)
        print({a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()}, flush=True)
    show = (0, len(sel) // 3, 2 * len(sel) // 3, len(sel) - 1)
    line = [torch.cat([a[q] / a[q].max() for q in show], 1) for a in (t, i)]
    Image.fromarray((torch.cat(line).clamp(0, 1).numpy() * 255).astype("uint8")).save(OUT / f"core_{name}.png")
    f = OUT / "core.jsonl"
    old = [x for x in f.read_text().splitlines() if json.loads(x)["name"] != name] if f.exists() else []
    f.write_text("\n".join(old + [json.dumps(r) for r in rows]) + "\n")


if __name__ == "__main__":
    torch.mps.set_per_process_memory_fraction(0.2)
    a = sys.argv[1:]
    main(
        a[0],
        *map(int, a[1:7]),
        float(a[7]),
        a[8],
        int(a[9]) if len(a) > 9 else 2,
        a[10] if len(a) > 10 else "amplitude",
    )
