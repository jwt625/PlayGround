"""Check the film pair on a finer grid with everything that can go wrong. Writes outputs/diy/verify.json and png."""

import json
import math

import matplotlib
import numpy as np
import torch
from diy_design import DEV, OUT, Model, digits, light, optics, score, show, trial, turns
from PIL import Image
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K, PITCH, PIX = 6, 12.0, 256
TYPICAL = dict(
    shift_um=60.0,
    turn_deg=0.8,
    blur_um=2.0,
    growth_um=1.0,
    density=4.5,
    wave=0.1,
    beam_mm=2.5,
    beam_clip_mm=3.0,
    beam_off_mm=0.3,
)


def film(m, blur_um, growth_um=0.0):
    """Edge blur (Gaussian sigma) after opaque areas have grown by growth_um at each edge (negative = shrunk)."""
    f2 = m.f2

    def lp(a, s):
        return torch.fft.ifft2(torch.fft.fft2(a) * torch.exp(-2 * (math.pi * s) ** 2 * f2)).real

    def go(a):
        if growth_um:
            s = 3.0
            a = (lp(a, s) > 0.5 * (1 + math.erf(growth_um / s / math.sqrt(2)))).float()
        return lp(a, blur_um).clamp(0, 1) if blur_um else a

    return go


def ripple(m, rms_waves, seed):
    """Smooth random film waviness: Gaussian spectrum, correlation length about a third of the aperture."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(m.n, m.n, generator=g).to(m.dev)
    z = torch.fft.ifft2(torch.fft.fft2(z) * torch.exp(-2 * (math.pi * m.radius / 3) ** 2 * m.f2)).real
    on = m.ap > 0
    z = (z - z[on].mean()) / z[on].std() * rms_waves * 2 * math.pi
    return torch.polar(torch.ones_like(z), z)


def main():
    if DEV == "mps":
        torch.mps.set_per_process_memory_fraction(0.2)
    ps = np.load(OUT / "film.npz")["plates"]
    bare = np.load(OUT / "film_no_margin.npz")["plates"]
    t = digits(K, 64, 88)
    tt = torch.as_tensor(t)
    ang = turns(K)
    o4 = optics(PITCH, PIX, sub=4)
    m4 = light(Model(o4))
    res = {"as_designed": trial(ps, o4, t, ang, 0, 0, 1, beam_mm=3.0)}

    def fixed(m, o, plates, dx=0.0, turn=0.0, **kw):
        """Average over eight directions of the same offset."""
        r = []
        for d in range(4 if dx else 1):
            for s in (1, -1) if turn else (1,):
                a = d * math.pi / 2 + 0.3
                i = torch.stack(
                    [
                        show(m, plates, q + math.radians(turn) * s, dx * math.cos(a), dx * math.sin(a), **kw).cpu()
                        for q in ang
                    ]
                )
                r.append(score(i, tt, o))
        return {
            k: round(float(np.mean([x[k] for x in r])), 3) for k in ("corr", "contrast", "light_percent", "read_right")
        }

    res["shift_um"] = [
        [d, fixed(m4, o4, ps, dx=d), fixed(m4, o4, bare, dx=d)] for d in (0, 10, 25, 50, 75, 100, 150, 200, 300)
    ]
    res["turn_deg"] = [
        [d, fixed(m4, o4, ps, turn=d), fixed(m4, o4, bare, turn=d)] for d in (0, 0.2, 0.5, 1, 2, 3, 5, 8)
    ]
    o8 = optics(PITCH, PIX, sub=8)
    m8 = light(Model(o8))
    res["blur_um"] = [[b, fixed(m8, o8, ps, blur=film(m8, b))] for b in (0, 1, 2, 3, 4)]
    res["growth_um"] = [[g, fixed(m8, o8, ps, blur=film(m8, 1.0, g))] for g in (-3, -2, -1, 1, 2, 3)]
    # worst case for the plotter: every lone clear square closes up and every lone opaque square vanishes
    lost = []
    for p in ps:
        for v in (True, False):
            lab, _ = ndimage.label(p == v)
            p = np.where((p == v) & (np.bincount(lab.ravel())[lab] == 1), not v, p)
        lost.append(p)
    res["single_squares_lost"] = fixed(m4, o4, lost)
    res["density"] = [[d, fixed(m4, o4, ps, leak=10 ** (-d / 2))] for d in (1, 1.5, 2, 3, 4.5)]
    res["wavefront_rms_waves"] = [[w, fixed(m4, o4, ps, wavefront=ripple(m4, w, 1))] for w in (0, 0.1, 0.25, 0.5, 1.0)]
    res["gap_um"] = []
    for g in (0, 10, 100, 200, 400, 1000):
        o = optics(PITCH, PIX, sub=4, gap=float(g))
        res["gap_um"].append([g, fixed(light(Model(o)), o, ps)])
    res["beam_diameter_mm"] = []  # cut off at 3 mm by the laser's own aperture
    for d in (1, 1.5, 2, 2.5, 3, 6):
        res["beam_diameter_mm"].append([d, fixed(light(Model(o4), d, clip_mm=3.0), o4, ps)])
    res["beam_off_centre_mm"] = [[d, fixed(light(Model(o4), 3.0, (d, 0.0)), o4, ps)] for d in (0, 0.25, 0.5, 1)]
    # focus: beam aimed to focus at the wall is 0; a parallel beam on a wall z metres away is 1/z dioptres off
    r2 = (m4.x**2 + m4.y**2) * 1e-6  # mm^2
    res["defocus_dioptre"] = []
    for d in (0, 0.1, 0.2, 0.33, 0.5, 1.0):
        z = math.pi * r2 * d / (0.650e-3 * 1000)
        res["defocus_dioptre"].append([d, fixed(m4, o4, ps, wavefront=torch.polar(torch.ones_like(z), z))])
    # everything at once, ten random assemblies
    light(m8, TYPICAL["beam_mm"], (TYPICAL["beam_off_mm"], 0.0), TYPICAL["beam_clip_mm"])
    rng = np.random.default_rng(7)
    rows, frames = [], []
    for n in range(10):
        j = rng.normal(size=(K, 3))
        i = torch.stack(
            [
                show(
                    m8,
                    ps,
                    a + math.radians(TYPICAL["turn_deg"]) * r[0],
                    TYPICAL["shift_um"] * r[1],
                    TYPICAL["shift_um"] * r[2],
                    leak=10 ** (-TYPICAL["density"] / 2),
                    blur=film(m8, TYPICAL["blur_um"], TYPICAL["growth_um"]),
                    wavefront=ripple(m8, TYPICAL["wave"], n),
                ).cpu()
                for a, r in zip(ang, j, strict=True)
            ]
        )
        rows.append(score(i, tt, o8))
        frames.append(i)
    res["all_together"] = TYPICAL | {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}
    res["all_together"]["corr_min"] = round(min(r["corr_min"] for r in rows), 3)
    # light budget over the whole wall and what each film shows alone
    ow = optics(PITCH, PIX, win=(256, 256), cy=0.0, sub=4)
    mw = light(Model(ow))
    wall = torch.stack([show(mw, ps, a).cpu() for a in ang])
    v, u = mw.v[:, None].expand(wall.shape[1:]), mw.u[None].expand(wall.shape[1:])
    zero = (u.abs() < 3) & (v.abs() < 3)
    up = (u.abs() < 32) & ((v - 76).abs() < 44)
    dn = (u.abs() < 32) & ((v + 76).abs() < 44)
    res["wall_percent"] = {
        n: round(100 * (wall[:, k].sum() / 4 / K).item(), 3)
        for n, k in (("central_spot", zero), ("picture_window", up), ("twin_window", dn), ("shown_area", up | ~up))
    }
    clear = np.ones_like(ps[0])
    alone = [show(m4, [ps[0], clear], 0).cpu(), show(m4, [clear, ps[1]], 0).cpu()]
    z = lambda a: (a - a.mean()) / a.std()  # noqa: E731
    res["alone_corr_with_each_digit"] = [[round((z(i) * z(q)).mean().item(), 3) for q in tt] for i in alone]
    (OUT / "verify.json").write_text(json.dumps(res, indent=1))
    for k, x in res.items():
        print(k, json.dumps(x), flush=True)

    # pictures: designed, assembled badly, each film alone
    wt = 0.8 * torch.stack([wall[k][up].reshape(176, 128) for k in range(K)]).quantile(0.97)
    pic = lambda i: np.pad(((i / wt).clamp(0, 1) ** 0.5).numpy() * 255, 3, constant_values=70)  # noqa: E731
    clean = [show(m4, ps, a).cpu() for a in ang]
    sheet = np.vstack(
        [
            np.hstack([pic(i) for i in clean]),
            np.hstack([pic(i) for i in frames[0]]),
            np.hstack([pic(i) for i in frames[1]]),
        ]
    )
    Image.fromarray(sheet.astype("uint8")).save(OUT / "pictures.png")
    Image.fromarray(np.hstack([pic(i) for i in alone]).astype("uint8")).save(OUT / "each_film_alone.png")
    Image.fromarray(((wall[2] / wt).clamp(0, 1) ** 0.5 * 255).numpy().astype("uint8")).save(OUT / "whole_wall.png")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    for a, k, lab in (
        (ax[0], "shift_um", "sideways error between films (um)"),
        (ax[1], "turn_deg", "turn error (deg)"),
    ):
        a.plot([r[0] for r in res[k]], [r[1]["corr"] for r in res[k]], "o-", label="designed for 60 um, 0.8 deg rms")
        a.plot([r[0] for r in res[k]], [r[2]["corr"] for r in res[k]], "s--", label="designed for perfect placement")
        a.set(xlabel=lab, ylabel="correlation with the digit", ylim=(0, 1))
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    for w in map(json.loads, (OUT / "tradeoff.jsonl").read_text().splitlines()):
        if w["sweep"] == "placement" or (w["sweep"] == "pictures" and w["pictures"] == 6):
            ax[2].plot(w["test_shift_um"], w["placed"]["corr"], "ko")
    ax[2].set(
        xlabel="rms sideways error designed and tested for (um)\n(turn error 0.01 deg per um)",
        ylabel="correlation, 6 digits",
        ylim=(0, 1),
    )
    ax[2].grid(alpha=0.3)
    fig.savefig(OUT / "tolerance.png", dpi=130)


if __name__ == "__main__":
    main()
