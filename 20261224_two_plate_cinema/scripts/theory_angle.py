"""How far must a plate turn before it can give another picture? uv run python scripts/theory_angle.py corr|design"""

import sys

import numpy as np
from theory_lib import Bench, append, corr, design, glyphs, rows


def gamma(a, nr=400, nphi=361):
    """Field correlation of a random plate with itself after a turn delta, a = delta P / 2 (rim motion in pixels).

    Mean over the disc of tri(shift along pixel columns) tri(shift along rows), shift = a r / R.
    """
    r = (np.arange(nr) + 0.5) / nr
    f = (np.arange(nphi) + 0.5) / nphi * np.pi / 2
    s = np.atleast_1d(a)[:, None, None] * r[None, :, None]
    tri = np.clip(1 - s * np.cos(f), 0, None) * np.clip(1 - s * np.sin(f), 0, None)
    return (tri.mean(2) * 2 * r).mean(1)


def gamma_window(a, p, rng, n=400):
    """Same, but only for the light that lands in the picture window (frequencies f in cycles per plate pixel).

    Cross spectrum of incident light (random pixels, turned by a random angle) times a random plate moved by s:
    C(f; s) = integral tri2(tau) tri2(tau + s) exp(-2 pi i f tau) d tau, averaged over the disc, normalised at s = 0.
    """
    q = np.arange(-2, 2.001, 0.125)
    tx, ty = np.meshgrid(q, q)
    fx, fy = np.meshgrid(np.linspace(-9, 9, 5) / p, np.linspace(9, 27, 5) / p)
    tri2 = lambda x, y: np.clip(1 - abs(x), 0, None) * np.clip(1 - abs(y), 0, None)  # noqa: E731
    num = den = 0
    for _ in range(n):
        r, phi, th, ft = np.sqrt(rng.random()), *(rng.random(3) * 2 * np.pi)
        c, s = np.cos(th), np.sin(th)
        r0 = tri2(c * tx + s * ty, -s * tx + c * ty)
        gx, gy = np.cos(ft) * fx - np.sin(ft) * fy, np.sin(ft) * fx + np.cos(ft) * fy
        k = np.exp(-2j * np.pi * (gx[..., None, None] * tx + gy[..., None, None] * ty))
        num += (k * r0 * tri2(tx + a * r * np.cos(phi), ty + a * r * np.sin(phi))).sum()
        den += (k * r0 * tri2(tx, ty)).sum()
    return abs(num / den)


part = sys.argv[1] if __name__ == "__main__" else ""
if part == "corr":
    x = np.concatenate([np.arange(0, 3, 0.1), np.arange(3, 12.1, 0.5)])
    for p in (64, 128):
        gw = np.array([gamma_window(q, p, np.random.default_rng(3)) for q in x])
        for name, g in (("whole wall", gamma(x)), ("window", gw)):
            c1 = 2 * np.trapezoid(g**2, x)
            append(
                "angle_const.jsonl",
                dict(
                    p=p,
                    light=name,
                    c=c1,
                    k_independent=np.pi * p / c1,
                    k_over_p=np.pi / c1,
                    half_a=float(np.interp(-0.5, -(g[:30] ** 2), x[:30])),
                ),
            )
        b = Bench(p, 24, 18.0, 2, sub=8 if p == 64 else 4)
        rng = np.random.default_rng(1)
        A = (0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
        n = 24 if p == 64 else 10
        e = np.zeros((len(A), n, 48, 48), complex)
        for t in range(n):
            f = [np.exp(2j * np.pi * rng.random(p * p)).astype("complex64") for _ in range(2)]
            th = rng.random() * 2 * np.pi
            for j, q in enumerate(A):
                e[j, t] = b.field(f, [b.index(0.0), b.index(th + 2 * q / p)])[0]
        for j, q in enumerate(A):
            g = (e[j] * e[0].conj()).sum() / np.sqrt((abs(e[j]) ** 2).sum() * (abs(e[0]) ** 2).sum())
            append(
                "angle_corr.jsonl",
                dict(
                    p=p,
                    a=q,
                    field=abs(g),
                    intensity=corr(abs(e[j]) ** 2, abs(e[0]) ** 2).mean(),
                    theory_wall=gamma(q)[0],
                    theory_window=float(np.interp(q, x, gw)),
                ),
            )
if part == "design":  # K pictures one small step apart, light load, so only the turn can limit them
    p, k = int(sys.argv[2]), 4
    b, fine = Bench(p, 24, 18.0, 2), Bench(p, 24, 18.0, 2, sub=8 if p == 64 else 4)
    t = glyphs(k, 48, 3)

    def score(i):
        d, td = i - i.mean(0), t - t.mean(0)
        return dict(corr=corr(i, t).mean(), distinct=(d * td).sum() / np.sqrt((d**2).sum() * (td**2).sum()))

    for eta in map(float, sys.argv[3].split(",")):
        for a in (0.03, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 6):
            if any((r["p"], r["eta"], r["a"]) == (p, eta, a) for r in rows("angle_design.jsonl")):
                continue
            ang = np.stack([np.zeros(k), 0.3 + np.arange(k) * 2 * a / p], 1)
            ph, e, loss = design(b, t, ang, eta, 400, dither=True)
            f = [np.exp(1j * q).astype("complex64") for q in ph]
            ef = np.stack([fine.field(f, [fine.index(q) for q in row])[0] for row in ang])
            coarse, s = score(abs(e) ** 2), score(abs(ef) ** 2)
            moved = np.mean([(abs(ef[j + 1] - ef[j]) ** 2).sum() / 4 for j in range(k - 1)])
            pix = [fine.index(q) for q in ang[:, 1]]
            swept = np.mean([((pix[j + 1] != pix[j]) * fine.ap).sum() / fine.ap.sum() for j in range(k - 1)])
            append(
                "angle_design.jsonl",
                dict(
                    p=p,
                    eta=eta,
                    a=a,
                    **s,
                    distinct_design_grid=coarse["distinct"],
                    loss=loss,
                    wall_change=moved,
                    swept=swept,
                    swept_theory=1 - gamma(a)[0],
                ),
            )
