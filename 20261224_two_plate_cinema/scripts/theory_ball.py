"""Speckle-plus-budget prediction: no plates are designed here.

Each picture starts as the wall field of a random pixel field with unit power. The plates may move that field by a
vector z (in the aperture) of energy R2, the same for every picture. Minimise the amplitude error on the wall.
R2 = e_L^2 / K : Gaussian width of L phase plates (optimistic). R2 = L / (2K) : count of real unknowns.
"""

import sys
from functools import lru_cache

import numpy as np
from theory_lib import Bench, blobs, corr, glyphs


@lru_cache
def bench(p, over):
    return Bench(p, 24, 18.0, over)


def predict(r2, p=64, over=2, eta=0.05, target="glyphs", n=8, iters=300, seed=0, smooth=0.4):
    """Mean picture correlation and relative loss over n pictures for budget r2."""
    b = bench(p, over)
    rng = np.random.default_rng(100 + seed)
    if target == "glyphs":
        t = glyphs(n, 24 * over, 50 + seed)
    elif target == "blobs":
        t = blobs(n, 24 * over, 50 + seed)
    else:
        t = np.kron(rng.uniform(0.25, 1, (n, 24, 24)), np.ones((over, over)))
    amp = np.sqrt(np.maximum(t, 0) * eta * over**2 * n / t.sum())
    uu = np.pi * 0.35 / (b.win / 2) * (b.u[None] ** 2 + b.u[:, None] ** 2)
    phasor = np.exp(1j * uu)
    ix = b.index(0.0)
    # unit-power field per pixel; wall field = K e; the operator has norm^2 about over^2 (oversampled, near-isometry)
    es, loss = [], 0.0
    pw = np.sqrt(b.ap.sum())
    for k in range(n):
        e0 = np.exp(2j * np.pi * rng.random(p * p))[ix] * b.ap
        z = np.zeros_like(e0)
        w, zp = z, z
        rad = np.sqrt(r2) * pw
        for it in range(iters):
            e = (b.kv @ (e0 + w) @ b.ku) / b.norm
            r = e - amp[k] * phasor if it < smooth * iters else e * (1 - amp[k] / (np.abs(e) + 1e-12))
            g = (
                (b.kv.conj().T @ r @ b.ku.conj().T)
                * b.ap
                * b.norm
                / b.n**2
                / over**2
                * (b.n**2 / b.norm**2)
                * b.ap.sum()
            )
            zn = w - 0.8 * g
            s = np.sqrt((np.abs(zn) ** 2).sum())
            if s > rad:
                zn = zn * rad / s
            if it == int(smooth * iters):
                zp = zn
            w = zn + it / (it + 3) * (zn - zp) * (it > 1)
            zp = zn
        e = (b.kv @ (e0 + zp) @ b.ku) / b.norm
        es.append(e)
        loss += ((np.abs(e) - amp[k]) ** 2).sum()
    i = np.abs(np.stack(es)) ** 2
    return dict(
        corr=float(corr(i, t).mean()), loss=float(loss / (amp**2).sum()), eta_got=float(i.sum((1, 2)).mean() / over**2)
    )


if __name__ == "__main__":
    for r in map(float, sys.argv[1:]):
        print(r, predict(r, n=4), predict(r, n=4, iters=900), flush=True)
