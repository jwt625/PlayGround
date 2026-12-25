"""Gaussian width of the set of plate phases: largest overlap of L phase plates with K unrelated random fields.

e_L = max Re sum_k sum_x J_k(x) prod_l v_l(pi_kl(x)) / (Np sqrt(K)), J ~ CN(0,1). e_1 = sqrt(pi)/2 exactly.
uv run python scripts/theory_width.py
"""

import numpy as np
from theory_lib import append

rng = np.random.default_rng(0)
for npix, k in ((1000, 32), (1000, 128), (4000, 32)):
    for L in (1, 2, 3):
        best = []
        for _trial in range(6):
            J = (rng.normal(size=(k, npix)) + 1j * rng.normal(size=(k, npix))) / np.sqrt(2)
            perm = [np.stack([rng.permutation(npix) if q else np.arange(npix) for _ in range(k)]) for q in range(L)]
            v = [np.exp(2j * np.pi * rng.random(npix)) for _ in range(L)]
            for _sweep in range(400 if L > 1 else 1):
                for q in range(L):
                    z = J.copy()
                    for s in range(L):
                        if s != q:
                            z = z * v[s][perm[s]]
                    h = np.bincount(perm[q].ravel(), z.real.ravel()) + 1j * np.bincount(perm[q].ravel(), z.imag.ravel())
                    v[q] = np.exp(-1j * np.angle(h))
            best.append(np.abs(h).sum() / (npix * np.sqrt(k)))
        append("width.jsonl", dict(plates=L, pixels=npix, pictures=k, e_mean=np.mean(best), e_max=np.max(best)))
