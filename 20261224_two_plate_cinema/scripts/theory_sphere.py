"""Check of the key formula by exact linear algebra: min ||A v - s|| over the sphere |v|^2 = d, A real Gaussian.

Prediction: loss = (sqrt(m (1 + rho)) - sqrt(d))^2 / (m rho), zero below threshold. Solved by the secular equation.
"""

import numpy as np
from scipy.optimize import brentq
from theory_lib import append

rng = np.random.default_rng(0)
d = 400
for rho in (0.3, 1.0, 5.0):
    for ratio in (0.5, 1, 1.5, 2, 4, 8, 16):
        m = int(ratio * d)
        got = []
        for _ in range(3):
            A = rng.normal(size=(m, d)) / np.sqrt(d) * 1.0
            s = rng.normal(size=m) * np.sqrt(rho)
            u, w, _ = np.linalg.svd(A, full_matrices=False)
            c, w2 = u.T @ s, w**2
            # v = (A'A + t)^-1 A's with |v|^2 = d; t > -min eigenvalue gives the global minimum
            f = lambda t: ((w * c / (w2 + t)) ** 2).sum() - d  # noqa: B023, E731
            lo = -w2.min() if m >= d else 0.0
            if m < d and f(1e-12) < 0:
                got.append(0.0)  # null space supplies the missing length at zero error
                continue
            t = brentq(f, lo + 1e-12, 1e6)
            v = w * c / (w2 + t)
            got.append((((w * v - c) ** 2).sum() + (s**2).sum() - (c**2).sum()) / (m * rho))
        x = np.sqrt(m * (1 + rho)) - np.sqrt(d)
        append(
            "sphere.jsonl",
            dict(rho=rho, equations_per_unknown=ratio, loss=np.mean(got), predicted=max(x, 0) ** 2 / (m * rho)),
        )
