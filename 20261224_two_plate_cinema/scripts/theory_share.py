"""Share of the light that random stacks of 1 to 4 plates put in the picture window, relative to one plate."""

import numpy as np
from theory_lib import Bench, append, rows

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for p, win, cy in ((64, 24, 18.0), (128, 24, 18.0), (128, 48, 36.0), (256, 48, 36.0)):
        for sub in (2, 4) if p < 256 else (2,):
            b, one = Bench(p, win, cy, 1, sub=sub), None
            for L in (1, 2, 3):
                s = []
                for _ in range(40 if p == 64 else 12):
                    f = [np.exp(2j * np.pi * rng.random(p * p)).astype("complex64") for _ in range(L)]
                    e = b.field(f, [b.index(x) for x in np.r_[0, rng.random(L - 1) * 6.28]])[0]
                    s.append((abs(e) ** 2).sum())
                one = one or np.mean(s)
                append(
                    "share.jsonl",
                    dict(
                        p=p,
                        win=win,
                        sub=sub,
                        plates=L,
                        share=np.mean(s),
                        dim=np.mean(s) / one,
                        one_plate_formula=b.env * win**2 / p**2,
                    ),
                )


def dim(p, win, sub, plates):
    return next(
        r["dim"] for r in rows("share.jsonl") if (r["p"], r["win"], r["sub"], r["plates"]) == (p, win, sub, plates)
    )
