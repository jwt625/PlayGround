"""Parameter-free prediction for every point of sweep.jsonl. Writes predict.jsonl.

Budget R2 = L / (2K) per picture ("count": L Np real unknowns) or e_L^2 / K ("width": lower bound on the loss in the
Gaussian model). Speckle share of L stacked plates from theory_share.py. uv run python scripts/theory_predict.py
"""

from theory_ball import predict
from theory_lib import append, rows
from theory_share import dim

E2 = {1: 0.785398, 2: 1.71**2, 3: 2.27**2}  # squared Gaussian width per aperture pixel, theory_width.py
KEY = ("p", "over", "eta", "target", "plates", "frozen", "frames")

if __name__ == "__main__":
    done = {(*(r[q] for q in KEY), r["budget"]) for r in rows("predict.jsonl")}
    for r in rows("sweep.jsonl"):
        L = r["plates"] - r["frozen"]
        d = dim(r["p"], 24, 2, r["plates"])
        for name, r2 in (("count", L / 2 / r["frames"]), ("width", E2[L] / r["frames"])):
            key = tuple(r[q] for q in KEY)
            if (*key, name) in done:
                continue
            done.add((*key, name))
            q = predict(
                r2,
                p=r["p"],
                over=r["over"],
                eta=r["eta"] / d,
                target=r["target"],
                n=8 if r["p"] == 64 else 4,
                iters=200,
            )
            q["eta_got"] *= d
            append("predict.jsonl", dict(zip(KEY, key, strict=True)) | dict(budget=name, r2=r2, dim=d) | q)
