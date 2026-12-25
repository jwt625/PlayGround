"""Closed form for unrelated pictures scored at one wall sample per unit. Writes closed.json.

error = max(0, sqrt(1 + q - a sqrt(pi q)) - sqrt(2 q / (pi load)))^2,  q = speckle share / picture share,
a = mean(sqrt t) / sqrt(mean t). For two samples per unit the band-limit floor is added (a rough patch, not derived).
"""

import json

import numpy as np
from theory_lib import OUT, blobs, glyphs, rows

share = {(r["p"], r["plates"]): r["share"] for r in rows("share.jsonl") if r["win"] == 24 and r["sub"] == 2}
A = {
    n: float(np.mean(np.sqrt(np.maximum(t, 0))) / np.sqrt(t.mean()))
    for n, t in (("glyphs", glyphs(64, 48, 0)), ("blobs", blobs(64, 48, 0)))
}


def closed(load, q, a):
    return max(0.0, np.sqrt(1 + q - a * np.sqrt(np.pi * q)) - np.sqrt(2 * q / (np.pi * load))) ** 2


if __name__ == "__main__":
    out = []
    pr = [r for r in rows("predict.jsonl") if r["budget"] == "width" and r["over"] == 2]
    floor = {t: min(r["loss"] for r in pr if r["target"] == t) for t in A}
    for r in rows("sweep.jsonl"):
        if r["target"] in A and (r["target"] == "blobs" or r.get("scramble")) and r["iters"] != 2000:
            q = share[r["p"], r["plates"]] / r["eta"]
            c = closed(r["load"], q, A[r["target"]]) + (floor[r["target"]] if r["over"] == 2 else 0)
            out.append(
                dict(
                    over=r["over"],
                    target=r["target"],
                    scramble=r.get("scramble", 0),
                    p=r["p"],
                    eta=r["eta"],
                    free=r["plates"] - r["frozen"],
                    load=r["load"],
                    q=q,
                    loss=r["loss"],
                    closed=c,
                )
            )
    e = {}
    for name, s in (
        ("one sample, eta 0.05", [o for o in out if o["over"] == 1]),
        ("two samples, eta 0.05", [o for o in out if o["over"] == 2 and o["eta"] == 0.05]),
        ("two samples, other eta", [o for o in out if o["over"] == 2 and o["eta"] != 0.05]),
    ):
        d = np.array([o["loss"] - o["closed"] for o in s])
        e[name] = dict(points=len(s), mean_abs=float(abs(d).mean()), max_abs=float(abs(d).max()), bias=float(d.mean()))
        print(name, e[name])
    (OUT / "closed.json").write_text(json.dumps(dict(a=A, floor=floor, errors=e, points=out), indent=1))
    for o in out:
        if o["over"] == 1 or o["eta"] != 0.05:
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in o.items()})
