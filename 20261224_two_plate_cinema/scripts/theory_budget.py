"""Loss against budget curve, inverted: which budget would explain each measured point? Writes budget.json."""

import json

import numpy as np
from theory_ball import predict
from theory_lib import OUT, rows
from theory_share import dim

GRID = np.geomspace(0.003, 0.6, 14)

if __name__ == "__main__":
    out, curves = [], {}
    for r in rows("sweep.jsonl"):
        if (r["over"], r["p"], r["eta"], r["smooth"]) != (2, 64, 0.05, 0.4) or r["iters"] == 2000:
            continue
        t, d = r["target"], dim(64, 24, 2, r["plates"])
        if t + str(r["plates"]) not in curves:
            curves[t + str(r["plates"])] = [predict(x, eta=0.05 / d, n=8, target=t) for x in GRID]
        c = np.array([q["loss"] for q in curves[t + str(r["plates"])]])
        if r["loss"] < 1.35 * c.min():
            continue  # at the band-limit floor, budget not identifiable
        r2 = float(np.exp(np.interp(-np.log(r["loss"]), -np.log(c), np.log(GRID))))
        out.append(
            dict(
                target=t,
                scramble=r.get("scramble", 0),
                free_plates=r["plates"] - r["frozen"],
                frames=r["frames"],
                load=r["load"],
                loss=r["loss"],
                budget_times_k=r2 * r["frames"],
            )
        )
    (OUT / "budget.json").write_text(json.dumps(dict(grid=GRID.tolist(), curves=curves, points=out), indent=1))
    for r in sorted(out, key=lambda r: (r["target"], r["scramble"], r["free_plates"], r["frames"])):
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
