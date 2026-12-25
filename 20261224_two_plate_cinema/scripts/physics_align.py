"""Placement of each plate, one at a time: sideways shift, angle, gap and tilt. Then everything at once.

The limit is the error at which mean correlation has dropped by 0.02 (just visible) and by 0.10 (poor), by linear
interpolation. A static misalignment that is the same in every frame acts like the shift here; runout moves with angle.
"""

import numpy as np
from physics_lib import Stack, reel_arg, save, show

r = reel_arg()
s = Stack(r, 3)
if r == "clock":
    s.frames = s.frames[::2]
L = len(s.lev)
base = s.case()
res = {"reel": r, "frames": s.frames, "baseline": base}
show(base)


def limits(rows):
    out = {}
    for drop in (0.02, 0.10):
        px, pc = 0.0, base["corr"]
        lim = None
        for x, c in rows:
            if base["corr"] - c["corr"] >= drop:
                lim = px + (x - px) * (pc - (base["corr"] - drop)) / (pc - c["corr"])
                break
            px, pc = x, c["corr"]
        out[f"error_for_drop_of_{drop:.2f}"] = lim and round(float(lim), 2)
    return out


def sweep(key, vals, fn):
    rows = []
    for v in vals:
        rows.append([v, fn(v)])
    res[key] = {**limits(rows), "rows": rows}
    show(key, limits(rows), [(v, c["corr"], c["light"]) for v, c in rows])


name = {0: "plate 1", 1: "plate 2", 2: "plate 3"}
for q in range(1, L):
    sweep(f"shift_um {name[q]}", (0.5, 1, 1.5, 2, 3, 4), lambda v, q=q: s.case(
        shift=[(v * np.cos(1.0), v * np.sin(1.0)) if j == q else (0, 0) for j in range(L)]))
    sweep(f"angle_mrad {name[q]}", (0.25, 0.5, 1, 1.5, 2, 3), lambda v, q=q: s.case(
        dtheta=[v / 1000 if j == q else 0 for j in range(L)]))
for g in range(L - 1):
    for sg in (1, -1):
        sweep(f"gap_um {'+' if sg > 0 else '-'} between {name[g]} and {name[g + 1]}", (2, 5, 10, 20, 40),
              lambda v, g=g, sg=sg: s.case(dgap=[sg * v if j == g else 0 for j in range(L - 1)]))
for q in range(1, L):
    keep, s.frames = s.frames, s.frames[:3]
    b3 = s.case()
    rows = []
    for v in (0.1, 0.3, 1, 3, 10):
        c = [s.case(tilt=(q, v / 1000, az)) for az in ((0.0, np.pi / 2) if v >= 1 else (0.7,))]
        rows.append([v, {**c[0], "corr": round(float(np.mean([a["corr"] for a in c])) + base["corr"] - b3["corr"], 4)}])
    s.frames = keep
    res[f"tilt_mrad {name[q]}"] = {**limits(rows), "gap_change_at_edge_um_per_mrad": round(s.D / 2 / 1000, 2),
                                   "touches_at_mrad": round(50 / (s.D / 2) * 1000, 1), "rows": rows}
    show("tilt", name[q], limits(rows), [(v, c["corr"], c["light"]) for v, c in rows])

# all at once, Gaussian errors with these one-sigma sizes on every plate after the first
rng = np.random.default_rng(7)
res["combined"] = []
for label, sh, an, gp, ti in (("precision stage", 0.3, 0.1, 2, 0.2), ("good bearing", 1.0, 0.3, 5, 1.0),
                              ("hobby bearing", 5.0, 1.0, 10, 3.0)):
    cs = []
    for _ in range(5):
        e = rng.normal(size=(L, 5))
        pics = {}
        for k in s.frames:  # new runout each frame, same gap and tilt
            z = rng.normal(size=(L, 3))
            kw = dict(shift=[(sh * a[0] * (q > 0), sh * a[1] * (q > 0)) for q, a in enumerate(z)],
                      dtheta=[an / 1000 * a[2] * (q > 0) for q, a in enumerate(z)],
                      dgap=[float(np.clip(gp * a[3], -30, 30)) for a in e[1:]])
            pics[k] = np.abs(s.far(s.run(k, tilt=(1, ti / 1000 * abs(e[1, 4]), 6.28 * rng.random()), **kw))) ** 2
        cs.append(s.score(pics))
    m = {q: round(float(np.mean([c[q] for c in cs])), 4) for q in cs[0]}
    res["combined"].append({"label": label, "sigma_shift_um_per_axis": sh, "sigma_angle_mrad": an, "sigma_gap_um": gp,
                            "sigma_tilt_mrad": ti, "draws": 5, "mean": m, "worst_corr": min(c["corr"] for c in cs)})
    show(res["combined"][-1])
save(f"align_{r}", res)
