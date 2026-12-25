# ruff: noqa: E501, B023
"""Reference scores of the design model on the grids used here, and limiting cases of the shared code."""

import numpy as np
from physics_lib import Stack, reel_arg, save, show

r = reel_arg()
res = {"reel": r, "grid_convergence": []}
for sub in (2, 3, 4):
    s = Stack(r, sub)
    c = s.case()
    res["grid_convergence"].append({"samples_per_pixel": sub, **c})
    show(sub, c)
    if sub != 3:
        continue
    k = s.frames[1]
    a = s.run(k)
    d = lambda b: round(float(np.linalg.norm(a - b) / np.linalg.norm(a)), 5)  # noqa: E731
    res["checks"] = {
        "tilt_1e-9_rad_equals_no_tilt": d(s.run(k, tilt=(1, 1e-9, 0.3))),
        "flat_field_after_gap_stays_flat": round(float(np.abs(np.abs(
            s.prop(s.ap.astype("c8"), s.gaps[0])[s.n // 2 - 50 : s.n // 2 + 50, s.n // 2 - 50 : s.n // 2 + 50]) - 1).max()), 4),
        "energy_after_gap": round(float(np.linalg.norm(s.prop(s.t(0, 0.0), s.gaps[0])) ** 2 / s.open), 5),
    }
    # a gap error of +4 um must equal the tilted propagator evaluated in a constant-offset limit
    f = s.t(0, 0.0)
    g = s.gaps[0]
    mid = s.n // 2
    x = s.x
    tl = s.prop_tilted(f, g, 4 / 1000.0, 0.0)
    col = int(np.argmin(np.abs(x - 1000)))
    ref = s.prop(f, [(g[0][0] + 4 * x[col] / 1000, "air")])
    res["checks"]["tilted_column_vs_exact_plane"] = round(
        float(np.linalg.norm(tl[:, col] - ref[:, col]) / np.linalg.norm(ref[:, col])), 5)
    show(res["checks"])
save(f"baseline_{r}", res)
