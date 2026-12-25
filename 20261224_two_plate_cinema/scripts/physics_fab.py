# ruff: noqa: E501
"""Etched relief as a mask shop would deliver it: four binary etches of 8, 4, 2 and 1 units (0.0722 um each).

Transmission is averaged over 9 jittered points inside every simulation sample, so errors far below the 1.33 um
sample still count. Light scattered beyond the sample band is dropped (it lands far outside the picture).
Cases: overlay (each etch shifted as a whole, random direction, fixed length, new draw per plate), etch depth per
step, rounded mask corners (mask blurred, then cut at half), line-width bias (cut off half), and sloped walls
(height blurred; a Gaussian of sigma g has a 10 to 90 percent width of 2.56 g).

Usage: physics_fab.py <reel> [overlay|rest|combined]
"""

import sys

import numpy as np
from physics_lib import WL, Stack, save, show, silica
from scipy.ndimage import gaussian_filter

r = sys.argv[1]
part = sys.argv[2]
s = Stack(r, 3)
s.frames = s.frames[::2]
L, NS = len(s.lev), 9
SHORT = r == "clock"  # three plates: only the cases the ranked table needs, one overlay draw
if any((a % 16).any() for a in s.lev):
    raise SystemExit("plates are not 16-level")
units = [(a // 16).astype("u1") for a in s.lev]  # glass left standing, 0..15
W = (8, 4, 2, 1)
opened = [[((u // w) % 2 == 0) for w in W] for u in units]  # mask opens where the bit is 0


def offsets():
    g = np.random.default_rng(11)
    k = int(np.sqrt(NS))
    for i in range(k):
        for j in range(k):
            yield [((q + g.random((s.n, s.n), dtype="f4")) / k - 0.5) * s.dx for q in (i, j)]


def averaged(code):
    """code(q, theta, shift, off) = (small integers per sample, height of each integer in sixteenths of a wave)."""
    memo = {}

    def t(q, th, sh):
        if q == 0 and "t0" in memo:  # plate 1 never moves
            return memo["t0"]
        out = np.zeros((s.n, s.n), "c8")
        for off in offsets():
            c, height = code(q, th, sh, off)
            out += np.exp(1j * s.kphi / 16 * np.asarray(height, "f8")).astype("c8")[c]
        out *= s.ap / np.float32(NS)
        if q == 0:
            memo["t0"] = out
        return out
    return t


def plain(q, th, sh, off):
    return units[q].ravel()[s.index(th, sh, off)], np.arange(16)


def masks(shift_um, gain):
    """shift_um[q][m] = (dx, dy) of mask m in plate coordinates; gain[q][m] = depth factor."""
    def h(q, th, sh, off):
        c, z = np.cos(th), np.sin(th)
        code, i, last = np.zeros((s.n, s.n), "u1"), None, None
        for m in range(4):
            dx, dy = shift_um[q][m]
            if (dx, dy) != last:
                i, last = s.index(th, (sh[0] + c * dx - z * dy, sh[1] + z * dx + c * dy), off), (dx, dy)
            code |= opened[q][m].ravel()[i].astype("u1") << m
        height = [15 - sum(w * gain[q][m] for m, w in enumerate(W) if n >> m & 1) for n in range(16)]
        return code, height
    return h


UP = 8


def fine(sig, cut=None):
    """Reliefs on 0.5 um cells. cut None = blur the height; else blur each mask and open it where blur > cut."""
    out = []
    for q in range(L):
        a = np.zeros((s.P * UP, s.P * UP), "f4")
        if cut is None:
            a = gaussian_filter(np.repeat(np.repeat(units[q], UP, 0), UP, 1).astype("f4"), sig / s.pitch * UP,
                                truncate=3, mode="nearest")
        else:
            a += 15
            for m, w in enumerate(W):
                b = gaussian_filter(np.repeat(np.repeat(opened[q][m], UP, 0), UP, 1).astype("f4"), sig / s.pitch * UP,
                                    truncate=3, mode="nearest")
                a -= np.float32(w) * (b > cut)
        out.append(np.round(a * 16).astype("u1"))
    return out


def fine_height(cells):
    def h(q, th, sh, off):
        # same map as Stack.index on a grid UP times finer
        c, z = np.float32(np.cos(th) * UP / s.pitch), np.float32(np.sin(th) * UP / s.pitch)
        x = (s.x[None] - sh[0]).astype("f4") + off[0]
        y = (s.x[:, None] - sh[1]).astype("f4") + off[1]
        n = s.P * UP
        col = np.clip(np.floor(c * x + z * y + n / 2), 0, n - 1).astype("i4")
        row = np.clip(np.floor(c * y - z * x + n / 2), 0, n - 1).astype("i4")
        return cells[q].ravel()[row * n + col], np.arange(256) / 16
    return h


zero = [[(0.0, 0.0)] * 4] * L
one = [[1.0] * 4] * L
res = {"reel": r, "frames": s.frames, "point_sampled": s.case()}
res["reference_area_averaged"] = s.case(t=averaged(plain))
show(res["point_sampled"], res["reference_area_averaged"])
if part == "overlay":
    c = s.case(t=averaged(masks(zero, one)))
    res["check_four_masks_without_error"] = c
    show("check", c)
    res["overlay"] = []
    for e in (0.25, 1.0) if SHORT else (0.1, 0.25, 0.5, 1.0):
        rows = []
        for seed in range(1 if SHORT else 2):
            g = np.random.default_rng(20 + seed)
            ph = g.uniform(0, 2 * np.pi, (L, 4))
            sh = [[(0.0, 0.0) if m == 0 else (e * np.cos(ph[q, m]), e * np.sin(ph[q, m])) for m in range(4)]
                  for q in range(L)]  # first etch is the reference
            rows.append(s.case(t=averaged(masks(sh, one))))
        res["overlay"].append({"length_um": e, "draws": rows, **{k: round(float(np.mean([a[k] for a in rows])), 4)
                                                                 for k in rows[0]}})
        show("overlay", e, {k: v for k, v in res["overlay"][-1].items() if k != "draws"})
elif part == "combined":
    # Several assumed errors at once. Light also carries the reflection loss of every face.
    n0 = silica(WL)
    R0 = ((n0 - 1) / (n0 + 1)) ** 2
    res["builds"] = []
    for label, w, ov, dep, sh, an, gp, coated in (
            ("careful build", 1.5, 0.25, 0.02, 1.0, 0.3, 5, True), ("plain build", 1.0, 0.5, 0.03, 2.0, 0.5, 10, False)):
        rows = []
        for seed in range(2):
            g = np.random.default_rng(50 + seed)
            ph = g.uniform(0, 2 * np.pi, (L, 4))
            ms = [[(0.0, 0.0) if m == 0 else (ov * np.cos(ph[q, m]), ov * np.sin(ph[q, m])) for m in range(4)]
                  for q in range(L)]
            t = averaged(masks(ms, (1 + dep * g.normal(size=(L, 4))).tolist()))
            a = np.exp(-s.r2 / (w * s.D / 2) ** 2)
            a = a * np.sqrt(s.open * s.dx**2 / (np.pi * (w * s.D / 2) ** 2 / 2))
            gap = [float(gp * v) for v in g.normal(size=L - 1)]
            pics = {}
            for k in s.frames:
                z = g.normal(size=(L, 3))
                f = s.run(k, illum=a, t=t, dgap=gap, dtheta=[an / 1000 * v[2] * (q > 0) for q, v in enumerate(z)],
                          shift=[(sh * v[0] * (q > 0), sh * v[1] * (q > 0)) for q, v in enumerate(z)])
                pics[k] = np.abs(s.far(f)) ** 2
            rows.append(s.score(pics))
        m = {k: round(float(np.mean([a[k] for a in rows])), 4) for k in rows[0]}
        faces = 2 * L
        loss = (1 - 0.005) ** L * (1 - R0) ** L if coated else (1 - R0) ** faces
        m["light"] = round(m["light"] * loss, 4)
        res["builds"].append({"label": label, "beam_w_over_radius": w, "overlay_um": ov, "depth_rms": dep,
                              "sigma_shift_um_per_axis": sh, "sigma_angle_mrad": an, "sigma_gap_um": gp,
                              "flat_faces_coated": coated, "reflection_factor": round(loss, 4), "draws": 2, **m,
                              "corr_each_draw": [a["corr"] for a in rows]})
        show(res["builds"][-1])
else:
    res["depth"] = []
    for label, gn in (("all steps +2 percent", [1.02] * 4), ("all steps +5 percent", [1.05] * 4),
                      ("all steps -5 percent", [0.95] * 4), ("all steps +10 percent", [1.1] * 4),
                      ("deepest step +2 percent", [1.02, 1, 1, 1]), ("deepest step +5 percent", [1.05, 1, 1, 1]),
                      ("each step random, 3 percent rms", None)):
        if SHORT and label != "all steps +5 percent":
            continue
        g = np.random.default_rng(31)
        gain = [gn] * L if gn else (1 + 0.03 * g.normal(size=(L, 4))).tolist()
        res["depth"].append({"case": label, **s.case(t=averaged(masks(zero, gain)))})
        show(res["depth"][-1])
    res["shape"] = []
    for label, sig, cut in (("check: blur 0.01 um", 0.01, None), ("sloped walls, sigma 0.1 um", 0.1, None),
                            ("sloped walls, sigma 0.25 um", 0.25, None), ("sloped walls, sigma 0.5 um", 0.5, None),
                            ("sloped walls, sigma 1 um", 1.0, None),
                            ("rounded mask corners, sigma 0.5 um", 0.5, 0.5),
                            ("rounded mask corners, sigma 1 um", 1.0, 0.5),
                            ("openings about 0.25 um too wide per edge (sigma 0.5 um)", 0.5, 0.31)):
        if SHORT and (sig, cut) not in ((0.25, None), (0.5, None), (0.5, 0.31)):
            continue
        res["shape"].append({"case": label, **s.case(t=averaged(fine_height(fine(sig, cut))))})
        show(res["shape"][-1])
save(f"fab_{part}_{r}", res)
