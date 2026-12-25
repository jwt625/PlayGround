"""Where the rest of the light goes, dust, and body flatness.

Wall map: plus or minus 512 lambda/D on both axes, one sample per lambda/D (the reach of a 4 um pixel's first lobe).
Zero order: light within 3 lambda/D of the axis. "White" is the brightness that displays as full white.
"""

import json

import numpy as np
from physics_lib import ROOT, WL, Stack, reel_arg, save, show
from scipy.ndimage import gaussian_filter

r = reel_arg()
s = Stack(r, 3)
s.frames = s.frames[::2]
white = float(np.ravel(json.loads((ROOT / "web/data" / r / "reel.json").read_text())["white"])[0])
o = s.o
res = {"reel": r, "frames": s.frames, "baseline": s.case(), "white": white}
g = np.arange(-512, 512) + 0.5
kern = s.kernels(g, g[::-1])
inside = (np.abs(g[None]) < o["win_w"] / 2) & (np.abs(g[::-1, None] - o["win_cy"]) < o["win_h"] / 2)
near = np.hypot(g[None], g[::-1, None]) < 256
z = np.linspace(-3, 3, 25)
zk = s.kernels(z, z)
disc = np.hypot(z[None], z[:, None]) <= 3
rows = []
for label, etch in (("as designed", 1.0), ("etch 2 percent deep", 1.02), ("etch 5 percent deep", 1.05),
                    ("blank glass (check: all light in the zero order)", 0.0)):
    s.lut = np.exp(1j * s.kphi * etch * np.arange(256) / 256).astype("c8")
    m, zo, zp = [], [], []
    for k in s.frames:
        f = s.run(k)
        m.append(np.abs(s.far(f, kern)) ** 2)
        a = np.abs(s.far(f, zk)) ** 2
        zo.append(float(a[disc].sum() / 16))
        zp.append(float(a.max()))
    m = np.mean(m, 0)
    rows.append({"case": label, "light_in_picture": round(float(m[inside].sum()), 4),
                 "light_within_512": round(float(m.sum()), 4),
                 "zero_order_light": round(float(np.mean(zo)), 5),
                 "zero_order_peak_over_white": round(float(np.mean(zp)) / white, 1),
                 "mean_brightness_around_picture_over_white": round(float(m[near & ~inside].mean()) / white, 3),
                 "mean_brightness_mirror_window_over_white": round(float(m[::-1][inside].mean()) / white, 3)})
    show(rows[-1])
res["wall"] = rows
s.set_wl(WL)

rng = np.random.default_rng(9)
res["dust"] = []
for cover, size in ((0.001, 20), (0.01, 20), (0.05, 20), (0.01, 100)):
    nd = int(cover * s.D**2 / (np.pi * size**2 / 4) + 0.5)
    mask = np.ones((s.n, s.n), "f4")
    for x, y in rng.integers(0, s.n, (nd, 2)):
        h = int(size / 2 / s.dx) + 1
        yy, xx = np.ogrid[max(y - h, 0) : min(y + h + 1, s.n), max(x - h, 0) : min(x + h + 1, s.n)]
        mask[max(y - h, 0) : y + h + 1, max(x - h, 0) : x + h + 1][
            (yy - y) ** 2 + (xx - x) ** 2 <= (size / 2 / s.dx) ** 2] = 0
    res["dust"].append({"covered": round(1 - float(mask[s.ap].mean()), 4), "speck_um": size, **s.case(illum=mask)})
    show(res["dust"][-1])
res["flatness"] = []
w = gaussian_filter(rng.normal(size=(s.P // 8, s.P // 8)), s.P / 8 / 6)
w = np.kron((w - w.min()) / np.ptp(w), np.ones((8 * s.sub, 8 * s.sub)))
w = gaussian_filter(w.astype("f4"), 8 * s.sub / 2)
w /= np.ptp(w[s.ap])
for pv in (0.1, 0.25, 0.5, 1.0):
    res["flatness"].append({"wavefront_error_peak_to_valley_waves": pv,
                            **s.case(illum=np.exp(2j * np.pi * pv * w).astype("c8"))})
    show(res["flatness"][-1])
save(f"surround_{r}", res)
