"""What an eye or camera sees on a rough screen, and wavelength errors once the picture is allowed to change size.

Screen: every wall sample (1/8 lambda/D) gets an independent random phase. The viewer's round pupil passes detail down
to a blur circle: speckle size on the screen = wl * viewing distance / pupil diameter. The picture is compared with the
target blurred by the same pupil, so only the grain counts against it. "Looks" = independent speckle patterns averaged
(2 = a depolarising screen; more = moving screen or several lasers). The camera case has grain as fine as the
simulation sample, so its grain contrast is a lower bound.
"""

import numpy as np
from physics_lib import WL, Stack, reel_arg, save, show
from scipy.ndimage import zoom

r = reel_arg()
s = Stack(r, 3)
s.frames = s.frames[::2]
wall = 2.0  # m, lens of 2 m focal length
res = {"reel": r, "frames": s.frames, "wall_m": wall, "one_lambda_over_D_mm": round(WL / s.D * wall * 1e3, 4),
       "picture_mm": [round(s.o[k] * WL / s.D * wall * 1e3, 1) for k in ("win_w", "win_h")]}
OV = 8
u = (np.arange(s.o["win_w"] * OV) + 0.5) / OV - s.o["win_w"] / 2
v = s.o["win_cy"] + s.o["win_h"] / 2 - (np.arange(s.o["win_h"] * OV) + 0.5) / OV
kern = s.kernels(u, v)
e = {k: s.far(s.run(k), kern) for k in s.frames}
fy, fx = np.fft.fftfreq(len(v), 1 / OV), np.fft.fftfreq(len(u), 1 / OV)
rho = np.hypot(fy[:, None], fx[None])
rng = np.random.default_rng(4)


def mtf(q):  # incoherent round pupil, cut-off q (cycles per lambda/D)
    a = np.clip(rho / q, 0, 1)
    return 2 / np.pi * (np.arccos(a) - a * np.sqrt(1 - a * a))


def look(field, q):
    """Coherent image through the pupil: rough screen, then low-pass at q/2."""
    g = np.fft.ifft2(np.fft.fft2(field * np.exp(2j * np.pi * rng.random(field.shape))) * (rho < q / 2))
    return np.abs(g) ** 2


res["check_uniform_patch_contrast_one_look"] = round(float((lambda a: a.std() / a.mean())(
    look(np.ones_like(e[s.frames[0]]), 0.5))), 3)
res["rows"] = []
for label, dist, pupil in (("eye 3 mm pupil at 1 m", 1.0, 3.0), ("eye 3 mm pupil at 3 m", 3.0, 3.0),
                           ("camera 25 mm aperture at 2 m", 2.0, 25.0)):
    grain = WL * 1e-3 * dist * 1e3 / pupil  # mm on the screen
    q = res["one_lambda_over_D_mm"] / grain  # cut-off of intensity detail, cycles per lambda/D
    row = {"viewer": label, "grain_mm": round(grain, 3), "grain_in_lambda_over_D": round(1 / q, 2), "looks": {}}
    for looks in (0, 1, 2, 16, 64):
        c, sp = [], []
        for k in s.frames:
            t = np.fft.ifft2(np.fft.fft2(zoom(s.target[k], OV // 2, order=1, grid_mode=True, mode="nearest"))
                             * mtf(q)).real
            clean = np.fft.ifft2(np.fft.fft2(np.abs(e[k]) ** 2) * mtf(q)).real
            p = clean if looks == 0 else sum(look(e[k], q) for _ in range(looks))
            c.append(np.corrcoef(p.ravel(), t.ravel())[0, 1])
            if looks:
                m = clean > 0.5 * clean.max()
                x = p[m] / clean[m]
                sp.append(x.std() / x.mean())
        row["looks"]["no grain" if looks == 0 else str(looks)] = {
            "corr_with_equally_blurred_target": round(float(np.mean(c)), 4),
            "grain_contrast": round(float(np.mean(sp)), 3) if sp else 0.0}
    res["rows"].append(row)
    show(row)

# wavelength error with the wall picture rescaled to the design size
res["wavelength_resized"] = []
for d in (-12, -5, -2, 0, 2, 5):
    s.set_wl(WL + d / 1000)
    kw = s.kernels(s.u * s.wl / WL, s.v * s.wl / WL)
    c = s.score({k: np.abs(s.far(s.run(k), kw)) ** 2 for k in s.frames})
    res["wavelength_resized"].append({"offset_nm": d, "size_change_percent": round(d / WL / 10, 2), "resized": c,
                                      "fixed_wall": s.case()})
    show(res["wavelength_resized"][-1])
save(f"speckle_{r}", res)
