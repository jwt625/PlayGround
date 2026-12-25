# ruff: noqa: E501
"""Every double bounce between glass-air faces, with the relief crossed and reflected from its real side.

Stack: flat entry face, glass, relief 1, air, relief 2, glass, flat exit face; the clock adds one more plate. Path (i, j)
goes through to face j, back to face i, and on. Height h of glass left standing: h = level/256 * 0.532 um / (n - 1).
Reflected at a relief from the air side: phase -4 pi h / wl, amplitude -rho; from the glass side: +4 pi n h / wl, +rho.
Sub-wavelength thicknesses are unknown, so each segment gets a random phase; the spread over draws is reported.
Not included: triple bounces and beyond (amplitude rho^4), polarisation, angle dependence of rho (under 0.1 percent of
rho at 4 degrees), light scattered by mounts.
"""

import numpy as np
from physics_lib import WL, Stack, reel_arg, save, show, silica

r = reel_arg()
s = Stack(r, 3)
n = silica(WL)
GLASS = [(500.0, "silica")]  # plate body: 500 um in the clock model, assumed the same for the horse
AIR = [(50.0, "air")]
# (kind, plate, side the light arrives from going forward), segments between consecutive faces
if r == "horse":
    faces, segs = [("flat", 0), ("exit", 0), ("entry", 1), ("flat", 1)], [GLASS, AIR, GLASS]
    names = ["entry face of plate 1", "relief 1", "relief 2", "exit face of plate 2"]
else:
    faces = [("flat", 0), ("exit", 0), ("entry", 1), ("flat", 1), ("entry", 2), ("flat", 2)]
    segs = [GLASS, AIR, GLASS, AIR, GLASS]
    names = ["entry face of plate 1", "relief 1", "relief 2", "exit face of plate 2", "relief 3", "exit face of plate 3"]
N = len(faces)
relief = [f[0] != "flat" for f in faces]
lut_air = np.exp(-4j * np.pi / WL * np.arange(256) / 256 * WL / (n - 1)).astype("c8")
lut_glass = np.exp(4j * np.pi * n / WL * np.arange(256) / 256 * WL / (n - 1)).astype("c8")


def paths(k, blank=False):
    ang = s.angles[k]
    lev = [None if blank else s.level(q, ang[q]) for q in range(len(ang))]
    tr = [s.ap.astype("c8") if (blank or not relief[i]) else s.lut[lev[f[1]]] * s.ap for i, f in enumerate(faces)]

    def bounce(i, f, forward):
        """Reflection at face i of light travelling forward or backward, with its sign in units of rho."""
        kind = faces[i][0]
        if kind == "flat":  # entry face of plate 1: air then glass going forward; the others: glass then air
            from_glass = forward == (i != 0)
        elif kind == "exit":
            from_glass = forward
        else:
            from_glass = not forward
        sign = 1 if from_glass else -1
        if blank or not relief[i]:
            return sign * f
        return sign * f * (lut_glass if from_glass else lut_air)[lev[faces[i][1]]]

    at = [s.ap.astype("c8")]  # field arriving at each face
    for i in range(N - 1):
        at.append(s.prop(at[i] * tr[i], segs[i]))
    far = {"direct": s.far(at[-1] * tr[-1])}
    power = {}
    for j in range(1, N):
        b = bounce(j, at[j], True)
        for i in range(j - 1, -1, -1):
            b = s.prop(b, segs[i])
            f = bounce(i, b, False)
            for q in range(i, N - 1):  # face i was a reflection, so start behind it
                f = s.prop(f, segs[q])
                f *= tr[q + 1]
            far[(i, j)] = s.far(f)
            power[f"{names[i]} / {names[j]}"] = round(float(np.linalg.norm(f) ** 2 / s.open), 4)
            b *= tr[i]
    return far, power


chk, _ = paths(s.frames[0], blank=True)
# blank glass: every bounce is a copy of the direct beam up to a constant phase, away from the diffracting edge
s0 = Stack.kernels(s, np.array([0.0]), np.array([0.0]))
res = {"reel": r, "reflectance_bare": round(((n - 1) / (n + 1)) ** 2, 5), "faces": names}
sv = s.Ku, s.Kv
s.Ku, s.Kv = s0
b, _ = paths(s.frames[0], blank=True)
res["check_blank_glass_axis_amplitude_vs_direct"] = [
    round(float(min(abs(v / b["direct"]).item() for v in b.values())), 4),
    round(float(max(abs(v / b["direct"]).item() for v in b.values())), 4)]
s.Ku, s.Kv = sv
show(res)
frames = s.frames if r == "horse" else s.frames[::2]
s.frames = frames
fars = {}
for k in frames:
    fars[k], pw = paths(k)
    show(k)
res["frames"] = frames
res["path_power_leaving_relative_to_incident_times_rho4"] = pw
R0 = res["reflectance_bare"]
rng = np.random.default_rng(1)


def total(k, R, phases, coherent=True):
    """R: reflectance per face."""
    through = np.sqrt(np.prod(1 - R))
    amp = {(i, j): np.sqrt(R[i] * R[j]) * np.prod(1 - R[i + 1 : j]) for i in range(N) for j in range(i + 1, N)}
    if coherent:
        e = fars[k]["direct"] + sum(a * np.exp(2j * phases[p[0] : p[1]].sum()) * fars[k][p] for p, a in amp.items())
        return np.abs(through * e) ** 2
    return through**2 * (np.abs(fars[k]["direct"]) ** 2 + sum(a * a * np.abs(fars[k][p]) ** 2 for p, a in amp.items()))


flat = np.array([not q for q in relief])
coat = {"no reflections": np.zeros(N), "bare glass": np.full(N, R0),
        "flat faces coated to 0.5 percent": np.where(flat, 0.005, R0), "all faces coated to 0.5 percent": np.full(N, 0.005),
        "only the facing reliefs reflect (bare)": np.where(flat, 0, R0)}
res["cases"] = {}
for name, R in coat.items():
    inc = s.score({k: total(k, R, None, False) for k in frames})
    draws = [rng.uniform(0, 2 * np.pi, N - 1) for _ in range(24)]
    co = [s.score({k: total(k, R, d) for k in frames}) for d in draws]
    pics = np.stack([total(frames[0], R, d) for d in draws])
    t = s.target[frames[0]] > 0.5
    agg = {q: [round(float(np.mean([c[q] for c in co])), 5), round(float(np.min([c[q] for c in co])), 5),
               round(float(np.max([c[q] for c in co])), 5)] for q in ("corr", "psnr_db", "light", "contrast")}
    res["cases"][name] = {
        "long_coherence_mean_min_max": agg, "short_coherence": inc,
        "flicker_of_bright_samples_rms": round(float((pics.std(0) / pics.mean(0))[t].mean()), 4),
        "flicker_of_picture_total_rms": round(float(pics.sum((1, 2)).std() / pics.sum((1, 2)).mean()), 4)}
    show(name, res["cases"][name])
save(f"reflections_{r}", res)
