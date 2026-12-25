# ruff: noqa: E501
"""Laser beam profile, centring, residual curvature, missing lens, plate wedge, linewidth and wavelength offset.

Light is the share of the whole laser beam that reaches the picture, clipping at the round aperture included.
Curvature is a quadratic wavefront; "sag" is its size at the aperture edge in waves. "Refocused" adds the opposite
quadratic behind the last plate (moving the wall or lens), which leaves only the scaling between plates.
"""

import numpy as np
from physics_lib import WL, Stack, reel_arg, save, show, silica

r = reel_arg()
s = Stack(r, 3)
R = s.D / 2
res = {"reel": r, "frames": s.frames, "baseline_uniform": s.case()}
show(res["baseline_uniform"])


def gauss(w, x0=0.0):
    """Amplitude exp(-r^2/w^2), scaled so that the full unclipped beam carries the uniform beam's power."""
    x, y = s.x[None] - x0, s.x[:, None]
    a = np.exp(-(x**2 + y**2) / w**2)
    return (a * np.sqrt(s.open * s.dx**2 / (np.pi * w**2 / 2))).astype("f4")


res["gaussian"] = []
for f in (0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 100.0):
    g = gauss(f * R)
    clip = float((g[s.ap].astype("f8") ** 2).sum() / s.open)
    c = s.case(illum=g)
    if f == 100.0:  # limiting case: same picture as the uniform beam
        c = {"limit_check_corr": c["corr"], "limit_check_psnr_db": c["psnr_db"]}
        clip = None
    res["gaussian"].append({"w_over_aperture_radius": f, "through_aperture": clip and round(clip, 4), **c})
    show(res["gaussian"][-1])
res["off_centre"] = []
for f, x0 in ((0.7, 100), (0.7, 250), (0.7, 500), (1.0, 250), (1.0, 500), (1.0, 1000)):
    res["off_centre"].append({"w_over_aperture_radius": f, "offset_um": x0, **s.case(illum=gauss(f * R, x0))})
    show(res["off_centre"][-1])
res["curvature"] = []
for z in (100.0, 30.0, 10.0, 5.0, 2.0, 1.0):  # metres
    q = np.exp(1j * np.pi * s.r2 / (WL * z * 1e6)).astype("c8")
    res["curvature"].append({"radius_m": z, "sag_waves": round(R**2 / (2 * z * 1e6 * WL), 3), "as_built": s.case(illum=q),
                             "refocused": s.case(illum=q, post=np.conj(q))})
    show(res["curvature"][-1])
res["no_lens"] = {
    "far_field_distance_m_D2_over_wl": round(s.D**2 / WL / 1e6, 1),
    "note": "a wall at distance z without a lens adds the same quadratic as curvature radius z",
    "wall_at_2_m_corr": res["curvature"][4]["as_built"]["corr"]}

# plate wedge: a ramp fixed to the turning plate, behind the last relief, plus the pure picture walk
res["wedge"] = {"unit_mrad": round(WL / s.D * 1e3, 4), "rows": []}
for sec in (5, 10, 20, 60):
    b = sec / 3600 * np.pi / 180
    walk = (silica(WL) - 1) * b / (WL / s.D)
    pics = {}
    for k in s.frames:
        a = s.angles[k, -1]
        ph = 2 * np.pi * (silica(WL) - 1) * b / WL
        ramp = np.exp(1j * ph * (np.cos(a) * s.x[None] + np.sin(a) * s.x[:, None])).astype("c8")
        pics[k] = np.abs(s.far(s.run(k, post=ramp))) ** 2
    res["wedge"]["rows"].append({"wedge_arcsec": sec, "picture_walk_radius_lambda_over_D": round(walk, 3),
                                 **s.score(pics)})
    show(res["wedge"]["rows"][-1])

# wavelength: pictures at single wavelengths, then incoherent sums over a Gaussian line
grid = np.round(np.arange(-6, 6.01, 0.5), 2)
pics = {}
for d in grid:
    s.set_wl(WL + d / 1000)
    pics[d] = {k: np.abs(s.far(s.run(k))) ** 2 for k in s.frames}
show("wavelength grid done")
res["wavelength_offset_nm"] = [[float(d), s.score(pics[d])] for d in grid if d == int(d)]
for d in (-12.0, -17.0):
    s.set_wl(WL + d / 1000)
    res["wavelength_offset_nm"].append([d, s.case()])
res["linewidth_fwhm_nm"] = []
for fw in (0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0):
    if fw < 0.5:  # narrower than the grid: second-order estimate from the curvature of the picture with wavelength
        v = (fw / 2.3548) ** 2
        p = {k: pics[0.0][k] + v / 2 * (pics[0.5][k] - 2 * pics[0.0][k] + pics[-0.5][k]) / 0.25 for k in s.frames}
    else:
        w = np.exp(-4 * np.log(2) * (grid / fw) ** 2)
        w /= w.sum()
        p = {k: sum(a * pics[d][k] for a, d in zip(w, grid, strict=True)) for k in s.frames}
    res["linewidth_fwhm_nm"].append([fw, s.score(p)])
    show(res["linewidth_fwhm_nm"][-1])
nt = silica(WL) * 500 * (1 if r == "horse" else 2)
res["coherence"] = {
    "round_trip_in_one_500_um_plate_mm": round(2 * silica(WL) * 0.5, 3),
    "coherence_length_mm_at_fwhm_nm": {str(f): round(WL**2 / f * 1e-0 , 3) for f in (0.01, 0.1, 1.0, 2.0)},
    "wavelength_step_for_one_ghost_fringe_nm": round(WL**2 / (2 * silica(WL) * 500) * 1e3, 3),
    "path_difference_across_beam_at_picture_top_um": round((s.o["win_cy"] + s.o["win_h"] / 2) * WL, 1),
    "path_difference_across_beam_at_picture_corner_um": round(float(np.hypot(s.v.max(), s.u.max())) * WL, 1)}
res["wavelength_offset_nm"].sort()
show(res["wavelength_offset_nm"], res["coherence"])
save(f"beam_{r}", res)
