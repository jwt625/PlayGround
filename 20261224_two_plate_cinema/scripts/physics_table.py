# ruff: noqa: E501
"""Collect the neglected-physics results into one ranked table: outputs/physics/table.md and table.json."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs/physics"
REELS = ("horse", "clock")
F = {(n, r): json.loads((OUT / f"{n}_{r}.json").read_text()) for r in REELS for n in (
    "beam", "align", "reflections", "speckle", "fab_overlay", "fab_rest", "surround", "rcwa_inject")}


def row(rows, key, val):
    return next(q for q in rows if (q[key] if isinstance(q, dict) else q[key]) == val)


def pair(name, base, case):
    return lambda r: (base(F[name, r]), case(F[name, r]))


def beam(case):
    return pair("beam", lambda d: d["baseline_uniform"], case)


def fab(part, case):
    return pair(part, lambda d: d["reference_area_averaged"], case)


def surround(case):
    return pair("surround", lambda d: d["baseline"], case)


def grain(looks):
    def f(r):
        q = F["speckle", r]["rows"][1]["looks"]
        return ({"corr": q["no grain"]["corr_with_equally_blurred_target"], "light": 1},
                {"corr": q[looks]["corr_with_equally_blurred_target"], "light": 1})
    return f


def mirror(name):
    def f(r):
        c = F["reflections", r]["cases"]
        a, b = (c[n]["long_coherence_mean_min_max"] for n in ("no reflections", name))
        return {k: a[k][0] for k in ("corr", "light")}, {k: b[k][0] for k in ("corr", "light")}
    return f


def tilt(r):
    d = F["align", r]
    q = max((k for k in d if k.startswith("tilt")), key=lambda k: d["baseline"]["corr"] - d[k]["rows"][-1][1]["corr"])
    a, b = d[q]["rows"][0][1], d[q]["rows"][-1][1]
    return a, b


W = "w_over_aperture_radius"
ROWS = [
    ("Laser grain on a still rough screen", "eye at 3 m, screen that scrambles polarisation (2 patterns)", "speckle", grain("2")),
    ("Laser grain, 64 patterns averaged", "moving screen", "speckle", grain("64")),
    ("No lens", "bare wall at 2 m", "beam", beam(lambda d: row(d["curvature"], "radius_m", 2.0)["as_built"])),
    ("Beam not flat-phased", "10 m wavefront radius, wall not refocused", "beam",
     beam(lambda d: row(d["curvature"], "radius_m", 10.0)["as_built"])),
    ("Same, refocused", "10 m wavefront radius", "beam", beam(lambda d: row(d["curvature"], "radius_m", 10.0)["refocused"])),
    ("Gaussian beam, narrow", "1/e2 radius 0.5 of the aperture radius", "beam", beam(lambda d: row(d["gaussian"], W, 0.5))),
    ("Gaussian beam, matched", "1/e2 radius equal to the aperture radius", "beam", beam(lambda d: row(d["gaussian"], W, 1.0))),
    ("Gaussian beam, wide", "1/e2 radius twice the aperture radius", "beam", beam(lambda d: row(d["gaussian"], W, 2.0))),
    ("Matched beam off centre", "0.5 mm", "beam", beam(lambda d: d["off_centre"][4])),
    ("Everything loose", "runout 5 um, angle 1 mrad, gap 10 um, tilt 3 mrad (sigma)", "align",
     pair("align", lambda d: d["baseline"], lambda d: d["combined"][2]["mean"])),
    ("Good bearing", "runout 1 um, angle 0.3 mrad, gap 5 um, tilt 1 mrad (sigma)", "align",
     pair("align", lambda d: d["baseline"], lambda d: d["combined"][1]["mean"])),
    ("Tilt", "10 mrad, worst plate", "align", tilt),
    ("520 nm diode, wall not resized", "-12 nm", "beam", beam(lambda d: row(d["wavelength_offset_nm"], 0, -12.0)[1])),
    ("520 nm diode, picture resized", "-12 nm", "speckle", pair("speckle", lambda d: d["wavelength_resized"][3]["resized"],
                                                               lambda d: d["wavelength_resized"][0]["resized"])),
    ("Laser linewidth", "2 nm full width", "beam", beam(lambda d: row(d["linewidth_fwhm_nm"], 0, 2.0)[1])),
    ("Wedge in the last plate", "20 arcsec", "beam", beam(lambda d: row(d["wedge"]["rows"], "wedge_arcsec", 20))),
    ("Wedge in the last plate", "60 arcsec", "beam", beam(lambda d: row(d["wedge"]["rows"], "wedge_arcsec", 60))),
    ("Etch masks misplaced", "0.25 um", "fab_overlay", fab("fab_overlay", lambda d: row(d["overlay"], "length_um", 0.25))),
    ("Etch masks misplaced", "1 um", "fab_overlay", fab("fab_overlay", lambda d: row(d["overlay"], "length_um", 1.0))),
    ("Etch depth", "all steps 5 percent deep", "fab_rest", fab("fab_rest", lambda d: row(d["depth"], "case", "all steps +5 percent"))),
    ("Sloped walls", "blur sigma 0.25 um", "fab_rest", fab("fab_rest", lambda d: row(d["shape"], "case", "sloped walls, sigma 0.25 um"))),
    ("Sloped walls", "blur sigma 0.5 um", "fab_rest", fab("fab_rest", lambda d: row(d["shape"], "case", "sloped walls, sigma 0.5 um"))),
    ("Openings too wide", "about 0.25 um per edge", "fab_rest", fab("fab_rest", lambda d: next(q for q in d["shape"] if q["case"].startswith("openings")))),
    ("Dust", "1 percent of the area, 20 um specks", "surround", surround(lambda d: d["dust"][1])),
    ("Glass not flat", "0.5 wave peak to valley", "surround", surround(lambda d: d["flatness"][2])),
    ("Reflections, bare glass", "3.5 percent per face, long coherence", "reflections", mirror("bare glass")),
    ("Reflections, flat faces coated", "0.5 percent on flat faces", "reflections", mirror("flat faces coated to 0.5 percent")),
    ("Thin-relief approximation", "rigorous 1D error, both directions", "rcwa_inject",
     pair("rcwa_inject", lambda d: d["rows"][0], lambda d: d["rows"][2])),
]
out = []
for effect, size, src, fn in ROWS:
    q = {"effect": effect, "assumed": size, "source": f"{src}_<reel>.json"}
    for r in REELS:
        a, b = fn(r)
        q[r] = {"corr_from": round(a["corr"], 3), "corr_to": round(b["corr"], 3), "change": round(b["corr"] - a["corr"], 3),
                "light_percent": round(100 * (b["light"] / a["light"] - 1), 1)}
    out.append(q)
out.sort(key=lambda q: sum(q[r]["change"] for r in REELS))
txt = ["| Effect | Assumed size | Horse correlation | Clock correlation | Light, horse / clock | Source |", "|---|---|---|---|---|---|"]
for q in out:
    c = [f"{q[r]['corr_from']:.3f} to {q[r]['corr_to']:.3f} ({q[r]['change']:+.3f})" for r in REELS]
    lt = "not changed" if q["source"].startswith("speckle") and "grain" in q["effect"] else " / ".join(
        f"{q[r]['light_percent']:+.0f} %" for r in REELS)
    txt.append(f"| {q['effect']} | {q['assumed']} | {c[0]} | {c[1]} | {lt} | {q['source']} |")
(OUT / "table.md").write_text("\n".join(txt) + "\n")
(OUT / "table.json").write_text(json.dumps(out, indent=1))
print("\n".join(txt))
