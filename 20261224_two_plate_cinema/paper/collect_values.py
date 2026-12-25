"""Writes numbers.tex and phys_rows.tex: every value quoted in the write-up, read from output files.

A value whose file is missing or belongs to other plates becomes N/A, and the switch \\have<Name> stays false, so the
sentence that needs it is left out.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
out, switches = [], []
REELS = ("clock", "horse", "earth", "snow")


def put(name, val, fmt="{}"):
    out.append(f"\\newcommand{{\\{name}}}{{{fmt.format(val) if val is not None else 'N/A'}}}")


def have(name, yes):
    switches.append(f"\\newif\\ifhave{name}\\have{name}{'true' if yes else 'false'}")


def load(p):
    f = ROOT / p
    return json.loads(f.read_text()) if f.exists() and f.stat().st_size else None


def rows(p):
    f = ROOT / p
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def span(v, fmt="{:.2f}"):
    a, b = fmt.format(min(v)), fmt.format(max(v))
    return a if a == b else f"{a} to {b}"


def drop_at(pairs, drop):
    """First positive error at which the correlation has fallen by `drop`, linear between the computed points."""
    pairs = [q for q in pairs if q[0] >= 0]
    x0, c0 = pairs[0]
    for (xa, a), (xb, b) in zip(pairs, pairs[1:], strict=False):
        if c0 - b >= drop:
            return xa + (xb - xa) * (a - c0 + drop) / (a - b)
    return None


# designs, their independent check, and their tolerances
reel, tol_ok = {}, True
for r in REELS:
    js, v = load(f"web/data/{r}/reel.json"), load(f"outputs/verify/{r}.json")
    tol = load(f"outputs/study/tolerance_{r}.json")
    ver = js["version"] if js else None
    if v and v.get("version") != ver:
        print("STALE check left out:", r)
        v = None
    if tol and tol.get("version") != ver:
        print("STALE tolerance left out:", r)
        tol = None
    reel[r] = ver
    m = js["metrics"] if js else {}
    put(r + "Corr", m.get("corr"), "{:.3f}")
    put(r + "Min", m.get("corr_min"), "{:.3f}")
    put(r + "Psnr", m.get("psnr_db"), "{:.1f}")
    put(r + "Eff", 100 * m["efficiency"] if m else None, "{:.1f}")
    put(r + "Frames", len(js["angles"]) if js else None)
    put(r + "Levels", m.get("relief_levels"))
    o = js["optics"]
    colors = max(1, len(o["colors_um"]))
    put(r + "Load", len(js["angles"]) * colors * o["win_w"] * o["win_h"]
        / (len(js["angles"][0]) * o["pixels"] ** 2 * np.pi / 4), "{:.2f}")
    s = v["summary"] if v else None
    put(r + "VCorr", s["corr"]["mean"] if s else None, "{:.3f}")
    put(r + "VMin", s["corr"]["min"] if s else None, "{:.3f}")
    put(r + "VPsnr", s["psnr_unclipped_db"]["mean"] if s else None, "{:.1f}")
    put(r + "VEff", 100 * s["light_in_window"]["mean"] if s else None, "{:.1f}")
    ident = v.get("identification") if v else None
    put(r + "Ident", f"{ident['correct']} of {ident['tested']}" if ident else None)
    put(r + "Alone", max(abs(q["corr_own_frame"][e]) for q in v["missing_plates"] for e in ("min", "max")) if v else None, "{:.2f}")
    put(r + "Others", v["control"]["target_vs_other_targets"]["mean"] if v else None, "{:.2f}")
    for key, name in (("shift_um", "Shift"), ("rotation_mrad", "Turn"), ("extra_gap_um", "Gap"),
                      ("etch_depth_percent", "Etch"), ("wavelength_nm", "Wave")):
        x = drop_at(tol[key], 0.05) if tol and key in tol else None
        big = tol and key in tol and x is None
        out.append(f"\\newcommand{{\\{r}Tol{name}}}{{" + (f"$>$\\,{tol[key][-1][0]}" if big else f"{x:.1f}" if x else "N/A") + "}")

# hour drive
d = {n: load(f"outputs/study/clock_drive_{n}.json") for n in ("geared", "jump")}
have("Drive", all(d.values()))
for k, n in (("geared", "Geared"), ("jump", "Jump")):
    j = d[k]
    put("drive" + n, j["spread"]["corr"] if j else None, "{:.3f}")
    put("drive" + n + "Hour", j["hour_change"]["corr"] if j else None, "{:.3f}")
put("driveSeen", d["jump"]["steps"] * 24 / 720 if d["jump"] else None, "{:.0f}")

# small controls made for this write-up
c = rows("paper/data/drive.jsonl")
have("Halves", len(c) == 8)
for pics, a in (("shared halves", "Shared"), ("shuffled", "Shuffled")):
    for dr, b in (("jump", "Jump"), ("steady", "Steady")):
        v = [q["corr"] for q in c if q["pictures"] == pics and q["drive"] == dr]
        put(f"ctl{a}{b}", span(v, "{:.3f}") if v else None)
for pics, a in (("shared halves", "Shared"), ("shuffled", "Shuffled")):
    v = {k: [q["corr"] for q in c if q["pictures"] == pics and q["drive"] == k] for k in ("jump", "steady")}
    put("ctlLead" + a, np.mean(v["jump"]) - np.mean(v["steady"]) if all(v.values()) else None, "{:.2f}")
c = rows("paper/data/staircase.jsonl")
have("Stairs", len(c) == 32)
for eta, a in ((0.05, "Low"), (0.2, "High")):
    for mov, b in ((False, "Fixed"), (True, "Moving")):
        for sub, e in ((2, "Own"), (8, "Fine")):
            q = [x for x in c if (x["eta"], x["moving_grid"], x["score_samples_per_pixel"]) == (eta, mov, sub)]
            put(f"st{a}{b}{e}", np.mean([x["psnr_db"] for x in q]) if q else None, "{:.1f}")
            put(f"st{a}{b}{e}Corr", np.mean([x["corr"] for x in q]) if q else None, "{:.3f}")
b = load("outputs/physics/baseline_horse.json")
for q in b["grid_convergence"] if b else []:
    put("horseGrid" + {2: "Two", 3: "Three", 4: "Four"}[q["samples_per_pixel"]], q["psnr_db"], "{:.1f}")

# capacity study
cap = rows("outputs/study/capacity.jsonl")
stacks = {}
for q in cap:
    if q["frames"] > 1:
        stacks.setdefault((q["plates"], q["pixels"]), {}).setdefault(q["load"], []).append(q["corr_specific"])
have("Capacity", sum(max(v) > 3.5 for v in stacks.values()) >= 3)
put("capPoints", sum(q["frames"] > 1 for q in cap) or None)
put("capStacks", len(stacks) or None)
low = [np.mean(v) for s in stacks.values() for x, v in s.items() if x < 0.4]
put("capLow", span(low) if low else None)
for at, n in ((1, "One"), (2, "Two"), (3.5, "Four")):
    y = [np.interp(np.log(at), np.log(sorted(s)), [np.mean(s[x]) for x in sorted(s)])
         for s in stacks.values() if min(s) < at < max(s)]
    put("cap" + n + "N", len(y))
    put("cap" + n, span(y) if y else None)
put("capBigLoad", max(stacks[2, 512]) if (2, 512) in stacks else None, "{:.1f}")
put("capMost", max((q["frames"] for q in cap), default=None))
print("capacity stacks:", {k: len(v) for k, v in stacks.items()})

ct = {(q["pixels"], q["frames"]): q["corr"] for q in rows("paper/data/capacity_theory.jsonl")}
real = {(q["pixels"], q["frames"]): q["corr"] for q in cap if q["plates"] == 2 and q["seed"] == 0}
three = ((128, 8, "A"), (256, 32, "B"), (512, 128, "C"))
have("CapTheory", all((p, k) in ct and (p, k) in real for p, k, _ in three))
put("ctLoad", 8 * 48**2 / (2 * 128**2 * np.pi / 4), "{:.2f}")
for p, k, n in three:
    put("ctMeas" + n, real.get((p, k)), "{:.3f}")
    put("ctPred" + n, ct.get((p, k)), "{:.3f}")
qs = []
for r in REELS:  # window area over plate area is an upper limit on the share random plates put into the window
    js = load(f"web/data/{r}/reel.json")
    o = js["optics"]
    qs.append(o["win_w"] * o["win_h"] / o["pixels"] ** 2 / js["metrics"]["efficiency"])
put("qMax", np.ceil(10 * max(qs)) / 10, "{:.1f}")

# capacity theory
P = load("outputs/theory/summary.json")["points"]
two = [p for p in P if p["over"] == 2]
std = [p for p in two if p["eta"] == 0.05]
sets = {
    "A": [p for p in std if p["kind"] == "unrelated" and p["p"] == 64],
    "B": [p for p in two if p["kind"] == "unrelated" and not (p["p"] == 64 and p["eta"] == 0.05)],
    "C": [p for p in std if p["kind"] == "letters" and p["free_plates"] == 1],
    "D": [p for p in std if p["kind"] == "letters" and p["free_plates"] > 1 and p["load"] <= 0.75],
    "E": [p for p in std if p["kind"] == "letters" and p["free_plates"] > 1 and p["load"] > 0.75],
}
for n, s in sets.items():
    e = np.abs([p["corr"] - p["corr_pred"] for p in s])
    q = [p["loss"] / p["loss_pred"] for p in s]
    put(f"th{n}N", len(s))
    put(f"th{n}Load", span([p["load"] for p in s]))
    put(f"th{n}Mean", e.mean(), "{:.3f}")
    put(f"th{n}Max", e.max(), "{:.2f}")
    put(f"th{n}Ratio", span(q))
C = load("outputs/theory/closed.json")
e = C["errors"]["one sample, eta 0.05"]
put("thClosedN", e["points"])
put("thClosedMean", e["mean_abs"], "{:.3f}")
put("thClosedMax", e["max_abs"], "{:.3f}")
put("thShapes", C["a"]["blobs"], "{:.2f}")
put("thLetters", C["a"]["glyphs"], "{:.2f}")
put("thFloorShapes", C["floor"]["blobs"], "{:.3f}")
put("thFloorLetters", C["floor"]["glyphs"], "{:.3f}")
q = next(p["q"] for p in C["points"] if p["over"] == 1)
a = C["a"]["blobs"]
put("thQ", q, "{:.2f}")
put("thOnset", 2 * q / (np.pi * (1 + q - a * np.sqrt(np.pi * q))), "{:.2f}")
B = load("outputs/theory/budget.json")["points"]
for n, w in ((1, "One"), (2, "Two"), (3, "Three")):
    v = [p["budget_times_k"] for p in B if p["free_plates"] == n and (p["target"] == "blobs")]
    put("thBudget" + w, span(v))
S = rows("outputs/theory/sphere.jsonl")
put("thSphereN", len(S))
put("thSphereMax", max(abs(x["loss"] - x["predicted"]) for x in S), "{:.3f}")
sh = {(x["p"], x["win"], x["sub"], x["plates"]): x["dim"] for x in rows("outputs/theory/share.jsonl")}
put("thDimTwo", sh[64, 24, 2, 2], "{:.2f}")
put("thDimThree", sh[64, 24, 2, 3], "{:.2f}")
put("thStill", next(x["corr"] for x in rows("outputs/theory/static.jsonl") if x["target"] == "glyphs" and x["frames"] == 64), "{:.2f}")
g = {x["p"]: x for x in rows("outputs/theory/angle_const.jsonl") if x["light"] == "window"}
put("angHalf", span([x["half_a"] for x in g.values()]))
D = {x["a"]: x["distinct"] for x in rows("outputs/theory/angle_design.jsonl") if x["eta"] == 0.05 and x["p"] == 64}
for at, n in ((0.5, "Half"), (1, "One"), (6, "Six")):
    put("ang" + (n + "Step" if n == "Half" else n), D.get(at), "{:.2f}")

# neglected physics, horse and clock
W = "w_over_aperture_radius"


def phys(name, base, case, scale=lambda q: (q["corr"], q["light"])):
    cells = []
    for r in ("horse", "clock"):
        j = load(f"outputs/physics/{name}_{r}.json")
        try:
            (a, la), (b, lb) = scale(base(j)), scale(case(j))
            cells += [f"{a:.3f} to {b:.3f}"]
        except (TypeError, KeyError, StopIteration, IndexError):
            cells += ["N/A"]
    return cells


def pick(rs, key, val):
    return next(q for q in rs if abs(q[key] - val) < 1e-9)


uni, area = (lambda j: j["baseline_uniform"]), (lambda j: j["reference_area_averaged"])
first = lambda j: j["baseline"]  # noqa: E731
eye = lambda n: lambda j: {"corr": j["rows"][1]["looks"][n]["corr_with_equally_blurred_target"], "light": 1}  # noqa: E731
mir = lambda n: lambda j: {k: v[0] for k, v in j["cases"][n]["long_coherence_mean_min_max"].items()}  # noqa: E731


def tilt(j):
    return min((j[k]["rows"][-1][1] for k in j if k.startswith("tilt")), key=lambda q: q["corr"])


table = [
    ("Laser grain on a rough screen, eye at \\SI{3}{m}", *phys("speckle", eye("no grain"), eye("2"))),
    ("Same, 64 grain patterns averaged", *phys("speckle", eye("no grain"), eye("64"))),
    ("No lens, bare wall at \\SI{2}{m}", *phys("beam", uni, lambda j: pick(j["curvature"], "radius_m", 2.0)["as_built"])),
    ("Glass bent by half a wave, peak to valley", *phys("surround", first, lambda j: j["flatness"][2])),
    ("Gaussian beam, $1/e^2$ radius half the aperture radius", *phys("beam", uni, lambda j: pick(j["gaussian"], W, 0.5))),
    ("Gaussian beam, $1/e^2$ radius equal to it", *phys("beam", uni, lambda j: pick(j["gaussian"], W, 1.0))),
    ("Random placement: \\SI{5}{\\um}, \\SI{1}{mrad}, gap \\SI{10}{\\um}, tilt \\SI{3}{mrad}",
     *phys("align", first, lambda j: j["combined"][2]["mean"])),
    ("Random placement: \\SI{1}{\\um}, \\SI{0.3}{mrad}, gap \\SI{5}{\\um}, tilt \\SI{1}{mrad}",
     *phys("align", first, lambda j: j["combined"][1]["mean"])),
    ("One plate tilted by \\SI{10}{mrad}", *phys("align", first, tilt)),
    ("Etch masks misplaced by \\SI{1}{\\um}", *phys("fab_overlay", area, lambda j: pick(j["overlay"], "length_um", 1.0))),
    ("Sloped walls, blur of \\SI{0.5}{\\um} (sigma)", *phys("fab_rest", area, lambda j: next(q for q in j["shape"] if q["case"] == "sloped walls, sigma 0.5 um"))),
    ("Reflections between uncoated faces", *phys("reflections", mir("no reflections"), mir("bare glass"))),
    ("Error of the thin-relief model", *phys("rcwa_inject", lambda j: j["rows"][0], lambda j: j["rows"][2])),
    ("Careful build, errors together", *phys("fab_combined", area, lambda j: j["builds"][0])),
    ("Plain build, errors together", *phys("fab_combined", area, lambda j: j["builds"][1])),
]
table = [r for r in table if r[1:] != ("N/A", "N/A")]
(HERE / "phys_rows.tex").write_text(" \\\\\n".join(" & ".join(r) for r in table) + "%\n")
have("Physics", len(table) >= 6)
builds = {x: load(f"outputs/physics/fab_combined_{x}.json") for x in ("horse", "clock")}
have("Build", all(builds.values()))
for x, j in builds.items():
    for i, n in enumerate(("Care", "Plain")):
        put("build" + n + x.title(), j and j["builds"][i]["corr"], "{:.2f}")
rf = load("outputs/physics/reflections_horse.json")
lit = [rf["cases"][k]["long_coherence_mean_min_max"]["light"][0] for k in ("no reflections", "bare glass")] if rf else None
put("reflLight", 100 * (1 - lit[1] / lit[0]) if lit else None, "{:.0f}")
rc = load("outputs/physics/rcwa.json")
put("rcwaMean", 100 * rc["error_power_mean_max"][0] if rc else None, "{:.2f}")
put("rcwaMax", 100 * rc["error_power_mean_max"][1] if rc else None, "{:.2f}")
sp = load("outputs/physics/speckle_clock.json")
put("clockWide", sp["picture_mm"][0] if sp else None, "{:.1f}")
put("clockTall", sp["picture_mm"][1] if sp else None, "{:.1f}")

# rebuilds of published schemes, scored on finer grids
F = {(q["name"], q["plate_samples_per_pixel"], q["picture_samples_per_pixel"], q.get("averaged_over_a_pixel")): q["corr"]
     for q in rows("outputs/compare/fan.jsonl")}
fan = [F.get(k) for k in (("half_30", 1, 1, False), ("half_30", 4, 4, True), ("half_30_fine", 4, 4, True))]
have("Fan", None not in fan)
for n, v in zip(("Own", "Fine", "Cure"), fan, strict=True):
    put("fan" + n, v, "{:.2f}")

feng = [next((q["corr"] for q in rows("outputs/compare/feng.jsonl")
              if (q["name"], q["plate_samples_per_pixel"], q["picture_samples_per_pixel"], q["levels"]) == ("as_paper", n, 1, None)),
             None) for n in (1, 4)]
have("Feng", None not in feng)
for n, v in zip(("Own", "Fine"), feng, strict=True):
    put("feng" + n, v, "{:.2f}")

# published stacks and two tests of this project's designer
pub = (load("outputs/compare/published.json") or {"points": []})["points"]
get = lambda src: next((q for q in pub if q["source"] == src and q["work"].startswith("Feng")), None)  # noqa: E731
sim, meas = get("text, Fig. 2f"), get("text, Fig. 2g (measured)")
big = next((q for q in pub if q["work"].startswith("Feng") and q["pictures"] == 576 and "corr" in q), None)
for n, q in (("Sim", sim), ("Meas", meas), ("Big", big)):
    put("pub" + n, q and q["corr"], "{:.2f}")
    put("pub" + n + "K", q and q["pictures"])
    put("pub" + n + "Load", q and q["load_cells"], "{:.2f}")
for n, px, k in (("Small", 128, 8), ("Big", 256, 128)):
    q = [x for x in cap if (x["plates"], x["pixels"], x["frames"]) == (3, px, k)]
    put("ours" + n, np.mean([x["corr"] for x in q]) if q else None, "{:.2f}")
    put(f"ours{n}Load", q[0]["load"] if q else None, "{:.2f}")
core = {q["name"]: q for q in rows("outputs/compare/core.jsonl")
        if (q["plate_samples_per_pixel"], q["picture_samples_per_cell"]) == (4, 2)}
for n, k in (("Ours", ""), ("Theirs", "_intensity")):
    a, b = core.get("numbers_30" + k), core.get("letters_144" + k)
    put("loss" + n, a and a["corr"], "{:.2f}")
    put("loss" + n + "Let", b and b["corr"], "{:.3f}")
    put("loss" + n + "Light", b and 100 * b["efficiency"], "{:.1f}")
gap = [F.get((n, 4, 4, avg)) for avg in (False, True) for n in ("half_30_fine_gap0.01", "half_30_fine_light")]
for n, v in zip(("Narrow", "Wide", "NarrowAvg", "WideAvg"), gap, strict=True):
    put("gap" + n, v, "{:.3f}")
have("Pub", None not in (sim, meas, big, *gap) and len(core) >= 4)

# film version and clock drive mechanism
f = load("outputs/diy/verify.json")
put("filmCorr", f["as_designed"]["corr"], "{:.2f}")
put("filmAll", f["all_together"]["corr"], "{:.2f}")
put("filmWorst", f["all_together"]["corr_min"], "{:.2f}")
put("filmLight", f["as_designed"]["light_percent"], "{:.1f}")
put("filmAloneLow", min(f["alone_corr_with_each_digit"][0]), "{:.2f}")
put("filmAloneHigh", max(f["alone_corr_with_each_digit"][0]), "{:.2f}")
w = dict(f["wavefront_rms_waves"])
put("filmWaveHalf", w[0.5]["corr"], "{:.2f}")
h = load("hardware/out/seat_effect.json")
seat = {q[0]: q for q in h["ball_seat_error_um"]} if h and h["plates_version"] == reel["clock"] else {}
have("Seats", 1.0 in seat)
put("seatNone", h["shift_of_one_plate_um"][0][1] if seat else None, "{:.3f}")
put("seatOne", seat[1.0][1] if seat else None, "{:.3f}")
put("seatOneWorst", seat[1.0][3] if seat else None, "{:.3f}")

(HERE / "numbers.tex").write_text("\n".join(out + switches) + "\n")
print(len(out), "numbers,", sum("N/A" in x for x in out), "missing;", *(x.split("\\have")[-1] for x in switches))
sys.exit(0)
