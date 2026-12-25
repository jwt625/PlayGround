"""Figures for the write-up, drawn only from files in outputs/, web/data/ and paper/data/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper/fig"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "font.family": "sans-serif", "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "legend.frameon": False, "legend.fontsize": 6.8,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.1})
COL_W, FULL_W = 3.4, 7.05  # inches, one and two columns
BLUE, ORANGE, GREEN, GREY = "#257de0", "#e76624", "#00906f", "#666666"
C = {1: GREEN, 2: BLUE, 3: ORANGE}
NAME = {"clock": "Clock", "horse": "Horse", "earth": "Earth", "snow": "Snow"}
COL = {"clock": BLUE, "horse": ORANGE, "earth": GREEN, "snow": "#9a5fc0"}
STYLE = {"clock": "-", "horse": "--", "earth": "-.", "snow": ":"}


def lines(p):
    f = ROOT / p
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def reel(name):
    return json.loads((ROOT / f"web/data/{name}/reel.json").read_text())


def plain_log(ax, x=None, y=None):
    for axis, ticks in ((ax.xaxis, x), (ax.yaxis, y)):
        if ticks is not None:
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())


def layout():
    """Light path of the clock, one corner of each plate, and plate angle against time for both drives."""
    fig = plt.figure(figsize=(FULL_W, 2.05))
    ax = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    ax.set(xlim=(0, 47), ylim=(0, 20.5))
    ax.axis("off")
    beam = "#2a9d3a"
    ax.add_patch(Rectangle((1, 7.5), 30.5, 6, color=beam, alpha=0.16, lw=0))
    ax.add_patch(Polygon([(31.5, 7.5), (31.5, 13.5), (43.5, 16.6), (43.5, 12.6)], color=beam, alpha=0.16, lw=0))
    ax.annotate("", (5.4, 10.5), (1.2, 10.5), arrowprops=dict(arrowstyle="->", color=beam, lw=1))
    ax.text(3.2, 5.4, "laser\n532 nm", ha="center", va="top", fontsize=6.8)
    rng = np.random.default_rng(1)
    glass = dict(facecolor="#cfe3f3", edgecolor="#4a6a85", lw=0.6)
    for x0, side in ((7.5, 1), (13.7, -1), (19.9, -1)):  # relief on the exit face, then on two entry faces
        w = 4.4
        face = x0 + w if side > 0 else x0
        y = np.linspace(4.5, 16.5, 25)
        d = np.repeat(rng.random(24) * 0.9, 2)
        yy = np.repeat(y, 2)[1:-1]
        back = x0 if side > 0 else x0 + w
        ax.add_patch(Polygon([(back, 4.5), *zip(face - side * d, yy, strict=True), (back, 16.5)], **glass))
    for x, s in ((9.7, "fixed"), (15.9, "hour"), (22.1, "minute")):
        ax.text(x, 18.9, s, ha="center", va="center", fontsize=7)
    ax.text(11.6, 3.4, "50 µm\nair", ha="center", va="top", fontsize=6.5)
    ax.text(20.2, 3.4, "0.5 mm glass\n+ 50 µm air", ha="center", va="top", fontsize=6.5)
    ax.annotate("", (28.6, 13.5), (28.6, 7.5), arrowprops=dict(arrowstyle="<->", lw=0.6, color="k"))
    ax.text(28.0, 10.5, "4.1 mm", ha="right", va="center", fontsize=6.5, rotation=90)
    t = np.linspace(-1, 1, 30)
    ax.add_patch(Polygon(np.r_[np.c_[31.5 + 0.8 * (1 - t**2), 10.5 + 5 * t], np.c_[31.5 - 0.8 * (1 - t**2), 10.5 - 5 * t]], **glass))
    ax.text(31.5, 4.6, "lens", ha="center", va="top", fontsize=6.8)
    ax.plot([43.5, 43.5], [2.5, 18], color="k", lw=1.6)
    ax.plot([43.5], [10.5], "o", ms=3, color=beam)
    ax.plot([43.5, 43.5], [12.6, 16.6], color=beam, lw=3)
    ax.text(42.7, 10.2, "undiffracted\nspot", ha="right", va="top", fontsize=6.5)
    ax.text(42.4, 17.8, "picture", ha="right", va="center", fontsize=6.8)
    ax.text(45.6, 10.5, "wall", ha="center", va="center", fontsize=6.8, rotation=90)
    ax.text(0.4, 19.4, "(a)", fontsize=8)

    side = 0.62
    for q, lab in enumerate(("fixed", "hour", "minute")):
        a = fig.add_axes([0.505 + 0.0, 0.70 - 0.31 * q, side * 0.30 * 2.05 / FULL_W * 1.55, side * 0.30 * 1.55])
        im = np.asarray(Image.open(ROOT / f"web/data/clock/plate{q}.png"))[496:528, 496:528]
        a.imshow(im, cmap="gray", vmin=0, vmax=240, interpolation="nearest")
        a.set(xticks=[], yticks=[])
        a.set_ylabel(lab, fontsize=6.8, labelpad=2)
        if q == 0:
            fig.text(0.476, 0.945, "(b)", fontsize=8, va="center")
    m = np.arange(0, 181)
    b = fig.add_axes([0.675, 0.19, 0.3, 0.73])
    b.step(m, m * 6 % 360, where="post", color="#bbbbbb", lw=0.7, label="minute plate")
    b.plot(m, m * 0.5, color=ORANGE, lw=1.2, ls="--", label="hour plate, steady 12:1")
    b.step(m, m // 60 * 30, where="post", color=BLUE, lw=1.4, label="hour plate, jumping")
    b.set(xlim=(0, 180), ylim=(0, 540), xlabel="Time (h:mm)", ylabel="Plate angle (degrees)", yticks=[0, 90, 180, 270, 360],
          xticks=[0, 60, 120, 180], xticklabels=["12:00", "1:00", "2:00", "3:00"])
    b.legend(loc="upper left", fontsize=6.5, borderaxespad=0.2, labelspacing=0.25)
    fig.text(0.603, 0.945, "(c)", fontsize=8, va="center")
    fig.savefig(FIG / "layout.pdf", dpi=300)


def capacity():
    rows = [r for r in lines("outputs/study/capacity.jsonl") if r["frames"] > 1]
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.35), sharey=True)
    mark = {128: "o", 256: "s", 512: "^"}
    for pl, px in sorted({(r["plates"], r["pixels"]) for r in rows}):
        by = {}
        for r in rows:
            if (r["plates"], r["pixels"]) == (pl, px):
                by.setdefault(r["frames"], []).append(r)
        k = sorted(by)
        y = [np.mean([r["corr_specific"] for r in by[q]]) for q in k]
        for a, x in ((ax[0], k), (ax[1], [by[q][0]["load"] for q in k])):
            a.plot(x, y, marker=mark[px], ms=3.5, lw=1, color=C[pl], mfc="w" if px == 128 else C[pl],
                   label=f"{pl} plates, {px} px")
    ax[0].set(xscale="log", xlabel="Pictures stored", ylabel="Correlation, specific part", ylim=(0, 1))
    ax[1].set(xscale="log", xlabel="Picture samples per plate pixel")
    plain_log(ax[0], [2, 8, 32, 128, 512])
    plain_log(ax[1], [0.01, 0.03, 0.1, 0.3, 1, 3])
    ax[1].legend(loc="lower left")
    for a in ax:
        a.grid(lw=0.3, alpha=0.5)
    fig.tight_layout(pad=0.3, w_pad=1)
    fig.savefig(FIG / "capacity.pdf")


def theory():
    """Left: error against load for random shapes. Right: designed against predicted error, all pictures."""
    pts = json.loads((ROOT / "outputs/theory/summary.json").read_text())["points"]
    cl = json.loads((ROOT / "outputs/theory/closed.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.75))
    mark = {1: "o", 2: "s", 3: "^"}
    for n in (1, 2, 3):
        s = [p for p in pts if p["kind"] == "unrelated" and (p["over"], p["p"], p["eta"], p["free_plates"]) == (2, 64, 0.05, n)]
        s.sort(key=lambda p: p["load"])
        by = {p["load"]: p["loss_pred"] for p in s}
        ax[0].plot(list(by), list(by.values()), color=C[n], lw=1)
        ax[0].plot([p["load"] for p in s], [p["loss"] for p in s], mark[n], ms=4, mfc="w", mew=0.9, color=C[n],
                   label=f"{n} plate{'s' * (n > 1)}, half-unit samples")
    one = [p for p in cl["points"] if p["over"] == 1]
    x = np.geomspace(0.1, 20, 400)
    q, a = one[0]["q"], cl["a"]["blobs"]
    y = np.maximum(0, np.sqrt(1 + q - a * np.sqrt(np.pi * q)) - np.sqrt(2 * q / (np.pi * x))) ** 2
    ax[0].plot(x[y > 0], y[y > 0], "k--", lw=1)
    ax[0].plot([p["load"] for p in one], [p["loss"] for p in one], "D", ms=3.6, color="k", label="2 plates, unit samples")
    ax[0].set(xscale="log", yscale="log", xlim=(0.13, 15), ylim=(4e-4, 1.2), xlabel="Picture samples per plate pixel",
              ylabel="Relative amplitude error")
    plain_log(ax[0], [0.2, 0.5, 1, 2, 5, 10])
    ax[0].legend(loc="lower right", handletextpad=0.2)
    for kind, m, c, lab in (("letters", "^", ORANGE, "letter pairs"), ("unrelated", "o", BLUE, "random shapes"),
                            ("letters, unrelated beams", "s", GREEN, "letter pairs, unrelated beams")):
        s = [p for p in pts if p["kind"] == kind and p["over"] == 2]
        ax[1].plot([p["loss_pred"] for p in s], [p["loss"] for p in s], m, ms=3.6, mfc="none", mew=0.8, color=c, label=lab)
    ax[1].plot([5e-3, 5], [5e-3, 5], color=GREY, lw=0.8)
    ax[1].set(xscale="log", yscale="log", xlim=(0.009, 5), ylim=(0.009, 1.3), xlabel="Predicted error", ylabel="Error of the design")
    plain_log(ax[1], [0.01, 0.1, 1], [0.01, 0.1, 1])
    ax[1].legend(loc="lower right", handletextpad=0.2)
    for a, t in zip(ax, ("(a)", "(b)"), strict=True):
        a.grid(lw=0.3, alpha=0.5)
        a.text(0.02, 0.97, t, transform=a.transAxes, va="top")
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(FIG / "theory.pdf")


def staircase():
    rows = lines("paper/data/staircase.jsonl")
    if len(rows) < 32:
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.15))
    for eta, m in ((0.05, "o"), (0.2, "s")):
        for mov, c in ((False, ORANGE), (True, BLUE)):
            s = {}
            for r in rows:
                if (r["eta"], r["moving_grid"]) == (eta, mov):
                    s.setdefault(r["score_samples_per_pixel"], []).append(r["psnr_db"])
            ax.plot(list(s), [np.mean(v) for v in s.values()], marker=m, ms=3.8, color=c, ls="-" if mov else "--",
                    mfc=c if eta == 0.05 else "w", label=f"{'moving' if mov else 'fixed'} grid, {100 * eta:.0f}% light")
    ax.set(xscale="log", xlabel="Samples per plate pixel when scored", ylabel="PSNR (dB)")
    ax.minorticks_off()
    plain_log(ax, [2, 3, 4, 8])
    ax.grid(lw=0.3, alpha=0.5)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.32 * (hi - lo), hi)
    ax.legend(ncol=2, loc="lower center", columnspacing=1)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "staircase.pdf")


def tolerance():
    lab = {"shift_um": "Sideways shift (µm)", "rotation_mrad": "Rotation (mrad)", "extra_gap_um": "Gap error (µm)",
           "etch_depth_percent": "Etch depth error (%)", "wavelength_nm": "Wavelength error (nm)"}
    fig, ax = plt.subplots(1, 5, figsize=(FULL_W, 1.7), sharey=True)
    for a, (k, t) in zip(ax, lab.items(), strict=True):
        for r in NAME:
            f = ROOT / f"outputs/study/tolerance_{r}.json"
            if f.exists() and k in (d := json.loads(f.read_text())) and d.get("version") == reel(r)["version"]:
                a.plot(*zip(*d[k], strict=True), lw=1.1, ls=STYLE[r], color=COL[r], label=NAME[r])
        a.set_xlabel(t, fontsize=7.5)
        a.grid(lw=0.3, alpha=0.5)
        a.set_ylim(0, 1.02)
    ax[0].set_ylabel("Correlation")
    ax[2].legend(loc="lower center", fontsize=6.5, handlelength=2.4)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    fig.savefig(FIG / "tolerance.pdf")


def pictures(name, cols=6):
    """Simulated wall pictures from the published plates, at 4 samples per plate pixel."""
    z = np.load(ROOT / f"tmp/ref/{name}/ref.npz")
    i = np.clip(z["intensity"][:cols] / reel(name)["white"], 0, 1) ** (1 / 2.2)
    row = np.concatenate([np.pad(a, ((0, 0), (0, 6), (0, 0)), constant_values=1) for a in i], 1)
    row = np.repeat(row, 3, 2) if row.shape[2] == 1 else row
    Image.fromarray((row * 255).astype("uint8")).save(FIG / f"{name}.png")


if __name__ == "__main__":
    for r in NAME:
        if (ROOT / f"tmp/ref/{r}/ref.npz").exists() and (ROOT / f"web/data/{r}/reel.json").exists():
            pictures(r)
        else:
            print(f"{r}: picture row NOT redrawn, tmp/ref is missing (made by scripts/export_web.py); old file kept")
    layout()
    capacity()
    theory()
    staircase()
    tolerance()
    print(sorted(p.name for p in FIG.iterdir()))
