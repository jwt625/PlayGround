"""Published pictures-per-plate results on this project's load axis. Writes published.json and load.png.

Load = pictures x picture cells / plate pixels. A cell is one resolvable spot, wavelength x distance / plate width.
Values marked fig are read off the printed curve by eye, about +-0.2 dB or +-0.005.
"""

import json
import math

import matplotlib
import numpy as np
from compare_fan import numbers
from compare_feng import OUT, letters

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"Feng et al. 2026": "#3987e5", "Fan et al. 2024": "#d95926", "This project": "#199e70"}


def feng(width, fov, k, d3_cm, src, **q):
    """Distances scale with the layer width, as the paper states."""
    cells = [fov * 9 / (0.532 * d * 1e4 * width / 400 / (width * 9)) for d in d3_cm]
    s = float(np.mean(np.square(cells)))
    return dict(
        work="Feng et al. 2026",
        layers=3,
        pixels=width,
        pictures=k,
        picture_px=fov,
        cells_across=[round(min(cells), 1), round(max(cells), 1)],
        load_cells=k * s / (3 * width**2),
        load_px=k * fov**2 / (3 * width**2),
        source=src,
        **q,
    )


def fan(k, corr, src):
    area = math.pi / 4 * 512**2
    cells = 200 * 1.25 / (0.532 * 1000 / 640)  # assumes 532 nm and an output plane at 1000 um
    return dict(
        work="Fan et al. 2024",
        layers=2,
        pixels=512,
        pictures=k,
        picture_px=200,
        cells_across=[round(cells, 1)] * 2,
        load_cells=k * cells**2 / (2 * area),
        load_px=k * 200**2 / (2 * area),
        corr=corr,
        source=src,
        cells_assumed=True,
    )


pub = [
    feng(400, 200, 144, (30, 32, 34), "text, Fig. 2f", psnr_db=23.2, corr=0.99, light=0.045),
    feng(400, 200, 144, (30, 32, 34), "text, Fig. 2g (measured)", psnr_db=18.6, corr=0.91, light=None),
]
every = (24, 26, 28, 30, 32, 34)
# which spacings the 36 to 468 picture sets use is not printed: all six assumed
for k, p, c in (
    (36, 29.7, 0.998),
    (144, 23.1, 0.987),
    (252, 20.5, 0.967),
    (360, 18.4, 0.943),
    (468, 17.2, 0.916),
    (576, 16.5, 0.892),
):
    pub.append(feng(400, 200, k, every, "Fig. 5b", psnr_db=p, corr=c, light=0.045))
for w, k in ((200, 80), (300, 116), (400, 160), (500, 208), (600, 256)):
    pub.append(feng(w, 200, k, every, "Fig. 5e", psnr_db=23.0, light=0.045))
for w, f in ((200, 106), (300, 164), (400, 220), (500, 290), (600, 366)):
    pub.append(feng(w, f, 144, every, "Fig. 5c", psnr_db=23.0, light=0.045))
for k, c in (
    (1, 1.0),
    (10, 0.975),
    (20, 0.91),
    (30, 0.85),
    (40, 0.855),
    (50, 0.855),
    (60, 0.85),
    (70, 0.835),
    (80, 0.82),
    (90, 0.81),
    (100, 0.80),
):
    pub.append(fan(k, c, "Fig. 3c"))


def floor(t):
    """Correlation of the average picture with each picture: what a still image would score."""
    a = t.mean(0)
    a, b = a - a.mean(), t - t.mean((1, 2), keepdim=True)
    return ((a * b).sum((1, 2)) / (a.norm() * b.flatten(1).norm(dim=1))).mean().item()


still = {
    "letters, 144": floor(letters(144, 200)),
    "letters, 576": floor(letters(576, 200)),
    "numbers, 30": floor(numbers(30, 200)),
    "numbers, 100": floor(numbers(100, 200)),
}
(OUT / "published.json").write_text(
    json.dumps({"points": pub, "still_picture_correlation_of_our_test_sets": still}, indent=1)
)

cap = OUT.parent / "study/capacity.jsonl"
cap = [json.loads(x) for x in cap.read_text().splitlines()] if cap.exists() else []
plt.rcParams.update(
    {
        "figure.facecolor": "#101214",
        "axes.facecolor": "#101214",
        "savefig.facecolor": "#101214",
        "text.color": "#d8dadd",
        "axes.labelcolor": "#d8dadd",
        "xtick.color": "#a9adb3",
        "ytick.color": "#a9adb3",
        "axes.edgecolor": "#5a5f66",
        "grid.color": "#2a2e33",
        "font.size": 10,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)
fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
kw = dict(ms=7, lw=1.6, mec="#101214", mew=1)
q = [r for r in pub if r["source"] == "Fig. 5b"]
ax.plot(
    [r["load_cells"] for r in q],
    [r["corr"] for r in q],
    "o-",
    c=COL["Feng et al. 2026"],
    label="Feng et al. 2026, 3 layers, simulated",
    **kw,
)
ax.plot(
    pub[1]["load_cells"],
    pub[1]["corr"],
    "D",
    c=COL["Feng et al. 2026"],
    label="Feng et al. 2026, 144 pictures, measured",
    **kw,
)
q = [r for r in pub if r["work"].startswith("Fan")]
ax.plot(
    [r["load_px"] for r in q],
    [r["corr"] for r in q],
    "o-",
    c=COL["Fan et al. 2024"],
    label="Fan et al. 2024, 2 layers, simulated (load from picture pixels)",
    **kw,
)
for (p, n), mk in zip(sorted({(r["pixels"], r["plates"]) for r in cap}), "s^vPX*<>", strict=False):
    q = sorted((r for r in cap if (r["pixels"], r["plates"]) == (p, n) and r["seed"] == 0), key=lambda r: r["load"])
    ax.plot(
        [r["load"] for r in q],
        [r["corr"] for r in q],
        mk + "--",
        c=COL["This project"],
        label=f"This project, {n} plates, {p} px, letters",
        **kw,
    )
ax.axhline(still["letters, 144"], color="#a9adb3", lw=1.2, ls=":", label="One still average picture, letters")
ax.set(
    xscale="log",
    xlabel="Load: pictures x resolvable picture cells / plate pixels",
    ylabel="Correlation with the target",
    ylim=(0, 1.02),
)
ax.grid(True)
ax.legend(loc="lower left")
fig.savefig(OUT / "load.png", dpi=150)

for r in pub:
    print({a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()})
print({a: round(b, 3) for a, b in still.items()}, "capacity points", len(cap))
