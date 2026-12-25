"""Tables and figures: measured against predicted. Writes summary.json and PNGs. uv run python scripts/theory_plot.py"""

import json

import matplotlib
import numpy as np
from theory_angle import gamma
from theory_lib import OUT, rows
from theory_predict import KEY

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
        "axes.grid": True,
        "font.size": 10,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)
COL = {1: "#e0a03c", 2: "#4fb0d8", 3: "#c77dd6"}
pred = {(*(r[q] for q in KEY), r["budget"]): r for r in rows("predict.jsonl")}
pts = []
for r in rows("sweep.jsonl"):
    if r["iters"] == 2000 or r["smooth"] != 0.4:
        continue
    k = tuple(r[q] for q in KEY)
    if (*k, "count") not in pred:
        continue
    c, w = pred[(*k, "count")], pred[(*k, "width")]
    kind = (
        "unrelated"
        if r["target"] == "blobs"
        else "bright"
        if r["target"] == "bright"
        else ("letters, unrelated beams" if r.get("scramble") else "letters")
    )
    pts.append(
        dict(
            kind=kind,
            scramble=r.get("scramble", 0),
            free_plates=r["plates"] - r["frozen"],
            over=r["over"],
            p=r["p"],
            eta=r["eta"],
            frames=r["frames"],
            seed=r["seed"],
            load=r["load"],
            corr=r["corr"],
            loss=r["loss"],
            eta_got=r["eta_got"],
            corr_pred=c["corr"],
            loss_pred=c["loss"],
            eta_pred=c["eta_got"],
            loss_bound=w["loss"],
            corr_bound=w["corr"],
        )
    )


def err(sel):
    if not sel:
        return None
    a = np.array([[q["corr"] - q["corr_pred"], q["loss"] - q["loss_pred"]] for q in sel])
    return dict(
        points=len(sel),
        corr_mean_abs=float(abs(a[:, 0]).mean()),
        corr_max_abs=float(abs(a[:, 0]).max()),
        corr_bias=float(a[:, 0].mean()),
        loss_mean_abs=float(abs(a[:, 1]).mean()),
        loss_max_abs=float(abs(a[:, 1]).max()),
        loss_below_bound=int(sum(q["loss"] < q["loss_bound"] for q in sel)),
    )


groups = {}
for kind in ("unrelated", "letters, unrelated beams", "letters", "bright"):
    for over in (2, 1):
        s = [q for q in pts if q["kind"] == kind and q["over"] == over]
        if s:
            groups[f"{kind}, {over} wall samples per unit"] = err(s)
            if over == 2:
                groups[f"{kind}, 2 wall samples per unit, load up to 1"] = err([q for q in s if q["load"] <= 1])
                groups[f"{kind}, 2 wall samples per unit, load above 1"] = err([q for q in s if q["load"] > 1])
(OUT / "summary.json").write_text(json.dumps(dict(errors=groups, points=pts), indent=1))
for k, v in groups.items():
    print(k, {a: round(b, 3) for a, b in v.items()} if v else None)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
for A, kinds in ((ax[0], ("unrelated", "letters, unrelated beams")), (ax[1], ("letters",))):
    for L in (1, 2, 3):
        s = sorted(
            (
                q
                for q in pts
                if q["kind"] in kinds
                and q["over"] == 2
                and q["p"] == 64
                and q["eta"] == 0.05
                and q["free_plates"] == L
                and q["kind"] == kinds[0]
            ),
            key=lambda q: q["load"],
        )
        if not s:
            continue
        x = [q["load"] for q in s]
        A.plot(
            x, [q["corr_pred"] for q in s], "-", color=COL[L], lw=1.5, label=f"{L} free plate{'s' * (L > 1)}, theory"
        )
        A.plot(x, [q["corr"] for q in s], "o", color=COL[L], ms=5, label=f"{L} free plate{'s' * (L > 1)}, designed")
    A.set(
        xscale="log",
        ylim=(0, 1.02),
        xlabel="load K S / (L P$^2$ π/4)",
        ylabel="picture correlation, " + ("random shapes" if A is ax[0] else "two-letter pictures"),
    )
st = next(r for r in rows("static.jsonl") if r["target"] == "glyphs" and r["frames"] == 64)["corr"]
ax[1].axhline(st, color="#8a9098", ls=":", lw=1.2, label="one still picture (mean of the set)")
for A in ax:
    A.legend(loc="lower left")
fig.savefig(OUT / "corr_vs_load.png", dpi=160)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
for A, q1, q2 in ((ax[0], "corr", "corr_pred"), (ax[1], "loss", "loss_pred")):
    for kind, m, col in (
        ("unrelated", "o", "#4fb0d8"),
        ("letters, unrelated beams", "s", "#7bc47f"),
        ("letters", "^", "#e0a03c"),
    ):
        s = [q for q in pts if q["kind"] == kind and q["over"] == 2]
        A.plot(
            [q[q2] for q in s],
            [q[q1] for q in s],
            m,
            color=col,
            ms=5,
            mfc="none",
            label=kind.replace("unrelated", "random shapes") if kind == "unrelated" else kind,
        )
    lim = (0, 1.02) if q1 == "corr" else (0.008, 1.5)
    A.plot(lim, lim, color="#8a9098", lw=1)
    n = "picture correlation" if q1 == "corr" else "relative amplitude error"
    A.set(xlim=lim, ylim=lim, xlabel=f"predicted {n}", ylabel=f"designed {n}")
    if q1 == "loss":
        A.set(xscale="log", yscale="log")
    A.legend()
fig.savefig(OUT / "measured_vs_predicted.png", dpi=160)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
a = np.linspace(0, 6, 121)
ax[0].plot(a, gamma(a), color="#8a9098", label="theory, whole wall")
for p, col in ((64, "#4fb0d8"), (128, "#e0a03c")):
    s = [r for r in rows("angle_corr.jsonl") if r["p"] == p]
    x = [r["a"] for r in s]
    ax[0].plot(x, [r["theory_window"] for r in s], "-", color=col, label=f"theory, picture window, {p} px")
    ax[0].plot(x, [r["field"] for r in s], "o", color=col, mfc="none", label=f"simulated, {p} px")
ax[0].set(xlabel="turn, in pixels of motion at the rim", ylabel="field correlation after the turn")
for eta, col in ((0.05, "#4fb0d8"), (0.2, "#c77dd6")):
    s = [r for r in rows("angle_design.jsonl") if r["eta"] == eta]
    ax[1].plot(
        [r["a"] for r in s],
        [r["distinct"] for r in s],
        "o-",
        color=col,
        mfc="none",
        label=f"four pictures, {eta:.0%} of the light",
    )
ax[1].set(
    xscale="log",
    ylim=(0, 1),
    xlabel="turn between pictures, in pixels of motion at the rim",
    ylabel="correlation after removing the mean picture",
)
for A in ax:
    A.legend()
fig.savefig(OUT / "angle.png", dpi=160)
