"""Independent check of the published plates.

Written from the spec (DevLog-001) and textbook optics, without reading or importing scripts/core.py.
The design comes only from web/data/<reel>/reel.json and the plate PNGs; the target pictures it is compared with come
from scripts/reels.py. CPU, numpy and scipy, one process, 4 threads.

  uv run python scripts/verify.py clock [--samples 4] [--frames 0] [--converge 3,6]

Method: point samples of the hard-edged relief on a grid finer than the design used (4 per pixel against 2), exact
angular-spectrum gaps on a zero-padded grid, and a direct matrix Fourier transform to the picture window at a
quarter of lambda/D. No periodic far-field grid is involved, so nothing wraps on the wall.
"""

import os

THREADS = 4
for _k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = str(THREADS)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.fft as sf  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POOL = ThreadPoolExecutor(THREADS)
DESIGN_WL = 0.532


def n_silica(wl):
    """Fused silica at 20 C, three-term Sellmeier formula of Malitson, J. Opt. Soc. Am. 55, 1205 (1965); wl in um."""
    b, c = (0.6961663, 0.4079426, 0.8974794), (0.0684043, 0.1162414, 9.896161)
    return float(np.sqrt(1 + sum(bi * wl**2 / (wl**2 - ci**2) for bi, ci in zip(b, c, strict=True))))


def rows(n, fn, step=256):
    """Run fn(slice) over blocks of rows on the thread pool."""
    list(POOL.map(fn, [slice(i, min(i + step, n)) for i in range(0, n, step)]))


class Bench:
    """Coaxial phase plates and gaps followed by a far-field window."""

    def __init__(self, plates, optics, samples=4, wl=DESIGN_WL, over=4, guard=0.5):
        o = optics
        self.P, self.pitch, self.waves = o["pixels"], o["pitch_um"], o["waves"]
        self.s, self.wl, self.gaps = samples, wl, [layers(g, wl) for g in o["gaps"]]
        self.n = self.P * samples
        self.dx = self.pitch / samples
        self.D = self.P * self.pitch
        self.x = (np.arange(self.n) - (self.n - 1) / 2) * self.dx
        self.r2max = (self.D / 2) ** 2
        disc = (self.x[:, None] ** 2 + self.x[None] ** 2) < self.r2max
        self.open = int(disc.sum())
        self.half = np.sqrt(np.maximum(self.r2max - self.x**2, 0))  # half chord of the aperture, per row
        # retardation in waves at 532 nm is a fixed etched depth: depth (n-1) = relief * 0.532
        scale = (DESIGN_WL / wl) * (n_silica(wl) - 1) / (n_silica(DESIGN_WL) - 1)
        self.t = [np.exp(2j * np.pi * scale * self.waves * p.astype("f8") / 256).astype("c8") for p in plates]
        # Guard band: light must not cross the periodic padding from one side of the aperture to the other.
        fmax = 0.5 / self.dx
        self.m = sf.next_fast_len(int(np.ceil(self.n * (1 + guard))))
        self.guard = self.m * self.dx - self.D
        self.walk = max(sum(d * fmax / np.sqrt((nn / wl) ** 2 - fmax**2) for d, nn in g) if fmax < 1 / wl else np.inf
                        for g in self.gaps)
        self.H = {}
        # far-field window, cell centres, in units of design-wavelength lambda/D
        self.over = over
        w, h = int(round(o["win_w"] * over)), int(round(o["win_h"] * over))
        self.u = (np.arange(w) - (w - 1) / 2) / over
        self.v = o["win_cy"] - (np.arange(h) - (h - 1) / 2) / over  # first row is the top of the picture
        k = -2j * np.pi / self.D * DESIGN_WL / wl
        self.Ku = np.exp(k * np.outer(self.x, self.u)).astype("c8")
        self.Kv = np.exp(k * np.outer(self.v, self.x)).astype("c8")

    def apply(self, f, i, theta, shift=(0.0, 0.0)):
        """Multiply the n x n field in place by plate i turned by theta (None = blank glass) and its aperture."""
        c, s, x = np.cos(theta), np.sin(theta), self.x - shift[0]
        t = None if i is None else self.t[i]

        def block(sl):
            for j in range(sl.start, sl.stop):
                y = self.x[j] - shift[1]
                out = np.abs(x) >= np.sqrt(max(self.r2max - y * y, 0))
                if t is not None:
                    col = np.floor((c * x + s * y) / self.pitch + self.P / 2).astype(np.intp)
                    row = np.floor((c * y - s * x) / self.pitch + self.P / 2).astype(np.intp)
                    np.clip(col, 0, self.P - 1, col)
                    np.clip(row, 0, self.P - 1, row)
                    f[j] *= t[row, col]
                f[j, out] = 0

        rows(self.n, block)
        return f

    def transfer(self, g):
        if g not in self.H:
            f2 = sf.fftfreq(self.m, self.dx) ** 2
            h = np.empty((self.m, self.m), "c8")

            def block(sl):
                ph = 0
                for d, nn in self.gaps[g]:
                    k = nn / self.wl
                    q = k * k - f2[sl, None] - f2[None]
                    root = np.sqrt(np.abs(q))
                    # written as a difference of squares to keep the small number accurate
                    ph = ph + d * np.where(q >= 0, -(f2[sl, None] + f2[None]) / (root + k), 1j * root - k)
                h[sl] = np.exp(2j * np.pi * ph)

            rows(self.m, block, 64)
            self.H[g] = h
        return self.H[g]

    def gap(self, f, g):
        if all(d == 0 for d, _ in self.gaps[g]):
            return f
        h, a = self.transfer(g), (self.m - self.n) // 2
        b = np.zeros((self.m, self.m), "c8")
        b[a : a + self.n, a : a + self.n] = f
        b = sf.fft2(b, workers=THREADS, overwrite_x=True)
        rows(self.m, lambda sl: np.multiply(b[sl], h[sl], out=b[sl]))
        b = sf.ifft2(b, workers=THREADS, overwrite_x=True)
        return b[a : a + self.n, a : a + self.n].copy()

    def wall(self, f):
        """Intensity in the window; its sum over the plane at unit spacing is the share of light that passed plate 0."""
        e = self.Kv @ f @ self.Ku
        return (e.real**2 + e.imag**2) / (self.open * float(self.n) ** 2)

    def picture(self, angles, present=None, cache=None):
        """Far field for one set of plate angles. cache keeps the field up to the last gap between calls."""
        present = present or [True] * len(self.t)
        last = len(self.t) - 1
        key = (tuple(present[:last]), tuple(round(float(a), 12) for a, p in zip(angles[:last], present, strict=False)
                                            if p))
        if cache is not None and cache.get("key") == key:
            f = cache["f"].copy()
        else:
            f = np.ones((self.n, self.n), "c8")
            for i in range(last):
                self.apply(f, i if present[i] else None, angles[i])
                f = self.gap(f, i)
            if cache is not None:
                cache["key"], cache["f"] = key, f.copy()
        self.apply(f, last if present[last] else None, angles[last])
        self.exit_share = float(np.vdot(f, f).real / self.open)
        return self.wall(f)


def layers(g, wl):
    """A gap in reel.json, [[thickness um, "air" | "silica"], ...], as [(thickness, index), ...]."""
    index = {"air": 1.0, "silica": n_silica(wl)}
    return [(float(d), index[mat]) for d, mat in g]


def targets(reel, optics, nfr):
    """Target film, (frames, colours, h, w), two pixels per lambda/D: the pictures the design was asked for."""
    from make_reel import spec  # pictures of scripts/reels.py in playing order; nothing else is taken from it

    t = np.asarray(spec(reel)[1], "f4")
    if t.shape[:3] != (nfr, int(optics["win_h"] * 2), int(optics["win_w"] * 2)):
        raise ValueError(f"target film {t.shape} does not fit the published reel")
    return np.moveaxis(t, -1, 1) if t.ndim == 4 else t[:, None]


def resample(img, over, shift=(0, 0)):
    """Target pixels (2 per unit) to cell centres of the simulation (over per unit): pixel j covers [j, j+1]/2."""
    h, w = img.shape
    y = (np.arange(h * over // 2) + 0.5) * 2 / over - 0.5 + shift[1]
    x = (np.arange(w * over // 2) + 0.5) * 2 / over - 0.5 + shift[0]
    return map_coordinates(img, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest").astype("f4")


def cells(a, k):
    h, w = a.shape[-2] // k * k, a.shape[-1] // k * k
    return a[..., :h, :w].reshape(*a.shape[:-2], h // k, k, w // k, k).mean((-3, -1))


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else 0.0


def psnr(a, b):
    return float(10 * np.log10(1 / max(np.mean((a - b) ** 2), 1e-12)))


def gain(a, t):
    return float((a * t).sum() / max((a * a).sum(), 1e-30))


def stats(v):
    v = np.asarray(v, float)
    return {"mean": round(float(v.mean()), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


def unit_rows(a):
    a = a.reshape(len(a), -1).astype("f4")
    a = a - a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-20)


def load(d):
    d = Path(d)
    r = json.loads((d / "reel.json").read_text())
    files = sorted(d.glob("plate*.png"), key=lambda p: int(p.stem[5:]))
    pl = [np.asarray(Image.open(p)) for p in files]
    if any(p.shape != (r["optics"]["pixels"],) * 2 or p.dtype != np.uint8 for p in pl):
        raise ValueError("plate PNGs are not 8-bit grey P x P")
    if len(pl) != len(r["optics"]["gaps"]) + 1 or any(len(a) != len(pl) for a in r["angles"]):
        raise ValueError("plate count, gaps and angles disagree")
    return r, pl


def version_matches(reel, plates):
    """Recompute the published hash from the files actually read; None if the reel carries no version.

    The hash was taken from angles rounded once to 6 decimals, but the file holds them rounded to 7, and rounding twice
    can differ in the last digit. So the angles are also tried snapped to exact multiples of 1/720 turn, provided the
    file agrees with those to its own precision.
    """
    if "version" not in reel:
        return None
    ang = np.asarray(reel["angles"], float)
    snap = np.rint(ang * 720 / (2 * np.pi)) * 2 * np.pi / 720
    tries = [ang] + [snap] * bool(np.abs(snap - ang).max() < 6e-8)
    out = []
    for x in tries:
        h = hashlib.sha256()
        for p in plates:
            h.update(p.tobytes())
        h.update(np.round(x, 6).astype("<f8").tobytes())
        out.append(h.hexdigest()[:16] == reel["version"])
    return any(out)


def combos(n):
    """Every incomplete set of plates: singles, and pairs when there are three."""
    out = [[j == i for j in range(n)] for i in range(n)]
    if n > 2:
        out += [[j != i for j in range(n)] for i in range(n)]
    return out


def name(p):
    return ("plate " if sum(p) == 1 else "plates ") + "+".join(str(i + 1) for i, q in enumerate(p) if q) + " only"


def pick(reel, nfr, want):
    """All frames, or one random frame per equal block; the clock also gets minutes 0 and 59 of every hour."""
    if not want or want >= nfr:
        return list(range(nfr))
    rng = np.random.default_rng(20261224)
    e = np.linspace(0, nfr, want + 1).astype(int)
    out = {int(rng.integers(a, b)) for a, b in zip(e[:-1], e[1:], strict=True)}
    if reel == "clock":
        out |= {m for m in range(nfr) if m % 60 in (0, 59)}
    return sorted(out)


def contact(path, rowsimg, heads, scale_to=170):
    """Rows of grey or RGB pictures (0..1) with a text label per row."""
    f = ImageFont.load_default(12)
    h, w = rowsimg[0][0].shape[:2]
    k = max(scale_to / max(h, w), 0.05)
    W, H = int(w * k), int(h * k)
    lab = 150
    im = Image.new("RGB", (lab + (W + 4) * max(len(r) for r in rowsimg), (H + 4) * len(rowsimg)), (24, 24, 24))
    d = ImageDraw.Draw(im)
    for j, (r, t) in enumerate(zip(rowsimg, heads, strict=True)):
        d.multiline_text((4, j * (H + 4) + 4), t, fill=(220, 220, 220), font=f)
        for i, a in enumerate(r):
            q = Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8")).convert("RGB").resize((W, H), Image.LANCZOS)
            im.paste(q, (lab + i * (W + 4), j * (H + 4)))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reel")
    ap.add_argument("--data", default=None, help="folder with reel.json (default web/data/<reel>)")
    ap.add_argument("--out", default=str(ROOT / "outputs/verify"))
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--frames", type=int, default=0, help="stratified sample of frames, 0 = all")
    ap.add_argument("--part-frames", type=int, default=12, help="frames for the missing-plate tests")
    ap.add_argument("--converge", default="2,3,6", help="other samplings, one frame each")
    a = ap.parse_args()
    t0 = time.time()
    reel, plates = load(a.data or ROOT / "web/data" / a.reel)
    o, ang = reel["optics"], reel["angles"]
    nfr = len(ang)
    cols = o.get("colors_um") or [o["wavelength_um"]]
    tg = targets(a.reel, o, nfr)
    if len(tg) != nfr:
        raise ValueError(f"{len(tg)} target pictures for {nfr} frames")
    over = 4
    white = np.broadcast_to(np.asarray(reel["white"], float).ravel(), (len(cols),))
    fine = lambda k: np.stack([resample(c, over) for c in tg[k]])  # noqa: E731
    tcell = np.stack([np.stack([cells(c, 2) for c in t]) for t in tg])  # one value per lambda/D cell
    benches = [Bench(plates, o, a.samples, wl, over) for wl in cols]
    b0 = benches[0]
    print(f"{a.reel}: {len(plates)} plates {b0.P} px, {nfr} frames, colours {cols}, grid {b0.n} padded {b0.m}, "
          f"guard {b0.guard:.0f} um, largest walk-off {b0.walk:.0f} um", flush=True)
    frames = pick(a.reel, nfr, a.frames)
    caches = [{} for _ in cols]

    def simulate(k, present=None, bs=benches, cs=caches):
        p = np.stack([b.picture(ang[k], present, c) for b, c in zip(bs, cs, strict=True)])
        return p, [float(x.sum() / over**2) for x in p], [b.exit_share for b in bs]

    per, keep, simcells = [], {}, []
    show = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(8, len(frames))).round()]
    for k in frames:
        p, share, exit_ = simulate(k)
        t = fine(k)
        c = cells(p, over)
        disp = np.clip(p / white[:, None, None], 0, 1)
        dc = np.clip(c / white[:, None, None], 0, 1)
        per.append({
            "frame": k, "label": reel["labels"][k] if reel.get("labels") else str(k),
            "corr": [round(corr(x, y), 4) for x, y in zip(p, t, strict=True)],
            "corr_cell": [round(corr(x, y), 4) for x, y in zip(c, tcell[k], strict=True)],
            "psnr_db": round(psnr(disp, t), 2),
            "psnr_unclipped_db": round(psnr(p / white[:, None, None], t), 2),
            "psnr_best_gain_db": round(psnr(np.stack([x * gain(x, y) for x, y in zip(p, t, strict=True)]), t), 2),
            "psnr_cell_db": round(psnr(dc, tcell[k]), 2),
            "light_in_window": [round(s, 5) for s in share],
            "light_leaving_last_plate": [round(e, 4) for e in exit_]})
        simcells.append(c)
        if k in show:
            keep[k] = (disp, t)
        if len(per) in (1, 5) or len(per) % 25 == 0:
            print(f"  {len(per)}/{len(frames)} {time.time() - t0:.0f} s", per[-1]["corr"], per[-1]["psnr_db"],
                  flush=True)

    res = {
        "version": reel.get("version"), "version_recomputed_equal": version_matches(reel, plates),
        "reel": a.reel, "generated": time.strftime("%Y-%m-%d %H:%M"), "code": "scripts/verify.py",
        "samples_per_pixel": a.samples, "sample_um": b0.dx, "grid": b0.n, "padded_grid": b0.m,
        "guard_um": round(b0.guard, 1), "largest_walkoff_um": round(b0.walk, 1),
        "wall_step_lambda_over_D": 1 / over, "precision": "complex64 fields, float64 phases",
        "wavelengths_um": cols, "frames_total": nfr, "frames_checked": len(per),
        "summary": {"corr": stats([x["corr"] for x in per]), "corr_cell": stats([x["corr_cell"] for x in per]),
                    **{q: stats([x[q] for x in per]) for q in ("psnr_db", "psnr_unclipped_db", "psnr_best_gain_db",
                                                               "psnr_cell_db",
                                                               "light_in_window", "light_leaving_last_plate")}},
        "notes": {"corr": "Pearson correlation, wall sampled every quarter lambda/D; the target, two pixels per unit, "
                          "is interpolated linearly, which favours smooth pictures slightly over the published metric",
                  "corr_cell": "same after averaging over cells of one lambda/D",
                  "psnr_db": "display value intensity/white clipped to 0..1, against the target",
                  "psnr_unclipped_db": "same without the clip; comparable to the published metric",
                  "psnr_best_gain_db": "one free brightness factor per picture, no clipping",
                  "light_in_window": "share of the light that passed the first aperture"}}

    # Does the simulated picture sit where the target says? Peak of the correlation against a trial shift.
    k = frames[len(frames) // 2]
    p = simulate(k)[0]
    best = max((corr(p[0], resample(tg[k][0], over, (sx * 2, sy * 2))), sx, sy)
               for sx in np.arange(-0.75, 0.76, 0.125) for sy in np.arange(-0.75, 0.76, 0.125))
    # x and y are in lambda/D; a positive y shift of the target sampling moves the sampling point down the picture
    res["registration"] = {"frame": k, "best_shift_right": float(-best[1]), "best_shift_up": float(best[2]),
                           "corr_at_best": round(best[0], 4), "unit": "lambda/D"}

    # Frame identification: which of all target pictures does each simulated picture resemble most?
    T = unit_rows(tcell)
    S = unit_rows(np.stack(simcells))
    C = S @ T.T
    guess = C.argmax(1)
    # a film may show the same picture twice; reading either is right
    twin = np.array([[np.array_equal(x, y) for x in tcell] for y in tcell])
    own = C[np.arange(len(frames)), frames]
    rest = C.copy()
    rest[twin[frames]] = -1
    wrong = [{"shown": per[i]["label"], "read_as": reel["labels"][int(g)] if reel.get("labels") else int(g)}
             for i, (g, k) in enumerate(zip(guess, frames, strict=True)) if not twin[g, k]]
    res["identification"] = {"tested": len(frames), "candidates": nfr, "correct": len(frames) - len(wrong),
                             "wrong": wrong[:40], "smallest_margin": round(float((own - rest.max(1)).min()), 4)}
    print("  identified", res["identification"]["correct"], "of", len(frames), flush=True)

    # Missing plates: blank glass in place of the others. Compared with every target picture, not only its own.
    ctl = T @ T.T
    np.fill_diagonal(ctl, np.nan)
    res["control"] = {"target_vs_other_targets": stats(ctl[~np.isnan(ctl)]),
                      "mean_target_vs_targets": stats(T @ unit_rows(tcell.mean(0)[None])[0])}
    res["missing_plates"], alone_rows = [], []
    pf = sorted({frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(a.part_frames, len(frames))).round()})
    film = unit_rows(tcell - tcell.mean(0))  # what changes from frame to frame
    for pr in combos(len(plates)):
        cs = [{} for _ in cols]
        sim, share, pic = [], [], {}
        for k in pf:
            p, s, _ = simulate(k, pr, benches, cs)
            sim.append(cells(p, over))
            share.append(s)
            if len(pic) < 8:
                pic[k] = p
        U = unit_rows(np.stack(sim))
        q = U @ T.T
        full = np.stack([simcells[frames.index(k)] for k in pf])
        same = (U * unit_rows(full)).sum(1)
        res["missing_plates"].append({
            "present": name(pr), "frames": len(pf), "corr_own_frame": stats([q[i, k] for i, k in enumerate(pf)]),
            "corr_any_frame": stats(q), "corr_with_changing_part": stats(U @ film.T),
            "corr_with_average_picture": stats(U @ unit_rows(tcell.mean(0)[None])[0]),
            "corr_with_full_stack_picture": stats(same), "identified": int(twin[q.argmax(1), pf].sum()),
            "light_in_window": stats(share)})
        # stretched to its own mean brightness so that structure is visible
        alone_rows.append(([np.moveaxis(np.clip(x / (4 * max(x.mean(), 1e-30)), 0, 1), 0, -1).squeeze()
                            for x in pic.values()], name(pr)))
        print("  ", res["missing_plates"][-1], flush=True)

    # Convergence with sampling, one frame
    res["convergence"] = []
    k, ref = frames[len(frames) // 2], simcells[len(frames) // 2]
    del benches[1:], caches[:]
    b0.H.clear()
    for s in [int(x) for x in a.converge.split(",") if x]:
        b = Bench(plates, o, s, cols[0], over)
        p = b.picture(ang[k])
        c = cells(p, over)
        res["convergence"].append({
            "samples_per_pixel": s, "frame": k, "corr": round(corr(p, fine(k)[0]), 4),
            "psnr_db": round(psnr(np.clip(p / white[0], 0, 1), fine(k)[0]), 2),
            "light_in_window": round(float(p.sum() / over**2), 5),
            "corr_with_main_run": round(corr(c, ref[0]), 5),
            "rms_difference_from_main_run": round(float(np.linalg.norm(c - ref[0]) / np.linalg.norm(ref[0])), 4)})
        print("  ", res["convergence"][-1], flush=True)
        del b
    res["published_metrics"] = reel.get("metrics")
    res["runtime_s"] = round(time.time() - t0, 1)
    res["peak_memory_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)
    res["frames"] = per
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.reel}.json").write_text(json.dumps(res, indent=1))
    pic = lambda x: np.moveaxis(x, 0, -1).squeeze()  # noqa: E731
    heads = ["target", f"simulated\n{a.samples} samples/pixel\nall plates"]
    heads += [t.replace(" only", "\nonly, contrast\nstretched") for _, t in alone_rows]
    contact(out / f"{a.reel}.png",
            [[pic(keep[k][1]) for k in show], [pic(keep[k][0]) for k in show]] + [r for r, _ in alone_rows], heads)
    print(json.dumps(res["summary"]), res["registration"], res["runtime_s"], "s", res["peak_memory_gb"], "GB")


if __name__ == "__main__":
    main()
