# ruff: noqa: E402 (thread limits must be set before numpy loads)
"""Sceptical review of the film version. Reads only the Gerber file, numpy on the CPU, own parser and own far field.

  uv run python scripts/diy_review.py check    orientation and assembly mistakes, check.json, orientation.png
  uv run python scripts/diy_review.py stress   beam shape, waviness, reflections, gap, stress.json, stress.png
  uv run python scripts/diy_review.py mixture  random first tries, mixture.json, mixture.png
  uv run python scripts/diy_review.py cell     extra test pieces as Gerber, with readback, cell.json, cell_preview.png
All coordinates: x right, y up, seen by somebody at the laser looking at the wall.
"""

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "3"
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs/diy/print/two_film_sheet.gbr"
OUT = ROOT / "outputs/diy/review"
WL = 0.650  # um
W = 3072.0  # um, window
DX = 4.0  # um, sampling step
N = 768


# ---------------------------------------------------------------- Gerber
def parse(path):
    """List of (polarity, kind, data) in um. kind: flash (shape, sizes, x, y), circle line (x, y, r, w), region."""
    ap, ops, pol, cur, pos = {}, [], "D", None, (0.0, 0.0)
    region, poly = False, []
    for raw in path.read_text().split("\n"):
        s = raw.strip()
        if s.startswith("%AD"):
            m = re.match(r"%ADD(\d+)([CR]),([\d.X]+)\*%", s)
            ap[int(m[1])] = (m[2], [float(v) * 1000 for v in m[3].split("X")])
        elif s.startswith("%LP"):
            pol = s[3]
        elif s.startswith("%FS"):
            assert s == "%FSLAX46Y46*%"
        elif s.startswith("%MO"):
            assert s == "%MOMM*%"
        elif s == "G36*":
            region, poly = True, []
        elif s == "G37*":
            ops.append((pol, "region", np.array(poly)))
            region = False
        elif re.fullmatch(r"D\d\d+\*", s):
            cur = ap[int(s[1:-1])]
        elif s.startswith("X"):
            m = re.fullmatch(r"X(-?\d+)Y(-?\d+)(?:I(-?\d+)J(-?\d+))?D0([123])\*", s)
            x, y = int(m[1]) / 1000, int(m[2]) / 1000
            if region:
                poly.append((x, y))
            elif m[5] == "3":
                ops.append((pol, "flash", (cur[0], cur[1], x, y)))
            elif m[5] == "1":
                assert m[3] is not None and (x, y) == pos, "only full circles are expected outside regions"
                i, j = int(m[3]) / 1000, int(m[4]) / 1000
                ops.append((pol, "circle", (x + i, y + j, math.hypot(i, j), cur[1][0])))
            pos = (x, y)
        else:
            assert s == "" or s[:2] in ("G0", "G7", "M0", "%T"), s
    return ops


def paint(ops, cx, cy, half, step):
    """Opaque map on square cells of size step around (cx, cy); a cell takes the value at its centre."""
    n = round(2 * half / step)
    c = (np.arange(n) + 0.5) * step - half
    img = np.zeros((n, n), bool)
    for pol, kind, d in ops:
        v = pol == "D"
        if kind == "region":
            b = (*d.min(0), *d.max(0))
        elif kind == "circle":
            e = d[2] + d[3] / 2
            b = (d[0] - e, d[1] - e, d[0] + e, d[1] + e)
        else:
            w, h = d[1][0] / 2, d[1][-1] / 2
            b = (d[2] - w, d[3] - h, d[2] + w, d[3] + h)
        i0, i1 = (np.searchsorted(c, q - cx) for q in (b[0], b[2]))
        j0, j1 = (np.searchsorted(c, q - cy) for q in (b[1], b[3]))
        if i1 <= i0 or j1 <= j0:
            continue
        sub = img[j0:j1, i0:i1]
        if kind == "flash" and d[0] == "R":
            sub[:] = v
            continue
        if kind == "region":
            im = Image.new("1", (i1 - i0, j1 - j0))
            q = (d - [cx, cy] + half) / step - 0.5 - [i0, j0]
            ImageDraw.Draw(im).polygon([tuple(p) for p in q], fill=1)
            sub[np.asarray(im)] = v
            continue
        ox, oy = (d[2], d[3]) if kind == "flash" else (d[0], d[1])
        r = np.hypot(c[None, i0:i1] + cx - ox, c[j0:j1, None] + cy - oy)
        sub[(r < d[1][0] / 2) if kind == "flash" else (abs(r - d[2]) < d[3] / 2)] = v
    return img


# ---------------------------------------------------------------- optics
C = (np.arange(N) + 0.5) * DX - N * DX / 2
X, Y = np.meshgrid(C, C)
DISC = np.hypot(X, Y) < W / 2
U = (np.arange(512) + 0.5) / 2 - 128  # wall, in units of wavelength / window
_K = np.exp(-2j * np.pi * np.outer(U, C) / W).astype("complex64")


def beam(wx=3000.0, wy=3000.0, off=(0.0, 0.0), clip=3000.0):
    """Field of a Gaussian beam, 1/e2 intensity widths wx, wy, cut off by a round opening."""
    x, y = X - off[0], Y - off[1]
    b = np.exp(-((x / (wx / 2)) ** 2) - (y / (wy / 2)) ** 2)
    return b * (np.hypot(x, y) < clip / 2) if clip else b


def turned(opens, deg=0.0, dx=0.0, dy=0.0, mirror=False):
    """Transmission of a film, first mirrored left-right, then turned counterclockwise, then moved."""
    a = math.radians(deg)
    x, y = X - dx, Y - dy
    bx, by = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
    if mirror:
        bx = -bx
    n = opens.shape[0]
    i, j = (np.floor(v / (W / 256) * (n / 256) + n / 2).astype(int) for v in (bx, by))
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    return np.where(ok, opens[j.clip(0, n - 1), i.clip(0, n - 1)], opens[0, 0]).astype("float32")


def carry(e, gap, pad=2):
    """Angular spectrum over gap um of air."""
    if not gap:
        return e
    n = N * pad
    f = np.fft.fftfreq(n, DX)
    s2 = f[None] ** 2 + f[:, None] ** 2
    h = np.exp(-1j * np.pi * WL * gap * s2)
    return np.fft.ifft2(np.fft.fft2(e, (n, n)) * h)[:N, :N].astype("complex64")


def wall(e):
    return (np.abs(_K @ e.astype("complex64") @ _K.T) ** 2).astype("float32")


def soft(i, s=3.0):
    """Blur by s samples (half a unit each), about what the eye does with the grain."""
    f = np.fft.fftfreq(i.shape[0])
    g = np.exp(-2 * (np.pi * s) ** 2 * (f[None] ** 2 + f[:, None] ** 2))
    return np.fft.ifft2(np.fft.fft2(i) * g).real


def glyph(c):
    im = Image.new("L", (512, 704), 0)
    f = ImageFont.load_default(size=704 * 1.15)
    g = ImageDraw.Draw(im)
    x0, y0, x1, y1 = g.textbbox((0, 0), c, font=f, stroke_width=8)
    g.text(((512 - x1 - x0) / 2, (704 - y1 - y0) / 2), c, fill=255, font=f, stroke_width=8, stroke_fill=255)
    return np.asarray(im.resize((128, 176), Image.LANCZOS))[::-1] / 255.0  # row 0 = bottom


Z = {c: (g - g.mean()) / g.std() for c, g in ((c, glyph(c)) for c in "123456789")}


def frame(i, where="up"):
    """Picture frame above the spot, or below it."""
    j = 256 + (152 if where == "up" else -152)
    return i[j - 88 : j + 88, 256 - 64 : 256 + 64]


def read(i, where="up"):
    """Best match among 1..9, upright, turned by half a turn, and mirrored: (label, pose, correlation)."""
    q = frame(soft(i), where)
    q = (q - q.mean()) / q.std()
    best = []
    for pose, t in (("upright", q), ("upside down", q[::-1, ::-1]), ("mirrored", q[:, ::-1])):
        # an upside-down 6 is a 9 and the reverse, so only the upright name is kept
        best += [(float((t * z).mean()), c, pose) for c, z in Z.items() if pose != "upside down" or c not in "69"]
    r, c, pose = max(best)
    return c, pose, round(r, 2)


def corr(i, c):
    q = frame(soft(i))
    return float(((q - q.mean()) / q.std() * Z[c]).mean())


def show(i, top=None):
    top = top or np.quantile(np.r_[frame(i).ravel(), frame(i, "dn").ravel()], 0.97) * 0.9
    return np.pad((np.clip(i[::-1] / top, 0, 1) ** 0.5 * 255).astype("uint8"), 2, constant_values=90)


def films():
    ops = parse(SRC)
    return [~paint(ops, x, 23_000, W / 2, 12.0) for x in (-23_000, 23_000)], ops


# ---------------------------------------------------------------- 1 orientation
def check():
    (a, b), ops = films()
    fine = [
        ~paint(ops, x, y, W / 2, 1.0)
        for x, y in ((-23_000, 23_000), (23_000, 23_000), (-23_000, -23_000), (23_000, -23_000))
    ]
    for q, name in zip(fine, "ABAB", strict=True):
        p = a if name == "A" else b
        assert (np.kron(p, np.ones((12, 12), bool)) == q).all()
    g = beam()
    res = {"clear_fraction": [round(float(turned(p)[DISC].mean()), 3) for p in (a, b)]}
    rows, cases = [], {}

    def run(name, fa, fb, opens=(a, b)):
        out, pic = [], []
        for k in range(6):
            i = wall(g * fa(opens[0], k) * fb(opens[1], k))
            out.append({"above": read(i), "below": read(i, "dn")})
            pic.append(i)
        cases[name] = out
        print(name, [f"{q['above'][0]} {q['above'][1]} {q['above'][2]}" for q in out], flush=True)
        rows.append(pic)

    still = lambda p, k: turned(p)  # noqa: E731
    run("as instructed: B counterclockwise", still, lambda p, k: turned(p, 60 * k))
    run("B turned clockwise", still, lambda p, k: turned(p, -60 * k))
    run("B face flipped about its arrow axis", still, lambda p, k: turned(p, 60 * k, mirror=True))
    run("A face flipped", lambda p, k: turned(p, mirror=True), lambda p, k: turned(p, 60 * k))
    run("whole stack back to front", lambda p, k: turned(p, mirror=True), lambda p, k: turned(p, -60 * k, mirror=True))
    run("whole stack upside down", lambda p, k: turned(p, 180), lambda p, k: turned(p, 180 + 60 * k))
    run("B starts upside down (arrow at 4)", still, lambda p, k: turned(p, 180 + 60 * k))
    inv = [~p for p in (a, b)]
    run("both films plotted as negatives", still, lambda p, k: turned(p, 60 * k), inv)
    res["cases"] = cases
    n = wall(g * turned(inv[0]) * turned(inv[1]))
    p = wall(g * turned(a) * turned(b))
    res["light_through_negative_vs_right"] = round(
        float((g**2 * turned(inv[0]) * turned(inv[1])).sum() / (g**2 * turned(a) * turned(b)).sum()), 1
    )
    res["spot_peak_negative_vs_right"] = round(float(n.max() / p.max()), 1)
    # A alone in the beam
    i = wall(g * turned(a))
    res["A_alone_reads"] = read(i)
    res["A_alone_corr"] = {c: round(corr(i, c), 2) for c in "123456"}
    # geometry of what lands where, first digit
    un = WL / W * 1000  # mrad per unit
    res["mrad_per_unit"] = round(un, 4)
    res["mm_at_3m"] = {
        "centre_above_spot": round(76 * un * 3, 1),
        "frame": [round(64 * un * 3, 1), round(88 * un * 3, 1)],
    }
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    img = np.vstack([np.hstack([show(i) for i in r]) for r in rows])
    im = Image.fromarray(img)
    im.resize((im.width // 2, im.height // 2), Image.BOX).save(OUT / "orientation.png", optimize=True)


# ---------------------------------------------------------------- 2 stress
def screen(rng, rms, kind):
    """Random phase over the window. smooth: features of about 1 mm. rough: power spectrum f^-3, also fine ripple."""
    n = 1536
    f = np.hypot(np.fft.fftfreq(n, DX)[None], np.fft.fftfreq(n, DX)[:, None])
    f[0, 0] = 1
    amp = np.exp(-((f * 1000) ** 2)) if kind == "smooth" else f**-1.5 / (1 + (f * 20) ** 4)
    amp[0, 0] = 0
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * amp).real[:N, :N]
    # a tilt only moves the whole picture, so remove it before stating the rms
    m = np.c_[np.ones(DISC.sum()), X[DISC], Y[DISC]]
    z = z - (np.linalg.lstsq(m, z[DISC], rcond=None)[0] @ np.stack([np.ones(N * N), X.ravel(), Y.ravel()])).reshape(
        N, N
    )
    return np.exp(2j * np.pi * rms * z / z[DISC].std()).astype("complex64")


def width(i):
    """Diameter in units around the centroid that holds 80 percent of the light within 60 units of the axis."""
    u, v = np.meshgrid(U, U)
    m = i * (np.hypot(u, v) < 60)
    cu, cv = (m * u).sum() / m.sum(), (m * v).sum() / m.sum()
    r = np.hypot(u - cu, v - cv).ravel()
    o = np.argsort(r)
    c = np.cumsum(m.ravel()[o])
    return float(2 * r[o][np.searchsorted(c, 0.8 * c[-1])])


def stress():
    (a, b), _ = films()
    ta, tb = turned(a), [turned(b, 60 * k) for k in range(6)]
    res, pics = {}, []

    def score(g, fa=ta, fb=tb, phase=1.0, gap=0.0, keep=False):
        shots = [wall((carry(g * fa, gap) if gap else g * fa) * q * phase) for q in fb]
        rd = [read(i) for i in shots]
        if keep:
            pics.append(shots)
        return {
            "corr": round(float(np.mean([corr(i, str(k + 1)) for k, i in enumerate(shots)])), 3),
            "right_of_nine": sum(r[0] == str(k + 1) and r[1] == "upright" for k, r in enumerate(rd)),
            "reads": "".join(r[0] for r in rd),
        }

    def put(name, **v):
        res[name] = v
        print(name, v, flush=True)

    put("reference 3 mm round beam", **score(beam(), keep=True))
    # 650 nm 5 mW diode, half-power angles 9 x 28 degrees; behind a lens of focal length f, 1/e2 width = 1.699 * FWHM
    for f in (4, 6, 8):
        wx, wy = (1.699 * 2 * f * 1000 * math.tan(math.radians(q / 2)) for q in (9, 28))
        for name, p in (("slow axis sideways", (wx, wy)), ("slow axis upright", (wy, wx))):
            g = beam(*p)
            # share of diode light that gets through the 3 mm opening and the window
            full = np.pi / 2 * (wx / 2) * (wy / 2)
            put(
                f"elliptic beam, {f} mm lens, {name}",
                widths_um=[round(q) for q in p],
                through_opening=round(float((g**2).sum() * DX**2 / full), 2),
                **score(g, keep=f == 4 and p[0] == wx),
            )
    r2 = (X**2 + Y**2) * 1e-6
    # astigmatism of a diode behind a lens f: defocus between axes = dz / f^2 dioptre
    dz, f = 6e-6, 6e-3
    d = dz / f**2
    put(
        "astigmatism 6 um, 6 mm lens, best compromise focus",
        dioptre=round(d, 3),
        **score(beam(), phase=np.exp(1j * np.pi / (WL * 1e-3) * (X**2 - Y**2) * 1e-6 * d / 2 / 1000)),
    )
    for q in (0.33, 1.0):
        put(f"focus off by {q} dioptre", **score(beam(), phase=np.exp(1j * np.pi * r2 * q / (WL * 1e-3 * 1000))))
    for gap in (300, 1000, 3000, 7000):
        put(f"gap {gap} um", **score(beam(), gap=gap, keep=gap == 7000))
    # light bouncing once between two glossy film faces, air wedge with some fringes over the window
    r = ((1.65 - 1) / 2.65) ** 2
    for fr in (0.5, 3, 10):
        ph = 2 * np.pi * fr * (X + 0.3 * Y + 0.2 * Y**2 / 1500) / W
        put(
            f"air film between films, {fr} fringes",
            reflect=round(r, 3),
            **score(beam(), phase=1 / (1 - r * np.exp(1j * ph))),
        )
    rng = np.random.default_rng(3)
    put("sideways 100 um", **score(beam(), fb=[turned(b, 60 * k, 70, 70) for k in range(6)]))
    # waviness: is the blank-film spot a fair predictor?
    base = width(wall(beam() * DISC))
    res["blank_spot_units"] = round(base, 1)
    rows = []
    for kind in ("smooth", "rough"):
        for rms in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
            for t in range(5):
                p = screen(rng, rms, kind)
                s = score(beam(), phase=p, keep=t == 0 and rms in (0.3, 0.5, 1.0) and kind == "smooth")
                rows.append({"kind": kind, "rms": rms, "spot": round(width(wall(beam() * DISC * p)), 1), **s})
            q = rows[-5:]
            print(
                kind,
                rms,
                "spot",
                [w["spot"] for w in q],
                "corr",
                [w["corr"] for w in q],
                "right",
                [w["right_of_nine"] for w in q],
                flush=True,
            )
    res["waviness"] = rows
    # brightness of the strokes, 1 mW leaving the laser
    e = 1e-3 * 0.0125 * 683 * 0.107
    area = float((glyph("3") > 0.5).mean()) * 64 * 88 * (WL / W) ** 2
    res["lux_on_strokes_if_1mW_enters_window"] = {f"{z} m": round(e / (area * z * z), 2) for z in (1, 2, 3)}
    print(res["lux_on_strokes_if_1mW_enters_window"])
    (OUT / "stress.json").write_text(json.dumps(res, indent=1))
    im = Image.fromarray(np.vstack([np.hstack([show(i)[:260] for i in r]) for r in pics]))
    im.resize((im.width // 2, im.height // 2), Image.BOX).save(OUT / "stress.png", optimize=True)


def mixture():
    """Random first tries. Every spread below is a guess. Waviness as it comes, and reduced by oil between glass."""
    (a, b), _ = films()
    ta = turned(a)
    r2 = (X**2 + Y**2) * 1e-6
    oil = (1.65 - 1.47) / (1.65 - 1)  # index step polyester to mineral oil over polyester to air
    res, pics = {}, []
    for name, cut in (("as it comes", 1.0), ("oil and glass", oil)):
        rng = np.random.default_rng(3)
        mix = []
        for t in range(100):
            f = rng.uniform(4, 8)  # lens focal length, mm; diode half-power angles 6 to 11 and 24 to 38 degrees
            wx, wy = (
                1.699 * 2 * f * 1000 * math.tan(math.radians(q / 2)) for q in (rng.uniform(6, 11), rng.uniform(24, 38))
            )
            if rng.random() < 0.5:
                wx, wy = wy, wx
            rms = float(np.exp(rng.normal(math.log(0.3), 0.8)))  # waves, both films together
            ph = screen(rng, rms * cut, "smooth" if rng.random() < 0.5 else "rough")
            ph = ph * np.exp(1j * np.pi * r2 * rng.normal(0, 0.2) / (WL * 1e-3 * 1000))
            g = beam(wx, wy, rng.normal(0, 250, 2))
            shots = [
                wall(g * ta * turned(b, 60 * k + rng.normal(0, 1.5), *rng.normal(0, 80, 2)) * ph) for k in range(6)
            ]
            rd = [read(i) for i in shots]
            ok = [r[0] == str(k + 1) and r[1] == "upright" for k, r in enumerate(rd)]
            mix.append(
                {
                    "rms": round(rms * cut, 3),
                    "ok": ok,
                    "corr": round(float(np.mean([corr(i, str(k + 1)) for k, i in enumerate(shots)])), 3),
                }
            )
            if t < 8:
                pics.append(shots)
        n = np.array([m["ok"] for m in mix])
        w = np.array([m["rms"] for m in mix])
        s = {
            "all_six": (n.sum(1) == 6).mean(),
            "at_least_five": (n.sum(1) >= 5).mean(),
            "at_least_four": (n.sum(1) >= 4).mean(),
            "at_most_one": (n.sum(1) <= 1).mean(),
        }
        res[name] = {k: round(float(v), 2) for k, v in s.items()} | {"right_per_digit": n.mean(0).round(2).tolist()}
        res[name]["mean_digits_right_by_waviness"] = {
            f"{lo} to {hi}": [int(((w >= lo) & (w < hi)).sum()), round(float(n[(w >= lo) & (w < hi)].sum(1).mean()), 2)]
            for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 9))
            if ((w >= lo) & (w < hi)).any()
        }
        res[name]["rms_first_eight"] = w[:8].tolist()
        print(name, json.dumps(res[name]), flush=True)
        res[name]["tries"] = [m | {"ok": sum(m["ok"])} for m in mix]
    (OUT / "mixture.json").write_text(json.dumps(res))
    im = Image.fromarray(
        np.vstack([np.hstack([show(i)[:260, 130:386] for i in r + q]) for r, q in zip(pics[:8], pics[8:], strict=True)])
    )
    im.resize((im.width // 2, im.height // 2), Image.BOX).save(OUT / "mixture.png", optimize=True)


# ---------------------------------------------------------------- 3 extra test pieces
def test_hologram(px, seed=1):
    """One clear-or-opaque film that shows an upright F above the spot. px pixels across the 3.072 mm window."""
    m = 512
    c = np.arange(px) + 0.5 - px / 2
    on = np.hypot(c[None], c[:, None]) < px / 2
    # target on an fft grid with half a unit per step; F 14 wide, 22 tall, centred 18 units above the spot
    t = np.zeros((m, m))
    t[m // 2 + 14 : m // 2 + 58, m // 2 - 14 : m // 2 - 6] = 1
    t[m // 2 + 50 : m // 2 + 58, m // 2 - 14 : m // 2 + 14] = 1
    t[m // 2 + 32 : m // 2 + 40, m // 2 - 14 : m // 2 + 6] = 1
    zone = np.zeros((m, m), bool)
    zone[m // 2 + 8 : m // 2 + 64, m // 2 - 24 : m // 2 + 24] = True
    rng = np.random.default_rng(seed)
    # half-pixel centring gives a linear phase that does not change intensities, only the sign rule used below
    f = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(t * np.exp(2j * np.pi * rng.random((m, m))))))
    k = slice(m // 2 - px // 2, m // 2 + px // 2)

    def far(a):
        q = np.zeros((m * 1, m), complex)
        q[k, k] = a
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(q)))

    def back(g):
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(g)))[k, k]

    # window of px pixels in m = 2 * 256 samples: one step is px / 512 units, so resample the target for small px
    del f
    s = 512 / px * 0.5
    yy, xx = np.mgrid[0:m, 0:m] - m // 2

    def pick(q):
        u, v = np.round(xx / s / 1.0 * 1.0).astype(int) + m // 2, np.round(yy / s).astype(int) + m // 2
        ok = (u >= 0) & (u < m) & (v >= 0) & (v < m)
        return np.where(ok, q[v.clip(0, m - 1), u.clip(0, m - 1)], 0)

    tt, zz = pick(t), pick(zone) > 0
    a = back(tt * np.exp(2j * np.pi * rng.random((m, m)))).real * on
    amp = None
    for i in range(300):
        frac = min(1.0, i / 200)  # harden the threshold gradually
        v = a / (np.abs(a[on]).mean() + 1e-12)
        b = np.clip(0.5 + v / (2 * (1.6 * (1 - frac) + 0.02)), 0, 1) * on
        g = far(b)
        amp = np.abs(g[tt > 0]).mean()
        g2 = np.where(zz, (1.15 * tt * amp) * np.exp(1j * np.angle(g)), g)
        a = a * 0.5 + 0.5 * (back(g2).real - 0.5 * on) * 2 * on + (b - 0.5) * 0.3 * on
    return (a > 0) & on


def rects(opaque, p, cx, cy):
    """Horizontal runs of opaque pixels, equal runs in following rows joined, as flash operations."""
    n, live, out = opaque.shape[0], {}, []
    for y in range(n + 1):
        d = np.flatnonzero(np.diff(np.r_[0, opaque[y].astype(int), 0])) if y < n else []
        now = {(int(i), int(j)) for i, j in zip(d[::2], d[1::2], strict=True)}
        for k in [k for k in live if k not in now]:
            y0 = live.pop(k)
            w, h = (k[1] - k[0]) * p, (y - y0) * p
            out.append(("D", "flash", ("R", [w, h], cx + ((k[0] + k[1]) - n) * p / 2, cy + ((y + y0) - n) * p / 2)))
        for k in now:
            live.setdefault(k, y)
    return out


def box(x0, y0, x1, y1, pol="D"):
    return (pol, "region", np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], float))


def label(s, x, y, size):
    """Centred text of capital height about 0.73 size; the holes of letters are cleared after the bodies."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    tp = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    (x0, y0), (x1, y1) = tp.get_extents().get_points()
    out = []
    for q in tp.to_polygons():
        if len(q) > 3:
            area = np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1])
            out.append(("C" if area > 0 else "D", "region", (q + [x - (x0 + x1) / 2, y - (y0 + y1) / 2]).round()))
    return sorted(out, key=lambda o: o[0] == "C")


def ring(x, y, r, w=100.0):
    return ("D", "circle", (x, y, float(r), w))


def corners(cx, cy, hx, hy):
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = cx + sx * hx, cy + sy * hy
            out.append(
                box(*sorted((x, x - sx * 2000))[:1], min(y, y - sy * 100), max(x, x - sx * 2000), max(y, y - sy * 100))
            )
            out.append(box(min(x, x - sx * 100), min(y, y - sy * 2000), max(x, x - sx * 100), max(y, y - sy * 2000)))
    return out


def piece(ops, x0, y0, x, y, scale=1.0, drop=None):
    """Copy the 46 mm piece centred at x0, y0 to x, y. The picture window alone can be enlarged."""
    out = []
    for pol, kind, d in ops:
        if kind == "region":
            c = (d.min(0) + d.max(0)) / 2 - [x0, y0]
            if max(abs(c)) < 23_050 and not (drop and drop(c)):
                out.append((pol, kind, d - [x0, y0] + [x, y]))
        elif kind == "circle":
            if math.hypot(d[0] - x0, d[1] - y0) < 100:
                out.append((pol, kind, (x, y, d[2], d[3])))
        elif math.hypot(d[2] - x0, d[3] - y0) < 5000:
            k = scale if d[0] == "R" else 1.0
            out.append((pol, kind, (d[0], [v * k for v in d[1]], x + (d[2] - x0) * k, y + (d[3] - y0) * k)))
    return out


def write(ops, path, note):
    nm = lambda v: f"{round(v) * 1000:d}"  # noqa: E731
    head = [f"G04 {note}*", "%TF.FilePolarity,Positive*%", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%"]
    ap, body, pol, cur = {}, ["G75*"], "D", None
    for q, kind, d in ops:
        if q != pol:
            pol = q
            body.append(f"%LP{q}*%")
        if kind == "region":
            assert (d[0] == d[-1]).all()
            body += ["G36*", f"X{nm(d[0][0])}Y{nm(d[0][1])}D02*"]
            body += [f"X{nm(x)}Y{nm(y)}D01*" for x, y in d[1:]] + ["G37*"]
            continue
        key = f"C,{d[3] / 1000:.3f}" if kind == "circle" else f"{d[0]}," + "X".join(f"{v / 1000:.3f}" for v in d[1])
        t = ap.setdefault(key, 10 + len(ap))
        if t != cur:
            cur = t
            body.append(f"D{t}*")
        if kind == "flash":
            for c, w in zip(d[2:], (d[1][0], d[1][-1]), strict=True):
                assert float(c - w / 2).is_integer(), "edge off the 1 um grid"
            body.append(f"X{nm(d[2])}Y{nm(d[3])}D03*")
        else:
            x, y, r, _ = d
            body += [f"X{nm(x + r)}Y{nm(y)}D02*", "G03*", f"X{nm(x + r)}Y{nm(y)}I{nm(-r)}J0D01*", "G01*"]
    path.write_text("\n".join(head + [f"%ADD{t}{k}*%" for k, t in ap.items()] + body + ["M02*"]) + "\n")


def cell():
    (a, b), ops = films()
    A0, B0 = (-23_000, 23_000), (23_000, 23_000)
    new, res, want = [], {"places_mm": {}}, []

    def at(name, x, y):
        res["places_mm"][name] = [x / 1000, y / 1000]
        return x, y

    # fallback pair: same squares at 18 um, window 4.608 mm
    for name, o, x in (("A", A0, 73_000), ("B", B0, 119_000)):
        x, y = at(f"pair at 18 um, film {name}", x, 23_000)
        new += piece(ops, *o, x, y, 1.5) + label(
            "18 um squares", x + 13_500, y + (20_300 if name == "A" else -20_300), 1500
        )
        want.append((x, y, a if name == "A" else b, 18))
    # pair for a 40 x 52 x 7 mm ball bearing
    edge = lambda c: min(abs(abs(c) - 23_000)) < 1_100  # noqa: E731, corner marks of the 46 mm piece
    x, y = at("bearing pair, film A", 176_000, 16_000)
    new += piece(ops, *A0, x, y, drop=edge) + corners(x, y, 30_000, 30_000) + [ring(x, y, 26_000)]
    new += label("circle 52 mm = outside of bearing", x, y - 27_800, 1400)
    want.append((x, y, a, 12))
    x, y = at("bearing pair, film B", 169_000, -37_000)
    new += piece(ops, *B0, x, y, drop=lambda c: edge(c) or abs(c[1]) > 19_000)
    new += [ring(x, y, 20_000), ring(x, y, 21_250)] + label("FILM B  LASER SIDE", x, y - 18_300, 800)
    new += label("inner circle 40 mm = bore, cut on outer circle", x, y - 22_300, 1000)
    want.append((x, y, b, 12))
    # test strip, 92 x 46 mm, lower left corner at 50, -46
    ox, oy = at("test strip, lower left corner", 50_000, -46_000)
    new += corners(ox + 46_000, oy + 23_000, 46_000, 23_000) + label(
        "TEST STRIP  LASER SIDE", ox + 20_000, oy + 43_500, 1500
    )
    dark = lambda x, y: [box(x - 3_000, y - 3_000, x + 3_000, y + 3_000)]  # noqa: E731
    clear = lambda x, y, w=3_072: [("C", "flash", ("R", [w, w], x, y))]  # noqa: E731
    holos = {}
    row = oy + 37_000
    for k, px in enumerate((256, 128, 64)):
        x, p = ox + 6_000 + 9_000 * k, 3072 // px
        h = holos[p] = test_hologram(px)
        new += dark(x, row) + clear(x, row) + rects(~h, p, x, row) + label(f"F {p}", x, row - 4_300, 1200)
        want.append((x, row, h, p))
    x = ox + 33_000  # blank round window of the same size: shows the smear caused by laser and film alone
    new += dark(x, row) + [("C", "flash", ("C", [3_072.0], x, row))] + label("OPEN", x, row - 4_300, 1200)
    x = ox + 47_000  # clear field with a rim scale for counting reflection fringes, inside a 10 mm frame
    new += [
        box(x - 5_500, row - 5_500, x + 5_500, row + 5_500),
        box(x - 5_000, row - 5_000, x + 5_000, row + 5_000, "C"),
    ]
    for k in range(-4, 5):
        new += [
            box(x + 1000 * k - 25, row - 5_000, x + 1000 * k + 25, row - 4_600),
            box(x - 5_000, row + 1000 * k - 25, x - 4_600, row + 1000 * k + 25),
        ]
    new += label("FRINGES", x, row - 6_400, 1200)
    x = ox + 60_000  # focus star, 36 opaque and 36 clear wedges
    for k in range(36):
        t = np.radians([10 * k, 10 * k + 5])
        new.append(
            (
                "D",
                "region",
                np.round(
                    np.array([(x, row), *((x + 3000 * math.cos(q), row + 3000 * math.sin(q)) for q in t), (x, row)])
                ),
            )
        )
    new += [("C", "flash", ("C", [100.0], x, row))] + label("STAR", x, row - 4_300, 1200)
    # line gratings, vertical lines, half opaque; the last one has horizontal lines
    row = oy + 22_000
    for k, (p, flat) in enumerate(((24, 0), (30, 0), (40, 0), (60, 0), (100, 0), (200, 0), (24, 1))):
        x, n = ox + 6_000 + 9_000 * k, 3000 // p
        s = n * p
        new += dark(x, row) + clear(x, row, s)
        for j in range(n):
            q = -s // 2 + j * p
            new.append(
                (
                    "D",
                    "flash",
                    ("R", [s, p // 2], x, row + q + p / 4) if flat else ("R", [p // 2, s], x + q + p / 4, row),
                )
            )
        new += label(f"{p}{'H' if flat else ''}", x, row - 4_300, 1200)
    # lone squares: clear in dark, dark in clear, 12 and 18 um, every 60 um; and a chequerboard of 12 um
    row = oy + 8_000
    for k, (p, inv) in enumerate(((12, 0), (18, 0), (24, 0), (12, 1), (18, 1))):
        x = ox + 6_000 + 9_000 * k
        new += dark(x, row) + (clear(x, row, 3_000) if inv else [])
        c = np.arange(-24, 25) * 60
        new += [("D" if inv else "C", "flash", ("R", [p, p], x + i, row + j)) for i in c for j in c]
        new += label(f"{'dark' if inv else 'clear'} {p}", x, row - 4_300, 1000)
    x = ox + 51_000
    q = np.indices((250, 250)).sum(0) % 2 == 0
    new += dark(x, row) + clear(x, row, 3_000) + rects(q, 12, x, row) + label("chequer 12", x, row - 4_300, 1000)
    want.append((x, row, ~q, 12))

    write(
        new,
        OUT / "extra_pieces.gbr",
        "Extra test pieces for the two-film projector, drawn = opaque, seen from the laser side",
    )
    write(
        ops + new,
        OUT / "sheet_with_extras.gbr",
        "Two-film projector with extra test pieces, drawn = opaque, seen from the laser side",
    )
    # readback
    for f in ("extra_pieces.gbr", "sheet_with_extras.gbr"):
        back = parse(OUT / f)
        bad = 0
        for x, y, w, p in want:
            n = w.shape[0]
            got = ~paint(back, x, y, n * p / 2, 1.0)
            c = np.arange(n) + 0.5 - n / 2
            bad += int((np.kron(w, np.ones((p, p), bool)) != got).sum())
        ext = np.vstack(
            [
                d
                if k == "region"
                else np.array(
                    [[d[-2] - d[1][0] / 2, d[-1] - d[1][-1] / 2], [d[-2] + d[1][0] / 2, d[-1] + d[1][-1] / 2]]
                )
                if k == "flash"
                else np.array([[d[0] - d[2], d[1] - d[2]], [d[0] + d[2], d[1] + d[2]]])
                for _, k, d in back
            ]
        )
        lo, hi = ext.min(0) / 1000, ext.max(0) / 1000
        size = hi - lo
        res[f] = {
            "windows_checked": len(want),
            "wrong_um2": bad,
            "extent_mm": [*lo.round(3).tolist(), *hi.round(3).tolist()],
            "square_inches_with_half_inch_border": round(float(np.prod(size / 25.4 + 1)), 1),
            "bytes": (OUT / f).stat().st_size,
        }
    orig = [paint(parse(OUT / "sheet_with_extras.gbr"), 0, 0, 46_000, 20.0), paint(ops, 0, 0, 46_000, 20.0)]
    res["original_sheet_cells_changed"] = int((orig[0] != orig[1]).sum())
    # what the new pieces show
    res["pair_18_um"] = {}
    two = {}
    for name, g in (
        ("3 mm round beam", beam()),
        ("1.6 x 5.1 mm beam", beam(1605, 5083)),
        ("1.07 x 3.4 mm beam", beam(1070, 3389)),
        ("5.1 x 1.6 mm beam", beam(5083, 1605)),
    ):
        # a window 1.5 times larger is the same as a beam 1.5 times smaller
        q = [wall(_shrink(g, 1.5) * turned(a) * turned(b, 60 * k)) for k in range(6)]
        res["pair_18_um"][name] = {
            "corr": round(float(np.mean([corr(i, str(k + 1)) for k, i in enumerate(q)])), 3),
            "reads": "".join(read(i)[0] for i in q),
        }
        two[name] = q
    pics = []
    for p, h in holos.items():
        i = wall(beam() * turned(h))
        pics.append(i[256 - 80 : 256 + 80, 256 - 80 : 256 + 80])
        zone = i[256 + 8 : 256 + 64, 256 - 24 : 256 + 24]
        f = np.zeros((56, 48), bool)
        f[6:50, 10:18] = f[42:50, 10:38] = f[24:32, 10:30] = True
        res[f"test F, {p} um squares"] = {
            "contrast": round(float(zone[f].mean() / zone[~f].mean()), 1),
            "light_percent": round(float(100 * zone[f].sum() / i.sum()), 2),
        }
    (OUT / "cell.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    big = paint(parse(OUT / "sheet_with_extras.gbr"), 80_000, 0, 128_000, 32.0)
    j = round((128_000 - 61_000) / 32)
    im = Image.fromarray(((~big[::-1])[j:-j] * 255).astype("uint8"))
    im.resize((im.width // 4, im.height // 4), Image.BOX).save(OUT / "cell_preview.png", optimize=True)
    im.crop((int((50 + 48) / 0.032), int(61 / 0.032), int((142 + 48) / 0.032), int(107.5 / 0.032))).resize(
        (1840, 930), Image.BOX
    ).save(OUT / "test_strip_preview.png", optimize=True)
    top = np.quantile(pics[0], 0.985)
    f = Image.fromarray(np.hstack([show(q, top) for q in pics]))
    f.resize((f.width * 2, f.height * 2)).save(OUT / "test_f_wall.png", optimize=True)
    w = np.vstack([np.hstack([show(i)[:260] for i in q]) for q in two.values()])
    Image.fromarray(w).resize((w.shape[1] // 2, w.shape[0] // 2), Image.BOX).save(
        OUT / "pair_18um_wall.png", optimize=True
    )


def _shrink(g, k):
    """Beam as seen by a design enlarged k times: sampled at k times the coordinates."""
    i = np.round((C * k) / DX + N / 2 - 0.5).astype(int)
    ok = (i >= 0) & (i < N)
    return np.where(ok[:, None] & ok[None], g[i.clip(0, N - 1)[:, None], i.clip(0, N - 1)[None]], 0)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"check": check, "stress": stress, "mixture": mixture, "cell": cell}[sys.argv[1]]()
