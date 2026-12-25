# ruff: noqa: E402
"""Small CPU model for the capacity theory: same optics as core.py, written again in numpy with a hand-made adjoint."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import fft2, ifft2

OUT = Path(__file__).resolve().parent.parent / "outputs/theory"
OUT.mkdir(parents=True, exist_ok=True)
WL, PITCH = 0.532, 4.0


def append(name, rec):
    rec = {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()}
    with (OUT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def rows(name):
    p = OUT / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def glyphs(k, n, seed):
    """Same recipe as the capacity study: two random letters or digits per picture."""
    rng = np.random.default_rng(1000 + seed)
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(n * 1.3), index=1)
    abc = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    out = []
    for _ in range(k):
        im = Image.new("L", (n * 2, n * 2))
        d = ImageDraw.Draw(im)
        for x in (0.5, 1.5):
            d.text((n * x, n * 1.46), abc[rng.integers(len(abc))], fill=255, font=f, anchor="ms")
        out.append(np.asarray(im.resize((n, n), Image.LANCZOS), dtype="float32") / 255)
    return np.stack(out)


def blobs(k, n, seed, fill=0.35, cells=6):
    """Control pictures with no common part: smooth random two-tone shapes."""
    rng = np.random.default_rng(2000 + seed)
    f = np.fft.fftfreq(n) * n
    low = np.exp(-(f[:, None] ** 2 + f[None] ** 2) / cells**2)
    a = np.fft.ifft2(np.fft.fft2(rng.normal(size=(k, n, n))) * low).real
    q = np.quantile(a, 1 - fill, axis=(1, 2), keepdims=True)
    s = a.std((1, 2), keepdims=True)
    return np.clip((a - q) / (0.3 * s) + 0.5, 0, 1).astype("float32")


def corr(i, t):
    a, b = i - i.mean((1, 2), keepdims=True), t - t.mean((1, 2), keepdims=True)
    return (a * b).sum((1, 2)) / np.sqrt((a**2).sum((1, 2)) * (b**2).sum((1, 2)))


class Bench:
    """P pixels, window win x win centred at cy (units lambda/D), over = wall samples per unit."""

    def __init__(self, p, win, cy, over=2, sub=2, gap_um=50.0):
        self.p, self.win, self.over, self.sub = p, win, over, sub
        n = self.n = p * sub
        dx = PITCH / sub
        c = (np.arange(n) + 0.5 - n / 2) * dx
        self.x, self.y = np.meshgrid(c, c)
        self.ap = (self.x**2 + self.y**2 <= (p * PITCH / 2) ** 2).astype("float32")
        self.norm = np.sqrt(self.ap.sum()) * n
        u = (np.arange(win * over) + 0.5) / over - win / 2
        v = cy - u
        s = c / (n * dx)
        self.ku = np.exp(-2j * np.pi * np.outer(s, u)).astype("complex64")
        self.kv = np.exp(-2j * np.pi * np.outer(v, s)).astype("complex64")
        f = np.fft.fftfreq(n, dx)
        f2 = f[None] ** 2 + f[:, None] ** 2
        self.h = np.exp(2j * np.pi * gap_um * (np.sqrt(1 / WL**2 - f2) - 1 / WL)).astype("complex64")
        self.u, self.v = u, v
        self.env = float((np.sinc(u / p) ** 2)[None].mean() * (np.sinc(v / p) ** 2).mean())
        self.np_ = float(self.ap.sum()) / sub**2  # pixels inside the aperture

    def index(self, th, off=(0.0, 0.0)):
        c, s, p = np.cos(th), np.sin(th), self.p
        x, y = self.x + off[0], self.y + off[1]
        i = np.clip(np.floor((c * x + s * y) / PITCH + p / 2), 0, p - 1).astype("int32")
        j = np.clip(np.floor((-s * x + c * y) / PITCH + p / 2), 0, p - 1).astype("int32")
        return j * p + i

    def field(self, phasors, idx, beam=None):
        """Returns wall field and the per-plate incoming fields. beam: optional incident pixel phasor."""
        e, inc, ts = self.ap.astype("complex64"), [], []
        for q, (f, ix) in enumerate(zip(phasors, idx, strict=True)):
            if q == 0 and beam is not None:
                e = beam
            if q:
                e = ifft2(fft2(e, workers=1) * self.h, workers=1)
            t = f[ix] * self.ap
            inc.append(e)
            ts.append(t)
            e = e * t
        return (self.kv @ e @ self.ku) / self.norm, inc, ts

    def grad(self, r, inc, ts, idx, free):
        """r = dLoss/dconj(E). Returns dLoss/dphase per plate (sum over samples of 2 Re)."""
        b = (self.kv.conj().T @ r @ self.ku.conj().T) / self.norm
        out = [None] * len(ts)
        for q in range(len(ts) - 1, -1, -1):
            if free[q]:
                g = 2 * (b.conj() * (1j * inc[q] * ts[q])).real
                out[q] = np.bincount(idx[q].ravel(), g.ravel(), self.p**2)
            if q == 0 or not any(free[:q]):
                break
            b = ifft2(fft2(b * ts[q].conj(), workers=1) * self.h.conj(), workers=1)
        return out


def angles(k, plates):
    t = 2 * np.pi
    if plates == 2:
        return np.stack([np.zeros(k), np.arange(k) * t / k], 1)
    if plates > 3:  # unrelated random turns
        return np.concatenate([np.zeros((k, 1)), np.random.default_rng(5).random((k, plates - 1)) * t], 1)
    a = max(q for q in range(1, int(np.sqrt(k)) + 1) if k % q == 0)
    i, j = np.divmod(np.arange(k), k // a)
    return np.stack([np.zeros(k), i * t / a, j * t / (k // a)], 1)


def design(b, t, ang, eta=0.05, iters=400, lr=0.08, free=None, seed=0, smooth=0.4, per=None, beams=None, dither=False):
    """Adam on the plate phases, as in core.design. t: (K, h, w). Returns phases, wall intensities, loss."""
    rng = np.random.default_rng(seed)
    k, nl = ang.shape
    free = free or [True] * nl
    ph = [rng.random(b.p**2) * 2 * np.pi for _ in range(nl)]
    amp = np.sqrt(np.maximum(t, 0) * eta * b.over**2 * k / t.sum()).astype("float32")
    uu = np.pi * 0.35 / (b.win / 2) * (b.u[None] ** 2 + b.u[:, None] ** 2)
    phasor = np.exp(1j * uu).astype("complex64")
    cache = {}

    def ix(th):
        if th not in cache:
            cache[th] = b.index(th)
        return cache[th]

    idx = [[ix(a) for a in row] for row in ang]
    m1 = [np.zeros(b.p**2) for _ in ph]
    m2 = [np.zeros(b.p**2) for _ in ph]
    per = per or k
    order, st = [], 0
    for it in range(iters):
        if len(order) < per:
            order += rng.permutation(k).tolist()
        now, order = order[:per], order[per:]
        if dither:  # random sub-sample grid offset, so staircases of rotated pixel edges cannot be learned
            off, cache = (rng.random(2) - 0.5) * PITCH / b.sub, {}
            idx = [[cache.setdefault(a, b.index(a, off)) for a in row] for row in ang]
        f = [np.exp(1j * q).astype("complex64") for q in ph]
        g = [np.zeros(b.p**2) for _ in ph]
        for j in now:
            e, inc, ts = b.field(f, idx[j], beams and beams[j])
            if it < smooth * iters:
                r = e - amp[j] * phasor
            else:
                a = np.abs(e) + 1e-12
                r = e * (1 - amp[j] / a)
            for q, gg in enumerate(b.grad(r, inc, ts, idx[j], free)):
                if gg is not None:
                    g[q] += gg
        s = lr * min(1, 5 * (1 - it / iters) + 0.02)
        st += 1
        for q in range(nl):
            if free[q]:
                gq = g[q] / (eta * per * b.over**2)
                m1[q] = 0.9 * m1[q] + 0.1 * gq
                m2[q] = 0.99 * m2[q] + 0.01 * gq**2
                ph[q] -= s * (m1[q] / (1 - 0.9**st)) / (np.sqrt(m2[q] / (1 - 0.99**st)) + 1e-9)
    f = [np.exp(1j * q).astype("complex64") for q in ph]
    es = np.stack([b.field(f, idx[j], beams and beams[j])[0] for j in range(k)])
    loss = float(((np.abs(es) - amp) ** 2).sum() / (amp**2).sum())
    return ph, es, loss
