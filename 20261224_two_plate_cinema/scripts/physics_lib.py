"""Shared pieces for the neglected-physics checks (DevLog-004). numpy/scipy, CPU, 2 threads.

A Stack is a list of thin reliefs with gaps. Fields are n x n on a grid of `sub` samples per plate pixel; the wall is
sampled on the target pixels (2 per lambda/D). Intensity sums to the share of the light that passed the first aperture.
"""

import os

for _k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"

import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.fft as sf  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/physics"
WL = 0.532
T0 = time.time()


def silica(w):
    b, c = (0.6961663, 0.4079426, 0.8974794), (0.0684043, 0.1162414, 9.896161)
    return float(np.sqrt(1 + sum(p * w**2 / (w**2 - q**2) for p, q in zip(b, c, strict=True))))


class Stack:
    def __init__(self, name, sub=3, guard=0.125, wl=WL):
        import reels

        d = ROOT / "web/data" / name
        js = json.loads((d / "reel.json").read_text())
        self.name, self.o, self.angles = name, js["optics"], np.array(js["angles"])
        self.lev = [np.asarray(Image.open(d / f"plate{i}.png")) for i in range(self.angles.shape[1])]
        o = self.o
        assert not o["colors_um"] and o["waves"] == 1.0
        self.P, self.pitch = o["pixels"], o["pitch_um"]
        self.D = self.P * self.pitch
        self.sub, self.n, self.dx = sub, self.P * sub, self.pitch / sub
        self.x = (np.arange(self.n) + 0.5 - self.n / 2) * self.dx
        self.r2 = (self.x[:, None] ** 2 + self.x[None] ** 2).astype("f4")
        self.ap = self.r2 <= (self.D / 2) ** 2
        self.open = int(self.ap.sum())
        self.m = sf.next_fast_len(int(self.n * (1 + guard)))
        self.gaps = [[(d, m) for d, m in g] for g in o["gaps"]]
        w, h = o["win_w"], o["win_h"]
        self.u = (np.arange(2 * w) + 0.5) / 2 - w / 2
        self.v = o["win_cy"] + h / 2 - (np.arange(2 * h) + 0.5) / 2
        k = {"horse": np.arange(0, 15, 3), "clock": np.linspace(37, 700, 6).astype(int)}[name]
        self.frames = [int(q) for q in k]
        t = reels.horse(2 * w, 2 * h) if name == "horse" else reels.clock(2 * w, 2 * h)
        self.target = {q: np.asarray(t[q], "f8") for q in self.frames}
        self.set_wl(wl)

    def set_wl(self, wl):
        """Fixed wall, fixed etch depth."""
        self.wl, self.H = wl, {}
        self.kphi = 2 * np.pi * WL / wl * (silica(wl) - 1) / (silica(WL) - 1)
        self.lut = np.exp(1j * self.kphi * np.arange(256) / 256).astype("c8")
        self.Ku, self.Kv = self.kernels(self.u, self.v)

    def kernels(self, u, v):
        k = -2j * np.pi / self.D * WL / self.wl
        return np.exp(k * np.outer(self.x, u)).astype("c8"), np.exp(k * np.outer(v, self.x)).astype("c8")

    def index(self, theta, shift=(0.0, 0.0), off=None):
        """Flat pixel index per sample. off = (ox, oy) sample offsets in um (arrays or scalars)."""
        c, s = np.float32(np.cos(theta) / self.pitch), np.float32(np.sin(theta) / self.pitch)
        ox, oy = off if off is not None else (0.0, 0.0)
        x = (self.x[None] - shift[0]).astype("f4") + np.float32(ox)
        y = (self.x[:, None] - shift[1]).astype("f4") + np.float32(oy)
        col = np.floor(c * x + s * y + self.P / 2).astype("i4")
        row = np.floor(c * y - s * x + self.P / 2).astype("i4")
        np.clip(col, 0, self.P - 1, col)
        np.clip(row, 0, self.P - 1, row)
        return row * self.P + col

    def level(self, q, theta, shift=(0.0, 0.0)):
        return self.lev[q].ravel()[self.index(theta, shift)]

    def t(self, q, theta, shift=(0.0, 0.0)):
        return self.lut[self.level(q, theta, shift)] * self.ap

    def kz(self, n0):
        f2 = sf.fftfreq(self.m, self.dx) ** 2
        q = f2[:, None] + f2[None]
        k = n0 / self.wl
        return -q / (np.sqrt(k * k - q) + k)

    def transfer(self, layers):
        key = tuple(layers)
        if key not in self.H:
            if len(self.H) > 2:
                self.H.pop(next(iter(self.H)))
            ph = sum(d * self.kz(1.0 if m == "air" else silica(self.wl)) for d, m in layers)
            self.H[key] = np.exp(2j * np.pi * (ph % 1)).astype("c8")
        return self.H[key]

    def pad(self, f):
        b = np.zeros((self.m, self.m), "c8")
        a = (self.m - self.n) // 2
        b[a : a + self.n, a : a + self.n] = f
        return b

    def crop(self, b):
        a = (self.m - self.n) // 2
        return b[a : a + self.n, a : a + self.n]

    def prop(self, f, layers):
        b = sf.fft2(self.pad(f), workers=2, overwrite_x=True)
        b *= self.transfer(layers)
        return self.crop(sf.ifft2(b, workers=2, overwrite_x=True)).copy()

    def prop_tilted(self, f, layers, slope, az, step=2.0):
        """Field on a plane whose distance is d + slope * (x cos az + y sin az), carrier removed.

        Interpolates between fields on parallel planes `step` um apart."""
        F = sf.fft2(self.pad(f), workers=2, overwrite_x=True)
        F *= self.transfer(layers)
        delta = (slope * (np.cos(az) * self.x[None] + np.sin(az) * self.x[:, None])).astype("f4")
        top = int(np.ceil(abs(slope) * self.D / 2 / step))
        out = np.zeros_like(f)
        kz = self.kz(1.0).astype("f4")
        st = np.exp(2j * np.pi * step * kz).astype("c8")
        F *= np.exp(-2j * np.pi * step * top * kz).astype("c8")
        for k in range(-top, top + 1):
            w = np.maximum(0, 1 - np.abs(delta / step - k))
            out += w * self.crop(sf.ifft2(F, workers=2))
            F *= st
        return out

    def run(self, k, shift=None, dtheta=None, dgap=None, tilt=None, illum=None, post=None, t=None):
        """Exit field for frame k. shift: [(dx, dy)] and dtheta: [rad] per plate; dgap: [um] per gap (air);
        tilt: (plate >= 1, rad, azimuth); illum: complex input field; t: function(q, theta, shift) -> transmission."""
        L = len(self.lev)
        shift = shift or [(0.0, 0.0)] * L
        dtheta, dgap = dtheta or [0.0] * L, dgap or [0.0] * (L - 1)
        t = t or self.t
        f = self.ap.astype("c8") if illum is None else (illum * self.ap).astype("c8")
        walk = np.zeros(2)
        for q in range(L):
            if q:
                g = [*self.gaps[q - 1]]
                if dgap[q - 1]:
                    g[-1] = (g[-1][0] + dgap[q - 1], "air")
                if tilt and tilt[0] == q:
                    f = self.prop_tilted(f, g, tilt[1], tilt[2])
                elif tilt and tilt[0] == q - 1 and q > 1:
                    # the gap behind a tilted plate closes where the gap in front opens; its body displaces the beam
                    f = self.prop_tilted(f, g, -tilt[1], tilt[2])
                    body = sum(d for d, m in g if m == "silica")
                    a = body * tilt[1] * (1 - 1 / silica(self.wl))
                    walk = walk + a * np.array([np.cos(tilt[2]), np.sin(tilt[2])])
                else:
                    f = self.prop(f, g)
            sh = (shift[q][0] - walk[0], shift[q][1] - walk[1])
            f *= t(q, self.angles[k, q] + dtheta[q], sh)
        if post is not None:
            f = f * post
        return f

    def far(self, f, kern=None):
        a, b = kern or (self.Ku, self.Kv)
        return (b @ f @ a) / (np.sqrt(self.open) * self.n)

    def score(self, pics):
        """pics: {frame: intensity}. One brightness scale for all frames, as in the published metric."""
        i = np.stack([pics[k] for k in pics]).astype("f8")
        t = np.stack([self.target[k] for k in pics])
        s = (i * t).sum() / (i * i).sum()
        c = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(i, t, strict=True)]
        dark = i[t < 0.02].mean()
        return {"corr": round(float(np.mean(c)), 4), "corr_min": round(float(np.min(c)), 4),
                "psnr_db": round(float(10 * np.log10(1 / np.mean((s * i - t) ** 2))), 2),
                "light": round(float(i.sum((1, 2)).mean() / 4), 5),
                "contrast": round(float(i[t > 0.5].mean() / dark), 1)}

    def case(self, **kw):
        return self.score({k: np.abs(self.far(self.run(k, **kw))) ** 2 for k in self.frames})


def save(name, res):
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "runtime_s": round(time.time() - T0, 1),
           "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2), **res}
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print("saved", name, res["runtime_s"], "s", res["peak_memory_gb"], "GB")


def show(*a):
    print(f"{time.time() - T0:6.1f}", *a, flush=True)


def reel_arg():
    return sys.argv[1] if len(sys.argv) > 1 else "horse"
