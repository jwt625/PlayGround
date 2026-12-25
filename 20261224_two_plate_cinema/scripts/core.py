"""Wave-optics model of two stacked phase plates and a gradient-based designer.

Geometry: collimated laser -> fixed plate -> air gap -> rotating plate -> far field (lens or distant wall).
Plates are hard-edged square pixels sampled on a finer grid. The far field is evaluated by a direct matrix
Fourier transform on any angular grid, so it can be oversampled beyond the aperture-limited spacing.
"""

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class Optics:
    wavelength_um: float = 0.532
    pitch_um: float = 4.0
    pixels: int = 512
    gaps: tuple = (((50.0, "air"),),)  # per interface: layers of (thickness in um, material)
    colors_um: tuple = ()  # empty = one laser at wavelength_um
    waves: float = 1.0  # maximum relief depth, in waves of retardation at wavelength_um
    sub: int = 2  # samples per plate pixel
    win_w: int = 192  # image width in units of lambda / aperture
    win_h: int = 128
    win_cy: float = 88.0  # image centre above the optical axis, same units (keeps the zero order out)
    over: int = 2  # far-field samples per lambda / aperture

    def dict(self):
        return asdict(self)


def silica_index(wl_um):
    """Fused silica, Malitson 1965 Sellmeier equation."""
    w = wl_um**2
    return math.sqrt(1 + 0.6961663 * w / (w - 0.0684043**2) + 0.4079426 * w / (w - 0.1162414**2)
                     + 0.8974794 * w / (w - 9.896161**2))


class Model:
    def __init__(self, o: Optics, dev=DEV):
        self.o, self.dev = o, dev
        n = o.pixels * o.sub
        self.n = n
        self.dx = o.pitch_um / o.sub
        c = (torch.arange(n, dtype=torch.float32) + 0.5 - n / 2) * self.dx
        self.c = c.to(dev)
        y, x = torch.meshgrid(self.c, self.c, indexing="ij")
        self.x, self.y = x, y
        self.off = (0.0, 0.0)  # offset of the sampling grid relative to the plates
        self.radius = o.pixels * o.pitch_um / 2
        self.ap = ((x**2 + y**2) <= self.radius**2).float()
        self.power = self.ap.sum()
        f = torch.fft.fftfreq(n, self.dx)
        fy, fx = torch.meshgrid(f, f, indexing="ij")
        self.f2 = (fx**2 + fy**2).to(dev)
        # far-field sample positions in units of lambda / (n dx)
        self.u = (torch.arange(o.win_w * o.over, dtype=torch.float32) + 0.5) / o.over - o.win_w / 2
        self.v = o.win_cy + o.win_h / 2 - (torch.arange(o.win_h * o.over, dtype=torch.float32) + 0.5) / o.over
        self.set_color(o.wavelength_um)

    def set_far(self, wl_ratio):
        """Direct Fourier kernels. wl_ratio = design wavelength / actual wavelength at fixed wall positions."""
        c = self.c.cpu().double() / (self.n * self.dx)
        ku = -2 * math.pi * wl_ratio * torch.outer(c, self.u.double())
        kv = -2 * math.pi * wl_ratio * torch.outer(self.v.double(), c)
        self.ku = torch.polar(torch.ones_like(ku).float(), ku.float()).to(self.dev)
        self.kv = torch.polar(torch.ones_like(kv).float(), kv.float()).to(self.dev)

    def set_color(self, wl, extra_gap_um=0.0):
        """Select the laser. The wall is fixed, so far-field positions scale with the wavelength."""
        o = self.o
        self.wl = wl
        self.set_far(o.wavelength_um / wl)
        # phase (rad) per wave of design retardation
        self.k = 2 * math.pi * o.wavelength_um / wl * (silica_index(wl) - 1) / (silica_index(o.wavelength_um) - 1)
        self.h = []
        for layers in o.gaps:
            kz = 0
            for d, mat in (*layers, (extra_gap_um, "air")):
                n = 1.0 if mat == "air" else silica_index(wl)
                kz = kz + 2 * math.pi * d * (torch.sqrt((n / wl) ** 2 - self.f2.cpu().double()) - n / wl)
            kz = (kz % (2 * math.pi)).float().to(self.dev)
            self.h.append(torch.polar(torch.ones_like(kz), kz))

    def index(self, theta, dx_um=0.0, dy_um=0.0):
        """Pixel index of the plate at each fine sample, plate rotated by theta (rad) and shifted."""
        p, pitch = self.o.pixels, self.o.pitch_um
        c, s = math.cos(theta), math.sin(theta)
        x, y = self.x + self.off[0] - dx_um, self.y + self.off[1] - dy_um
        i = torch.floor((c * x + s * y) / pitch + p / 2).long().clamp(0, p - 1)
        j = torch.floor((-s * x + c * y) / pitch + p / 2).long().clamp(0, p - 1)
        return j * p + i

    def field(self, plates, idx):
        """plates: list of flat relief arrays in waves (None = blank glass); idx: list of (B or 1, n, n) index maps."""
        e = None
        for q, (p, ix) in enumerate(zip(plates, idx, strict=True)):
            if q:
                e = torch.fft.ifft2(torch.fft.fft2(e) * self.h[q - 1])
            if p is None:
                t = self.ap.to(torch.complex64).expand(ix.shape)
            else:
                a = p[ix] * self.k
                t = torch.polar(self.ap.expand_as(a).contiguous(), a)
            e = t if e is None else e * t
        return e

    def far(self, e):
        """Intensity normalised so that the sum over a full period at over=1 equals the transmitted fraction."""
        a = self.far_field(e)
        return a.real**2 + a.imag**2

    def far_field(self, e):
        return (self.kv @ e @ self.ku) / (torch.sqrt(self.power) * self.n)


def metrics(i, t):
    """i, t: (B, h, w). One brightness scale shared by all frames."""
    s = (i * t).sum() / (i * i).sum()
    e = s * i - t
    mse = (e**2).mean(dim=(1, 2))
    ic, tc = i - i.mean((1, 2), keepdim=True), t - t.mean((1, 2), keepdim=True)
    corr = (ic * tc).sum((1, 2)) / torch.sqrt((ic**2).sum((1, 2)) * (tc**2).sum((1, 2)))
    return {
        "psnr_db": (10 * torch.log10(t.max() ** 2 / mse)).mean().item(),
        "corr": corr.mean().item(),
        "corr_min": corr.min().item(),
    }


def efficiency(i, over):
    return (i.sum((1, 2)) / over**2).mean().item()


def design(o: Optics, targets, angles, iters=300, lr=0.08, eff=0.05, jitter_um=0.0, jitter_rad=0.0, batch=5,
           per_step=None, seed=0, log=print, model=None, smooth=0.4, init=None):
    """targets: (K, h*over, w*over[, colors]) intensities in 0..1. angles: (K, L) plate angles in rad.

    per_step: frames drawn per optimizer step (None = all). Returns list of (P, P) reliefs in waves and metrics.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = model or Model(o)
    angles = np.asarray(angles, float)
    k, nl = angles.shape
    t = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
    if t.ndim == 3:
        t = t[..., None]
    colors = o.colors_um or (o.wavelength_um,)
    amp = torch.sqrt(t)
    norm = (t.sum() / k / len(colors)).item()
    scale = eff / (norm / o.over**2)  # intensity that a fully white pixel should get
    plates = [(torch.as_tensor(init[q].ravel()).to(m.dev) if init is not None
               else torch.rand(o.pixels**2, device=m.dev) * o.waves).requires_grad_(True) for q in range(nl)]
    opt = torch.optim.Adam(plates, lr=lr / (2 * math.pi), betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda q: min(1, 5 * (1 - q / iters) + 0.02))
    # vortex-free starting phase on the wall that spreads each frame's light over the aperture
    qu = math.pi * 0.35 / (o.win_w / 2) * m.u**2
    qv = math.pi * 0.35 / (o.win_h / 2) * (m.v - o.win_cy) ** 2
    ph = (qv[:, None] + qu[None]).to(m.dev)
    phasor = torch.polar(torch.ones_like(ph), ph)
    still = [np.ptp(angles[:, q]) == 0 for q in range(nl)]
    n_step = per_step or k
    order, t0 = [], time.time()
    for it in range(iters):
        opt.zero_grad(set_to_none=True)
        if len(order) < n_step:
            order = order + rng.permutation(k).tolist()
        now, order = order[:n_step], order[n_step:]
        # a fresh sub-sample grid offset each step, so pixel-edge staircases cannot be learned
        m.off = tuple((rng.random(2) - 0.5) * m.dx)
        base = [m.index(angles[0, q])[None] if still[q] else None for q in range(nl)]
        tot = 0.0
        for b in range(0, n_step, batch):
            ks = now[b : b + batch]
            idx = []
            for q in range(nl):
                if still[q] and (q == 0 or not (jitter_um or jitter_rad)):
                    idx.append(base[q])
                    continue
                j = rng.normal(size=(len(ks), 3)) * (q > 0)  # plate 0 is the reference
                idx.append(torch.stack([m.index(angles[f, q] + jitter_rad * r[0], jitter_um * r[1], jitter_um * r[2])
                                        for f, r in zip(ks, j, strict=True)]))
            for c, wl in enumerate(colors):
                if len(colors) > 1:
                    m.set_color(wl)
                e = m.far_field(m.field(plates, idx)) / math.sqrt(scale)
                a = amp[ks, ..., c].to(m.dev)
                if it < smooth * iters:
                    d = e - a * phasor
                    loss = (d.real**2 + d.imag**2).sum()
                else:
                    loss = ((torch.sqrt(e.real**2 + e.imag**2 + 1e-4) - a) ** 2).sum()
                loss = loss / (norm * n_step * len(colors))
                loss.backward()
                tot += loss.detach()
        opt.step()
        if len(colors) > 1:
            with torch.no_grad():
                for p in plates:
                    p.clamp_(0, o.waves)
        sched.step()
        if log and (it % max(1, iters // 6) == 0 or it == iters - 1):
            log(f"it {it} loss {tot.item():.4f} t {time.time() - t0:.1f}s", flush=True)
    m.off = (0.0, 0.0)
    plates = [p.detach() if len(colors) > 1 else p.detach() % 1 for p in plates]
    sel = np.unique(np.linspace(0, k - 1, min(k, 48)).astype(int))
    met = []
    for c, wl in enumerate(colors):
        m.set_color(wl)
        i = play(m, plates, angles[sel])
        met.append(metrics(i, t[sel][..., c]) | {"efficiency": efficiency(i, o.over)})
    met = {key: float(np.mean([q[key] for q in met])) for key in met[0]} | {"seconds": time.time() - t0}
    return [p.reshape(o.pixels, -1).cpu().numpy() for p in plates], met


@torch.no_grad()
def play(m, plates, angles, shift_um=(0.0, 0.0), dtheta=0.0):
    """Far-field frames. shift_um and dtheta misplace the moving plates.

    A third and later plate is misplaced the opposite way, so moving plates are also off relative to each other.
    """
    sign = [0, 1, -1, 1]
    ps = [None if p is None else torch.as_tensor(p, dtype=torch.float32).flatten().to(m.dev) for p in plates]
    out = []
    for row in np.asarray(angles, float):
        idx = [m.index(a + dtheta * sign[q], shift_um[0] * sign[q], shift_um[1] * sign[q])[None]
               for q, a in enumerate(row)]
        out.append(m.far(m.field(ps, idx)).cpu())
    return torch.cat(out)
