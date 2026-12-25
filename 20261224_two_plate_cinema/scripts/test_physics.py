"""Analytic checks of scripts/core.py: uv run pytest scripts/test_physics.py"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import j1

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

DEV = core.DEV
TINY_GAP = (((0.0, "air"),),)


def model(p=128, **kw):
    kw = dict(gaps=TINY_GAP, win_w=16, win_h=16, win_cy=0.0) | kw
    return core.Model(core.Optics(pixels=p, **kw), DEV)


def test_silica_index_matches_published():
    # Malitson 1965 table values (20 C): F line, d line, C line and 1.52952 um
    for wl, n in ((0.486133, 1.46313), (0.587561, 1.45846), (0.656272, 1.45637), (1.52952, 1.44427)):
        assert core.silica_index(wl) == pytest.approx(n, abs=1.5e-5)


def test_blank_plates_give_airy_pattern():
    m = model(256)
    i = core.play(m, [None, None], [[0.0, 0.3]])[0].numpy()
    u, v = np.meshgrid(m.u.numpy(), m.v.numpy())
    r = np.pi * np.hypot(u, v)
    airy = math.pi / 4 * (2 * j1(r) / r) ** 2  # peak is the open share of the square, pi/4
    assert np.abs(i - airy).max() < 3e-3 * airy.max()


def test_wall_sums_to_transmitted_light():
    """Parseval: unit spacing over one full period must collect everything that leaves the plates."""
    p = 64
    m = model(p, gaps=(((50.0, "air"),),), win_w=2 * p, win_h=2 * p, over=1)
    plates = [np.random.default_rng(s).random((p, p)) for s in (1, 2)]
    i = core.play(m, plates, [[0.0, 0.7]])[0]
    idx = [m.index(a)[None] for a in (0.0, 0.7)]
    ts = [torch.as_tensor(q, dtype=torch.float32).flatten().to(m.dev) for q in plates]
    e = m.field(ts, idx)
    left = ((e.abs() ** 2).sum() / m.power).item()
    assert 0.5 < left < 1
    assert i.sum().item() == pytest.approx(left, rel=1e-3)


@pytest.mark.parametrize("period,angle", [(8, 0.0), (16, 0.0), (8, math.pi / 2), (8, math.pi)])
def test_blazed_grating_lands_where_predicted(period, angle):
    """Phase rising along +x sends the light to u = +P/period; turning the plate by +90 degrees sends it to +v."""
    p, order = 256, 256 // period
    m = model(p, win_w=2 * order + 16, win_h=2 * order + 16)
    g = np.tile((np.arange(p) % period) / period, (p, 1))
    i = core.play(m, [None, g], [[0.0, angle]])[0].numpy()
    a, b = np.unravel_index(i.argmax(), i.shape)
    assert m.u[b].item() == pytest.approx(order * math.cos(angle), abs=0.26)
    assert m.v[a].item() == pytest.approx(order * math.sin(angle), abs=0.26)
    # A staircase with N steps puts sinc^2(1/N) into the first order; s samples per pixel replace the
    # integral over a step by a sum: (sin(pi/N) / (s sin(pi/(N s))))^2.
    s = m.o.sub
    want = (math.sin(math.pi / period) / (s * math.sin(math.pi / (period * s)))) ** 2
    assert want == pytest.approx(np.sinc(1 / period) ** 2, rel=0.02)
    peak = i.max() / core.play(model(p), [None, None], [[0.0, 0.0]]).max().item()
    assert peak == pytest.approx(want, rel=0.01)


def test_gap_propagates_a_gaussian_beam():
    layers = ((1500.0, "silica"), (3000.0, "air"))
    m = model(256, gaps=(layers,))
    wl, w0 = 0.532, 60.0
    r2 = (m.x**2 + m.y**2).cpu().numpy().astype(float)
    e = torch.as_tensor(np.exp(-r2 / w0**2).astype("complex64")).to(m.dev)
    got = torch.fft.ifft2(torch.fft.fft2(e) * m.h[0]).cpu().numpy()
    z = sum(d / (core.silica_index(wl) if mat == "silica" else 1) for d, mat in layers)
    q = z - 1j * math.pi * w0**2 / wl
    want = (q - z) / q * np.exp(1j * math.pi / wl * r2 / q)
    assert np.abs(got - want).max() < 2e-3


def test_talbot_self_image():
    """A grating repeats itself after one Talbot length and appears shifted by half a period after half of it."""
    period, wl = 32.0, 0.532
    length = wl / (1 - math.sqrt(1 - (wl / period) ** 2))
    for frac, shift in ((1.0, 0), (0.5, 8)):  # samples of 2 um: half a period is 8
        m = model(128, gaps=(((length * frac, "air"),),))
        line = 1 + 0.6 * torch.cos(2 * math.pi * m.c / period)
        e = line.expand(m.n, -1).to(torch.complex64)
        got = torch.fft.ifft2(torch.fft.fft2(e) * m.h[0]).abs().cpu()
        assert torch.allclose(got, torch.roll(e.abs().cpu(), shift, 1), atol=2e-3)


def test_half_turn_is_an_array_flip():
    p = 128
    m = model(p)
    a = np.random.default_rng(0).random((p, p))
    ap = m.ap.cpu().numpy().astype(bool)
    flat = a.ravel()
    turned, flipped = flat[m.index(math.pi).cpu().numpy()], a[::-1, ::-1].ravel()[m.index(0.0).cpu().numpy()]
    assert np.array_equal(turned[ap], flipped[ap])


def test_quarter_turn_direction():
    p = 64
    m = model(p)
    a = np.random.default_rng(0).random((p, p))
    got = a.ravel()[m.index(math.pi / 2).cpu().numpy()]
    want = np.rot90(a, -1).ravel()[m.index(0.0).cpu().numpy()]  # rows run along +y, so this is counter-clockwise
    ap = m.ap.cpu().numpy().astype(bool)
    assert np.array_equal(got[ap], want[ap])


def test_other_laser_keeps_the_wall_fixed():
    """A linear ramp keeps its deflection angle except for glass dispersion; the Airy width grows with wavelength."""
    m = model(256)
    m.set_color(0.638)
    i = core.play(m, [None, None], [[0.0, 0.0]])[0].numpy()
    u, v = np.meshgrid(m.u.numpy(), m.v.numpy())
    r = np.pi * np.hypot(u, v) * 0.532 / 0.638
    airy = math.pi / 4 * (2 * j1(r) / r) ** 2
    assert np.abs(i - airy).max() < 3e-3 * airy.max()
