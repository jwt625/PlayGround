"""Range scan on a simulated tilted sample: plane, travel needed, and direction toward the sample."""

import asyncio

import numpy as np
import pytest
import range_scan as rs
from focus_metric import blur
from test_autofocus import FakeRail


class TiltedCam:
    """Best focus runs from left to right; moving up the rail makes the picture grow by `growth` per mm."""

    def __init__(self, rail, slope, growth):
        self.rail, self.slope, self.growth, self.rng = rail, slope, growth, np.random.default_rng(2)
        self.scene = np.kron(self.rng.random((240, 320)), np.ones((4, 4))) * 200

    def grab(self, count, skip=0):
        h, w = 640, 960
        zoom = 1 + self.growth * self.rail.real / 1000
        y = ((np.arange(h) - h / 2) / zoom + 480)[:, None]
        x = ((np.arange(w) - w / 2) / zoom + 640)[None, :]
        y0, x0 = y.astype(int), x.astype(int)
        fy, fx, s = y - y0, x - x0, self.scene
        image = (s[y0, x0] * (1 - fx) + s[y0, x0 + 1] * fx) * (1 - fy)
        image += (s[y0 + 1, x0] * (1 - fx) + s[y0 + 1, x0 + 1] * fx) * fy
        out = np.zeros((h, w))
        for c in range(0, w, 32):
            n = 1 + int(abs(self.rail.real - self.slope * (c + 16 - w / 2)) / 40)
            strip = np.pad(image, 40, mode="edge")[:, c + 40 - n // 2 : c + 72 + n - 1 - n // 2]
            out[:, c : c + 32] = blur(strip, n)[40 - n // 2 : 40 - n // 2 + h]
        return out + self.rng.normal(0, 1.5, (h, w))


@pytest.mark.parametrize("slope,growth", [(1.0, 0.01), (-3.0, -0.01)])
def test_plane_range_and_direction(slope, growth):
    rail = FakeRail(backlash_um=26)
    cam = TiltedCam(rail, slope, growth)
    z, stack = asyncio.run(rs.scan(cam, rail, -650, 890, 50, lambda m: None))
    _, result = rs.analyse(z, stack)
    low, high = result["plane_range_um"]
    assert result["plane_um_per_px"][0] == pytest.approx(slope, abs=0.15)
    assert high - low == pytest.approx(960 * abs(slope), rel=0.12)
    assert result["image_growth"]["per_mm"] == pytest.approx(growth, abs=0.003)
