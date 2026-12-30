"""Focus search on a simulated rail with backlash and a simulated defocused image."""

import asyncio
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import autofocus as af
from focus_metric import blur


class FakeRail:
    def __init__(self, backlash_um=60):
        self.cmd, self.real, self.lash = 0.0, 0.0, backlash_um

    async def move_to(self, pulses, settle=0):
        um = pulses / af.PULSES_PER_UM
        assert abs(um) <= af.TRAVEL_LIMIT
        self.cmd = um
        self.real = max(self.real, um - self.lash) if um > self.real else min(self.real, um)


class FakeCam:
    def __init__(self, rail, focus):
        rng = np.random.default_rng(1)
        self.rail, self.focus, self.rng = rail, focus, rng
        self.scene = np.kron(rng.random((60, 90)), np.ones((6, 6))) * 200

    def grab(self, count, skip=0):
        n = 1 + int(abs(self.rail.real - self.focus) / 3)
        image = blur(np.pad(self.scene, 80, mode="edge"), min(n, 120))
        return image[60:300, 60:400] + self.rng.normal(0, 4 / count**0.5, (240, 340))


@pytest.mark.parametrize("focus", [-110, 5, 90, 330])
def test_finds_focus(focus):
    rail = FakeRail()
    cam = FakeCam(rail, focus)
    asyncio.run(af.focus(cam, rail, lambda m: None))
    assert abs(rail.real - focus) <= 4


def test_flat_image_is_refused():
    rail = FakeRail()
    cam = FakeCam(rail, 0)
    cam.scene[:] = 100
    with pytest.raises(RuntimeError):
        asyncio.run(af.focus(cam, rail, lambda m: None))


def test_exposure_converges():
    class Cam:
        now = {"shutter": 0x88, "iso": 0x48}

        def settings(self):
            opts = {"shutter": list(range(0x10, 0xA1)), "iso": list(range(0x48, 0x81))}
            s = {k: {"value": v, "options": opts[k]} for k, v in self.now.items()}
            return s | {"battery": {"value": 2}, "mode": {"value": 3}}

        def set(self, **v):
            self.now = self.now | v

        def grab(self, count, skip=0):
            stops = (self.now["iso"] - self.now["shutter"] + 0x40) / 8
            return np.full((50, 50), min(255, 4 * 2 ** (stops / 2.2)))

    assert 120 <= asyncio.run(af.expose(Cam(), lambda m: None)) <= 225
