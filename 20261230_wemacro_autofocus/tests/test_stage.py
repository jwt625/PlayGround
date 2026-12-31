"""Stage control on simulated controllers."""

import asyncio
import pathlib
import sys

import pytest
from simulators import SimTic

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import stage as xy

CFG = xy.load("stage") | {"settle_s": 0, "gear_ratio": 1.5, "thimble_mm_per_turn": 0.5}


def session(work, tics=None, cfg=CFG):
    tics = tics or (SimTic(), SimTic(at=70_000))

    async def go():
        async with xy.Stage(*tics, cfg, lambda m: None, poll=0.001) as stage:
            return await work(stage)

    return tics, go


def test_homes_and_arrives_from_the_same_side():
    async def work(stage):
        assert not stage.homed()
        with pytest.raises(xy.StageError, match="home"):
            await stage.move_to(5, 5)
        await stage.home()
        errors = []
        for x, y in ((5, 20), (3, 21), (3, 4), (3, 4), (21.9, 1.0)):
            assert await stage.move_to(x, y) == pytest.approx((x, y), abs=1 / 4800)
            errors += [t.table - t.zero - round(mm * 4800) for t, mm in zip(tics, (x, y))]
        assert set(errors) == {-300}  # backlash is always taken up the same way

    tics, go = session(work)
    asyncio.run(go())
    assert all(set(t.currents) == {2, 5} and t.currents[-1] == 2 for t in tics)  # 174 mA at rest


@pytest.mark.parametrize("x, y", [(0.5, 5), (5, 24.5), (float("nan"), 5)])
def test_soft_limits(x, y):
    async def work(stage):
        await stage.home()
        sent = [len(t.history) for t in tics]
        with pytest.raises(ValueError):
            await stage.move_to(x, y)
        assert sent == [len(t.history) for t in tics]

    tics, go = session(work)
    asyncio.run(go())


def test_position_survives_a_new_session():
    async def first(stage):
        await stage.home()
        await stage.move_to(5, 5)

    tics, go = session(first)
    asyncio.run(go())

    async def second(stage):
        assert stage.homed() and stage.position() == pytest.approx((5, 5))
        await stage.move_to(6, 6)

    asyncio.run(session(second, tics)[1]())


@pytest.mark.parametrize("break_it", ["driver", "stuck", "usb"])
def test_any_fault_stops_both_axes(break_it, monkeypatch):
    async def work(stage):
        await stage.home()
        if break_it == "driver":
            tics[1].error = 2
        elif break_it == "stuck":
            tics[1].stuck = True
        else:
            read, left = tics[1].get_misc_flags, iter([1])

            def unplugged():
                if next(left, None) is None:
                    raise OSError("unplugged")
                return read()

            tics[1].get_misc_flags = unplugged
        with pytest.raises((xy.StageError, OSError)):
            await stage.move_to(1.5, 1.5)
        assert tics[0].target is None and not stage.moving
        with pytest.raises((xy.StageError, OSError)):
            await stage.move_to(2, 2)

    cfg = CFG | {"speed_mm_s": 5, "accel_mm_s2": 100}
    monkeypatch.setattr(xy.time, "monotonic", fast_clock(xy.time.monotonic)) if break_it == "stuck" else None
    tics, go = session(work, cfg=cfg)
    if break_it == "stuck":
        for t in tics:
            t.timeout = 1e9
    asyncio.run(go())


def fast_clock(real):
    begin = real()
    return lambda: begin + 20 * (real() - begin)


def test_keeps_the_controllers_awake_while_waiting():
    async def work(stage):
        await stage.home()
        await asyncio.sleep(1.3)
        await stage.move_to(2, 2)

    asyncio.run(session(work)[1]())


def test_refuses_a_controller_that_is_not_set_up():
    async def work(stage):
        await stage.home()

    for name, value, text in (
        ("mode", 1, "control mode"),
        ("pin", "", "no reverse limit switch"),
        ("forward_pin", "", "no forward limit switch"),
        ("homing_speed", 10**6, "speed"),
    ):
        tics, go = session(work)
        setattr(tics[0].settings, name, value)
        with pytest.raises(xy.StageError, match=text):
            asyncio.run(go())


def test_gear_ratio_comes_from_params(tmp_path):
    (tmp_path / "stage.yaml").write_text("stage: {gear_ratio: {value: 1.5, basis: x}}")
    assert xy.load("stage", tmp_path)["gear_ratio"] == 1.5
    (tmp_path / "params.yaml").write_text("drive: {gear_ratio: {v: 2.0, basis: choice}}")
    assert xy.load("stage", tmp_path)["gear_ratio"] == 2


class CoastingTic(SimTic):
    """Still runs for a while after a killed program; every look at the count finds it further on."""

    coasting = 0

    def get_current_position(self):
        self.motor += self.coasting
        self.coasting = max(0, self.coasting - 50)
        return super().get_current_position()

    def set_current_limit(self, code):
        assert not self.coasting, "holding current on a moving motor"
        super().set_current_limit(code)


def test_waits_for_standstill_before_the_holding_current():
    async def home(stage):
        await stage.home()

    tics = CoastingTic(), CoastingTic(at=70_000)
    asyncio.run(session(home, tics)[1]())
    tics[1].coasting = 200

    async def again(stage):
        assert stage.homed()
        await stage.move_to(2, 2)

    asyncio.run(session(again, tics)[1]())
    tics[1].coasting = 10**9

    async def never(stage):
        with pytest.raises(xy.StageError, match="still moving"):
            await stage._standstill(0.3)

    asyncio.run(never(xy.Stage(*tics, CFG, lambda m: None)))
