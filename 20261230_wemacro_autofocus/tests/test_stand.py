"""Tilt and turn control on simulated controllers, and the frames against cases worked by hand."""

import asyncio
import itertools
import pathlib
import shutil
import sys

import numpy as np
import pytest
import yaml
from simulators import SimStandTic

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import stage as xy
import stand as st

MECHANICS = """
control:
  tilt: {motor_steps: {v: 200}, microsteps: {v: 8}, gear_ratio: {v: 7.5}, soft_limits_deg: {v: [0, 55]},
         hard_stops_deg: {v: [-3, 58]}, home_direction: {v: reverse}, home_offset_deg: {v: -1.5},
         approach: {v: increasing}, take_up_deg: {v: 1.0}, max_speed_deg_s: {v: 5},
         current_ma: {v: 634, basis: "step below the 670 mA of the motor"}}
  turn: {motor_steps: {v: 200}, microsteps: {v: 8}, gear_ratio: {v: 5.0}, soft_limits_deg: {v: null},
         home_direction: {v: reverse}, home_offset_deg: {v: -3}, approach: {v: increasing},
         take_up_deg: {v: 1.5}, max_speed_deg_s: {v: 15}, current_ma: {v: 343, basis: "step below the 400 mA of the motor"}}
"""


def config(tmp_path, change=None):
    """The real stand_drive.yaml with the mechanics above, changed by `change(control)`."""
    shutil.copy(xy.CONFIG / "stand_drive.yaml", tmp_path)
    mechanics = yaml.safe_load(MECHANICS)
    if change:
        change(mechanics["control"])
    (tmp_path / "motor_stand.yaml").write_text(yaml.safe_dump(mechanics))
    return st.load(tmp_path)


@pytest.fixture
def cfg(tmp_path):
    return config(tmp_path) | {"settle_s": 0}


SAMPLES = st.settings_value("forbidden_samples")


def table(rows, slide=0, magnification=2, carrier="osfp"):
    return st.check_table(rows, SAMPLES, carrier, slide, magnification)


def free(tilt, turn):
    return None


def tics():
    return SimStandTic(at=1500), SimStandTic(at=5000, full_turn=8000)


def use(cfg, work, pair=None):
    pair = pair or tics()

    async def go():
        async with st.Stand(*pair, cfg, lambda m: None, poll=0) as stand:
            await work(stand)

    asyncio.run(go())
    return pair


def test_homes_and_arrives_from_the_same_side(cfg):
    async def work(stand):
        with pytest.raises(st.StageError, match="home"):
            await stand.move_to(10, 10, free)
        await stand.home()
        assert stand.position() == pytest.approx((0, 0), abs=0.03)
        pair[1].passed.clear()
        for tilt, turn in ((55, 90), (30, 45), (30, 45), (0, 359), (12.5, 0)):
            assert await stand.move_to(tilt, turn, free) == pytest.approx((tilt, turn % 360), abs=0.03)
            for tic in pair:
                assert tic.table == tic.motor - tic.lash  # gear play always taken up the same way

    pair = tics()
    use(cfg, work, pair)
    after = pair[1].passed
    assert all(b >= a for a, b in itertools.pairwise(after))  # the turn never runs backward after homing
    assert pair[1].motor - pair[1].zero > 2 * 8000  # and passed its home notch without stopping
    assert all(t.currents[-1] == 2 for t in pair)


def test_limits_and_forbidden_poses_send_nothing(cfg):
    blocked = table([{"tilt": [40, None], "turn": [135, 225], "why": "lens"}])

    async def work(stand):
        await stand.home()
        sent = [len(t.history) for t in pair]
        for tilt, turn in ((-0.5, 0), (55.5, 0), (float("nan"), 0), (10, float("inf")), (50, 180)):
            with pytest.raises(ValueError):
                await stand.move_to(tilt, turn, blocked)
        assert sent == [len(t.history) for t in pair]

    pair = tics()
    use(cfg, work, pair)


def test_goes_around_forbidden_poses(cfg):
    blocked = table([{"tilt": [40, None], "turn": [135, 225], "why": "lens"}])
    seen = []

    async def work(stand):
        await stand.home()
        await stand.move_to(50, 90, blocked)
        for tic in pair:
            real = tic.get_misc_flags
            tic.get_misc_flags = lambda real=real: (real(), seen.append(stand.position()))[0]
        await stand.move_to(50, 270, blocked)
        assert stand.position() == pytest.approx((50, 270), abs=0.03)

    pair = tics()
    use(cfg, work, pair)
    assert len(seen) > 20 and not any(blocked(*p) for p in seen)
    assert min(p[0] for p in seen) <= 40
    legs = st.route(cfg, (50, 90), (50, 270), blocked)
    assert [a for a, _ in legs] == ["tilt", "turn", "tilt"]
    wall = table([{"turn": [90, 120]}])
    with pytest.raises(ValueError, match="no clear way"):
        st.route(cfg, (0, 75), (0, 180), wall)


def test_switch_fault_and_lost_link_stop_both(cfg):
    async def switch(stand):
        await stand.home()
        pair[0].zero = -100  # the count is off, so a legal target runs into the switch
        pair[0].motor = pair[0].table = 50
        pair[0].target = None
        await stand.move_to(0, 0, free)

    async def driver(stand):
        await stand.home()
        pair[1].error = 2
        await stand.move_to(10, 0, free)

    async def unplugged(stand):
        await stand.home()

        read, left = pair[1].get_misc_flags, iter(range(4))

        def gone():
            if next(left, None) is None:
                raise OSError("unplugged")
            return read()

        pair[1].get_misc_flags = gone
        await stand.move_to(10, 0, free)

    for work, error in ((switch, st.StageError), (driver, st.StageError), (unplugged, OSError)):
        pair = tics()
        with pytest.raises(error):
            use(cfg, work, pair)
        assert pair[0].target is None and pair[1].target is None


def test_refuses_wrong_controller_settings(cfg):
    for name, value, text in (
        ("mode", 1, "control mode"),
        ("pin", "", "limit switch"),
        ("homing_speed", 10**4, "speed"),
    ):
        pair = tics()
        setattr(pair[1].settings, name, value)
        with pytest.raises(st.StageError, match=text):
            use(cfg, lambda stand: stand.home(), pair)


def test_homing_forward_and_arriving_downward(tmp_path):
    def flip(control):
        control["tilt"] |= {
            "home_direction": {"v": "forward"},
            "home_offset_deg": {"v": 57},
            "approach": {"v": "decreasing"},
        }

    cfg = config(tmp_path, flip) | {"settle_s": 0}

    async def work(stand):
        await stand.home()
        for tilt in (20, 40, 0, 55):
            assert (await stand.move_to(tilt, 0, free))[0] == pytest.approx(tilt, abs=0.03)
            assert pair[0].table == pair[0].motor

    pair = SimStandTic(at=-900, side="forward"), tics()[1]
    use(cfg, work, pair)


def test_configuration_errors_are_clear(tmp_path):
    with pytest.raises(st.StageError, match="motor_stand.yaml is missing"):
        st.load(tmp_path)

    def drop(control):
        del control["tilt"]["gear_ratio"]
        control["turn"]["home_offset_deg"]["v"] = None

    with pytest.raises(st.StageError, match=r"control.tilt.gear_ratio, control.turn.home_offset_deg"):
        config(tmp_path, drop)
    for axis, key, value, text in (
        ("tilt", "soft_limits_deg", None, "soft_limits_deg"),
        ("tilt", "take_up_deg", 2, "homing switch"),
        ("tilt", "soft_limits_deg", [0, 59], "hard stops"),
        ("tilt", "microsteps_per_deg", 30, "does not match"),
        ("turn", "approach", "decreasing", "away from its home switch"),
        ("turn", "home_direction", "left", "home_direction"),
    ):
        with pytest.raises(st.StageError, match=text):
            config(tmp_path, lambda c, a=axis, k=key, v=value: c[a].update({k: {"v": v}}))


def test_each_motor_gets_its_own_current(tmp_path):
    cfg = config(tmp_path) | {"settle_s": 0}
    pair = use(cfg, lambda stand: stand.home())
    assert set(pair[0].currents) == {2, 5} and set(pair[1].currents) == {2, 3}  # Tic codes: 174, 343, 634 mA

    def change(**entry):
        return lambda control: control["turn"].update(entry)

    for entry, text in (
        ({"current_ma": {"v": 634, "basis": "below the 400 mA of the motor"}}, "rated 400 mA"),
        ({"current_ma": {"v": 343}, "rated_ma": {"v": 300}}, "rated 300 mA"),
        ({"current_ma": {"v": 343, "basis": "chosen"}}, "control.turn.rated_ma"),
        ({"current_ma": {"v": 100, "basis": "below the 400 mA of the motor"}}, "hold_current_ma"),
    ):
        with pytest.raises(st.StageError, match=text):
            config(tmp_path, change(**entry))
    config(tmp_path, change(current_ma={"v": 343}, rated_ma={"v": 400}))


def test_forbidden_list_is_strict_between_samples():
    row = {"tilt": [40, None], "turn": [-30, 30], "slide": [None, 9], "magnification": [3, None], "why": "x"}
    hit = table([row], 0, 5)
    assert hit(45, 0) == "x" and hit(55, 345) and not hit(40, 0) and not hit(45, 30) and not hit(45, 180)
    # just outside the row, but next to a refused sample: 45 in tilt, 15 in turn
    assert hit(40.5, 15) and hit(45, 29.5) and hit(40.5, 29.5) and not hit(40.5, 30.5) and not hit(39.5, 0)
    assert table([row], 8, 5)(45, 0) and not table([row], 9, 5)(45, 0)
    assert table([row], 0, 3.2)(45, 0) and not table([row], 0, 3)(45, 0)
    # two rows that touch at a corner: between them one neighbor is refused
    corner = table([{"tilt": [30, 40], "turn": [0, 30]}, {"tilt": [35, 45], "turn": [15, 45]}])
    assert corner(37, 16) and corner(38, 29) and not corner(29, 29)
    # a step count a little off a sample is still that sample
    assert not hit(40.02, 0) and not hit(45, 29.98) and hit(55.02, 0) == "x" and not table([row], 0, 3)(55.02, 0)
    assert table([row])(55.2, 100) == "beyond the checked range"
    assert table([{"tilt": [None, 15], "turn": [0, 30]}])(3, 15)  # below the first sample, that sample counts


def test_setups_that_were_not_checked_are_refused(tmp_path):
    row = [{"tilt": [55, None]}]
    for change in ({"magnification": 1}, {"magnification": 1.9}, {"carrier": "board"}, {"carrier": None}, {"slide": 38},
                   {"slide": 31, "carrier": "qsfp"}, {"slide": float("nan")}):  # fmt: skip
        with pytest.raises(st.StageError):
            table(row, **change)
    table(row, slide=30, carrier="qsfp")
    for bad in ({"tlt": [1, 2]}, {"tilt": [42, None]}, {"turn": [0, 20]}, {"slide": [10, None]}):
        with pytest.raises(st.StageError, match="forbidden list"):
            table([bad])
    config(tmp_path)  # a motor_stand.yaml without a list
    with pytest.raises(st.StageError, match="no list of forbidden poses"):
        st.forbidden("osfp", 0, 2, tmp_path)


def test_real_list_loads_and_is_the_only_one():
    raw = yaml.safe_load((xy.CONFIG / "stand_drive.yaml").read_text())
    assert "forbidden" not in raw
    rows = yaml.safe_load((xy.CONFIG / "motor_stand.yaml").read_text())["forbidden"]
    hit = st.forbidden("osfp", 0, 5)
    grid = [(t, u) for t in SAMPLES["tilt"] for u in range(0, 360, 15)]
    count = 0
    for tilt, turn in grid:  # on a sample the answer is what the rows say, no more
        inside = any(
            r.get("tilt", [0])[0] < tilt
            and ("turn" not in r or 0 < (turn - r["turn"][0]) % 360 < r["turn"][1] - r["turn"][0])
            and (r.get("slide", [None])[0] is None or r["slide"][0] < 0)
            and (r.get("slide", [0, None])[1] is None or r["slide"][1] > 0)
            for r in rows
        )
        assert bool(hit(tilt, turn)) == inside, (tilt, turn)
        count += inside
    assert 0 < count < len(grid) / 4


@pytest.mark.parametrize("axis, steps, ok", [
    (0, 0, True), (0, 32, False), (0, -32, False), (0, 8, True), (1, 32, False), (1, -64, False), (1, 0, True),
])  # fmt: skip
def test_home_check_finds_lost_steps(cfg, axis, steps, ok):
    """32 microsteps = 4 full steps, the least a stepper loses: 0.96 deg of tilt, 1.44 deg of turn."""
    result = {}

    async def work(stand):
        await stand.home()
        for turn in (90, 200, 10, 300, 40):
            await stand.move_to(30, turn, free)
        pair[axis].slip(steps)
        result.update(await stand.check_home(free))
        assert stand.position() == pytest.approx((0, 0), abs=0.03) and stand.counts() == stand.rest_counts()
        assert (await stand.check_home(free))["ok"]  # the count is right again

    pair = tics()
    use(cfg, work, pair)
    assert result["ok"] == ok
    name, other = ("tilt", "turn") if axis == 0 else ("turn", "tilt")
    assert result[name]["off_deg"] == pytest.approx(-steps / pair_per_deg(cfg, name), abs=0.15)
    assert result[other]["ok"]


def pair_per_deg(cfg, name):
    return 200 * 8 * cfg[name]["gear_ratio"] / 360


def test_home_check_after_running_into_the_far_end(cfg):
    async def work(stand):
        await stand.home()
        await stand.move_to(20, 0, free)
        pair[0].slip(-160)  # stalled against something for 4.8 degrees
        await stand.move_to(40, 0, free)
        check = await stand.check_home(free)
        assert not check["ok"] and not check["tilt"]["ok"] and check["turn"]["ok"]

    pair = tics()
    use(cfg, work, pair)


def test_home_check_needs_a_slow_approach(cfg):
    async def work(stand):
        stand.poll = 0.05
        stand.can_check_home()
        pair[1].away = 50_000_000
        with pytest.raises(st.StageError, match="homing speed away"):
            stand.can_check_home()

    pair = tics()
    use(cfg, work, pair)


GEOMETRY = st.settings("geometry")[0] | {"stage_on_axis_mm": [11.5, 11.5]}


def test_frames_against_cases_worked_by_hand():
    g = st.Geometry(GEOMETRY, 2)
    d = g.view_distance
    assert d == pytest.approx(238 / 3)

    def camera(tilt=0, turn=0, slide=0, stage=(11.5, 11.5), focus=137):
        return g.camera_to_module(tilt, turn, slide, stage, focus)

    # nothing moved: right in the picture is +X, down is toward the pillar, camera straight above the axis
    want = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, d], [0, 0, 0, 1]]
    np.testing.assert_allclose(camera(), want, atol=1e-9)
    # rail up 2 mm: camera 2 mm higher
    np.testing.assert_allclose(camera(focus=139)[:3, 3], [0, 0, d + 2], atol=1e-9)
    # slide 5 toward +Y: the module moves +Y under the camera, so the camera is at -5 in the module
    np.testing.assert_allclose(camera(slide=5)[:3, 3], [0, -5, d], atol=1e-9)
    # stage reading X +1 is rig X -1, so the camera is at +1; Y likewise
    np.testing.assert_allclose(camera(stage=(12.5, 13.5))[:3, 3], [1, 2, d], atol=1e-9)
    # turn 90 about +Z takes module X to rig Y; the camera at rig X +1 is at module Y -1
    np.testing.assert_allclose(camera(turn=90, stage=(12.5, 11.5))[:3, 3], [0, -1, d], atol=1e-9)
    # tilt 90 about -X takes +Y to -Z and +Z to +Y: straight above is then module -Y
    np.testing.assert_allclose(camera(tilt=90)[:3, 3], [0, -d, 0], atol=1e-9)
    # turn rides on tilt: turned 90 first, module X lies along the tilted Y, so straight above is module -X
    np.testing.assert_allclose(camera(tilt=90, turn=90)[:3, 3], [-d, 0, 0], atol=1e-9)
    # tilt 30: camera center leans by 30 degrees toward -Y
    np.testing.assert_allclose(camera(tilt=30)[:3, 3], [0, -d / 2, d * 3**0.5 / 2], atol=1e-9)


def test_axis_crossing_stays_put_and_aim_keeps_the_subject_centered():
    g, rng = st.Geometry(GEOMETRY, 3), np.random.default_rng(0)
    at = g.module_to_rig(37, 200, 0, [11.5, 11.5]) @ [0, 0, 0, 1]
    np.testing.assert_allclose(at[:3], [0, 15.3, 137], atol=1e-9)
    for _ in range(20):
        subject, tilt, turn, slide = (
            rng.uniform(-3, 3, 3),
            rng.uniform(0, 55),
            rng.uniform(0, 360),
            rng.uniform(-20, 20),
        )
        stage, height = g.aim(subject, tilt, turn, slide)
        rig = g.module_to_rig(tilt, turn, slide, stage) @ [*subject, 1]
        np.testing.assert_allclose(rig[:3], [0, 15.3, height], atol=1e-9)
        # seen from the camera: on the axis, at the view distance
        seen = np.linalg.inv(g.camera_to_module(tilt, turn, slide, stage, height)) @ [*subject, 1]
        np.testing.assert_allclose(seen[:3], [0, 0, g.view_distance], atol=1e-9)
    np.testing.assert_allclose(g.subject([12.5, 11.5], 0.5, 4), [1, -4, 0.5], atol=1e-9)


def test_same_motion_as_the_cad():
    trimesh = pytest.importorskip("trimesh")
    motions = yaml.safe_load((xy.CONFIG.parent / "cad" / "motions.json").read_text())["motions"]
    pose, m = {"tilt": 40, "turn": 70, "slide": 6}, np.eye(4)
    for name in ("slide", "turn", "tilt"):
        d = motions[name]
        if d["type"] == "linear":
            m = trimesh.transformations.translation_matrix(np.array(d["axis"]) * pose[name]) @ m
        else:
            m = trimesh.transformations.rotation_matrix(np.radians(pose[name]), d["axis"], d["point"]) @ m
    ours = st.Geometry(GEOMETRY, 2).module_to_rig(40, 70, 6, [11.5, 11.5])
    np.testing.assert_allclose(ours, m @ st.shift([0, 15.3, 137]), atol=1e-9)


def test_forbidden_list_must_fit_the_measured_base_position(tmp_path):
    def problem(**doc):
        (tmp_path / "motor_stand.yaml").write_text(yaml.safe_dump(doc))
        return st.base_problem(tmp_path)

    measured = {"offset_y": {"v": 1.2, "basis": "measured 2026-12-30 with calipers"}}
    assert problem(base=measured, forbidden_base_offset_y={"v": 1.2, "basis": "x"}) is None
    assert problem(base=measured, forbidden_base_offset_y=1.2) is None
    assert "1.2 mm, the list was made for 0 mm" in problem(base=measured, forbidden_base_offset_y=0)
    assert "forbidden_base_offset_y" in problem(base=measured)
    for base in ({}, {"offset_y": {"v": 0, "basis": "assumed: middle"}}, {"offset_y": 0}):
        assert "measured" in problem(base=base, forbidden_base_offset_y=0)
